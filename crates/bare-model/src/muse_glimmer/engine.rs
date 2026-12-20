use super::*;
use crate::engine::{argmax_f32, compute_prefix_reuse_len};
use crate::qwen3_moe::{run_copy_tasks, upload_f32, CopyTask};
use crate::BareModelEngine;
use bare_cuda::muse_glimmer_kernels::MuseGlimmerKernels;
use bare_cuda::{CudaContext, CudaError, CudaStream};
use bare_runtime::arena::{UnifiedArena, DEFAULT_ARENA_ALIGN};
use bare_runtime::mem_guard::MemoryGuard;
use std::collections::VecDeque;

mod draft;
use draft::{Draft, TAPS};

const B: usize = 8; // Maximum verification width. Only verification needs multiple logits.
const PREFILL: usize = 32;
const SCRATCH: [usize; 12] = [
    PREFILL * H,
    PREFILL * H,
    PREFILL * H,
    PREFILL * Q,
    PREFILL * KV,
    PREFILL * KV,
    PREFILL * Q,
    PREFILL * Q,
    PREFILL * I,
    PREFILL * I,
    PREFILL * I,
    B * V,
];

fn aligned(n: usize) -> usize {
    n.next_multiple_of(DEFAULT_ARENA_ALIGN)
}

fn matrix_bytes(n: usize, k: usize) -> usize {
    aligned(n * k / 2) + aligned(n * k / 16) + aligned(4)
}

fn read_ids(ids: &mut [u32], ptr: u64, stream: &CudaStream) -> Result<(), CudaError> {
    // SAFETY: u32 accepts all bit patterns, and the stream copy synchronizes before return.
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(ids.as_mut_ptr().cast(), std::mem::size_of_val(ids))
    };
    bare_cuda::copy_from_device_on_stream(bytes, ptr, stream)
}

// All rows of a prefill tile are written before attention. Leave enough
// space for the last row not to evict a key the first row still needs.
fn capacity(max_seq_len: usize, theta: f32) -> usize {
    if theta == 0. {
        max_seq_len
    } else {
        max_seq_len.min(WINDOW + PREFILL - 1)
    }
}

impl MuseGlimmerConfig {
    /// Bytes for packed weights, BF16 KV rings and scratch in one device arena.
    pub fn arena_bytes(&self, max_seq_len: usize) -> Result<usize, String> {
        if max_seq_len == 0 || max_seq_len > self.max_position_embeddings.min(1 << 20) {
            return Err(format!("invalid Muse Glimmer context length {max_seq_len}"));
        }
        let matrix = matrix_bytes;
        let weights = 2 * matrix(V, H)
            + aligned(H * 2)
            + L * (4 * aligned(H * 2) + 3 * matrix(Q, H) + 2 * matrix(KV, H) + 3 * matrix(I, H));
        let scratch = SCRATCH.iter().map(|n| aligned(2 * n)).sum::<usize>()
            + aligned(4 * B * V)
            + aligned(4 * B);
        self.theta
            .iter()
            .try_fold(weights + scratch, |total, &theta| {
                total
                    .checked_add(2 * aligned(2 * KV * capacity(max_seq_len, theta)))
                    .ok_or_else(|| "Muse Glimmer arena overflow".into())
            })
    }
}

struct Matrix {
    w: u64,
    sc: u64,
    global: u64,
    k: i32,
    n: i32,
}
struct Layer {
    norms: [u64; 4],
    proj: Vec<Matrix>,
    inputs: [f32; 3],
    keys: u64,
    values: u64,
    capacity: u32,
    theta: f32,
}
struct Upload<'a> {
    st: &'a ShardedSafetensors,
    arena: UnifiedArena,
    tasks: Vec<CopyTask>,
}
impl Upload<'_> {
    fn alloc(&mut self, bytes: usize) -> Result<u64, String> {
        self.arena
            .alloc_aligned(bytes, DEFAULT_ARENA_ALIGN)
            .map(|s| s.device_ptr)
            .map_err(|e| e.to_string())
    }
    fn tensor(&mut self, name: &str) -> Result<u64, String> {
        let (file, v) = self.st.get(name)?;
        let len = v.byte_len();
        let off = self.st.archive(file).tensor_file_offset(&v);
        let dst = self.alloc(len)?;
        self.tasks.push(CopyTask {
            file,
            off,
            len,
            dst,
        });
        Ok(dst)
    }
    fn bf16(&mut self, name: &str, shape: &[usize]) -> Result<u64, String> {
        expect(self.st, name, DType::BF16, shape)?;
        self.tensor(name)
    }
    fn matrix(&mut self, names: &Nvfp4Names, input_scale: f32) -> Result<Matrix, String> {
        let scale = scalar(self.st, &names.weight_scale_2)? * input_scale;
        Ok(Matrix {
            w: self.tensor(&names.weight)?,
            sc: self.tensor(&names.weight_scale)?,
            global: upload_f32(&mut self.arena, &[scale])?,
            k: names.in_features as i32,
            n: names.out_features as i32,
        })
    }
}

pub struct MuseGlimmerEngine {
    stream: CudaStream,
    mg: MuseGlimmerKernels,
    draft: Option<Draft>,
    // Verified (input, prediction) pairs. The public cursor advances only when
    // the caller actually consumes each input, even on a stop or cancellation.
    pending: VecDeque<(u32, u32)>,
    proposed: usize,
    accepted: usize,
    draft_rounds: usize,
    picked: u64,
    embed: Matrix,
    head: Matrix,
    norm: u64,
    layers: Vec<Layer>,
    scratch: [u64; 12],
    device_logits: u64,
    logits: Vec<f32>,
    resident: Vec<u32>,
    max_seq_len: usize,
    _arena: UnifiedArena,
    ctx: CudaContext,
}

impl MuseGlimmerEngine {
    pub fn load(
        dir: &Path,
        ctx: CudaContext,
        guard: &MemoryGuard,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        Self::load_inner(dir, ctx, guard, max_seq_len, None)
    }

    /// Zero steps selects the adaptive tree; 1..=7 selects a linear proposal.
    pub fn load_with_dflash2(
        dir: &Path,
        ctx: CudaContext,
        guard: &MemoryGuard,
        max_seq_len: usize,
        assistant: &Path,
        steps: usize,
    ) -> Result<Self, String> {
        Self::load_inner(dir, ctx, guard, max_seq_len, Some((assistant, steps)))
    }

    pub fn dflash2_counts(&self) -> (usize, usize) {
        (self.proposed, self.accepted)
    }

    /// Verification rounds with at least one proposal since the last reset.
    pub fn dflash2_rounds(&self) -> usize {
        self.draft_rounds
    }

    fn load_inner(
        dir: &Path,
        ctx: CudaContext,
        guard: &MemoryGuard,
        max_seq_len: usize,
        assistant: Option<(&Path, usize)>,
    ) -> Result<Self, String> {
        let cfg = MuseGlimmerConfig::from_dir(dir)?;
        let bytes = cfg.arena_bytes(max_seq_len)?;
        let draft_bytes = if assistant.is_some() {
            Draft::arena_bytes()
        } else {
            0
        };
        guard
            .compute_budget((bytes + draft_bytes) as u64)
            .map_err(|e| e.to_string())?;
        ctx.set_current().map_err(|e| e.to_string())?;
        let st = cfg.open_weights(dir)?;
        let binding = MuseGlimmerBinding::bind(&cfg, &st)?;
        let stream = CudaStream::new().map_err(|e| e.to_string())?;
        let mg = MuseGlimmerKernels::load().map_err(|e| e.to_string())?;
        let mut upload = Upload {
            st: &st,
            arena: UnifiedArena::allocate_device(bytes, guard).map_err(|e| e.to_string())?,
            tasks: vec![],
        };
        let embed = upload.matrix(&binding.embed, 1.)?;
        let head = upload.matrix(&binding.head, 1.)?;
        let norm = upload.tensor(&binding.norm)?;
        let mut layers = Vec::with_capacity(L);
        for (names, theta) in binding.layers.iter().zip(cfg.theta) {
            let mut norms = [0; 4];
            for (dst, name) in norms.iter_mut().zip(&names.norms) {
                *dst = upload.tensor(name)?;
            }
            let mut proj = Vec::with_capacity(8);
            for (i, p) in names.projections.iter().enumerate() {
                proj.push(upload.matrix(p, if i < 5 { 1. } else { names.inputs[i - 5] })?);
            }
            let cap = capacity(max_seq_len, theta);
            layers.push(Layer {
                norms,
                proj,
                inputs: names.inputs,
                keys: upload.alloc(cap * KV * 2)?,
                values: upload.alloc(cap * KV * 2)?,
                capacity: cap as u32,
                theta,
            });
        }
        let mut scratch = [0; 12];
        for (p, n) in scratch.iter_mut().zip(SCRATCH) {
            *p = upload.alloc(n * 2)?;
        }
        let device_logits = upload.alloc(4 * B * V)?;
        let picked = upload.alloc(4 * B)?;
        run_copy_tasks(&st, &upload.tasks)?;
        let draft = assistant
            .map(|(path, steps)| {
                crate::startup::step(crate::startup::Step::Dflash);
                Draft::load(path, steps, guard)
            })
            .transpose()?;
        Ok(Self {
            stream,
            mg,
            draft,
            pending: VecDeque::with_capacity(B),
            proposed: 0,
            accepted: 0,
            draft_rounds: 0,
            picked,
            embed,
            head,
            norm,
            layers,
            scratch,
            device_logits,
            logits: vec![0.; V],
            resident: Vec::new(),
            max_seq_len,
            _arena: upload.arena,
            ctx,
        })
    }

    fn linear(&self, m: &Matrix, x: u64, y: u64, rows: u32) -> Result<(), CudaError> {
        self.mg.projection(
            &self.stream,
            x,
            m.w,
            m.sc,
            m.global,
            m.k,
            m.n,
            y,
            rows,
            false,
        )
    }

    fn packed_linear(&self, m: &Matrix, x: u64, y: u64, rows: u32) -> Result<(), CudaError> {
        self.mg.projection(
            &self.stream,
            x,
            m.w,
            m.sc,
            m.global,
            m.k,
            m.n,
            y,
            rows,
            true,
        )
    }

    fn forward(&self, tokens: &[u32], pos: u32, tree: Option<(u32, u32)>) -> Result<(), CudaError> {
        let s = &self.stream;
        let mg = &self.mg;
        let rows = tokens.len() as u32;
        let [x, norm, tmp, q, k, v, gate, attn, ff, up, quant, _] = self.scratch;
        for (i, &id) in tokens.iter().enumerate() {
            let offset = id as u64 * H as u64;
            mg.embed(
                s,
                self.embed.w + offset / 2,
                self.embed.sc + offset / 16,
                self.embed.global,
                x + (2 * i * H) as u64,
            )?;
        }
        mg.norm(s, x, 0, x, H as u32, rows, 1e-5, false, false)?;
        for (index, l) in self.layers.iter().enumerate() {
            let [pre, post, ff_pre, ff_post] = l.norms;
            mg.norm(s, x, pre, norm, H as u32, rows, 1e-5, true, false)?;
            for (p, dst) in l.proj.iter().zip([q, k, v, gate]) {
                self.linear(p, norm, dst, rows)?;
            }
            let window = if l.theta == 0. { 0 } else { WINDOW as u32 };
            if let Some((main, branch)) = tree {
                mg.tree(
                    s, q, k, v, l.keys, l.values, gate, attn, pos, l.capacity, l.theta, window,
                    rows, main, branch,
                )?;
            } else {
                mg.qkv(s, q, k, v, l.keys, l.values, pos, l.capacity, l.theta, rows)?;
                mg.attention(
                    s, q, l.keys, l.values, gate, attn, pos, l.capacity, window, rows,
                )?;
            }
            self.linear(&l.proj[4], attn, tmp, rows)?;
            mg.norm(s, tmp, post, x, H as u32, rows, 1e-8, true, true)?;
            mg.norm(s, x, ff_pre, norm, H as u32, rows, 1e-5, true, false)?;
            mg.pack_int(s, norm, quant, H as u32, rows, l.inputs[0])?;
            self.packed_linear(&l.proj[5], quant, ff, rows)?;
            if l.inputs[1] != l.inputs[0] {
                mg.pack_int(s, norm, quant, H as u32, rows, l.inputs[1])?;
            }
            self.packed_linear(&l.proj[6], quant, up, rows)?;
            mg.swiglu(s, ff, up, rows)?;
            mg.pack_int(s, ff, quant, I as u32, rows, l.inputs[2])?;
            self.packed_linear(&l.proj[7], quant, tmp, rows)?;
            mg.norm(s, tmp, ff_post, x, H as u32, rows, 1e-8, true, true)?;
            if let Some(d) = &self.draft {
                if let Some(tap) = TAPS.iter().position(|&i| i == index) {
                    for i in 0..tokens.len() {
                        bare_cuda::copy_device_async(
                            d.taps + ((i * TAPS.len() + tap) * H * 2) as u64,
                            x + (i * H * 2) as u64,
                            H * 2,
                            s,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    fn output(&self, first: usize, rows: u32) -> Result<(), CudaError> {
        let [x, norm, .., head] = self.scratch;
        let row = x + (first * H * 2) as u64;
        self.mg.norm(
            &self.stream,
            row,
            self.norm,
            norm,
            H as u32,
            rows,
            1e-5,
            false,
            false,
        )?;
        self.linear(&self.head, norm, head, rows)?;
        self.mg
            .logits(&self.stream, head, self.device_logits, rows * V as u32)
    }

    fn run(&mut self, tokens: &[u32]) -> Result<(), CudaError> {
        self.ctx.set_current()?;
        let mut offset = 0;
        while offset < tokens.len() {
            let pos = self.pos() + offset;
            // Use exact widths: padding would commit extra target and assistant KV.
            let width = match tokens.len() - offset {
                PREFILL.. => PREFILL,
                16.. => 16,
                tail => tail.min(B),
            };
            let tile = &tokens[offset..offset + width];
            self.forward(tile, pos as u32, None)?;
            if let Some(d) = &self.draft {
                d.context(self, pos, width)?;
            }
            offset += width;
            if offset == tokens.len() {
                self.output(width - 1, 1)?;
            }
        }
        // SAFETY: the initialized f32 storage is writable for exactly V * 4 bytes.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(self.logits.as_mut_ptr().cast(), V * 4) };
        bare_cuda::copy_from_device_on_stream(bytes, self.device_logits, &self.stream)
    }

    // Move an accepted alternate from its private slot onto the causal path.
    // Source and destination cannot alias: every ring holds at least this tile.
    fn relocate(&self, d: &Draft, src: usize, dst: usize) -> Result<(), CudaError> {
        for l in &self.layers {
            let slot = |i: usize| (((self.pos() + i) % l.capacity as usize) * KV * 2) as u64;
            for ptr in [l.keys, l.values] {
                bare_cuda::copy_device_async(
                    ptr + slot(dst),
                    ptr + slot(src),
                    KV * 2,
                    &self.stream,
                )?;
            }
        }
        let bytes = TAPS.len() * H * 2;
        let tap = |i: usize| d.taps + (i * bytes) as u64;
        bare_cuda::copy_device_async(tap(dst), tap(src), bytes, &self.stream)
    }

    fn verify(&mut self, token: u32, cap: usize) -> Result<u32, String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        let pos = self.pos();
        let mut ids = [0; B];
        ids[0] = token;
        let mut rows = 1;
        let mut tree = None;
        if let Some(d) = &self.draft {
            let main = cap.min(if d.steps == 0 { 4 } else { 1 + d.steps });
            rows = main;
            if main > 1 {
                let mut alt = [0; 24];
                d.propose(self, pos, &mut ids[..main], &mut alt)
                    .map_err(|e| e.to_string())?;
                if d.steps == 0 && main < cap {
                    // Selector layout: runner-up IDs, their successors, then score margins.
                    let margin = |i: usize| f32::from_bits(alt[16 + i]);
                    let i = (0..main - 1)
                        .min_by(|&a, &b| margin(a).total_cmp(&margin(b)))
                        .unwrap();
                    if margin(i) <= 2. {
                        tree = Some((main as u32, (i + 1) as u32));
                        ids[rows] = alt[i];
                        rows += 1;
                        if rows < cap && i + 2 < main {
                            ids[rows] = alt[8 + i];
                            rows += 1;
                        }
                    }
                }
            }
        }
        if ids[0] != token || ids[..rows].iter().any(|&id| id as usize >= V) {
            return Err("invalid Muse Glimmer draft tokens".into());
        }
        self.verify_rows(&ids[..rows], tree)
    }

    fn verify_rows(&mut self, ids: &[u32], tree: Option<(u32, u32)>) -> Result<u32, String> {
        let pos = self.pos();
        let rows = ids.len();
        let main = tree.map_or(rows, |(main, _)| main as usize);
        let mut preds = [0; B];
        self.forward(ids, pos as u32, tree)
            .and_then(|_| self.output(0, rows as u32))
            .and_then(|_| {
                self.mg.winners(
                    &self.stream,
                    self.device_logits,
                    self.picked,
                    V as u32,
                    rows as u32,
                )
            })
            .and_then(|_| read_ids(&mut preds[..rows], self.picked, &self.stream))
            .map_err(|e| e.to_string())?;

        // A row's prediction verifies the next input. Keep the final prediction
        // even on mismatch; it is the target's correction, never a draft token.
        let mut keep = 1 + preds
            .iter()
            .zip(&ids[1..main])
            .take_while(|(a, b)| a == b)
            .count();
        if let Some(d) = &self.draft {
            if tree.is_some_and(|(_, branch)| branch as usize == keep) {
                for src in main..rows {
                    if preds[keep - 1] != ids[src] {
                        break;
                    }
                    self.relocate(d, src, keep).map_err(|e| e.to_string())?;
                    preds[keep] = preds[src];
                    keep += 1;
                }
            }
            d.context(self, pos, keep).map_err(|e| e.to_string())?;
        }
        self.proposed += rows - 1;
        self.draft_rounds += usize::from(rows > 1);
        self.pending
            .extend(preds[..keep].windows(2).map(|p| (p[0], p[1])));
        Ok(preds[0])
    }
}

impl BareModelEngine for MuseGlimmerEngine {
    fn model_type(&self) -> &'static str {
        "muse_glimmer"
    }
    fn eos_token_id(&self) -> u32 {
        200001
    }
    fn is_stop_token(&self, t: u32) -> bool {
        matches!(t, 200001 | 200008)
    }
    fn vocab_size(&self) -> usize {
        V
    }
    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
    fn pos(&self) -> usize {
        self.resident.len()
    }
    fn reset_caches(&mut self) -> Result<(), String> {
        self.resident.clear();
        self.pending.clear();
        self.proposed = 0;
        self.accepted = 0;
        self.draft_rounds = 0;
        Ok(())
    }
    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        compute_prefix_reuse_len(&self.resident, false, self.pos(), prompt, false)
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        if tokens.is_empty() || tokens.len() > self.max_seq_len - self.pos() {
            return Err(format!(
                "expected 1..={} Muse Glimmer input tokens",
                self.max_seq_len - self.pos()
            ));
        }
        if let Some(id) = tokens.iter().find(|&&id| id as usize >= V) {
            return Err(format!("invalid Muse Glimmer token {id}"));
        }
        self.pending.clear();
        if let Err(e) = self.run(tokens) {
            // A failed launch may have overwritten local ring entries.
            self.reset_caches()?;
            return Err(e.to_string());
        }
        self.resident.extend_from_slice(tokens);
        Ok(argmax_f32(&self.logits) as u32)
    }
    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.prefill(&[token])
    }
    fn greedy_step(&mut self, token: u32, remaining: usize) -> Result<u32, String> {
        let cap = B.min(remaining).min(self.max_seq_len - self.pos());
        if cap == 0 || token as usize >= V {
            return Err("invalid Muse Glimmer greedy token or exhausted capacity".into());
        }
        if let Some((expected, pred)) = self.pending.pop_front() {
            if expected == token {
                self.resident.push(token);
                self.accepted += 1;
                return Ok(pred);
            }
            self.pending.clear();
        }
        match self.verify(token, cap) {
            Ok(pred) => {
                self.resident.push(token);
                Ok(pred)
            }
            Err(e) => {
                self.reset_caches()?;
                Err(e)
            }
        }
    }
    fn logits(&self) -> &[f32] {
        &self.logits
    }
}

/// DFlash-2 KV rings, tap buffer, and ring geometry for prefix snapshots.
pub struct DraftLayout {
    pub rings: Vec<(u64, u64)>,
    pub rows: usize,
    pub row_bytes: usize,
    pub taps: u64,
}

impl MuseGlimmerEngine {
    pub fn ctx(&self) -> &CudaContext { &self.ctx }
    pub fn stream(&self) -> &CudaStream { &self.stream }
    pub fn resident(&self) -> &[u32] { &self.resident }
    pub fn set_resident(&mut self, tokens: Vec<u32>) { self.pending.clear(); self.resident = tokens; }
    pub fn logits_mut(&mut self) -> &mut [f32] { &mut self.logits }
    pub fn device_logits_ptr(&self) -> u64 { self.device_logits }
    pub fn kv_layout(&self) -> Vec<(u64, u64, usize, bool)> {
        self.layers.iter().map(|l| (l.keys, l.values, l.capacity as usize, l.theta == 0.)).collect()
    }
    pub fn draft_layout(&self) -> Option<DraftLayout> {
        self.draft.as_ref().map(|d| DraftLayout {
            rings: d.kv_rings().collect(),
            rows: Draft::ring_rows(),
            row_bytes: Draft::row_bytes(),
            taps: d.taps,
        })
    }
    pub fn restore_host_logits(&mut self, logits: &[f32]) -> Result<(), String> {
        if logits.len() != V { return Err("Muse Glimmer logits length mismatch".into()); }
        self.logits.copy_from_slice(logits);
        self.ctx.set_current().map_err(|e| e.to_string())?;
        let bytes = unsafe { std::slice::from_raw_parts(logits.as_ptr().cast(), V * 4) };
        bare_cuda::copy_to_device_sync(self.device_logits, bytes).map_err(|e| e.to_string())
    }
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn muse_glimmer_relocates_verified_alternate() {
    let dir = std::env::var_os("MUSE_GLIMMER_DIR").unwrap();
    let draft = std::env::var_os("MUSE_GLIMMER_ASSISTANT").unwrap();
    let ctx = CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
    let guard = MemoryGuard::new(Default::default());
    let mut engine = MuseGlimmerEngine::load_with_dflash2(
        Path::new(&dir),
        ctx,
        &guard,
        64,
        Path::new(&draft),
        0,
    )
    .unwrap();
    let prompt = [954, 7963, 323, 11698, 373];
    let anchor = engine.prefill(&prompt).unwrap();
    let alt = engine.decode_step(anchor).unwrap();
    let successor = engine.decode_step(alt).unwrap();
    let correction = engine.decode_step(successor).unwrap();
    engine.decode_step(correction).unwrap();
    let expected = engine.logits().to_vec();
    engine.reset_caches().unwrap();
    engine.prefill(&prompt).unwrap();
    // Force a wrong first guess on the main path and two correct alternates.
    let ids = [anchor, (alt + 1) % V as u32, 42, 123, alt, successor];
    assert_eq!(engine.verify_rows(&ids, Some((4, 1))).unwrap(), alt);
    engine.resident.push(anchor);
    assert_eq!(engine.pending.len(), 2);
    assert_eq!(engine.greedy_step(alt, 8).unwrap(), successor);
    assert_eq!(engine.greedy_step(successor, 7).unwrap(), correction);
    engine.decode_step(correction).unwrap();
    assert_eq!(engine.logits(), expected);
    engine.reset_caches().unwrap();
    engine.prefill(&prompt).unwrap();
    engine.verify_rows(&ids, Some((4, 1))).unwrap();
    engine.resident.push(anchor);
    assert_eq!(engine.pending.len(), 2);
    let other = engine.greedy_step(ids[1], 1).unwrap();
    assert!(engine.pending.is_empty());
    engine.reset_caches().unwrap();
    engine.prefill(&prompt).unwrap();
    assert_eq!(engine.prefill(&ids[..2]).unwrap(), other);
}
