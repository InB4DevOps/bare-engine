use super::*;
use crate::engine::{argmax_f32, compute_prefix_reuse_len};
use crate::qwen3_moe::{run_copy_tasks, upload_f32, CopyTask};
use crate::BareModelEngine;
use bare_cuda::muse_glimmer_kernels::MuseGlimmerKernels;
use bare_cuda::qwen_kernels::QwenKernels;
use bare_cuda::{CudaContext, CudaError, CudaStream};
use bare_runtime::arena::{UnifiedArena, DEFAULT_ARENA_ALIGN};
use bare_runtime::mem_guard::MemoryGuard;

const B: usize = 8;
const SCRATCH: [usize; 12] = [
    B * H,
    B * H,
    B * H,
    B * Q,
    B * KV,
    B * KV,
    B * Q,
    B * Q,
    B * I,
    B * I,
    B * I,
    V,
];

// All rows of a prefill tile are written before attention. Leave enough
// space for the last row not to evict a key the first row still needs.
fn capacity(max_seq_len: usize, theta: f32) -> usize {
    if theta == 0. {
        max_seq_len
    } else {
        max_seq_len.min(WINDOW + B - 1)
    }
}

impl MuseGlimmerConfig {
    /// Bytes for packed weights, BF16 KV rings and scratch in one device arena.
    pub fn arena_bytes(&self, max_seq_len: usize) -> Result<usize, String> {
        if max_seq_len == 0 || max_seq_len > self.max_position_embeddings.min(1 << 20) {
            return Err(format!("invalid Muse Glimmer context length {max_seq_len}"));
        }
        let aligned = |n: usize| n.next_multiple_of(DEFAULT_ARENA_ALIGN);
        let matrix = |n: usize, k: usize| aligned(n * k / 2) + aligned(n * k / 16) + aligned(4);
        let weights = 2 * matrix(V, H)
            + aligned(H * 2)
            + L * (4 * aligned(H * 2) + 3 * matrix(Q, H) + 2 * matrix(KV, H) + 3 * matrix(I, H));
        let scratch = SCRATCH.iter().map(|n| aligned(2 * n)).sum::<usize>() + aligned(4 * V);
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
    dense: QwenKernels,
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
        let cfg = MuseGlimmerConfig::from_dir(dir)?;
        let bytes = cfg.arena_bytes(max_seq_len)?;
        let st = cfg.open_weights(dir)?;
        let binding = MuseGlimmerBinding::bind(&cfg, &st)?;
        guard
            .compute_budget(bytes as u64)
            .map_err(|e| e.to_string())?;
        ctx.set_current().map_err(|e| e.to_string())?;
        let stream = CudaStream::new().map_err(|e| e.to_string())?;
        let mg = MuseGlimmerKernels::load().map_err(|e| e.to_string())?;
        let dense = QwenKernels::load().map_err(|e| e.to_string())?;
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
        let device_logits = upload.alloc(4 * V)?;
        run_copy_tasks(&st, &upload.tasks)?;
        Ok(Self {
            stream,
            mg,
            dense,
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
        self.dense.linear_nvfp4_batched(
            &self.stream,
            x,
            m.w,
            m.sc,
            m.global,
            rows as i32,
            m.k,
            m.n,
            y,
        )
    }

    fn forward(&self, tokens: &[u32], pos: u32, last: bool) -> Result<(), CudaError> {
        let s = &self.stream;
        let mg = &self.mg;
        let rows = tokens.len() as u32;
        let [x, norm, tmp, q, k, v, gate, attn, ff, up, quant, head] = self.scratch;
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
        for l in &self.layers {
            let [pre, post, ff_pre, ff_post] = l.norms;
            mg.norm(s, x, pre, norm, H as u32, rows, 1e-5, true, false)?;
            for (p, dst) in l.proj.iter().zip([q, k, v, gate]) {
                self.linear(p, norm, dst, rows)?;
            }
            mg.qkv(s, q, k, v, l.keys, l.values, pos, l.capacity, l.theta, rows)?;
            let window = if l.theta == 0. { 0 } else { WINDOW as u32 };
            mg.attention(
                s, q, l.keys, l.values, gate, attn, pos, l.capacity, window, rows,
            )?;
            self.linear(&l.proj[4], attn, tmp, rows)?;
            mg.norm(s, tmp, post, x, H as u32, rows, 1e-8, true, true)?;
            mg.norm(s, x, ff_pre, norm, H as u32, rows, 1e-5, true, false)?;
            mg.quantize(s, norm, quant, H as u32 * rows, l.inputs[0])?;
            self.linear(&l.proj[5], quant, ff, rows)?;
            if l.inputs[1] != l.inputs[0] {
                mg.quantize(s, norm, quant, H as u32 * rows, l.inputs[1])?;
            }
            self.linear(&l.proj[6], quant, up, rows)?;
            mg.swiglu(s, ff, up, rows)?;
            mg.quantize(s, ff, quant, I as u32 * rows, l.inputs[2])?;
            self.linear(&l.proj[7], quant, tmp, rows)?;
            mg.norm(s, tmp, ff_post, x, H as u32, rows, 1e-8, true, true)?;
        }
        if last {
            let row = x + ((tokens.len() - 1) * H * 2) as u64;
            mg.norm(s, row, self.norm, norm, H as u32, 1, 1e-5, false, false)?;
            self.linear(&self.head, norm, head, 1)?;
            mg.logits(s, head, self.device_logits, V as u32)?;
        }
        Ok(())
    }

    fn run(&mut self, tokens: &[u32]) -> Result<(), CudaError> {
        self.ctx.set_current()?;
        for (i, tile) in tokens.chunks(B).enumerate() {
            self.forward(
                tile,
                (self.pos() + i * B) as u32,
                (i + 1) * B >= tokens.len(),
            )?;
        }
        // SAFETY: the initialized f32 storage is writable for exactly V * 4 bytes.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(self.logits.as_mut_ptr().cast(), V * 4) };
        bare_cuda::copy_from_device_on_stream(bytes, self.device_logits, &self.stream)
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
        if let Err(e) = self.run(tokens) {
            // A failed launch may have overwritten local ring entries.
            self.resident.clear();
            return Err(e.to_string());
        }
        self.resident.extend_from_slice(tokens);
        Ok(argmax_f32(&self.logits) as u32)
    }
    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.prefill(&[token])
    }
    fn logits(&self) -> &[f32] {
        &self.logits
    }
}
