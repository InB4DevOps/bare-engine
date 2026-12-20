//! Wide prefill tiles, execution modes and the KV format of the global layers.
use super::*;
use crate::ExecMode;
use bare_cuda::muse_glimmer_kernels::{Attention, FastProjection, KvFormat};

/// Rows per prefill tile. Every tile reads all packed weights from DRAM once
/// (14 GB), so this bounds the bandwidth cost per token.
pub(super) const TILE_ROWS: usize = 512;
/// Rows written to the KV rings at once. Wide tiles attend in these steps, so
/// the local rings hold only `WINDOW + RING_ROWS - 1` tokens.
pub(super) const RING_ROWS: usize = 128;

/// Tiles above the decode and verification widths.
pub(super) fn is_wide(rows: u32) -> bool {
    rows > 16
}

/// Rows of the next tile. Never pads: that would commit extra KV rows.
pub(super) fn tile_rows(mode: ExecMode, left: usize) -> usize {
    match (mode, left) {
        (_, TILE_ROWS..) => TILE_ROWS,
        // Tensor Core tiles mask their unused rows.
        (ExecMode::Fast, 17..) => left,
        // Exact kernels run whole 32-row blocks, then short tails.
        (_, 32..) => left / 32 * 32,
        (_, 16..) => 16,
        (_, _) => left.min(B),
    }
}

pub(super) struct PrefillOptions {
    pub(super) mode: ExecMode,
    format: KvFormat,
    /// K and V planes of the global layers. The rings stay in the main arena.
    pub(super) global_kv: UnifiedArena,
    guard: MemoryGuard,
}

fn global_kv_bytes(format: KvFormat, capacity: usize) -> usize {
    2 * (L / 4) * aligned(format.plane_bytes(capacity))
}

impl PrefillOptions {
    pub(super) fn allocate(guard: &MemoryGuard, capacity: usize) -> Result<Self, String> {
        let format = KvFormat::default();
        Ok(Self {
            mode: ExecMode::default(),
            format,
            global_kv: UnifiedArena::allocate_device(global_kv_bytes(format, capacity), guard)
                .map_err(|e| e.to_string())?,
            guard: guard.clone(),
        })
    }
    pub(super) fn global_kv_bytes(&self) -> usize {
        self.global_kv.capacity_bytes()
    }
}

impl MuseGlimmerEngine {
    /// EXACT (the default) keeps the reference summation order. FAST prefill may
    /// reorder sums. Changing the mode clears the KV cache.
    pub fn set_exec_mode(&mut self, mode: ExecMode) -> Result<(), String> {
        if mode != self.prefill.mode {
            self.reset_caches()?;
            self.prefill.mode = mode;
        }
        Ok(())
    }

    pub fn exec_mode(&self) -> ExecMode {
        self.prefill.mode
    }

    /// Keep the 13 global layers' KV in NVFP4 (144 rather than 512 bytes per
    /// token and plane), as in the checkpoint's quantization-aware training.
    /// Off by default because it changes the output. Clears the KV cache.
    pub fn set_nvfp4_kv(&mut self, enabled: bool) -> Result<(), String> {
        let format = if enabled {
            KvFormat::Nvfp4
        } else {
            KvFormat::Bf16
        };
        if format == self.prefill.format {
            return Ok(());
        }
        self.ctx.set_current().map_err(|e| e.to_string())?;
        self.reset_caches()?;
        let bytes = global_kv_bytes(format, self.max_seq_len);
        let mut arena =
            UnifiedArena::allocate_device(bytes, &self.prefill.guard).map_err(|e| e.to_string())?;
        // Queued kernels may still use the old planes.
        self.stream.synchronize().map_err(|e| e.to_string())?;
        for l in self.layers.iter_mut().filter(|l| l.theta == 0.) {
            for plane in [&mut l.keys, &mut l.values] {
                *plane = arena
                    .alloc_aligned(format.plane_bytes(l.capacity as usize), DEFAULT_ARENA_ALIGN)
                    .map_err(|e| e.to_string())?
                    .device_ptr;
            }
        }
        self.prefill.global_kv = arena;
        self.prefill.format = format;
        Ok(())
    }

    pub fn nvfp4_kv(&self) -> bool {
        self.prefill.format == KvFormat::Nvfp4
    }

    /// Run prompt tokens that need no prediction: skips the final norm, the LM
    /// head and the logits copy. `logits()` keeps its previous contents. The
    /// work is only queued; the next call that reads a result reports failures.
    pub fn prefill_tokens_no_logits(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.advance(tokens, false)
    }

    pub(super) fn kv_format(&self, l: &Layer) -> KvFormat {
        if l.theta == 0. {
            self.prefill.format
        } else {
            KvFormat::Bf16
        }
    }

    fn fast(m: &Matrix, out: u64) -> FastProjection {
        FastProjection {
            weights: m.w,
            scales: m.sc,
            global: m.global,
            out,
        }
    }

    /// Project one BF16 tile through several matrices. Clobbers the quantized
    /// input scratch, which is free outside the MLP.
    fn wide_linears(&self, x: u64, outs: &[(&Matrix, u64)], rows: u32) -> Result<(), CudaError> {
        let s = &self.stream;
        let k = outs[0].0.k as u32;
        if self.prefill.mode == ExecMode::Fast {
            let mats: Vec<_> = outs
                .iter()
                .map(|&(m, y)| (Self::fast(m, y), m.n as u32))
                .collect();
            return self.mg.fast_projections(s, x, &mats, k, rows);
        }
        let packed = self.scratch[10];
        let step = (TILE_ROWS * I / k as usize / 32 * 32).min(rows as usize);
        for first in (0..rows as usize).step_by(step) {
            let n = step.min(rows as usize - first) as u32;
            self.mg
                .pack_wide(s, x + (first * k as usize * 2) as u64, packed, k, n)?;
            for &(m, y) in outs {
                let y = y + (first * m.n as usize * 2) as u64;
                self.mg
                    .projection(s, packed, m.w, m.sc, m.global, m.k, m.n, y, n, false)?;
            }
        }
        Ok(())
    }

    pub(super) fn wide_linear(
        &self,
        m: &Matrix,
        x: u64,
        y: u64,
        rows: u32,
    ) -> Result<(), CudaError> {
        self.wide_linears(x, &[(m, y)], rows)
    }

    /// Append K and V, then attend. `io` is `[q, k, v, gate, out]`. Up to
    /// `RING_ROWS` rows. Clobbers the MLP's `up` scratch.
    pub(super) fn attend(
        &self,
        l: &Layer,
        io: [u64; 5],
        pos: u32,
        rows: u32,
        tree: Option<(u32, u32)>,
    ) -> Result<(), CudaError> {
        let [q, _, _, gate, out] = io;
        let (s, mg) = (&self.stream, &self.mg);
        let format = self.kv_format(l);
        let window = if l.theta == 0. { 0 } else { WINDOW as u32 };
        if let (Some((main, branch)), KvFormat::Bf16) = (tree, format) {
            let [_, k, v, ..] = io;
            return mg.tree(
                s, q, k, v, l.keys, l.values, gate, out, pos, l.capacity, l.theta, window, rows,
                main, branch,
            );
        }
        self.append_kv(l, io, pos, rows)?;
        let (main, branch) = tree.unwrap_or((rows, 0));
        let a = Attention {
            q,
            keys: l.keys,
            values: l.values,
            gate,
            out,
            partials: self.scratch[9],
            pos: pos as i32,
            capacity: l.capacity as i32,
            window: window as i32,
            main_rows: main as i32,
            branch: branch as i32,
        };
        if self.prefill.mode == ExecMode::Fast && is_wide(rows) {
            // Short histories do not pay for the extra partials.
            let history = if window == 0 { pos + rows } else { window };
            let splits = if history > 4096 { 4 } else { 2 };
            return mg.flash_attention(s, &a, format, rows, splits);
        }
        mg.gqa_attention(s, &a, format, rows, !is_wide(rows))
    }

    fn append_kv(&self, l: &Layer, io: [u64; 5], pos: u32, rows: u32) -> Result<(), CudaError> {
        let [q, k, v, ..] = io;
        let (s, mg) = (&self.stream, &self.mg);
        if self.kv_format(l) == KvFormat::Bf16 {
            return mg.qkv(s, q, k, v, l.keys, l.values, pos, l.capacity, l.theta, rows);
        }
        // Normalize in place. Global layers have no rotary embedding.
        mg.qkv(s, q, k, v, k, v, 0, rows, 0., rows)?;
        mg.pack_kv(s, k, l.keys, pos, l.capacity, rows)?;
        mg.pack_kv(s, v, l.values, pos, l.capacity, rows)
    }

    /// One prompt tile above the decode widths. Nothing reads the last layer's
    /// output except the prediction, so other rows stop at their K and V.
    pub(super) fn forward_wide(
        &self,
        tokens: &[u32],
        pos: u32,
        predict: bool,
    ) -> Result<(), CudaError> {
        let (s, mg) = (&self.stream, &self.mg);
        let rows = tokens.len() as u32;
        let [x, norm, tmp, q, k, v, gate, attn, ff, up, quant, _] = self.scratch;
        let row = |p: u64, width: usize, i: u32| p + (i as usize * width * 2) as u64;
        for (i, &id) in tokens.iter().enumerate() {
            let offset = id as u64 * H as u64;
            mg.embed(
                s,
                self.embed.w + offset / 2,
                self.embed.sc + offset / 16,
                self.embed.global,
                row(x, H, i as u32),
            )?;
        }
        mg.norm(s, x, 0, x, H as u32, rows, 1e-5, false, false)?;
        for (index, l) in self.layers.iter().enumerate() {
            let [pre, post, ff_pre, ff_post] = l.norms;
            mg.norm(s, x, pre, norm, H as u32, rows, 1e-5, true, false)?;
            let tail = index + 1 == L;
            let p = &l.proj;
            if tail {
                self.wide_linears(norm, &[(&p[1], k), (&p[2], v)], rows)?;
            } else {
                let outs = [(&p[0], q), (&p[1], k), (&p[2], v), (&p[3], gate)];
                self.wide_linears(norm, &outs, rows)?;
            }
            for first in (0..rows).step_by(RING_ROWS) {
                let n = (rows - first).min(RING_ROWS as u32);
                let io = [
                    row(q, Q, first),
                    row(k, KV, first),
                    row(v, KV, first),
                    row(gate, Q, first),
                    row(attn, Q, first),
                ];
                if tail {
                    self.append_kv(l, io, pos + first, n)?;
                } else {
                    self.attend(l, io, pos + first, n, None)?;
                }
            }
            if tail {
                break;
            }
            self.wide_linear(&p[4], attn, tmp, rows)?;
            mg.norm(s, tmp, post, x, H as u32, rows, 1e-8, true, true)?;
            mg.norm(s, x, ff_pre, norm, H as u32, rows, 1e-5, true, false)?;
            if self.prefill.mode == ExecMode::Fast {
                self.fast_mlp(l, [norm, quant, ff, up, tmp], rows)?;
            } else {
                mg.pack_int(s, norm, quant, H as u32, rows, l.inputs[0])?;
                self.packed_linear(&p[5], quant, ff, rows)?;
                if l.inputs[1] != l.inputs[0] {
                    mg.pack_int(s, norm, quant, H as u32, rows, l.inputs[1])?;
                }
                self.packed_linear(&p[6], quant, up, rows)?;
                mg.swiglu(s, ff, up, rows)?;
                mg.pack_int(s, ff, quant, I as u32, rows, l.inputs[2])?;
                self.packed_linear(&p[7], quant, tmp, rows)?;
            }
            mg.norm(s, tmp, ff_post, x, H as u32, rows, 1e-8, true, true)?;
            if let Some(d) = &self.draft {
                if let Some(tap) = TAPS.iter().position(|&i| i == index) {
                    for i in 0..tokens.len() {
                        bare_cuda::copy_device_async(
                            d.taps + ((i * TAPS.len() + tap) * H * 2) as u64,
                            row(x, H, i as u32),
                            H * 2,
                            s,
                        )?;
                    }
                }
            }
        }
        if predict {
            self.last_layer_row(pos, rows - 1)?;
        }
        Ok(())
    }

    /// Finish the last layer for one row whose K and V are already cached.
    fn last_layer_row(&self, pos: u32, index: u32) -> Result<(), CudaError> {
        let (s, mg) = (&self.stream, &self.mg);
        let [x, norm, tmp, q, k, v, gate, attn, ff, up, quant, _] = self.scratch;
        let l = &self.layers[L - 1];
        let [_, post, ff_pre, ff_post] = l.norms;
        let x = x + u64::from(index) * 2 * H as u64;
        let norm = norm + u64::from(index) * 2 * H as u64;
        for (p, dst) in l.proj.iter().zip([q, k, v, gate]) {
            self.linear(p, norm, dst, 1)?;
        }
        // Rewrites this row's K and V with the same values in EXACT mode.
        self.attend(l, [q, k, v, gate, attn], pos + index, 1, None)?;
        self.linear(&l.proj[4], attn, tmp, 1)?;
        mg.norm(s, tmp, post, x, H as u32, 1, 1e-8, true, true)?;
        mg.norm(s, x, ff_pre, norm, H as u32, 1, 1e-5, true, false)?;
        mg.pack_int(s, norm, quant, H as u32, 1, l.inputs[0])?;
        self.packed_linear(&l.proj[5], quant, ff, 1)?;
        if l.inputs[1] != l.inputs[0] {
            mg.pack_int(s, norm, quant, H as u32, 1, l.inputs[1])?;
        }
        self.packed_linear(&l.proj[6], quant, up, 1)?;
        mg.swiglu(s, ff, up, 1)?;
        mg.pack_int(s, ff, quant, I as u32, 1, l.inputs[2])?;
        self.packed_linear(&l.proj[7], quant, tmp, 1)?;
        mg.norm(s, tmp, ff_post, x, H as u32, 1, 1e-8, true, true)
    }

    /// `io` is `[norm, quant, ff, up, out]`.
    fn fast_mlp(&self, l: &Layer, io: [u64; 5], rows: u32) -> Result<(), CudaError> {
        let [norm, quant, ff, up, out] = io;
        let (s, mg) = (&self.stream, &self.mg);
        let p = &l.proj;
        let (h, i) = (H as u32, I as u32);
        mg.pack_nvfp4(s, norm, quant, h, rows, l.inputs[0])?;
        if l.inputs[1] == l.inputs[0] {
            let gate = Self::fast(&p[5], ff);
            mg.fast_mlp(s, quant, gate, Some(Self::fast(&p[6], 0)), h, i, rows)?;
        } else {
            mg.fast_mlp(s, quant, Self::fast(&p[5], ff), None, h, i, rows)?;
            mg.pack_nvfp4(s, norm, quant, h, rows, l.inputs[1])?;
            mg.fast_mlp(s, quant, Self::fast(&p[6], up), None, h, i, rows)?;
            mg.swiglu(s, ff, up, rows)?;
        }
        mg.pack_nvfp4(s, ff, quant, i, rows, l.inputs[2])?;
        mg.fast_mlp(s, quant, Self::fast(&p[7], out), None, i, h, rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(capacity: usize, assistant: bool) -> MuseGlimmerEngine {
        let dir = std::env::var_os("MUSE_GLIMMER_DIR").unwrap();
        let ctx = CudaContext::primary(&bare_cuda::CudaDevice::get(0).unwrap()).unwrap();
        let guard = MemoryGuard::new(Default::default());
        if !assistant {
            return MuseGlimmerEngine::load(Path::new(&dir), ctx, &guard, capacity).unwrap();
        }
        let a = std::env::var_os("MUSE_GLIMMER_ASSISTANT").unwrap();
        let (dir, a) = (Path::new(&dir), Path::new(&a));
        MuseGlimmerEngine::load_with_dflash2(dir, ctx, &guard, capacity, a, 0).unwrap()
    }

    fn prompt(n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| (i * 131 + 43) % 190111).collect()
    }

    /// Every K and V byte a later token can read.
    fn kv(e: &MuseGlimmerEngine) -> Vec<u8> {
        e.stream.synchronize().unwrap();
        let mut live = Vec::new();
        for l in &e.layers {
            let (format, cap) = (e.kv_format(l), l.capacity as usize);
            let first = if l.theta == 0. {
                0
            } else {
                (e.pos() + 1).saturating_sub(WINDOW)
            };
            for ptr in [l.keys, l.values] {
                let mut plane = vec![0; format.plane_bytes(cap)];
                bare_cuda::copy_from_device_sync(&mut plane, ptr).unwrap();
                for pos in first..e.pos() {
                    for (offset, n) in format.slot_parts(pos % cap, cap) {
                        live.extend_from_slice(&plane[offset..offset + n]);
                    }
                }
            }
        }
        live
    }

    #[test]
    #[ignore = "requires GB10 and MUSE_GLIMMER_DIR"]
    fn muse_glimmer_exact_wide_prefill_is_bit_identical_at_every_boundary() {
        const LENGTHS: [usize; 14] = [1, 7, 8, 15, 16, 31, 32, 33, 64, 127, 128, 129, 2048, 2100];
        let prompt = prompt(2101);
        let mut e = load(2110, false);
        for nvfp4 in [false, true] {
            e.set_nvfp4_kv(nvfp4).unwrap();
            for n in LENGTHS {
                // The decode kernels, one or eight rows at a time.
                let mut reference = Vec::new();
                for step in [1, 8] {
                    if step == 1 && n > 129 {
                        continue;
                    }
                    e.reset_caches().unwrap();
                    for tile in prompt[..n].chunks(step) {
                        e.prefill(tile).unwrap();
                    }
                    let logits = e.logits().to_vec();
                    let cache = kv(&e);
                    e.decode_step(prompt[n]).unwrap();
                    let state = (logits, cache, e.logits().to_vec());
                    if !reference.is_empty() {
                        assert!(reference[0] == state, "short tiles differ at {n}");
                    }
                    reference.push(state);
                }
                let (logits, cache, next) = &reference[0];
                e.reset_caches().unwrap();
                e.prefill(&prompt[..n]).unwrap();
                assert!(e.logits() == logits, "logits differ at {n}, nvfp4={nvfp4}");
                assert!(kv(&e) == *cache, "KV differs at {n}, nvfp4={nvfp4}");
                e.decode_step(prompt[n]).unwrap();
                assert!(e.logits() == next, "decode differs at {n}, nvfp4={nvfp4}");
                // Without logits: same KV, and the old logits stay readable.
                e.reset_caches().unwrap();
                e.prefill_tokens_no_logits(&prompt[..n]).unwrap();
                assert_eq!(e.pos(), n);
                assert!(e.logits() == next);
                assert!(kv(&e) == *cache, "tail skip differs at {n}, nvfp4={nvfp4}");
                e.decode_step(prompt[n]).unwrap();
                assert!(e.logits() == next, "tail skip decode differs at {n}");
            }
        }
        assert!(e.prefill_tokens_no_logits(&[]).is_err());
        assert!(e.prefill_tokens_no_logits(&[V as u32]).is_err());
    }

    #[test]
    #[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
    fn muse_glimmer_modes_keep_dflash_lossless() {
        let prompt = prompt(2100);
        let mut e = load(2180, true);
        for (mode, nvfp4) in [
            (ExecMode::Exact, false),
            (ExecMode::Exact, true),
            (ExecMode::Fast, false),
            (ExecMode::Fast, true),
        ] {
            e.set_exec_mode(mode).unwrap();
            e.set_nvfp4_kv(nvfp4).unwrap();
            assert_eq!((e.exec_mode(), e.nvfp4_kv()), (mode, nvfp4));
            for n in [40, 2100] {
                e.reset_caches().unwrap();
                let mut plain = vec![e.prefill(&prompt[..n]).unwrap()];
                for i in 0..48 {
                    plain.push(e.decode_step(plain[i]).unwrap());
                }
                e.reset_caches().unwrap();
                assert_eq!(e.prefill(&prompt[..n]).unwrap(), plain[0]);
                for i in 0..48 {
                    let id = e.greedy_step(plain[i], 48 - i).unwrap();
                    assert_eq!(id, plain[i + 1], "{mode:?} nvfp4={nvfp4} n={n} at {i}");
                }
            }
        }
    }
}
