//! Wide prefill tiles, execution modes and the KV format of the global layers.
use super::*;
use bare_cuda::muse_glimmer_kernels::{Attention, FastProjection, WIDE_STEP_ROWS};

/// Rows per prefill tile. Every tile reads all packed weights from DRAM once
/// (14 GB), so this bounds the bandwidth cost per token.
pub(super) const TILE_ROWS: usize = 1024;
/// Rows written to the KV rings at once. Wide tiles attend in these steps, so
/// the local rings hold only `WINDOW + RING_ROWS - 1` tokens.
pub(super) const RING_ROWS: usize = 128;

/// Prefill tiles above the narrow decode width.
pub(super) fn is_wide(rows: u32) -> bool {
    rows as usize > DRAFT_B
}

/// Rows of the next tile. Never pads: that would commit extra KV rows.
pub(super) fn tile_rows(mode: ExecMode, left: usize) -> usize {
    match (mode, left) {
        (ExecMode::Exact, 512..) => 512,
        (ExecMode::Fast, TILE_ROWS..) => TILE_ROWS,
        // Tensor Core tiles mask their unused rows.
        (ExecMode::Fast, 17..) => left,
        // Exact kernels run whole 32-row blocks, then short tails.
        (_, 32..) => left / 32 * 32,
        (_, _) => left.min(DRAFT_B),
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
    /// EXACT (the default) keeps the reference summation order. FAST may reorder
    /// sums, in the same way at every decode width. Changing the mode clears the
    /// KV cache.
    pub fn set_exec_mode(&mut self, mode: ExecMode) -> Result<(), String> {
        if mode != self.prefill.mode {
            self.reset_caches()?;
            self.drop_graphs()?;
            self.prefill.mode = mode;
        }
        Ok(())
    }

    /// Forget captured work after changing what it depends on.
    fn drop_graphs(&mut self) -> Result<(), String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        // A queued launch may still run.
        self.stream.synchronize().map_err(|e| e.to_string())?;
        self.graphs = Graphs::default();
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
        self.reset_caches()?;
        // Graphs hold the addresses of the old planes.
        self.drop_graphs()?;
        let bytes = global_kv_bytes(format, capacity(self.max_seq_len, 0.));
        let mut arena =
            UnifiedArena::allocate_device(bytes, &self.prefill.guard).map_err(|e| e.to_string())?;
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
        let table = ring_table(&self.layers, format);
        bare_cuda::copy_to_device_sync(self.rings, &table).map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn nvfp4_kv(&self) -> bool {
        self.prefill.format == KvFormat::Nvfp4
    }

    /// Run prompt tokens that need no prediction: skips the final norm, the LM
    /// head and the logits copy. `logits()` keeps its previous contents. The
    /// work is only queued; the next call that reads a result reports failures.
    pub fn prefill_tokens_no_logits(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.append(tokens, false)
    }

    pub(super) fn kv_format(&self, l: &Layer) -> KvFormat {
        if l.theta == 0. {
            self.prefill.format
        } else {
            KvFormat::Bf16
        }
    }

    pub(super) fn fast(m: &Matrix, out: u64) -> FastProjection {
        FastProjection {
            weights: m.w,
            scales: m.sc,
            global: m.global,
            out,
        }
    }

    /// Project one BF16 tile through several matrices. Clobbers the quantized
    /// input scratch, which is free outside the MLP.
    pub(super) fn wide_linears(
        &self,
        x: u64,
        outs: &[(&Matrix, u64)],
        rows: u32,
    ) -> Result<(), CudaError> {
        let s = &self.stream;
        let k = outs[0].0.k as u32;
        if self.prefill.mode == ExecMode::Fast {
            // o_proj and DFlash-2's fc take BF16 activations.
            if let &[(m, y)] = outs {
                let mat = (Self::fast(m, y), m.n as u32);
                return self.mg.fast_projections(s, x, &[mat], k, rows);
            }
            // Q/K/V/gate share one input with dynamic per-16 scales.
            let quant = self.scratch[10];
            self.mg.pack_nvfp4(s, x, quant, k, rows, 1.0)?;
            if rows > WIDE_STEP_ROWS {
                // Both tensor maps in a pair use the same output width.
                let pair = |(a, y): (&Matrix, u64), (b, z): (&Matrix, u64)| {
                    self.mg.fast_pair(
                        s,
                        quant,
                        Self::fast(a, y),
                        Self::fast(b, z),
                        k,
                        a.n as u32,
                        rows,
                    )
                };
                match *outs {
                    [q, key, v, gate] if q.0.n == gate.0.n && key.0.n == v.0.n => {
                        pair(q, gate)?;
                        return pair(key, v);
                    }
                    [key, v] if key.0.n == v.0.n => return pair(key, v),
                    _ => {}
                }
            }
            for &(m, y) in outs {
                self.mg
                    .fast_mlp(s, quant, Self::fast(m, y), None, k, m.n as u32, rows)?;
            }
            return Ok(());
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
    /// `RING_ROWS` rows from `pos`, or the rows of the device tile. Clobbers the
    /// MLP's `up` scratch.
    pub(super) fn attend(
        &self,
        l: &Layer,
        io: [u64; 5],
        pos: Option<u32>,
        rows: u32,
    ) -> Result<(), CudaError> {
        let [q, _, _, gate, out] = io;
        let (s, mg) = (&self.stream, &self.mg);
        let format = self.kv_format(l);
        self.append_kv(l, io, pos, rows)?;
        let a = Attention {
            q,
            keys: l.keys,
            values: l.values,
            gate,
            out,
            partials: self.scratch[9],
            step: if pos.is_some() { 0 } else { self.step },
            pos: pos.unwrap_or(0) as i32,
            capacity: l.capacity as i32,
            window: if l.theta == 0. { 0 } else { WINDOW as i32 },
        };
        if self.prefill.mode == ExecMode::Fast {
            if a.step != 0 || !is_wide(rows) {
                return mg.flash_tree(s, &a, format, rows);
            }
            // Short histories do not pay for the extra partials.
            let history = if a.window == 0 {
                a.pos + rows as i32
            } else {
                a.window
            };
            let splits = if history > 4096 { 4 } else { 2 };
            return mg.flash_attention(s, &a, format, rows, splits);
        }
        // NVFP4 dequantization amortizes across rows. The specialized BF16
        // split16 remains faster on local rings. Graphs must never select
        // a kernel using the capture-time position.
        if format == KvFormat::Nvfp4 && (10..=16).contains(&rows)
            && (a.step != 0 || a.pos > 512)
        {
            return mg.gqa_tree(s, &a, format, rows);
        }
        mg.gqa_attention(s, &a, format, rows, !is_wide(rows))
    }

    fn append_kv(
        &self,
        l: &Layer,
        io: [u64; 5],
        pos: Option<u32>,
        rows: u32,
    ) -> Result<(), CudaError> {
        let [q, k, v, ..] = io;
        let (s, mg) = (&self.stream, &self.mg);
        let (keys, values, cap) = (l.keys, l.values, l.capacity);
        if self.kv_format(l) == KvFormat::Nvfp4 {
            // Normalize in place. Global layers have no rotary embedding.
            mg.qkv(s, q, k, v, k, v, 0, rows, 0., rows)?;
            let (step, pos) = pos.map_or((self.step, 0), |pos| (0, pos));
            mg.pack_kv(s, k, keys, step, pos, cap, rows)?;
            return mg.pack_kv(s, v, values, step, pos, cap, rows);
        }
        match pos {
            Some(pos) => mg.qkv(s, q, k, v, keys, values, pos, cap, l.theta, rows),
            None => mg.step_qkv(s, q, k, v, keys, values, self.step, cap, l.theta, rows),
        }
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
        for (i, ids) in tokens.chunks(32).enumerate() {
            let mut tile = [0; 32];
            for (dst, &id) in tile.iter_mut().zip(ids) {
                *dst = text_id(id);
            }
            let out = NormOut {
                w: self.layers[0].norms[0],
                ..Default::default()
            };
            let (w, sc, g) = (self.embed.w, self.embed.sc, self.embed.g);
            let x = row(x, H, i as u32 * 32);
            mg.embed_norm(s, 0, tile, w, sc, g, x, out, ids.len() as u32)?;
        }
        self.splice(pos as usize, tokens.len())?;
        let first = self.layers[0].norms[0];
        mg.norm(s, x, first, norm, H as u32, rows, 1e-5, true, false)?;
        for (index, l) in self.layers.iter().enumerate() {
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
                    self.append_kv(l, io, Some(pos + first), n)?;
                } else {
                    self.attend(l, io, Some(pos + first), n)?;
                }
            }
            if tail {
                break;
            }
            self.wide_linear(&p[4], attn, tmp, rows)?;
            let mut out = NormOut {
                w: l.norms[2],
                out: norm,
                centered: 1.,
                ..Default::default()
            };
            self.residual_norm(l, Branch::Attn, x, out, rows)?;
            if self.prefill.mode == ExecMode::Fast {
                self.nvfp4_mlp(l, [norm, quant, ff, up, tmp], rows)?;
            } else {
                let project = |index: usize, out| {
                    let m = &p[index];
                    let layout = l.mlp_layout[usize::from(index == 7)];
                    if layout == MlpLayout::Canonical {
                        return self.packed_linear(m, quant, out, rows);
                    }
                    mg.striped_wide(
                        s,
                        quant,
                        Self::fast(m, out),
                        m.k as u32,
                        m.n as u32,
                        rows,
                        layout,
                        index != 7,
                    )
                };
                mg.pack_int(s, norm, quant, H as u32, rows, l.inputs[0])?;
                project(5, ff)?;
                if l.inputs[1] != l.inputs[0] {
                    mg.pack_int(s, norm, quant, H as u32, rows, l.inputs[1])?;
                }
                project(6, up)?;
                mg.swiglu(s, ff, up, rows)?;
                mg.pack_int(s, ff, quant, I as u32, rows, l.inputs[2])?;
                project(7, tmp)?;
            }
            out.w = self.layers[index + 1].norms[0];
            if let (Some(d), Some(tap)) = (&self.draft, TAPS.iter().position(|&i| i == index)) {
                out.tap = d.taps + (tap * H * 2) as u64;
            }
            self.residual_norm(l, Branch::Mlp, x, out, rows)?;
        }
        if predict {
            self.last_layer_row(pos, rows - 1)?;
        }
        Ok(())
    }

    /// Finish the last layer and the output norm for one row whose K and V are
    /// already cached.
    fn last_layer_row(&self, pos: u32, index: u32) -> Result<(), CudaError> {
        let [x, norm, tmp, q, k, v, gate, attn, ..] = self.scratch;
        let l = &self.layers[L - 1];
        let at = u64::from(index) * 2 * H as u64;
        let heads = segments(&l.proj[..4], &[q, k, v, gate]);
        self.fuse(heads, H as i32, norm + at, 1)?;
        // Rewrites this row's K and V, with the same values in EXACT mode.
        self.attend(l, [q, k, v, gate, attn], Some(pos + index), 1)?;
        self.linear(&l.proj[4], attn, tmp, 1)?;
        self.residual_norm(l, Branch::Attn, x + at, self.mlp_input(l), 1)?;
        self.mlp(l, 1)?;
        let out = NormOut {
            w: self.norm,
            out: norm + at,
            ..Default::default()
        };
        self.residual_norm(l, Branch::Mlp, x + at, out, 1)
    }

    /// `io` is `[norm, quant, ff, up, out]`.
    pub(super) fn nvfp4_mlp(&self, l: &Layer, io: [u64; 5], rows: u32) -> Result<(), CudaError> {
        let [norm, quant, ff, up, out] = io;
        let (s, mg) = (&self.stream, &self.mg);
        let p = &l.proj;
        let (h, i) = (H as u32, I as u32);
        let project = |m, up, k, n, layout| {
            if layout == MlpLayout::Canonical {
                return mg.fast_mlp(s, quant, m, up, k, n, rows);
            }
            mg.striped_mlp(
                s,
                quant,
                m,
                up,
                k,
                n,
                rows,
                layout,
                self.prefill.mode == ExecMode::Exact,
            )
        };
        mg.pack_nvfp4(s, norm, quant, h, rows, l.inputs[0])?;
        if l.inputs[1] == l.inputs[0] {
            let gate = Self::fast(&p[5], ff);
            project(gate, Some(Self::fast(&p[6], 0)), h, i, l.mlp_layout[0])?;
        } else {
            mg.fast_mlp(s, quant, Self::fast(&p[5], ff), None, h, i, rows)?;
            mg.pack_nvfp4(s, norm, quant, h, rows, l.inputs[1])?;
            mg.fast_mlp(s, quant, Self::fast(&p[6], up), None, h, i, rows)?;
            mg.swiglu(s, ff, up, rows)?;
        }
        mg.pack_nvfp4(s, ff, quant, i, rows, l.inputs[2])?;
        project(Self::fast(&p[7], out), None, i, h, l.mlp_layout[1])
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

    #[test]
    #[ignore = "requires GB10 and MUSE_GLIMMER_DIR"]
    fn muse_glimmer_fast_wide_single_keeps_bf16_activations() {
        let mut e = load(128, false);
        e.set_exec_mode(ExecMode::Fast).unwrap();
        let m = &e.layers[0].proj[4];
        let [actual, expected, _, x, ..] = e.scratch;
        let rows = 65;
        let input: Vec<_> = (0..rows * Q)
            .flat_map(|i| (0x3f00 + (i % 127) as u16).to_ne_bytes())
            .collect();
        bare_cuda::copy_to_device_sync(x, &input).unwrap();
        e.wide_linear(m, x, actual, rows as u32).unwrap();
        e.mg
            .fast_projections(
                &e.stream,
                x,
                &[(MuseGlimmerEngine::fast(m, expected), H as u32)],
                Q as u32,
                rows as u32,
            )
            .unwrap();
        e.stream.synchronize().unwrap();
        let read = |ptr| {
            let mut out = vec![0; rows * H * 2];
            bare_cuda::copy_from_device_sync(&mut out, ptr).unwrap();
            out
        };
        assert!(
            read(actual) == read(expected),
            "o_proj lost BF16 input precision"
        );
    }

    #[test]
    #[ignore = "requires GB10 and MUSE_GLIMMER_DIR"]
    fn muse_glimmer_fast_wide_mixed_widths_preserve_all_columns() {
        let mut e = load(128, false);
        e.set_exec_mode(ExecMode::Fast).unwrap();
        let p = &e.layers[0].proj;
        let [x, _, _, q, k, v, gate, other, ..] = e.scratch;
        let rows = 65;
        let input = 0x3f80_u16.to_ne_bytes().repeat(rows * H);
        bare_cuda::copy_to_device_sync(x, &input).unwrap();
        let read = |ptr| {
            e.stream.synchronize().unwrap();
            let mut out = vec![0; rows * Q * 2];
            bare_cuda::copy_from_device_sync(&mut out, ptr).unwrap();
            out
        };
        e.wide_linears(x, &[(&p[0], q), (&p[3], gate)], rows as u32)
            .unwrap();
        let expected = read(q);
        let short = [(&p[1], k), (&p[0], other)];
        let outer = [(&p[1], k), (&p[1], v), (&p[2], gate), (&p[0], other)];
        let inner = [(&p[0], q), (&p[2], v), (&p[0], other), (&p[3], gate)];
        for (case, outs) in [("K+Q", &short[..]), ("outer", &outer), ("inner", &inner)] {
            bare_cuda::copy_to_device_sync(other, &vec![0; expected.len()]).unwrap();
            e.wide_linears(x, outs, rows as u32).unwrap();
            assert!(read(other) == expected, "{case} pair truncated Q");
        }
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
    fn muse_glimmer_switches_modes_on_one_packed_model() {
        let mut e = load(256, true);
        let ids = prompt(97);
        let mut run = |mode| {
            e.set_exec_mode(mode).unwrap();
            e.reset_caches().unwrap();
            let mut token = e.prefill(&ids).unwrap();
            let mut tokens = vec![token];
            for _ in 0..24 {
                token = e.greedy_step(token, 64).unwrap();
                tokens.push(token);
            }
            tokens
        };
        let exact = run(ExecMode::Exact);
        let fast = run(ExecMode::Fast);
        assert_eq!(fast, run(ExecMode::Fast));
        assert_eq!(exact, run(ExecMode::Exact));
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
    /// Compare next-token distributions on identical teacher-forced continuations.
    /// Input is one whitespace-separated sequence of token IDs per line.
    #[test]
    #[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_QUALITY_IDS"]
    fn muse_glimmer_teacher_forced_quality() {
        let data = std::fs::read_to_string(std::env::var_os("MUSE_QUALITY_IDS").unwrap()).unwrap();
        let mut e = load(4200, false);
        for nvfp4 in [false, true] {
            e.set_nvfp4_kv(nvfp4).unwrap();
            for (case, line) in data.lines().enumerate() {
                let ids: Vec<u32> = line
                    .split_whitespace()
                    .map(|x| x.parse().unwrap())
                    .collect();
                let (prefix, tail) = ids.split_at(ids.len() - 65);
                let mut run = |mode| {
                    e.set_exec_mode(mode).unwrap();
                    e.reset_caches().unwrap();
                    e.prefill(prefix).unwrap();
                    tail[..64]
                        .iter()
                        .map(|&id| {
                            e.decode_step(id).unwrap();
                            e.logits().to_vec()
                        })
                        .collect::<Vec<_>>()
                };
                let exact = run(ExecMode::Exact);
                let fast = run(ExecMode::Fast);
                let mut totals = [0.0; 4];
                for ((x, y), &target) in exact.iter().zip(&fast).zip(&tail[1..]) {
                    let log_z = |v: &[f32]| {
                        let top = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                        top + v.iter().map(|&a| (a as f64 - top).exp()).sum::<f64>().ln()
                    };
                    let (a, b) = (log_z(x), log_z(y));
                    totals[0] += a - x[target as usize] as f64;
                    totals[1] += b - y[target as usize] as f64;
                    for (&u, &v) in x.iter().zip(y) {
                        let (u, v) = (u as f64, v as f64);
                        totals[2] += (u - v).abs() / x.len() as f64;
                        totals[3] += (u - a).exp() * ((u - a) - (v - b));
                    }
                }
                assert!(totals.iter().all(|v| v.is_finite()));
                println!(
                    "QUALITY nvfp4={nvfp4} case={case} {:?}",
                    totals.map(|v| v / 64.0)
                );
            }
        }
    }
}
