//! Fixed geometry of NVIDIA's Qwen3.8-27B two-pass checkpoint.
use super::*;
use crate::kernels::InklingKernels;

pub const DELTA_BYTES: usize = 32 * (2 * 10240 * 2 + 4096 * 4 + 48 * 8);
pub const TOP_WORDS: usize = 42; // 20 IDs, 20 log probabilities, maximum and shifted mass
pub const LATTICE_BYTES: usize = 31 * 21 * 20 * 4;
pub const TOP_BYTES: usize = 31 * TOP_WORDS * 4;
pub const WORK_BYTES: usize =
    652 * (5120 * 2 + 512 * 2 + 512 * 4) + 621 * 512 * 2 + 31 * 544 * 4 + 621 * 2;

pub(super) struct Kernels {
    short: CUfunction,
    long: CUfunction,
    prefix: CUfunction,
    prefix_mixed: CUfunction,
    tail: CUfunction,
    lora_down: CUfunction,
    add: CUfunction,
    conv: CUfunction,
    draft_recur: CUfunction,
    recur: CUfunction,
    commit: CUfunction,
    compact: CUfunction,
    top: CUfunction,
    gather: CUfunction,
    ln: CUfunction,
    mix: CUfunction,
    scores: CUfunction,
}

impl Kernels {
    pub(super) fn load(module: &CudaModule) -> Result<Self, CudaError> {
        let get = |name| module.function(name).map(|f| f.raw());
        Ok(Self {
            short: get("solo_short")?,
            long: get("solo_long")?,
            prefix: get("solo_prefix")?,
            prefix_mixed: get("solo_prefix_mixed")?,
            tail: get("solo_tail")?,
            lora_down: get("solo_lora_down")?,
            add: get("solo_add")?,
            conv: get("solo_conv")?,
            draft_recur: get("solo_draft_recur")?,
            recur: get("solo_recur")?,
            commit: get("solo_commit")?,
            compact: get("solo_compact")?,
            top: get("solo_top")?,
            gather: get("solo_gather")?,
            ln: get("solo_ln")?,
            mix: get("solo_mix")?,
            scores: get("solo_scores")?,
        })
    }
}

fn split_groups(pos: u32, draft: bool) -> u32 {
    1 + u32::from(!draft && pos % 256 > 224)
}

// At 192K and above the longer window paid for itself in fewer adapter
// calls on the coding turns (see the Qwen3.8 recipe).
fn draft_recent(pos: u32) -> u32 {
    if pos >= 196608 {
        32768
    } else {
        16384
    }
}

// Keep [0, sink) and [start, pos) in original positions. Only complete
// stripes can be omitted; the tail includes the ragged suffix and all masks.
fn draft_ranges(pos: u32, draft: bool, recent: u32) -> Option<(u32, u32)> {
    const SINK: u32 = 1024;
    let start = (pos / 32 * 32).checked_sub(recent)?;
    (draft && pos > 32768 && start > SINK).then_some((SINK, start))
}

/// Greedy verifier IDs are independent of proposal hints, which mask a token
/// and rank ties differently. Reuse the eight-row reduction scratch in order.
///
/// # Safety
/// Provide 32 live FP32 rows with `stride >= vocab > 0` and a disjoint
/// output of 32 u32 IDs. Order all uses of `dense` scratch on this stream.
pub unsafe fn solo_argmax(
    dense: &InklingKernels,
    stream: &CudaStream,
    logits: u64,
    vocab: i32,
    stride: i32,
    out: u64,
) -> Result<(), CudaError> {
    for row in [0u64, 8, 16, 24] {
        dense.argmax_rows_strided(
            stream,
            8,
            logits + row * stride as u64 * 4,
            vocab,
            stride,
            out + row * 4,
        )?;
    }
    Ok(())
}

impl Qwen35Kernels {
    fn solo_grouped(
        &self,
        stream: &CudaStream,
        out: u64,
        kc: u64,
        vc: u64,
        ks: u64,
        pos: u32,
        paths: u64,
        scratch: u64,
        recent: u32,
    ) -> Result<(), CudaError> {
        // Null paths are exclusive to the adapter. Prepare QKV and RoPE at
        // the real position, but partition the selected stripes contiguously.
        let skip = draft_ranges(pos, paths == 0, recent).map_or(0, |(sink, start)| start - sink);
        let pos = pos - skip;
        // Six tiles of 32 queries cover 32 nodes x six heads per KV head.
        // A width group contains four KV heads x four splits.
        let groups = split_groups(pos, paths == 0);
        if groups == 1 && skip == 0 {
            launch(
                self.solo.prefix,
                (6, 16),
                128,
                stream,
                args![out, kc, vc, ks, pos, paths, scratch],
            )?;
        } else {
            launch(
                self.solo.prefix_mixed,
                (6, 16 * groups),
                128,
                stream,
                args![out, kc, vc, ks, pos, paths, scratch, skip],
            )?;
        }
        // All tail rows lie after the gap. Each plane has 4 x 256 FP8
        // values per row. For verification skip is always zero.
        let offset = u64::from(skip) * 4 * 256;
        let kc = kc + offset;
        let vc = vc + offset;
        launch(
            self.solo.tail,
            (32, 4),
            128,
            stream,
            args![out, kc, vc, ks, pos, paths, scratch],
        )
    }

    /// # Safety
    /// As `full_attention` for 32 rows, with 16-byte aligned KV planes.
    /// `paths` is null (draft) or
    /// [32,33] i32 rows of depth followed by valid root-to-node indices.
    pub unsafe fn solo_attention(
        &self,
        stream: &CudaStream,
        q: u64,
        k: u64,
        v: u64,
        norm: AttentionNorm,
        cache: AttentionCache,
        pos: u32,
        scratch: u64,
        out: u64,
        paths: u64,
    ) -> Result<(), CudaError> {
        let AttentionNorm {
            q_weight,
            k_weight,
            eps,
            rope_theta,
        } = norm;
        let AttentionCache {
            key: kc,
            value: vc,
            k_scale: ks,
            v_scale: vs,
            capacity,
        } = cache;
        assert!(capacity.saturating_sub(pos) >= 32);
        assert_eq!((kc | vc) % 16, 0);
        launch(
            self.prepare_qkv,
            (32, 28),
            128,
            stream,
            args![q, k, v, q_weight, k_weight, ks, vs, pos, eps, rope_theta, kc, vc, out, paths],
        )?;
        if pos < 256 {
            launch(
                self.solo.short,
                (32, 24),
                256,
                stream,
                args![out, kc, vc, ks, vs, pos, paths, scratch],
            )?;
        }
        // Split widths increase every 256 positions. A draft has one
        // visibility limit, but a tree straddling a boundary may have two.
        // At >=1024 all tree keys are guaranteed to fall in the fourth split.
        if pos >= 1024 {
            self.solo_grouped(
                stream,
                out,
                kc,
                vc,
                ks,
                pos,
                paths,
                scratch,
                draft_recent(pos),
            )?;
        } else if pos + 32 > 256 {
            launch(
                self.solo.long,
                (32, 16),
                128,
                stream,
                args![out, kc, vc, ks, pos, paths, scratch],
            )?;
        }
        let splits = 4u32;
        launch(
            self.merge_gate,
            (32, 24),
            256,
            stream,
            args![scratch, splits, vs, q, out],
        )
    }

    /// # Safety
    /// As `delta` for 32 rows, with DELTA_BYTES of retained scratch per
    /// layer and the same paths as `solo_attention`. For non-null paths,
    /// `order` points to 32 aligned [node, source slot, destination slot, 0]
    /// byte tuples in parent-first order, with node < 32 and slots < 5.
    /// Slot zero holds the initial state. State is read-only.
    pub unsafe fn solo_delta(
        &self,
        stream: &CudaStream,
        inputs: DeltaInputs,
        weights: DeltaWeights,
        state: DeltaState,
        d: u64,
        out: u64,
        paths: u64,
        order: u64,
    ) -> Result<(), CudaError> {
        let DeltaInputs { qkv, z, a, b } = inputs;
        let DeltaWeights {
            conv,
            a_log,
            dt_bias,
            norm,
            eps,
        } = weights;
        let DeltaState { matrix, history } = state;
        let filtered = d + 32 * 10240 * 2;
        let qk = filtered + 32 * 10240 * 2;
        let gates = qk + 32 * 4096 * 4;
        launch(
            self.solo.conv,
            (80, 32),
            128,
            stream,
            args![qkv, conv, history, paths, d],
        )?;
        launch(
            self.delta_prepare,
            (32, 16),
            32,
            stream,
            args![filtered, a, b, a_log, dt_bias, qk, gates],
        )?;
        // Eight lanes per value row. The tree kernel reserves spill slots
        // for exactly 64 threads per block.
        let grid = (6144 / 8, 1);
        if paths == 0 {
            launch(
                self.solo.draft_recur,
                grid,
                64,
                stream,
                args![d, matrix, out],
            )?;
        } else {
            launch(
                self.solo.recur,
                grid,
                64,
                stream,
                args![d, matrix, order, out],
            )?;
        }
        launch(
            self.delta_norm,
            (32, 48),
            32,
            stream,
            args![z, norm, eps, out],
        )
    }

    /// # Safety
    /// The 48 contiguous delta layers and 32 KV planes must contain the
    /// verified tree at pos. Path points to one row of that tree's paths.
    pub unsafe fn solo_commit(
        &self,
        stream: &CudaStream,
        deltas: u64,
        matrices: u64,
        histories: u64,
        kv: u64,
        capacity: u32,
        pos: u32,
        path: u64,
    ) -> Result<(), CudaError> {
        launch(
            self.solo.commit,
            (6144 * 32 / 128, 48),
            128,
            stream,
            args![deltas, matrices, histories, path],
        )?;
        launch(
            self.solo.compact,
            (32, 1),
            64,
            stream,
            args![kv, capacity, pos, path],
        )
    }

    /// # Safety
    /// BF16 input [32,6144] and A [128,6144] aligned to 4 bytes, B [5120,128]
    /// and temporary space for 32*(128+5120) BF16s aligned to 16 bytes, and
    /// BF16 branch [32,5120]. All buffers are disjoint and stream ordered.
    pub unsafe fn solo_lora(
        &self,
        stream: &CudaStream,
        dense: &InklingKernels,
        x: u64,
        [a, b]: [u64; 2],
        branch: u64,
        temp: u64,
    ) -> Result<(), CudaError> {
        let update = temp + 32 * 128 * 2;
        launch(self.solo.lora_down, (2, 16), 256, stream, args![x, a, temp])?;
        dense.linear_bf16_batched(stream, temp, b, 32, 128, 5120, update)?;
        launch(
            self.solo.add,
            (32 * 5120 / 256, 1),
            256,
            stream,
            args![branch, update],
        )
    }

    fn solo_top_rows(
        &self,
        stream: &CudaStream,
        rows: u32,
        logits: u64,
        work: u64,
        top: u64,
    ) -> Result<(), CudaError> {
        // LiteTree uses the full LM head, including padded vocabulary rows.
        // Only verification restricts argmax to decodable IDs.
        let vocab = 248320u32;
        let partial = work + u64::from(rows) * (TOP_WORDS * 4 * 1024) as u64;
        const _: () = assert!(WORK_BYTES >= 32 * TOP_WORDS * 4 * (1024 + 32));
        for (runs, input, output) in [(1024, 0u64, work), (32, work, partial), (1, partial, top)] {
            launch(
                self.solo.top,
                (runs, rows),
                32,
                stream,
                args![logits, vocab, input, output],
            )?;
        }
        Ok(())
    }

    /// Collect proposal hints before argmax reuses `work`. The draft lattice
    /// has already been consumed and is large enough for all verifier rows.
    ///
    /// # Safety
    /// Stream-ordered, disjoint FP32 logits [32,248320], WORK_BYTES scratch
    /// and LATTICE_BYTES output. Writes 32 rows of TOP_WORDS words.
    pub unsafe fn solo_verify_top(
        &self,
        stream: &CudaStream,
        logits: u64,
        work: u64,
        lattice: u64,
    ) -> Result<(), CudaError> {
        const _: () = assert!(LATTICE_BYTES >= 32 * TOP_WORDS * 4);
        self.solo_top_rows(stream, 32, logits, work, lattice)
    }

    /// # Safety
    /// All pointers are stream-ordered. `projections` are Wu, Wv, w and Wh
    /// (BF16); `head` is the SoloHead FP32 pointer array. Input rows are
    /// [31,5120] BF16, logits [31,248320] FP32 and embedding [248320,5120].
    /// Provide WORK_BYTES, TOP_BYTES and LATTICE_BYTES of disjoint outputs.
    pub unsafe fn solo_scores(
        &self,
        stream: &CudaStream,
        dense: &InklingKernels,
        projections: [u64; 4],
        head: [u64; 13],
        embed: u64,
        hidden: u64,
        logits: u64,
        root: u32,
        work: u64,
        top: u64,
        scores: u64,
    ) -> Result<(), CudaError> {
        self.solo_top_rows(stream, 31, logits, work, top)?;
        let [wu, wv, w, wh] = projections;
        let raw = work + 652 * 5120 * 2;
        let norm = raw + 652 * 512 * 2;
        let child = norm + 652 * 512 * 4;
        let mixed = child + 621 * 512 * 2;
        let unary = mixed + 31 * 544 * 4;
        launch(
            self.solo.gather,
            (652, 1),
            256,
            stream,
            args![top, root, embed, hidden, work],
        )?;
        dense.linear_bf16_batched(stream, work, wu, 621, 5120, 512, raw)?;
        dense.linear_bf16_batched(
            stream,
            work + 621 * 5120 * 2,
            wh,
            31,
            5120,
            512,
            raw + 621 * 512 * 2,
        )?;
        dense.linear_bf16_batched(stream, work, wv, 621, 5120, 512, child)?;
        dense.linear_bf16_batched(stream, work, w, 621, 5120, 1, unary)?;
        launch(self.solo.ln, (652, 1), 512, stream, args![raw, norm])?;
        let hp = norm + 621 * 512 * 4;
        launch(self.solo.mix, (544, 31), 32, stream, args![head, hp, mixed])?;
        launch(
            self.solo.scores,
            (21, 31),
            256,
            stream,
            args![head, top, root, norm, child, unary, mixed, scores],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CudaContext, CudaDevice, DeviceBuffer};

    #[test]
    #[ignore = "GB10"]
    fn solo_argmax_respects_padding_ties_and_batch_boundaries() {
        const VOCAB: usize = 248077;
        const STRIDE: usize = 248320;
        let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
        let stream = CudaStream::new().unwrap();
        let dense = InklingKernels::load().unwrap();
        let mut logits = DeviceBuffer::alloc_managed(32 * STRIDE * 4).unwrap();
        let mut out = DeviceBuffer::alloc_managed(34 * 4).unwrap();
        let mut expected = [u32::MAX; 34];
        unsafe {
            out.as_host_slice_mut::<u32>().fill(u32::MAX);
            let data = logits.as_host_slice_mut::<f32>();
            for (i, row) in data.as_chunks_mut::<STRIDE>().0.iter_mut().enumerate() {
                row[..VOCAB].fill(-10.0);
                row[VOCAB..].fill(100.0);
                let winner = match i {
                    7 => 248063, // The proposal mask is a valid verifier ID.
                    31 => VOCAB - 1,
                    _ => i * 6337 + 255,
                };
                row[winner] = 4.0;
                if winner + 257 < VOCAB {
                    row[winner + 257] = 4.0;
                }
                expected[i + 1] = winner as u32;
            }
            solo_argmax(
                &dense, &stream, logits.as_device_ptr(), VOCAB as i32, STRIDE as i32,
                out.as_device_ptr() + 4,
            ).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(unsafe { out.as_host_slice::<u32>() }, expected);
    }

    #[test]
    fn solo_split_groups() {
        assert_eq!(split_groups(65536 - 31, false), 2);
        assert_eq!(split_groups(65536 - 32, false), 1);
        assert_eq!(split_groups(65536 - 1, true), 1);
    }

    #[test]
    fn draft_ranges_are_disjoint() {
        assert_eq!(draft_recent(196607), 16384);
        assert_eq!(draft_recent(196608), 32768);
        assert_eq!(draft_recent(261856), 32768);
        assert_eq!(draft_ranges(65537, true, 32768), Some((1024, 32768)));
        assert_eq!(draft_ranges(65537, false, 32768), None);
        assert_eq!(draft_ranges(32768, true, 16384), None);
        assert_eq!(draft_ranges(32769, true, 16384), Some((1024, 16384)));
        assert_eq!(draft_ranges(33793, true, 32768), None);
        assert_eq!(draft_ranges(65537, true, 65536), None);
    }

    fn inputs(capacity: usize) -> (DeviceBuffer, DeviceBuffer) {
        let mut query = DeviceBuffer::alloc_managed(32 * 24 * 512 * 2).unwrap();
        let mut cache = DeviceBuffer::alloc_managed(capacity * 1024 * 2).unwrap();
        // Deterministic finite BF16 queries and FP8 keys/values. The query
        // buffer also supplies nonzero scales and gate inputs to the merge.
        unsafe {
            for (i, x) in query.as_host_slice_mut::<u16>().iter_mut().enumerate() {
                *x = 0x3e00 + (i % 311) as u16;
            }
            let mut rng = 7u32;
            for x in cache.as_host_slice_mut::<u8>() {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                *x = (rng >> 24) as u8 & 0xbf;
            }
        }
        (query, cache)
    }

    fn attention_bytes(
        kernels: &Qwen35Kernels,
        stream: &CudaStream,
        q: u64,
        guard: u8,
        attention: impl FnOnce(u64) -> Result<(), CudaError>,
    ) -> Vec<u8> {
        const PARTS: usize = 32 * 24 * 4 * 258 * 4;
        const OUT: usize = 32 * 24 * 256 * 2;
        let mut buffer = DeviceBuffer::alloc_managed(PARTS + OUT + 64).unwrap();
        let scratch = buffer.as_device_ptr() + 32;
        let out = scratch + PARTS as u64;
        unsafe { buffer.as_host_slice_mut::<u8>() }.fill(guard);
        attention(scratch).unwrap();
        let splits = 4u32;
        launch(
            kernels.merge_gate,
            (32, 24),
            256,
            stream,
            args![scratch, splits, q, q, out],
        )
        .unwrap();
        stream.synchronize().unwrap();
        let bytes = unsafe { buffer.as_host_slice::<u8>() };
        assert_eq!(&bytes[..32], &[guard; 32]);
        assert_eq!(&bytes[32 + PARTS + OUT..], &[guard; 32]);
        let data = &bytes[32..32 + PARTS + OUT];
        assert!(data[PARTS..]
            .as_chunks::<2>()
            .0
            .iter()
            .all(|&p| u16::from_ne_bytes(p) & 0x7f80 != 0x7f80));
        data.to_vec()
    }

    #[test]
    #[ignore = "GB10"]
    fn solo_grouped_matches_nodes() {
        let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
        let stream = CudaStream::new().unwrap();
        let kernels = Qwen35Kernels::load().unwrap();
        let (query, cache) = inputs(262144);
        let q = query.as_device_ptr();
        let k = cache.as_device_ptr();
        let v = k + 262144 * 1024;
        let mut tree = DeviceBuffer::alloc_managed(32 * 33 * 4).unwrap();
        // Draft, depth-31 chain, and a tree with nonmonotone depths.
        for kind in 0..3 {
            let paths = if kind == 0 {
                0
            } else {
                let rows = unsafe { tree.as_host_slice_mut::<u32>() };
                rows.fill(0);
                for node in 1..32 {
                    let parent = if kind == 2 && node % 5 == 4 {
                        0
                    } else {
                        node - 1
                    };
                    rows.copy_within(parent * 33..parent * 33 + 33, node * 33);
                    let depth = rows[node * 33] + 1;
                    rows[node * 33] = depth;
                    rows[node * 33 + depth as usize + 1] = node as u32;
                }
                tree.as_device_ptr()
            };
            for pos in [
                1024u32, 1249, 16353, 16384, 16415, 65503, 65504, 65505, 65533, 65535, 65536,
                261856,
            ] {
                let reference = attention_bytes(&kernels, &stream, q, 0xbb, |scratch| {
                    launch(
                        kernels.solo.long,
                        (32, 16),
                        128,
                        &stream,
                        args![q, k, v, q, pos, paths, scratch],
                    )
                });
                let actual = attention_bytes(&kernels, &stream, q, 0xaa, |scratch| {
                    kernels.solo_grouped(&stream, q, k, v, q, pos, paths, scratch, 262144)
                });
                assert_eq!(
                    actual.iter().zip(&reference).position(|(a, b)| a != b),
                    None,
                    "kind {kind} position {pos}"
                );
            }
        }
    }

    #[test]
    #[ignore = "GB10"]
    fn solo_sparse_matches_selected() {
        let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
        let stream = CudaStream::new().unwrap();
        let kernels = Qwen35Kernels::load().unwrap();
        for recent in [16384, 32768] {
            check_selected(&kernels, &stream, recent);
        }
    }

    fn check_selected(kernels: &Qwen35Kernels, stream: &CudaStream, recent: usize) {
        // Gather both planes independently. Reserve one ragged stripe and
        // all 32 draft positions beyond the last complete stripe.
        const ROW: usize = 4 * 256;
        const FULL: usize = 65536 + 64;
        let dense = 1024 + recent + 64;
        let (query, cache) = inputs(FULL);
        let mut gathered = DeviceBuffer::alloc_managed(2 * dense * ROW).unwrap();
        unsafe {
            let src = cache.as_host_slice::<u8>();
            let dst = gathered.as_host_slice_mut::<u8>();
            for (to, from) in dst.chunks_mut(dense * ROW).zip(src.chunks(FULL * ROW)) {
                to[..1024 * ROW].copy_from_slice(&from[..1024 * ROW]);
                to[1024 * ROW..].copy_from_slice(&from[(65536 - recent) * ROW..]);
            }
        }
        let q = query.as_device_ptr();
        for ragged in [0, 1, 31] {
            let run = |buffer: &DeviceBuffer, capacity: usize, window, guard| {
                let k = buffer.as_device_ptr();
                let v = k + (capacity * ROW) as u64;
                let pos = (capacity - 64) as u32 + ragged;
                attention_bytes(kernels, stream, q, guard, |scratch| {
                    kernels.solo_grouped(stream, q, k, v, q, pos, 0, scratch, window)
                })
            };
            let reference = run(&gathered, dense, 262144, 0xaa);
            let actual = run(&cache, FULL, recent as u32, 0xbb);
            assert_eq!(
                actual.iter().zip(reference).position(|(a, b)| *a != b),
                None,
                "recent {recent} ragged {ragged}"
            );
        }
    }
}
