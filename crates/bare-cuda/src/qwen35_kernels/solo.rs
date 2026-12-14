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

impl Qwen35Kernels {
    /// # Safety
    /// As `full_attention` for 32 rows. `paths` is null (draft) or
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
        assert!(capacity - pos >= 32);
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
        if pos >= 1024 && (paths == 0 || pos % 256 <= 224) {
            // Six tiles of 32 queries cover 32 nodes x six heads per KV head.
            launch(
                self.solo.prefix,
                (6, 16),
                128,
                stream,
                args![out, kc, vc, ks, pos, paths, scratch],
            )?;
            launch(
                self.solo.tail,
                (32, 4),
                128,
                stream,
                args![out, kc, vc, ks, pos, paths, scratch],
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
        if paths == 0 {
            launch(
                self.solo.draft_recur,
                (6144 / 4, 1),
                128,
                stream,
                args![d, matrix, out],
            )?;
        } else {
            launch(
                self.solo.recur,
                (6144 / 4, 1),
                128,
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
        launch(self.solo.lora_down, (2, 16), 32, stream, args![x, a, temp])?;
        dense.linear_bf16_batched(stream, temp, b, 32, 128, 5120, update)?;
        launch(
            self.solo.add,
            (32 * 5120 / 256, 1),
            256,
            stream,
            args![branch, update],
        )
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
        // LiteTree uses the full LM head, including padded vocabulary rows.
        // Only verification restricts argmax to decodable IDs.
        let vocab = 248320u32;
        let null = 0u64;
        let partial = work + (TOP_BYTES * 1024) as u64;
        const _: () = assert!(WORK_BYTES >= TOP_BYTES * (1024 + 32));
        for (runs, input, output) in [(1024, null, work), (32, work, partial), (1, partial, top)] {
            launch(
                self.solo.top,
                (runs, 31),
                32,
                stream,
                args![logits, vocab, input, output],
            )?;
        }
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
