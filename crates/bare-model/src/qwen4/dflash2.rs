//! Greedy block proposer for the RadixArk Qwen4 DFlash2 checkpoint.

use crate::safetensors::TensorView;
use bare_cuda::{
    copy_from_device_sync, copy_to_device_sync, dflash2_kernels::Dflash2Kernels,
    dspark_kernels::DsparkKernels, kernels::InklingKernels, qwen4_dflash2::CausalBlockAttention,
    CudaContext, CudaDevice, CudaError, CudaStream, DeviceBuffer,
};
use bare_runtime::mem_guard::MemoryGuard;
use std::path::Path;

use super::ops::{bf16, bytes};
#[path = "dflash2_weights.rs"]
mod weights;
use weights::{Conv, Weights};

pub const TAP_LAYERS: [usize; 5] = [19, 23, 27, 31, 35];
const HIDDEN: usize = 2048;
const VOCAB: usize = 248320;
pub const TAP_WIDTH: usize = HIDDEN * TAP_LAYERS.len();
const BATCH: usize = 8;
const KV_ROW_BYTES: usize = 256 * 2;
const WINDOW: usize = 2048;

/// Validate the complete fixed-shape draft before starting CUDA.
pub fn validate_checkpoint(dir: &Path) -> Result<(), String> {
    Weights::bind(&weights::open(dir)?, |_| Ok(())).map(drop)
}

// All matrices/rows are BF16 except logits, candidate scores and token IDs.
struct Scratch {
    taps: u64,
    hidden: u64,
    normed: u64,
    projected: u64,
    convolved: u64,
    delta: u64,
    q: u64,
    k: u64,
    v: u64,
    gate: u64,
    up: u64,
    logits: u64,
    selector: u64,
    top_vals: u64,
    top_ids: u64,
    part_vals: u64,
    part_ids: u64,
    tokens: u64,
}

impl Scratch {
    fn new(mut alloc: impl FnMut(usize) -> Result<u64, String>) -> Result<Self, String> {
        let rows = BATCH * 2;
        Ok(Self {
            taps: alloc(rows * TAP_WIDTH)?,
            hidden: alloc(rows * HIDDEN)?,
            normed: alloc(rows * HIDDEN)?,
            projected: alloc(rows * HIDDEN)?,
            convolved: alloc(rows * HIDDEN)?,
            delta: alloc(rows * 512)?,
            q: alloc(rows * HIDDEN)?,
            k: alloc(rows * 256)?,
            v: alloc(rows * 256)?,
            gate: alloc(rows * 6144)?,
            up: alloc(rows * 6144)?,
            logits: alloc(7 * VOCAB * 4)?,
            selector: alloc(7 * 256 * 2)?,
            top_vals: alloc(7 * 16 * 4)?,
            top_ids: alloc(7 * 16 * 4)?,
            part_vals: alloc(7 * 64 * 16 * 4)?,
            part_ids: alloc(7 * 64 * 16 * 4)?,
            tokens: alloc(8 * 4)?,
        })
    }
}

pub struct Qwen4DFlash2 {
    w: Weights<u64>,
    embedding: u64,
    head: u64,
    scratch: Scratch,
    // Absolute position addressing allows arbitrary prefix truncation. The
    // attention kernel reads at most its 2048-row window.
    cache: Vec<(u64, u64)>,
    len: usize,
    // Positions below this boundary were deliberately never projected.
    skipped: usize,
    // When prompt taps have been skipped, the whole suffix must be ready
    // before attention can read its normal absolute window.
    prompt_end: usize,
    capacity: usize,
    dense: InklingKernels,
    block: Dflash2Kernels,
    math: DsparkKernels,
    attention: CausalBlockAttention,
    stream: CudaStream,
    _buffers: Vec<DeviceBuffer>,
    ctx: CudaContext,
}

impl Qwen4DFlash2 {
    /// Upload the unmodified BF16 draft plus the target's independent BF16 embedding/head.
    pub fn load(
        dir: &Path,
        embedding: TensorView<'_>,
        lm_head: TensorView<'_>,
        max_context: usize,
        guard: &MemoryGuard,
    ) -> Result<Self, String> {
        Self::load_with_target_budget(dir, embedding, lm_head, max_context, guard, 0, 0)
    }

    pub(super) fn load_with_target_budget(
        dir: &Path,
        embedding: TensorView<'_>,
        lm_head: TensorView<'_>,
        max_context: usize,
        guard: &MemoryGuard,
        target_bytes: u64,
        verifier_bytes: u64,
    ) -> Result<Self, String> {
        if !(1..=1_048_576).contains(&max_context) {
            return Err("invalid draft context capacity".into());
        }
        let archive = weights::open(dir)?;
        for (view, name) in [
            (embedding, "model.language_model.embed_tokens.weight"),
            (lm_head, "lm_head.weight"),
        ] {
            if view.meta.name != name {
                return Err(format!("expected target tensor {name}"));
            }
            weights::check_tensor(view, &[VOCAB, HIDDEN])?;
        }
        let mut required = archive.file_size_bytes()
            + embedding.byte_len()
            + lm_head.byte_len()
            + 10 * max_context * KV_ROW_BYTES;
        Scratch::new(|size| {
            required += size;
            Ok(0)
        })?;
        // compute_budget checks the new allocation against live headroom.
        // The target already occupies memory. Count it again only against
        // the configured total ceiling, never against live free memory.
        let incremental = required as u64 + verifier_bytes;
        let budget = guard
            .compute_budget(incremental)
            .map_err(|e| e.to_string())?;
        let total = target_bytes + incremental;
        let ceiling = budget
            .effective_total_bytes
            .saturating_sub(budget.os_reserve_bytes);
        if total > ceiling {
            return Err(format!("Qwen4 target, verification and draft need {total} bytes; configured ceiling after OS reserve is {ceiling} bytes"));
        }
        let ctx = CudaContext::primary(&CudaDevice::get(0).map_err(err)?).map_err(err)?;
        let mut buffers = Vec::new();
        let mut alloc = |size| {
            let b = DeviceBuffer::alloc(size).map_err(err)?;
            let ptr = b.as_device_ptr();
            buffers.push(b);
            Ok(ptr)
        };
        // SafetensorsArchive::open already checked the header bounds.
        let header =
            8 + u64::from_le_bytes(archive.raw_file_slice()[..8].try_into().unwrap()) as usize;
        let payload = &archive.raw_file_slice()[header..];
        let base = alloc(payload.len())?;
        // Bind before the upload. All shapes are multiples of 16 bytes;
        // after open() checks contiguous extents, offsets are aligned.
        let w = Weights::bind(&archive, |v| Ok(base + v.meta.data_offsets.0 as u64))?;
        copy_to_device_sync(base, payload).map_err(err)?;
        let mut upload = |v: TensorView<'_>| -> Result<u64, String> {
            let ptr = alloc(v.byte_len())?;
            copy_to_device_sync(ptr, v.data).map_err(err)?;
            Ok(ptr)
        };
        let embedding = upload(embedding)?;
        let head = upload(lm_head)?;
        let mut cache = Vec::new();
        for _ in &w.layers {
            cache.push((
                alloc(max_context * KV_ROW_BYTES)?,
                alloc(max_context * KV_ROW_BYTES)?,
            ));
        }
        let scratch = Scratch::new(alloc)?;
        Ok(Self {
            w,
            embedding,
            head,
            scratch,
            cache,
            len: 0,
            skipped: 0,
            prompt_end: 0,
            capacity: max_context,
            dense: InklingKernels::load().map_err(err)?,
            block: Dflash2Kernels::load().map_err(err)?,
            math: DsparkKernels::load().map_err(err)?,
            attention: CausalBlockAttention::load().map_err(err)?,
            stream: CudaStream::new().map_err(err)?,
            _buffers: buffers,
            ctx,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Begin a fresh prompt. The return value is the number of leading tap
    /// rows callers should discard. Append the remaining rows in their normal
    /// order, including across tiles; their RoPE positions stay absolute.
    pub fn reset_for_prompt(&mut self, prompt_len: usize) -> Result<usize, String> {
        if prompt_len > self.capacity {
            return Err("prompt exceeds draft context capacity".into());
        }
        self.skipped = prompt_len.saturating_sub(WINDOW - 1);
        self.prompt_end = prompt_len;
        self.len = self.skipped;
        Ok(self.skipped)
    }

    pub fn truncate(&mut self, len: usize) -> Result<(), String> {
        if len == 0 {
            self.reset_for_prompt(0)?;
            return Ok(());
        }
        if len < self.skipped {
            return Err("draft prefix precedes first initialized tap row".into());
        }
        if len > self.len {
            return Err("cannot extend the draft context by truncating".into());
        }
        self.len = len;
        Ok(())
    }

    fn check_append(&self, elements: usize) -> Result<usize, String> {
        let rows = elements / TAP_WIDTH;
        if !elements.is_multiple_of(TAP_WIDTH) || rows > self.capacity - self.len {
            return Err("incomplete tap row or draft context capacity exceeded".into());
        }
        Ok(rows)
    }

    pub fn append_bf16(&mut self, taps: &[u16]) -> Result<(), String> {
        let rows = self.check_append(taps.len())?;
        self.ctx.set_current().map_err(err)?;
        for (i, chunk) in taps.chunks(BATCH * TAP_WIDTH).enumerate() {
            self.append_chunk(self.len + i * BATCH, chunk)?;
        }
        self.len += rows;
        Ok(())
    }

    pub fn append_f32(&mut self, taps: &[f32]) -> Result<(), String> {
        let rows = self.check_append(taps.len())?;
        self.ctx.set_current().map_err(err)?;
        let mut packed = Vec::with_capacity(taps.len().min(BATCH * TAP_WIDTH));
        for (i, chunk) in taps.chunks(BATCH * TAP_WIDTH).enumerate() {
            packed.clear();
            for &v in chunk {
                if !v.is_finite() {
                    return Err("non-finite target tap".into());
                }
                packed.push((bf16(v).to_bits() >> 16) as u16);
            }
            self.append_chunk(self.len + i * BATCH, &packed)?;
        }
        self.len += rows;
        Ok(())
    }

    fn append_chunk(&self, pos: usize, taps: &[u16]) -> Result<(), String> {
        if taps.iter().any(|bits| bits & 0x7f80 == 0x7f80) {
            return Err("non-finite BF16 target tap".into());
        }
        let s = &self.scratch;
        copy_to_device_sync(s.taps, bytes(taps)).map_err(err)?;
        let rows = (taps.len() / TAP_WIDTH) as i32;
        let result = (|| {
            self.linear(s.taps, self.w.fc, rows, TAP_WIDTH as i32, 2048, s.hidden)?;
            self.norm(s.hidden, self.w.hidden_norm, rows, 2048, s.normed)?;
            for (l, &(ck, cv)) in self.w.layers.iter().zip(&self.cache) {
                let offset = (pos * KV_ROW_BYTES) as u64;
                self.linear(s.normed, l.k, rows, 2048, 256, s.k)?;
                self.norm(s.k, l.k_norm, rows * 2, 128, ck + offset)?;
                self.rope(ck + offset, pos, rows, 2)?;
                self.linear(s.normed, l.v, rows, 2048, 256, cv + offset)?;
            }
            Ok(())
        })();
        self.drain(result)
    }

    fn drain(&self, result: Result<(), CudaError>) -> Result<(), String> {
        let sync = self.stream.synchronize();
        result.and(sync).map_err(err)
    }

    fn linear(&self, x: u64, w: u64, rows: i32, k: i32, n: i32, out: u64) -> Result<(), CudaError> {
        self.dense
            .linear_bf16_batched_mma(&self.stream, x, w, rows, k, n, out)
    }
    fn norm(&self, x: u64, w: u64, rows: i32, width: i32, out: u64) -> Result<(), CudaError> {
        self.dense
            .rms_norm_bf16(&self.stream, rows as u32, x, w, width, 1e-6, out)
    }
    fn rope(&self, x: u64, pos: usize, rows: i32, heads: i32) -> Result<(), CudaError> {
        self.math
            .rope_neox(&self.stream, x, pos as i32, rows, heads, 128, 10_000_000.)
    }

    fn prepare(&self, norm: u64, c: &Conv<u64>) -> Result<(), CudaError> {
        let s = &self.scratch;
        self.norm(s.hidden, norm, 8, 2048, s.normed)?;
        self.linear(s.normed, c.project, 8, 2048, 512, s.delta)?;
        self.block.dyn_conv(
            &self.stream,
            s.convolved,
            s.normed,
            c.base,
            s.delta,
            8,
            2048,
            128,
            16,
            0,
        )
    }

    fn finish(&self, c: &Conv<u64>) -> Result<(), CudaError> {
        let s = &self.scratch;
        self.block.dyn_conv(
            &self.stream,
            s.convolved,
            s.projected,
            c.base,
            s.delta,
            8,
            2048,
            128,
            16,
            1,
        )?;
        self.dense
            .residual_add2(&self.stream, s.hidden, s.convolved, 8 * 2048, s.hidden)
    }

    fn block_forward(&self, anchor: u32) -> Result<(), CudaError> {
        let s = &self.scratch;
        self.block.mask_embed_fill(
            &self.stream,
            s.hidden,
            self.embedding,
            anchor as i32,
            248077,
            8,
            2048,
        )?;
        for (l, &(ck, cv)) in self.w.layers.iter().zip(&self.cache) {
            self.prepare(l.input_norm, &l.attention_conv)?;
            self.linear(s.convolved, l.q, 8, 2048, 2048, s.q)?;
            self.linear(s.convolved, l.k, 8, 2048, 256, s.k)?;
            self.linear(s.convolved, l.v, 8, 2048, 256, s.v)?;
            self.norm(s.q, l.q_norm, 8 * 16, 128, s.q)?;
            self.norm(s.k, l.k_norm, 8 * 2, 128, s.k)?;
            self.rope(s.q, self.len, 8, 16)?;
            self.rope(s.k, self.len, 8, 2)?;
            // SAFETY: our cache has `capacity` committed-addressable rows;
            // Scratch owns separate Q/K/V and attention output buffers.
            unsafe {
                self.attention.forward(
                    &self.stream,
                    s.q,
                    ck,
                    cv,
                    s.k,
                    s.v,
                    self.len as i32,
                    s.normed,
                )?;
            }
            self.linear(s.normed, l.o, 8, 2048, 2048, s.projected)?;
            self.finish(&l.attention_conv)?;
            self.prepare(l.post_norm, &l.mlp_conv)?;
            self.linear(s.convolved, l.gate, 8, 2048, 6144, s.gate)?;
            self.linear(s.convolved, l.up, 8, 2048, 6144, s.up)?;
            self.math
                .swiglu(&self.stream, s.gate, s.up, 8 * 6144, s.gate)?;
            self.linear(s.gate, l.down, 8, 6144, 2048, s.projected)?;
            self.finish(&l.mlp_conv)?;
        }
        self.norm(s.hidden + 4096, self.w.final_norm, 7, 2048, s.normed)?;
        self.dense.linear_f32_batched_mma(
            &self.stream,
            s.normed,
            self.head,
            7,
            2048,
            VOCAB as i32,
            s.logits,
        )?;
        self.linear(s.normed, self.w.selector, 7, 2048, 256, s.selector)?;
        self.block.topk16(
            &self.stream,
            s.top_vals,
            s.top_ids,
            s.part_vals,
            s.part_ids,
            s.logits,
            7,
            VOCAB as i32,
            64,
        )?;
        self.block.select_step(
            &self.stream,
            s.tokens,
            0,
            s.top_ids,
            s.top_vals,
            s.selector,
            self.w.pred,
            self.w.succ,
            0.,
            7,
        )
    }

    /// Forward one fixed-width block. Proposals are advisory, and no KV is committed.
    pub fn propose(&mut self, anchor: u32) -> Result<[u32; 7], String> {
        if self.len < self.prompt_end {
            return Err("draft is missing prompt tap rows".into());
        }
        if anchor as usize >= VOCAB {
            return Err("draft anchor outside target vocabulary".into());
        }
        self.ctx.set_current().map_err(err)?;
        copy_to_device_sync(self.scratch.tokens, &anchor.to_ne_bytes()).map_err(err)?;
        self.drain(self.block_forward(anchor))?;
        let mut out = [0u8; 28];
        copy_from_device_sync(&mut out, self.scratch.tokens + 4).map_err(err)?;
        Ok(std::array::from_fn(|i| {
            u32::from_ne_bytes(out[i * 4..(i + 1) * 4].try_into().unwrap())
        }))
    }
}

fn err(e: CudaError) -> String {
    e.to_string()
}

#[cfg(test)]
#[path = "dflash2_tests.rs"]
mod tests;
