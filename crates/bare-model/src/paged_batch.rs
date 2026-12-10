//! Shared paged global-KV pool and multi-lane batched decode on one `InklingEngine`.
//!
//! Inkling-2-Mini's 48 effective layers include 8 global-attention visits (physical
//! layers 5 / 11 / 17 / 23, twice through the loop core); only they need full-context KV.
//! `PagedKvPool` holds that KV for every lane in 64-token pages (2 MiB per page across the
//! 8 visits: 8 x 2 x 64 x 2 KiB), up to 262,144 tokens (8 GiB), sized against the
//! `MemoryGuard`. Each lane owns small sliding-window rings for the 40 local visits, its
//! four conv states per layer and their verify save slots.
//!
//! `InklingBatchEngine` admits up to `MAX_LANES` sequences (each prefilled with the
//! engine's normal batched prefill, then moved into its rings / pages) and steps all
//! active lanes together: one forward over `sum(rows)` <= 8 rows, where every row-wise op
//! (embedding, norms, dense projections, MoE, LM head) runs once for all lanes, so the
//! weights are read once per step instead of once per sequence, and the per-sequence ops
//! (short convs, q / k clips, KV writes, attention) run per lane on the lane's own state.
//! The block kernels' per-row arithmetic does not depend on the block size or on the
//! other rows, so every lane's tokens are bit-identical to running it alone.

use std::collections::HashMap;
use std::time::Instant;

use bare_cuda::kernels::{ConvCommitEntry, KV_PAGE_TOKENS};
use bare_cuda::{CudaGraphExec, DeviceBuffer};
use bare_runtime::arena::{UnifiedArena, DEFAULT_ARENA_ALIGN};
use bare_runtime::mem_guard::MemoryGuard;

use super::{InklingEngine, LaneView, MAX_VERIFY_B};
use crate::sampling::{logits_to_probs, sample_from_probs, Rng, SamplingParams};

/// Tokens per page of the global KV pool.
pub const PAGE_TOKENS: usize = KV_PAGE_TOKENS;
/// Most lanes stepped together (one row each fills a verify-sized block).
pub const MAX_LANES: usize = MAX_VERIFY_B;
/// Default pool capacity: 262,144 tokens.
pub const DEFAULT_POOL_TOKENS: usize = 1 << 18;

fn alloc_in(arena: &mut UnifiedArena, bytes: usize) -> Result<u64, String> {
    arena.alloc_aligned(bytes.max(16), DEFAULT_ARENA_ALIGN).map(|s| s.device_ptr).map_err(|e| e.to_string())
}

/// Global-attention KV for all lanes in fixed-size pages.
pub struct PagedKvPool {
    _arena: UnifiedArena,
    /// Per effective layer: pool bases (0 for sliding-window layers).
    k_pool: Vec<u64>,
    v_pool: Vec<u64>,
    n_pages: usize,
    free: Vec<i32>,
    /// [max_lanes][max_pages_per_lane] i32 (logical page -> pool page), device visible.
    page_tables: DeviceBuffer,
    max_pages_per_lane: usize,
    bytes: usize,
}

impl PagedKvPool {
    /// Bytes of one page across every global layer of `engine`.
    pub fn page_bytes(engine: &InklingEngine) -> usize {
        let globals = engine.effective_is_local().iter().filter(|&&l| !l).count();
        globals * 2 * PAGE_TOKENS * engine.kv_row_bytes()
    }

    /// A pool of up to `capacity_tokens` (rounded to pages), halved until the
    /// `MemoryGuard` accepts it (at least one page per lane).
    pub fn new(engine: &InklingEngine, guard: &MemoryGuard, capacity_tokens: usize, max_lanes: usize) -> Result<Self, String> {
        let is_local = engine.effective_is_local();
        let globals: Vec<usize> = (0..is_local.len()).filter(|&i| !is_local[i]).collect();
        let page_bytes = Self::page_bytes(engine);
        let mut n_pages = capacity_tokens.div_ceil(PAGE_TOKENS).max(max_lanes);
        let slack = 4 * globals.len() * DEFAULT_ARENA_ALIGN;
        while n_pages > max_lanes && guard.check_headroom((n_pages * page_bytes + slack) as u64).is_err() {
            n_pages /= 2;
        }
        let bytes = n_pages * page_bytes + slack;
        let mut arena = UnifiedArena::allocate_device(bytes, guard).map_err(|e| e.to_string())?;
        let (mut k_pool, mut v_pool) = (vec![0u64; is_local.len()], vec![0u64; is_local.len()]);
        let layer_bytes = n_pages * PAGE_TOKENS * engine.kv_row_bytes();
        for &i in &globals {
            k_pool[i] = alloc_in(&mut arena, layer_bytes)?;
            v_pool[i] = alloc_in(&mut arena, layer_bytes)?;
        }
        let max_pages_per_lane = n_pages;
        let page_tables = DeviceBuffer::alloc_managed(max_lanes * max_pages_per_lane * 4).map_err(|e| e.to_string())?;
        Ok(Self {
            _arena: arena,
            k_pool,
            v_pool,
            n_pages,
            free: (0..n_pages as i32).rev().collect(),
            page_tables,
            max_pages_per_lane,
            bytes,
        })
    }

    pub fn capacity_tokens(&self) -> usize {
        self.n_pages * PAGE_TOKENS
    }

    pub fn free_pages(&self) -> usize {
        self.free.len()
    }

    pub fn total_pages(&self) -> usize {
        self.n_pages
    }

    /// Device bytes of the pool.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    fn table_ptr(&self, slot: usize) -> u64 {
        self.page_tables.as_device_ptr() + (slot * self.max_pages_per_lane * 4) as u64
    }

    /// Grows lane `slot`'s page list to cover `tokens` positions.
    fn ensure(&mut self, slot: usize, pages: &mut Vec<i32>, tokens: usize) -> Result<(), String> {
        let need = tokens.div_ceil(PAGE_TOKENS);
        if need > self.max_pages_per_lane {
            return Err(format!("lane needs {need} pages, table holds {}", self.max_pages_per_lane));
        }
        while pages.len() < need {
            let p = self.free.pop().ok_or_else(|| format!("KV pool exhausted ({} pages)", self.n_pages))?;
            unsafe { self.page_tables.as_host_slice_mut::<i32>()[slot * self.max_pages_per_lane + pages.len()] = p };
            pages.push(p);
        }
        Ok(())
    }

    fn release(&mut self, pages: &mut Vec<i32>) {
        self.free.extend(pages.drain(..).rev());
    }
}

/// One admitted sequence.
#[derive(Debug, Clone)]
pub struct LaneSeq {
    /// Committed positions (prompt + accepted tokens whose KV is written).
    pub pos: usize,
    /// Prompt length.
    pub prompt_len: usize,
    /// Generated tokens (the first comes from the prefill).
    pub generated: Vec<u32>,
    pub max_new: usize,
    pub done: bool,
    /// Per-lane LoRA slot (`0` = base, `1..=K` = loaded adapter `idx + 1`) & fingerprint.
    pub lora_slot: u32,
    pub lora_fp: crate::lora::AdapterFingerprint,
    pages: Vec<i32>,
    /// Temperature / top-p sampling with the lane's own RNG (None: greedy).
    sampler: Option<(SamplingParams, Rng)>,
}

/// Per-step timing of `InklingBatchEngine::step`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BatchStepStats {
    pub lanes: usize,
    pub rows: usize,
    pub ms: f64,
}

struct StepGraph {
    graph: CudaGraphExec,
    /// ConvCommitEntry table of this lane set, lane-major (kept alive for the graph).
    _table: DeviceBuffer,
    /// Multi-lane per-layer descriptor tables the graph's kernels read.
    _descs: DeviceBuffer,
}

/// Multi-lane batched greedy decode with a shared paged global-KV pool.
pub struct InklingBatchEngine {
    pool: PagedKvPool,
    _arena: UnifiedArena,
    max_lanes: usize,
    lane_ring: usize,
    eos: u32,
    /// Static per-slot state pointers (rows set per step).
    views: Vec<LaneView>,
    lanes: Vec<Option<LaneSeq>>,
    base_pos: DeviceBuffer, // [max_lanes] i32
    commit_slots: DeviceBuffer, // [max_lanes] i32 (zeros: one-row steps commit save slot 0)
    graphs: HashMap<Vec<usize>, StepGraph>,
    lane_bytes: usize,
}

impl InklingEngine {
    /// Per effective layer: sliding-window (true) or global attention.
    pub(crate) fn effective_is_local(&self) -> Vec<bool> {
        let tc = &self.cfg.text_config;
        let mut v = vec![false; self.kv_caps.len()];
        let (cs, ce) = (tc.loop_config.core_start, tc.loop_config.core_end);
        let mut mark = |l: usize, pass: usize| v[self.effective_layer_id(l, pass)] = tc.is_local_layer(l);
        for l in 0..cs {
            mark(l, 0);
        }
        for pass in 0..tc.loop_config.num_passes {
            for l in cs..ce {
                mark(l, pass);
            }
        }
        for l in ce..tc.num_hidden_layers {
            mark(l, 0);
        }
        v
    }

    /// Enqueues one batched step for `self.lanes` (set by the caller): the forward over
    /// `rows` rows, then every lane's conv states from save slot `slots[lane]`.
    fn enqueue_lanes_step(&self, rows: usize, table: u64, per_lane: i32, n_lanes: u32, slots: u64) -> Result<(), String> {
        self.enqueue_verify_block(rows, 0)?;
        self.kernels.conv_commit_lanes(&self.stream, table, per_lane, n_lanes, slots).map_err(|e| e.to_string())
    }
}

impl InklingBatchEngine {
    /// Device bytes of one lane's private state (rings, conv states, save slots).
    pub fn lane_bytes(engine: &InklingEngine) -> usize {
        let tc = &engine.cfg.text_config;
        let kv_row = engine.kv_row_bytes();
        let ring = tc.sliding_window_size + MAX_VERIFY_B - 1;
        let (conv_kv, conv_h) = (3 * kv_row, 3 * tc.hidden_size * 2);
        engine
            .effective_is_local()
            .iter()
            .map(|&local| {
                (if local { 2 * ring * kv_row } else { 0 })
                    + (1 + MAX_VERIFY_B) * (2 * conv_kv + 2 * conv_h)
                    + 10 * DEFAULT_ARENA_ALIGN
            })
            .sum()
    }

    /// `max_lanes` (1..=8) lane slots and a global-KV pool of up to `pool_tokens`.
    pub fn new(engine: &InklingEngine, guard: &MemoryGuard, max_lanes: usize, pool_tokens: usize) -> Result<Self, String> {
        if !(1..=MAX_LANES).contains(&max_lanes) {
            return Err(format!("max_lanes must be 1..={MAX_LANES}, got {max_lanes}"));
        }
        engine.ctx.set_current().map_err(|e| e.to_string())?;
        let tc = &engine.cfg.text_config;
        let pool = PagedKvPool::new(engine, guard, pool_tokens, max_lanes)?;
        let lane_bytes = Self::lane_bytes(engine);
        let mut arena = UnifiedArena::allocate_device(max_lanes * lane_bytes, guard).map_err(|e| e.to_string())?;
        let is_local = engine.effective_is_local();
        let n = is_local.len();
        let kv_row = engine.kv_row_bytes();
        let lane_ring = tc.sliding_window_size + MAX_VERIFY_B - 1;
        let (conv_kv, conv_h) = (3 * kv_row, 3 * tc.hidden_size * 2);
        let base_pos = DeviceBuffer::alloc_managed(max_lanes * 4).map_err(|e| e.to_string())?;
        let mut views = Vec::with_capacity(max_lanes);
        for slot in 0..max_lanes {
            let (mut k, mut v, mut caps, mut paged) = (vec![0; n], vec![0; n], vec![0; n], vec![false; n]);
            let mut conv: [Vec<u64>; 4] = Default::default();
            let mut saved: [Vec<u64>; 4] = Default::default();
            for i in 0..n {
                if is_local[i] {
                    k[i] = alloc_in(&mut arena, lane_ring * kv_row)?;
                    v[i] = alloc_in(&mut arena, lane_ring * kv_row)?;
                    caps[i] = lane_ring;
                } else {
                    k[i] = pool.k_pool[i];
                    v[i] = pool.v_pool[i];
                    caps[i] = 1;
                    paged[i] = true;
                }
                for (c, bytes) in [conv_kv, conv_kv, conv_h, conv_h].into_iter().enumerate() {
                    conv[c].push(alloc_in(&mut arena, bytes)?);
                    saved[c].push(alloc_in(&mut arena, MAX_VERIFY_B * bytes)?);
                }
            }
            views.push(LaneView {
                row0: 0,
                rows: 0,
                base_pos_ptr: base_pos.as_device_ptr() + (slot * 4) as u64,
                k_caches: k,
                v_caches: v,
                kv_caps: caps,
                paged,
                page_table: pool.table_ptr(slot),
                conv,
                saved,
            });
        }
        let mut commit_slots = DeviceBuffer::alloc_managed(max_lanes * 4).map_err(|e| e.to_string())?;
        unsafe { commit_slots.as_host_slice_mut::<i32>()[..max_lanes].fill(0) };
        Ok(Self {
            pool,
            _arena: arena,
            max_lanes,
            lane_ring,
            eos: engine.cfg.eos_token_id,
            views,
            lanes: (0..max_lanes).map(|_| None).collect(),
            base_pos,
            commit_slots,
            graphs: HashMap::new(),
            lane_bytes,
        })
    }

    pub fn pool(&self) -> &PagedKvPool {
        &self.pool
    }

    /// Device bytes of all lane slots' private state.
    pub fn lanes_bytes(&self) -> usize {
        self.max_lanes * self.lane_bytes
    }

    pub fn lane(&self, slot: usize) -> Option<&LaneSeq> {
        self.lanes.get(slot).and_then(|l| l.as_ref())
    }

    pub fn active_lanes(&self) -> usize {
        self.lanes.iter().filter(|l| l.as_ref().is_some_and(|s| !s.done)).count()
    }

    /// Prefills `prompt` on `engine` (its own conversation state is clobbered) and moves
    /// the result into a free lane: sliding-window KV into the lane's rings, global KV
    /// into pool pages, conv states into the lane. Returns the lane slot; its first
    /// generated token is the prefill's argmax.
    pub fn admit(&mut self, engine: &mut InklingEngine, prompt: &[u32], max_new: usize) -> Result<usize, String> {
        self.admit_sampled(engine, prompt, max_new, SamplingParams::default())
    }

    /// `admit` with temperature / top-p sampling (greedy when `sampling.is_greedy()`); the
    /// lane draws from its own `Rng::from_seed(sampling.seed)`.
    pub fn admit_sampled(
        &mut self,
        engine: &mut InklingEngine,
        prompt: &[u32],
        max_new: usize,
        sampling: SamplingParams,
    ) -> Result<usize, String> {
        self.admit_sampled_with_lora(engine, prompt, max_new, sampling, None)
    }

    /// `admit_sampled` bound to a specific loaded LoRA adapter (`None` = unadapted base).
    pub fn admit_sampled_with_lora(
        &mut self,
        engine: &mut InklingEngine,
        prompt: &[u32],
        max_new: usize,
        sampling: SamplingParams,
        lora_name: Option<&str>,
    ) -> Result<usize, String> {
        let (lora_slot, lora_fp) = engine.lora_adapter_slot(lora_name)?;
        let _ = engine.select_lora(lora_name)?;
        let slot = self.lanes.iter().position(|l| l.is_none()).ok_or("no free lane")?;
        if prompt.is_empty() || max_new == 0 {
            return Err(String::from("admit: empty prompt or max_new == 0"));
        }
        engine.ctx.set_current().map_err(|e| e.to_string())?;
        engine.reset_caches()?;
        let greedy_first = engine.prefill_chunked(prompt, &[], |_, _, _, _| Ok(()))?;
        let unpadded = engine.cfg.text_config.unpadded_vocab_size;
        let mut sampler = (!sampling.is_greedy()).then(|| {
            let rng = Rng::from_seed(sampling.seed);
            (sampling, rng)
        });
        let first = match sampler.as_mut() {
            None => greedy_first,
            Some((sp, rng)) => sample_from_probs(&logits_to_probs(engine.prefill_logits(), unpadded, sp.temperature, sp.top_p), rng),
        };
        let pos = engine.pos;
        let mut pages = Vec::new();
        self.pool.ensure(slot, &mut pages, pos + MAX_VERIFY_B)?;
        let tc = &engine.cfg.text_config;
        let kv_dim = (tc.num_key_value_heads * tc.head_dim) as i32;
        let window = tc.sliding_window_size;
        let view = &self.views[slot];
        let k = &engine.kernels;
        let st = &engine.stream;
        let e = |r: Result<(), bare_cuda::CudaError>| r.map_err(|e| e.to_string());
        for i in 0..engine.kv_caps.len() {
            let (src_k, src_v, src_cap) = (engine.k_caches[i], engine.v_caches[i], engine.kv_caps[i] as i32);
            if view.paged[i] {
                e(k.kv_rows_copy(st, src_k, src_v, src_cap, 0, view.k_caches[i], view.v_caches[i], 1, view.page_table, 0, pos as u32, kv_dim))?;
            } else {
                let p0 = pos.saturating_sub(window);
                e(k.kv_rows_copy(st, src_k, src_v, src_cap, 0, view.k_caches[i], view.v_caches[i], self.lane_ring as i32, 0, p0 as i32, (pos - p0) as u32, kv_dim))?;
            }
            let conv_src = [engine.k_conv_caches[i], engine.v_conv_caches[i], engine.attn_conv_caches[i], engine.mlp_conv_caches[i]];
            let conv_kv = 3 * engine.kv_row_bytes();
            let conv_h = 3 * tc.hidden_size * 2;
            for (c, &src) in conv_src.iter().enumerate() {
                let bytes = if c < 2 { conv_kv } else { conv_h };
                e(bare_cuda::copy_device_async(view.conv[c][i], src, bytes, st))?;
            }
        }
        st.synchronize().map_err(|e| e.to_string())?;
        engine.reset_caches()?;
        let done = first == self.eos || max_new <= 1;
        self.lanes[slot] = Some(LaneSeq { pos, prompt_len: prompt.len(), generated: vec![first], max_new, done, lora_slot, lora_fp, pages, sampler });
        Ok(slot)
    }

    /// Frees a lane (and its pages); returns its sequence.
    pub fn release(&mut self, slot: usize) -> Option<LaneSeq> {
        let mut seq = self.lanes.get_mut(slot)?.take()?;
        self.pool.release(&mut seq.pages);
        Some(seq)
    }

    /// One greedy token for every active lane, in a single batched forward (a CUDA graph
    /// per lane set). Lanes reaching EOS or their budget are marked done.
    pub fn step(&mut self, engine: &mut InklingEngine) -> Result<BatchStepStats, String> {
        let t0 = Instant::now();
        let active: Vec<usize> = (0..self.max_lanes)
            .filter(|&s| self.lanes[s].as_ref().is_some_and(|l| !l.done))
            .collect();
        if active.is_empty() {
            return Ok(BatchStepStats::default());
        }
        engine.ctx.set_current().map_err(|e| e.to_string())?;
        for (row, &slot) in active.iter().enumerate() {
            let lane = self.lanes[slot].as_mut().unwrap();
            let mut pages = std::mem::take(&mut lane.pages);
            let r = self.pool.ensure(slot, &mut pages, lane.pos + MAX_VERIFY_B);
            let lane = self.lanes[slot].as_mut().unwrap();
            lane.pages = pages;
            r?;
            unsafe {
                engine.batch_tok_ids.as_host_slice_mut::<i32>()[row] = *lane.generated.last().unwrap() as i32;
                self.base_pos.as_host_slice_mut::<i32>()[slot] = lane.pos as i32;
            }
        }
        if !self.graphs.contains_key(&active) {
            let g = self.capture(engine, &active)?;
            self.graphs.insert(active.clone(), g);
        }
        self.graphs[&active].graph.launch(&engine.stream).map_err(|e| e.to_string())?;
        engine.stream.synchronize().map_err(|e| e.to_string())?;
        let argmax: Vec<u32> =
            unsafe { engine.batch_argmax_ids.as_host_slice::<i32>()[..active.len()].iter().map(|&v| v as u32).collect() };
        let unpadded = engine.cfg.text_config.unpadded_vocab_size;
        for (row, &slot) in active.iter().enumerate() {
            let eos = self.eos;
            let lane = self.lanes[slot].as_mut().unwrap();
            let tok = match lane.sampler.as_mut() {
                None => argmax[row],
                Some((sp, rng)) => {
                    sample_from_probs(&logits_to_probs(engine.logits_row_slice(row), unpadded, sp.temperature, sp.top_p), rng)
                }
            };
            lane.pos += 1;
            lane.generated.push(tok);
            if tok == eos || lane.generated.len() >= lane.max_new {
                lane.done = true;
            }
        }
        Ok(BatchStepStats { lanes: active.len(), rows: active.len(), ms: t0.elapsed().as_secs_f64() * 1e3 })
    }

    /// Steps until every lane is done; returns (steps, generated tokens, seconds).
    pub fn run(&mut self, engine: &mut InklingEngine) -> Result<(usize, usize, f64), String> {
        let t0 = Instant::now();
        let (mut steps, mut toks) = (0, 0);
        while self.active_lanes() > 0 {
            toks += self.step(engine)?.rows;
            steps += 1;
        }
        Ok((steps, toks, t0.elapsed().as_secs_f64()))
    }

    fn capture(&self, engine: &mut InklingEngine, active: &[usize]) -> Result<StepGraph, String> {
        let per_lane = 4 * engine.kv_caps.len();
        let mut table =
            DeviceBuffer::alloc_managed(active.len() * per_lane * std::mem::size_of::<ConvCommitEntry>()).map_err(|e| e.to_string())?;
        let tc = &engine.cfg.text_config;
        let (kv_vecs, h_vecs) = ((3 * engine.kv_row_bytes() / 16) as i32, (3 * tc.hidden_size * 2 / 16) as i32);
        let mut lanes = Vec::with_capacity(active.len());
        unsafe {
            let t = std::slice::from_raw_parts_mut(
                table.as_host_slice_mut::<u8>().as_mut_ptr() as *mut ConvCommitEntry,
                active.len() * per_lane,
            );
            for (row, &slot) in active.iter().enumerate() {
                let mut v = self.views[slot].clone();
                v.row0 = row;
                v.rows = 1;
                for i in 0..engine.kv_caps.len() {
                    for c in 0..4 {
                        t[row * per_lane + 4 * i + c] = ConvCommitEntry {
                            saved: v.saved[c][i],
                            cache: v.conv[c][i],
                            vecs: if c < 2 { kv_vecs } else { h_vecs },
                            pad: 0,
                        };
                    }
                }
                lanes.push(v);
            }
        }
        engine.lanes = Some(lanes);
        let desc_bytes = 64 * 1024 * active.len() + 64 * 1024;
        let mut descs = DeviceBuffer::alloc_managed(desc_bytes).map_err(|e| e.to_string())?;
        let host = unsafe { descs.as_host_slice_mut::<u8>().as_mut_ptr() as u64 };
        engine.lane_desc.set((host, descs.as_device_ptr(), desc_bytes, 0));
        let rows = active.len();
        let (tab, slots) = (table.as_device_ptr(), self.commit_slots.as_device_ptr());
        let mut capture_err: Option<String> = None;
        let res = CudaGraphExec::capture(&engine.stream, || {
            if let Err(e) = engine.enqueue_lanes_step(rows, tab, per_lane as i32, rows as u32, slots) {
                capture_err = Some(e);
                return Err(bare_cuda::CudaError {
                    code: -1,
                    name: String::from("CAPTURE_ABORT"),
                    message: String::from("enqueue_lanes_step failed"),
                    op: "enqueue_lanes_step",
                });
            }
            Ok(())
        });
        engine.lanes = None;
        engine.lane_desc.set((0, 0, 0, 0));
        let graph = res.map_err(|e| capture_err.unwrap_or_else(|| e.to_string()))?;
        Ok(StepGraph { graph, _table: table, _descs: descs })
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Instant;

    use bare_cuda::{CudaContext, CudaDevice};
    use bare_runtime::comm::NoopCommunicator;
    use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};

    use super::{InklingBatchEngine, DEFAULT_POOL_TOKENS, MAX_LANES};
    use crate::engine::InklingEngine;
    use crate::{BareTokenizer, InklingModelConfig, InklingTextWeights, QuantConfig, SafetensorsArchive, ShardConfig};

    fn model_dir() -> Option<PathBuf> {
        if let Ok(d) = std::env::var("BARE_MODEL_DIR") {
            return Some(PathBuf::from(d));
        }
        let home = std::env::var("HOME").ok()?;
        let snaps = PathBuf::from(home).join(".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots");
        std::fs::read_dir(snaps).ok()?.flatten().map(|e| e.path()).find(|p| {
            p.join("config.json").exists() && p.join("model-00001-of-00001.safetensors").exists()
        })
    }

    fn env_usize(k: &str, d: usize) -> usize {
        std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
    }

    /// Standalone greedy reference: prefill, then one-row verify steps (the decode path
    /// the batch rows use), until `max_new` tokens or EOS. Returns (tokens, decode seconds).
    fn standalone(eng: &mut InklingEngine, prompt: &[u32], max_new: usize) -> (Vec<u32>, f64) {
        let eos = eng.config().eos_token_id;
        eng.reset_caches().unwrap();
        let mut out = vec![eng.prefill_chunked(prompt, &[], |_, _, _, _| Ok(())).unwrap()];
        let t0 = Instant::now();
        while out.len() < max_new && *out.last().unwrap() != eos {
            let (am, _) = eng.verify_block_argmax(&[*out.last().unwrap()]).unwrap();
            eng.commit_verified(1).unwrap();
            out.push(am[0]);
        }
        (out, t0.elapsed().as_secs_f64())
    }

    /// Multi-lane batched greedy decode on Inkling-2-Mini: every lane's tokens equal its
    /// standalone run at 1 / 2 / 4 / 8 concurrent lanes, a long-context lane runs from the
    /// paged pool next to short ones, and aggregate tok/s is reported.
    /// Env: BARE_BATCH_PROMPTS (comma-separated prompt files), BARE_BATCH_TOKENS (128),
    /// BARE_BATCH_LONG (40000 tokens; 0 skips), BARE_BATCH_POOL (262144), BARE_BATCH_FP8 (1).
    #[test]
    #[ignore = "needs GPU + Inkling-2-Mini weights"]
    fn batched_lanes_match_standalone() {
        let Some(dir) = model_dir() else {
            eprintln!("skipping: no model directory");
            return;
        };
        let cfg = InklingModelConfig::from_file(dir.join("config.json")).unwrap();
        let quant = QuantConfig::from_file(dir.join("hf_quant_config.json")).unwrap();
        let st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors")).unwrap();
        let tw = InklingTextWeights::bind(&st, &cfg, &quant, ShardConfig::default()).unwrap();
        let tok = BareTokenizer::from_dir(&dir).unwrap();
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let dev = CudaDevice::get(0).unwrap();
        let ctx = CudaContext::primary(&dev).unwrap();
        let long = env_usize("BARE_BATCH_LONG", 40_000);
        let max_seq = (long + 1024).max(8192);
        let mut eng = InklingEngine::new(ctx, &st, &tw, cfg.clone(), &guard, Arc::new(NoopCommunicator), max_seq).unwrap();
        if env_usize("BARE_BATCH_FP8", 1) == 1 {
            eng.enable_fp8_dense(&guard).unwrap();
        }
        let gen = env_usize("BARE_BATCH_TOKENS", 128);

        // Eight distinct prompts: given files, cut at different lengths, or built-in texts.
        let texts: Vec<String> = match std::env::var("BARE_BATCH_PROMPTS") {
            Ok(list) => list.split(',').map(|p| std::fs::read_to_string(p).unwrap()).collect(),
            Err(_) => vec![String::from(
                "Explain, step by step, how a paged key-value cache lets many conversations share one GPU. ",
            )],
        };
        let mut prompts: Vec<Vec<u32>> = Vec::new();
        let same = env_usize("BARE_BATCH_SAME", 0) == 1;
        for i in 0..MAX_LANES {
            let i = if same { 0 } else { i };
            let base = tok.encode(&texts[i % texts.len()], false).unwrap();
            let cut = base.len() * (4 + i) / (4 + MAX_LANES);
            let mut p = base[..cut.max(16).min(base.len())].to_vec();
            if base.len() < 16 {
                p = tok.encode(&format!("Lane {i}: {}", texts[i % texts.len()]), false).unwrap();
            }
            prompts.push(p);
        }

        let t_ref = Instant::now();
        let mut refs = Vec::new();
        let mut ref_secs = 0.0;
        for p in &prompts {
            let (r, secs) = standalone(&mut eng, p, gen);
            ref_secs += secs;
            refs.push(r);
        }
        let ref_toks: usize = refs.iter().map(|r| r.len() - 1).sum();
        println!(
            "standalone (M=1 decode, {} prompts of {}..{} tokens): {:.1} tok/s single-stream ({:.1} s total)",
            prompts.len(),
            prompts.iter().map(|p| p.len()).min().unwrap(),
            prompts.iter().map(|p| p.len()).max().unwrap(),
            ref_toks as f64 / ref_secs,
            t_ref.elapsed().as_secs_f64()
        );

        let pool_tokens = env_usize("BARE_BATCH_POOL", DEFAULT_POOL_TOKENS);
        let mut be = InklingBatchEngine::new(&eng, &guard, MAX_LANES, pool_tokens).unwrap();
        println!(
            "memory: global KV pool {} tokens = {:.2} GiB ({} pages x {:.2} MiB), lane state {:.0} MiB for {} lanes, engine arena {:.2} GiB",
            be.pool().capacity_tokens(),
            be.pool().bytes() as f64 / (1u64 << 30) as f64,
            be.pool().total_pages(),
            super::PagedKvPool::page_bytes(&eng) as f64 / (1 << 20) as f64,
            be.lanes_bytes() as f64 / (1 << 20) as f64,
            MAX_LANES,
            eng.arena_bytes() as f64 / (1u64 << 30) as f64
        );
        for b in [1usize, 2, 4, 8] {
            let slots: Vec<usize> = (0..b).map(|i| be.admit(&mut eng, &prompts[i], gen).unwrap()).collect();
            // Warm the graph for this lane set outside the timed loop.
            let t0 = Instant::now();
            let (steps, toks, _) = be.run(&mut eng).unwrap();
            let secs = t0.elapsed().as_secs_f64();
            let mut mismatches = 0;
            for (i, &s) in slots.iter().enumerate() {
                let lane = be.release(s).unwrap();
                if lane.generated != refs[i] {
                    let same = lane.generated.iter().zip(&refs[i]).take_while(|(a, b)| a == b).count();
                    println!("  lane {i}: MISMATCH after {same} tokens ({} vs {})", lane.generated.len(), refs[i].len());
                    mismatches += 1;
                }
            }
            println!(
                "B={b}: {steps} steps, {toks} tokens, {:.1} tok/s aggregate ({:.1} ms/step incl. first-step graph capture), lanes identical to standalone: {}",
                toks as f64 / secs,
                secs * 1e3 / steps.max(1) as f64,
                b - mismatches
            );
            assert_eq!(mismatches, 0, "B={b}: lanes differ from standalone");
        }
        // Steady state (graphs captured): B = 1 / 2 / 4 / 8 again, timing only.
        for b in [1usize, 2, 4, 8] {
            let slots: Vec<usize> = (0..b).map(|i| be.admit(&mut eng, &prompts[i], gen).unwrap()).collect();
            let (steps, toks, secs) = be.run(&mut eng).unwrap();
            for (i, &s) in slots.iter().enumerate() {
                assert_eq!(be.release(s).unwrap().generated, refs[i]);
            }
            println!("steady B={b}: {:.1} tok/s aggregate, {:.2} ms/step", toks as f64 / secs, secs * 1e3 / steps.max(1) as f64);
        }

        // Sampled lanes (temperature 0.8, top-p 0.95, per-lane seeds) vs standalone sampling
        // from the same logits with the same RNG.
        {
            let eos = eng.config().eos_token_id;
            let unpadded = eng.config().text_config.unpadded_vocab_size;
            let sp = |i: usize| crate::sampling::SamplingParams { temperature: 0.8, top_p: 0.95, seed: Some(1000 + i as u64), stop: Vec::new() };
            let mut srefs = Vec::new();
            for (i, prompt) in prompts.iter().enumerate().take(4) {
                let mut rng = crate::sampling::Rng::from_seed(sp(i).seed);
                eng.reset_caches().unwrap();
                eng.prefill_chunked(prompt, &[], |_, _, _, _| Ok(())).unwrap();
                let mut out = vec![crate::sampling::sample_from_probs(
                    &crate::sampling::logits_to_probs(eng.prefill_logits(), unpadded, 0.8, 0.95),
                    &mut rng,
                )];
                while out.len() < gen && *out.last().unwrap() != eos {
                    eng.verify_block_argmax(&[*out.last().unwrap()]).unwrap();
                    eng.commit_verified(1).unwrap();
                    out.push(crate::sampling::sample_from_probs(
                        &crate::sampling::logits_to_probs(eng.logits_row_slice(0), unpadded, 0.8, 0.95),
                        &mut rng,
                    ));
                }
                srefs.push(out);
            }
            let slots: Vec<usize> = (0..4).map(|i| be.admit_sampled(&mut eng, &prompts[i], gen, sp(i)).unwrap()).collect();
            let (_, toks, secs) = be.run(&mut eng).unwrap();
            let ok = slots.iter().enumerate().filter(|&(i, &s)| be.release(s).unwrap().generated == srefs[i]).count();
            println!("sampled B=4 (T=0.8, top-p 0.95): {:.1} tok/s aggregate, lanes identical to standalone sampling: {ok}/4", toks as f64 / secs);
            assert_eq!(ok, 4);
        }

        if long > 0 {
            let mut text = String::new();
            let mut i = 0;
            while tok.encode(&text, false).unwrap().len() < long {
                text.push_str(&texts[i % texts.len()]);
                text.push_str(&format!("\n\n[section {i}]\n"));
                i += 1;
            }
            let lp: Vec<u32> = tok.encode(&text, false).unwrap()[..long].to_vec();
            let n_long = 32;
            let (lref, _) = standalone(&mut eng, &lp, n_long);
            let t0 = Instant::now();
            let ls = be.admit(&mut eng, &lp, n_long).unwrap();
            let admit_s = t0.elapsed().as_secs_f64();
            let others: Vec<usize> = (0..3).map(|i| be.admit(&mut eng, &prompts[i], n_long).unwrap()).collect();
            let used = be.pool().total_pages() - be.pool().free_pages();
            let (steps, toks, secs) = be.run(&mut eng).unwrap();
            let lane = be.release(ls).unwrap();
            for (i, &s) in others.iter().enumerate() {
                assert_eq!(be.release(s).unwrap().generated[..], refs[i][..n_long.min(refs[i].len())]);
            }
            println!(
                "long context: {long}-token lane + 3 short lanes, {used} pages ({:.2} GiB of pool) in use, admit {:.1} s, {steps} steps {:.1} tok/s aggregate; long lane identical to standalone: {}",
                used as f64 * super::PagedKvPool::page_bytes(&eng) as f64 / (1u64 << 30) as f64,
                admit_s,
                toks as f64 / secs,
                lane.generated == lref
            );
            assert_eq!(lane.generated, lref, "long-context lane differs from standalone");
        }
    }
}
