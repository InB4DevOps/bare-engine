//! Muse Glimmer L1 LRU prefix slots and compact `.bssd` NVMe snapshots.
//!
//! Swaps exchange buffer contents so captured CUDA graphs keep the live device
//! addresses. SSD payloads store only the active SWA window, global NoPE rows,
//! optional DFlash-2 rings, and the boundary logits.

use std::path::Path;

use bare_cuda::DeviceBuffer;
use bare_runtime::arena::{UnifiedArena, DEFAULT_ARENA_ALIGN};
use bare_runtime::mem_guard::MemoryGuard;

use super::engine::MuseGlimmerEngine;
use super::{L, V};
use crate::BareModelEngine;
use crate::exec_mode::ExecMode;
use crate::prefix_cache::ssd_cache::{
    checksum, SsdCacheConfig, SsdFingerprint, SsdPrefixTier, SsdStateSource,
};
use crate::prefix_cache::{PrefixLru, PrefixPick, PrefixStore};
use crate::qwen4_cache::checkpoint_fingerprint;

const KV_ROW: usize = super::KV * 2;

/// Geometry + checkpoint identity folded into every `.bssd` header.
#[derive(Debug, Clone)]
pub struct MuseCacheIdentity {
    pub checkpoint: [u8; 16],
    pub max_seq_len: usize,
    pub local_capacity: usize,
    pub exec_mode: ExecMode,
    pub nvfp4_kv: bool,
    pub drafter: Option<String>,
}

impl MuseCacheIdentity {
    pub fn from_engine(
        dir: &Path,
        engine: &MuseGlimmerEngine,
        exec_mode: ExecMode,
        nvfp4_kv: bool,
        drafter: Option<&Path>,
    ) -> Result<Self, String> {
        let layout = engine.kv_layout();
        let local_capacity = layout.iter().find(|l| !l.3).map(|l| l.2).unwrap_or(0);
        let drafter = match drafter {
            Some(path) => {
                let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
                let fp = checkpoint_fingerprint(&canon).unwrap_or([0; 16]);
                Some(format!("{}:{fp:?}", canon.display()))
            }
            None => None,
        };
        Ok(Self {
            checkpoint: checkpoint_fingerprint(dir)?,
            max_seq_len: engine.max_seq_len(),
            local_capacity,
            exec_mode,
            nvfp4_kv,
            drafter,
        })
    }

    pub fn fingerprint(&self) -> SsdFingerprint {
        let mut model = 0xcbf29ce484222325u64;
        for b in self.checkpoint {
            model = (model ^ b as u64).wrapping_mul(0x100000001b3);
        }
        let geometry = checksum(
            format!(
                "muse-glimmer-v1 max_seq={} local_cap={} layers={L} kv_row={KV_ROW}",
                self.max_seq_len, self.local_capacity
            )
            .as_bytes(),
        );
        let quant = checksum(
            format!(
                "mode={:?} nvfp4_kv={} drafter={}",
                self.exec_mode,
                self.nvfp4_kv,
                self.drafter.as_deref().unwrap_or("none")
            )
            .as_bytes(),
        );
        SsdFingerprint { model, geometry, quant }
    }
}

fn local_rows(pos: usize, capacity: usize) -> usize {
    pos.min(capacity)
}

/// Compact payload size at `pos`: logits + active KV windows + optional draft rings.
pub fn payload_bytes(engine: &MuseGlimmerEngine, pos: usize) -> usize {
    let mut n = V * 4;
    for (_, _, cap, _) in engine.kv_layout() {
        n += 2 * local_rows(pos, cap) * KV_ROW;
    }
    if let Some(draft) = engine.draft_layout() {
        n += 2 * 5 * local_rows(pos, draft.rows) * draft.row_bytes;
    }
    n
}

fn regions(engine: &MuseGlimmerEngine, pos: usize) -> Vec<(u64, usize)> {
    let mut out = Vec::new();
    out.push((engine.device_logits_ptr(), V * 4));
    for (k, v, cap, _) in engine.kv_layout() {
        let bytes = local_rows(pos, cap) * KV_ROW;
        out.push((k, bytes));
        out.push((v, bytes));
    }
    if let Some(draft) = engine.draft_layout() {
        let bytes = local_rows(pos, draft.rows) * draft.row_bytes;
        for (k, v) in draft.rings {
            out.push((k, bytes));
            out.push((v, bytes));
        }
    }
    out
}

/// Live Muse Glimmer conversation as an SSD / checkpoint source.
pub struct MuseSsdSource<'a> {
    pub engine: &'a mut MuseGlimmerEngine,
    pub identity: MuseCacheIdentity,
}

impl<'a> MuseSsdSource<'a> {
    pub fn new(engine: &'a mut MuseGlimmerEngine, identity: MuseCacheIdentity) -> Self {
        Self { engine, identity }
    }
}

impl SsdStateSource for MuseSsdSource<'_> {
    fn ssd_fingerprint(&self) -> SsdFingerprint {
        self.identity.fingerprint()
    }

    fn ssd_live(&self) -> Option<(usize, Vec<u32>)> {
        let pos = self.engine.pos();
        (pos > 0 && self.engine.resident().len() == pos).then(|| (pos, self.engine.resident().to_vec()))
    }

    fn ssd_payload_bytes(&self, pos: usize) -> usize {
        payload_bytes(self.engine, pos)
    }

    fn ssd_gather(&self, dst: u64) -> Result<(), String> {
        self.engine.ctx().set_current().map_err(|e| e.to_string())?;
        // Host logits are authoritative after prefill; refresh the device copy first.
        let logits = self.engine.logits();
        let bytes = unsafe { std::slice::from_raw_parts(logits.as_ptr().cast(), logits.len() * 4) };
        bare_cuda::copy_to_device_sync(self.engine.device_logits_ptr(), bytes).map_err(|e| e.to_string())?;
        let mut off = 0u64;
        for (src, n) in regions(self.engine, self.engine.pos()) {
            if n > 0 {
                bare_cuda::copy_device_async(dst + off, src, n, self.engine.stream()).map_err(|e| e.to_string())?;
            }
            off += n as u64;
        }
        self.engine.stream().synchronize().map_err(|e| e.to_string())
    }

    fn ssd_scatter(&mut self, src: u64, pos: usize, tokens: &[u32]) -> Result<(), String> {
        if tokens.len() != pos || pos > self.engine.max_seq_len() {
            return Err(format!("muse ssd_scatter: {} tokens for pos {pos}", tokens.len()));
        }
        self.engine.ctx().set_current().map_err(|e| e.to_string())?;
        let mut off = 0u64;
        let regs = regions(self.engine, pos);
        for (dst, n) in &regs {
            if *n > 0 {
                bare_cuda::copy_device_async(*dst, src + off, *n, self.engine.stream()).map_err(|e| e.to_string())?;
            }
            off += *n as u64;
        }
        self.engine.stream().synchronize().map_err(|e| e.to_string())?;
        let mut logits = vec![0f32; V];
        let host = unsafe { std::slice::from_raw_parts_mut(logits.as_mut_ptr().cast(), V * 4) };
        bare_cuda::copy_from_device_sync(host, self.engine.device_logits_ptr()).map_err(|e| e.to_string())?;
        self.engine.restore_host_logits(&logits)?;
        self.engine.set_resident(tokens.to_vec());
        Ok(())
    }
}

/// One stored L1 conversation. Device addresses stay private; swaps copy bytes.
pub struct MuseSnapshot {
    _arena: UnifiedArena,
    kv: Vec<(u64, u64, usize)>,
    draft: Option<Vec<(u64, u64)>>,
    logits: Vec<f32>,
    resident: Vec<u32>,
}

impl MuseSnapshot {
    pub fn pos(&self) -> usize {
        self.resident.len()
    }

    pub fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        crate::engine::compute_prefix_reuse_len(&self.resident, false, self.pos(), prompt, false)
    }
}

fn alloc_snapshot(engine: &MuseGlimmerEngine, guard: &MemoryGuard) -> Result<MuseSnapshot, String> {
    engine.ctx().set_current().map_err(|e| e.to_string())?;
    let layout = engine.kv_layout();
    let mut bytes = 0usize;
    for (_, _, cap, _) in &layout {
        bytes += 2 * cap * KV_ROW + 2 * DEFAULT_ARENA_ALIGN;
    }
    if let Some(draft) = engine.draft_layout() {
        bytes += 2 * 5 * draft.rows * draft.row_bytes + 10 * DEFAULT_ARENA_ALIGN;
    }
    let mut arena = UnifiedArena::allocate_device(bytes.max(DEFAULT_ARENA_ALIGN), guard).map_err(|e| e.to_string())?;
    let mut kv = Vec::with_capacity(layout.len());
    for (_, _, cap, _) in layout {
        let k = arena.alloc_aligned(cap * KV_ROW, DEFAULT_ARENA_ALIGN).map_err(|e| e.to_string())?.device_ptr;
        let v = arena.alloc_aligned(cap * KV_ROW, DEFAULT_ARENA_ALIGN).map_err(|e| e.to_string())?.device_ptr;
        kv.push((k, v, cap));
    }
    let draft = if let Some(layout) = engine.draft_layout() {
        let mut rings = Vec::with_capacity(5);
        for _ in 0..5 {
            let k = arena.alloc_aligned(layout.rows * layout.row_bytes, DEFAULT_ARENA_ALIGN).map_err(|e| e.to_string())?.device_ptr;
            let v = arena.alloc_aligned(layout.rows * layout.row_bytes, DEFAULT_ARENA_ALIGN).map_err(|e| e.to_string())?.device_ptr;
            rings.push((k, v));
        }
        Some(rings)
    } else {
        None
    };
    Ok(MuseSnapshot {
        _arena: arena,
        kv,
        draft,
        logits: vec![0.; V],
        resident: Vec::new(),
    })
}

fn swap_bytes(engine: &MuseGlimmerEngine, staging: &DeviceBuffer, a: u64, b: u64, bytes: usize) -> Result<(), String> {
    if bytes == 0 {
        return Ok(());
    }
    if bytes > staging_len(staging) {
        return Err("Muse Glimmer swap staging is too small".into());
    }
    let stream = engine.stream();
    bare_cuda::copy_device_async(staging.as_device_ptr(), a, bytes, stream).map_err(|e| e.to_string())?;
    bare_cuda::copy_device_async(a, b, bytes, stream).map_err(|e| e.to_string())?;
    bare_cuda::copy_device_async(b, staging.as_device_ptr(), bytes, stream).map_err(|e| e.to_string())?;
    Ok(())
}

fn staging_len(buf: &DeviceBuffer) -> usize {
    buf.len_bytes()
}

/// Exchange live engine state with a stored slot without moving base pointers.
pub fn swap_state(
    engine: &mut MuseGlimmerEngine,
    snap: &mut MuseSnapshot,
    staging: &DeviceBuffer,
) -> Result<(), String> {
    engine.ctx().set_current().map_err(|e| e.to_string())?;
    let live = engine.kv_layout();
    if live.len() != snap.kv.len() {
        return Err("Muse snapshot layer count mismatch".into());
    }
    let live_pos = engine.pos();
    let snap_pos = snap.pos();
    for (i, (k, v, cap, _)) in live.iter().enumerate() {
        let rows = local_rows(live_pos.max(snap_pos), *cap);
        let bytes = rows * KV_ROW;
        swap_bytes(engine, staging, *k, snap.kv[i].0, bytes)?;
        swap_bytes(engine, staging, *v, snap.kv[i].1, bytes)?;
    }
    if let (Some(draft), Some(stored)) = (engine.draft_layout(), snap.draft.as_ref()) {
        let bytes = local_rows(live_pos.max(snap_pos), draft.rows) * draft.row_bytes;
        for (i, (k, v)) in draft.rings.into_iter().enumerate() {
            swap_bytes(engine, staging, k, stored[i].0, bytes)?;
            swap_bytes(engine, staging, v, stored[i].1, bytes)?;
        }
    }
    engine.stream().synchronize().map_err(|e| e.to_string())?;
    let mut live_logits = engine.logits().to_vec();
    std::mem::swap(&mut live_logits, &mut snap.logits);
    engine.restore_host_logits(&live_logits)?;
    let live_tokens = engine.resident().to_vec();
    engine.set_resident(snap.resident.clone());
    snap.resident = live_tokens;
    Ok(())
}

struct MuseStore<'a> {
    engine: &'a mut MuseGlimmerEngine,
    slots: &'a mut [MuseSnapshot],
    staging: &'a DeviceBuffer,
    ssd: Option<&'a mut SsdPrefixTier>,
    identity: MuseCacheIdentity,
}

impl PrefixStore for MuseStore<'_> {
    fn live_reuse(&self, prompt: &[u32], _: bool) -> usize {
        crate::engine::compute_prefix_reuse_len(self.engine.resident(), false, self.engine.pos(), prompt, false)
    }
    fn live_nonempty(&self) -> bool {
        self.engine.pos() > 0
    }
    fn slot_reuse(&self, i: usize, prompt: &[u32], _: bool) -> usize {
        self.slots[i].prefix_reuse_len(prompt)
    }
    fn swap(&mut self, i: usize) -> Result<(), String> {
        swap_state(self.engine, &mut self.slots[i], self.staging)
    }
    fn reset_live(&mut self) -> Result<(), String> {
        self.engine.reset_caches()
    }
    fn spill_live(&mut self) -> bool {
        let Some(tier) = self.ssd.as_deref_mut() else { return false };
        let identity = self.identity.clone();
        let src = MuseSsdSource { engine: self.engine, identity };
        match tier.spill(&src) {
            Ok(stored) => stored,
            Err(e) => {
                eprintln!("[muse-prefix-cache] SSD spill failed: {e}");
                false
            }
        }
    }
    fn ssd_reuse(&self, prompt: &[u32], has_visual: bool) -> usize {
        self.ssd.as_deref().map_or(0, |t| t.best_reuse(prompt, has_visual))
    }
    fn ssd_restore(&mut self, prompt: &[u32], has_visual: bool) -> Result<usize, String> {
        let Some(tier) = self.ssd.as_deref_mut() else { return Ok(0) };
        let identity = self.identity.clone();
        let mut dst = MuseSsdSource { engine: self.engine, identity };
        tier.restore(&mut dst, prompt, has_visual)
    }
}

/// Multi-slot L1 LRU plus optional `.bssd` tier for Muse Glimmer.
pub struct MusePrefixCache {
    lru: PrefixLru,
    slots: Vec<MuseSnapshot>,
    staging: DeviceBuffer,
    ssd: Option<SsdPrefixTier>,
    identity: MuseCacheIdentity,
}

impl MusePrefixCache {
    pub fn new(
        total: usize,
        engine: &MuseGlimmerEngine,
        guard: &MemoryGuard,
        identity: MuseCacheIdentity,
        ssd: Option<SsdCacheConfig>,
    ) -> Result<Self, String> {
        engine.ctx().set_current().map_err(|e| e.to_string())?;
        let lru = PrefixLru::new(total);
        let mut slots = Vec::with_capacity(lru.stored_slots());
        for _ in 0..lru.stored_slots() {
            slots.push(alloc_snapshot(engine, guard)?);
        }
        let max_swap = engine
            .kv_layout()
            .iter()
            .map(|(_, _, cap, _)| cap * KV_ROW)
            .max()
            .unwrap_or(KV_ROW)
            .max(
                engine
                    .draft_layout()
                    .map(|d| d.rows * d.row_bytes)
                    .unwrap_or(0),
            );
        let staging = DeviceBuffer::alloc(max_swap.max(16)).map_err(|e| e.to_string())?;
        let mut cache = Self { lru, slots, staging, ssd: None, identity };
        if let Some(cfg) = ssd.filter(|_| total > 0) {
            cache.ssd = Some(SsdPrefixTier::open(cfg, cache.identity.fingerprint())?);
        }
        Ok(cache)
    }

    pub fn stored_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn ssd_tier(&self) -> Option<&SsdPrefixTier> {
        self.ssd.as_ref()
    }

    pub fn identity(&self) -> &MuseCacheIdentity {
        &self.identity
    }

    pub fn prepare(&mut self, engine: &mut MuseGlimmerEngine, prompt: &[u32]) -> Result<PrefixPick, String> {
        let mut store = MuseStore {
            engine,
            slots: &mut self.slots,
            staging: &self.staging,
            ssd: self.ssd.as_mut(),
            identity: self.identity.clone(),
        };
        self.lru.prepare(&mut store, prompt, false)
    }

    pub fn spill_live(&mut self, engine: &mut MuseGlimmerEngine) -> Result<bool, String> {
        let Some(tier) = self.ssd.as_mut() else { return Ok(false) };
        let src = MuseSsdSource { engine, identity: self.identity.clone() };
        tier.spill(&src)
    }

    pub fn restore_ssd(&mut self, engine: &mut MuseGlimmerEngine, prompt: &[u32]) -> Result<usize, String> {
        let Some(tier) = self.ssd.as_mut() else { return Ok(0) };
        let mut dst = MuseSsdSource { engine, identity: self.identity.clone() };
        tier.restore(&mut dst, prompt, false)
    }
}

/// Checkpoint helpers for serve/chat: prompt end, and the token before `to=self`.
pub fn checkpoint_boundaries(ids: &[u32], decode: impl Fn(&[u32]) -> String) -> (Option<usize>, Option<usize>) {
    (
        super::protocol::prompt_end_checkpoint(ids),
        super::protocol::reasoning_block_start(ids, decode),
    )
}
