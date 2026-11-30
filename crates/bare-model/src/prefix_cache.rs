//! Multi-slot LRU prefix KV cache.
//!
//! The live engine state is one conversation; `slots - 1` stored snapshots hold others.
//! A request runs on whichever conversation its prompt strictly extends (longest match,
//! newest on ties). Switching exchanges buffer contents between the live state and a
//! snapshot, so captured CUDA graphs keep pointing at valid live buffers and no temporary
//! copy is needed: the previous live conversation simply becomes the stored one.

use bare_runtime::mem_guard::MemoryGuard;

use crate::dflash2::{SpecDrafter, SpecSnapshot};
use crate::engine::{EngineSnapshot, InklingEngine};
use crate::qwen3_moe::{Qwen3MoeEngine, QwenSnapshot};

/// The state operations the LRU policy needs; implemented for the real engines and by a
/// host-only fake in the tests.
pub trait PrefixStore {
    /// Prompt tokens the live conversation can skip.
    fn live_reuse(&self, prompt: &[u32], has_visual: bool) -> usize;
    /// Whether the live conversation holds anything worth keeping.
    fn live_nonempty(&self) -> bool;
    /// Prompt tokens stored slot `i` can skip.
    fn slot_reuse(&self, i: usize, prompt: &[u32], has_visual: bool) -> usize;
    /// Exchanges the live conversation with stored slot `i`.
    fn swap(&mut self, i: usize) -> Result<(), String>;
    /// Clears the live conversation.
    fn reset_live(&mut self) -> Result<(), String>;
}

/// Outcome of `PrefixLru::prepare`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixPick {
    /// Prompt tokens already resident in the live state after preparation.
    pub reuse: usize,
    /// Stored slot swapped in, if any.
    pub restored_slot: Option<usize>,
    /// Stored slot whose old content was evicted to make room, if any.
    pub evicted_slot: Option<usize>,
}

/// LRU bookkeeping over `n_slots` stored snapshots plus the live conversation.
#[derive(Debug, Clone)]
pub struct PrefixLru {
    enabled: bool,
    clock: u64,
    live_used: u64,
    slot_used: Vec<u64>,
}

impl PrefixLru {
    /// `total` retained conversations including the live one; 0 disables reuse entirely.
    pub fn new(total: usize) -> Self {
        Self {
            enabled: total > 0,
            clock: 0,
            live_used: 0,
            slot_used: vec![0; total.saturating_sub(1)],
        }
    }

    pub fn stored_slots(&self) -> usize {
        self.slot_used.len()
    }

    /// Makes the live state the best conversation for `prompt` and returns what it reuses.
    pub fn prepare(
        &mut self,
        store: &mut dyn PrefixStore,
        prompt: &[u32],
        has_visual: bool,
    ) -> Result<PrefixPick, String> {
        if !self.enabled {
            store.reset_live()?;
            return Ok(PrefixPick { reuse: 0, restored_slot: None, evicted_slot: None });
        }
        self.clock += 1;
        let live = store.live_reuse(prompt, has_visual);
        let mut best: Option<(usize, usize)> = None;
        for i in 0..self.slot_used.len() {
            let r = store.slot_reuse(i, prompt, has_visual);
            let better = match best {
                None => r > 0,
                Some((bi, br)) => r > br || (r == br && self.slot_used[i] > self.slot_used[bi]),
            };
            if better {
                best = Some((i, r));
            }
        }
        if let Some((i, r)) = best {
            if r > live {
                store.swap(i)?;
                self.slot_used[i] = self.live_used;
                self.live_used = self.clock;
                return Ok(PrefixPick { reuse: r, restored_slot: Some(i), evicted_slot: None });
            }
        }
        if live > 0 {
            self.live_used = self.clock;
            return Ok(PrefixPick { reuse: live, restored_slot: None, evicted_slot: None });
        }
        // No match anywhere: keep the live conversation by moving it into the least
        // recently used slot (whose old content is then discarded by the reset).
        let mut evicted = None;
        if store.live_nonempty() && !self.slot_used.is_empty() {
            let lru = (0..self.slot_used.len()).min_by_key(|&i| self.slot_used[i]).unwrap();
            store.swap(lru)?;
            self.slot_used[lru] = self.live_used;
            evicted = Some(lru);
        }
        store.reset_live()?;
        self.live_used = self.clock;
        Ok(PrefixPick { reuse: 0, restored_slot: None, evicted_slot: evicted })
    }
}

struct Slot {
    eng: EngineSnapshot,
    ds: Option<SpecSnapshot>,
}

/// GPU-backed prefix cache for an `InklingEngine` (+ optional drafter context KV).
pub struct PrefixCache {
    lru: PrefixLru,
    slots: Vec<Slot>,
}

impl PrefixCache {
    /// Bytes each stored slot needs.
    pub fn slot_bytes(engine: &InklingEngine, dspark: Option<&SpecDrafter>) -> usize {
        engine.snapshot_bytes() + dspark.map_or(0, |d| d.ctx_snapshot_bytes(engine))
    }

    /// `total` retained conversations including the live one (0 = off, 1 = live only).
    pub fn new(
        total: usize,
        engine: &InklingEngine,
        dspark: Option<&SpecDrafter>,
        guard: &MemoryGuard,
    ) -> Result<Self, String> {
        let lru = PrefixLru::new(total);
        let mut slots = Vec::with_capacity(lru.stored_slots());
        for _ in 0..lru.stored_slots() {
            let eng = engine.alloc_snapshot(guard)?;
            let ds = match dspark {
                Some(d) => Some(d.alloc_ctx_snapshot(engine, guard)?),
                None => None,
            };
            slots.push(Slot { eng, ds });
        }
        Ok(Self { lru, slots })
    }

    pub fn stored_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn prepare(
        &mut self,
        engine: &mut InklingEngine,
        dspark: Option<&mut SpecDrafter>,
        prompt: &[u32],
        has_visual: bool,
    ) -> Result<PrefixPick, String> {
        let mut store = GpuStore { engine, dspark, slots: &mut self.slots };
        self.lru.prepare(&mut store, prompt, has_visual)
    }
}

struct GpuStore<'a> {
    engine: &'a mut InklingEngine,
    dspark: Option<&'a mut SpecDrafter>,
    slots: &'a mut Vec<Slot>,
}

impl PrefixStore for GpuStore<'_> {
    fn live_reuse(&self, prompt: &[u32], has_visual: bool) -> usize {
        self.engine.prefix_reuse_len(prompt, has_visual)
    }

    fn live_nonempty(&self) -> bool {
        self.engine.pos > 0
    }

    fn slot_reuse(&self, i: usize, prompt: &[u32], has_visual: bool) -> usize {
        self.slots[i].eng.prefix_reuse_len(prompt, has_visual)
    }

    fn swap(&mut self, i: usize) -> Result<(), String> {
        let slot = &mut self.slots[i];
        let rows = self.engine.pos.max(slot.eng.pos());
        if let (Some(d), Some(ds)) = (self.dspark.as_deref(), slot.ds.as_mut()) {
            d.swap_ctx(self.engine, ds, rows)?;
        }
        self.engine.swap_state(&mut slot.eng)
    }

    fn reset_live(&mut self) -> Result<(), String> {
        self.engine.reset_caches()
    }
}

/// GPU-backed prefix cache for a Qwen3-MoE engine. The live engine is slot zero.
pub struct QwenPrefixCache {
    lru: PrefixLru,
    slots: Vec<QwenSnapshot>,
}

impl QwenPrefixCache {
    pub fn slot_bytes(engine: &Qwen3MoeEngine) -> usize {
        engine.snapshot_bytes()
    }

    /// `total` retained conversations including the live one (0 = off, 1 = live only).
    pub fn new(
        total: usize,
        engine: &Qwen3MoeEngine,
        guard: &MemoryGuard,
    ) -> Result<Self, String> {
        let stored = total.saturating_sub(1);
        if stored > 0 {
            let slot_bytes = Self::slot_bytes(engine);
            if slot_bytes == 0 {
                return Err("Qwen stored prefixes require a nonempty KV cache".into());
            }
            let bytes = slot_bytes.checked_mul(stored).ok_or("Qwen prefix cache size overflow")?;
            guard.check_headroom(bytes as u64).map_err(|e| e.to_string())?;
        }
        let slots = (0..stored).map(|_| engine.alloc_snapshot(guard))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { lru: PrefixLru::new(total), slots })
    }

    pub fn stored_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn prepare(
        &mut self,
        engine: &mut Qwen3MoeEngine,
        prompt: &[u32],
    ) -> Result<PrefixPick, String> {
        let mut store = QwenStore { engine, slots: &mut self.slots };
        self.lru.prepare(&mut store, prompt, false)
    }
}

struct QwenStore<'a> {
    engine: &'a mut Qwen3MoeEngine,
    slots: &'a mut [QwenSnapshot],
}

impl PrefixStore for QwenStore<'_> {
    fn live_reuse(&self, prompt: &[u32], _: bool) -> usize {
        self.engine.prefix_reuse_len(prompt)
    }

    fn live_nonempty(&self) -> bool {
        self.engine.pos > 0
    }

    fn slot_reuse(&self, i: usize, prompt: &[u32], _: bool) -> usize {
        self.slots[i].prefix_reuse_len(prompt)
    }

    fn swap(&mut self, i: usize) -> Result<(), String> {
        self.engine.swap_state(&mut self.slots[i])
    }

    fn reset_live(&mut self) -> Result<(), String> {
        self.engine.reset_caches()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Host-only conversations: token histories, with the same strict-extension rule.
    #[derive(Default)]
    struct FakeStore {
        live: Vec<u32>,
        slots: Vec<Vec<u32>>,
        swaps: usize,
    }

    fn reuse(resident: &[u32], prompt: &[u32]) -> usize {
        crate::engine::compute_prefix_reuse_len(resident, false, resident.len(), prompt, false)
    }

    impl PrefixStore for FakeStore {
        fn live_reuse(&self, prompt: &[u32], _: bool) -> usize {
            reuse(&self.live, prompt)
        }
        fn live_nonempty(&self) -> bool {
            !self.live.is_empty()
        }
        fn slot_reuse(&self, i: usize, prompt: &[u32], _: bool) -> usize {
            reuse(&self.slots[i], prompt)
        }
        fn swap(&mut self, i: usize) -> Result<(), String> {
            std::mem::swap(&mut self.live, &mut self.slots[i]);
            self.swaps += 1;
            Ok(())
        }
        fn reset_live(&mut self) -> Result<(), String> {
            self.live.clear();
            Ok(())
        }
    }

    /// Runs a request: prepare, then "prefill + decode" by making the live history the
    /// full prompt plus a generated reply.
    fn request(lru: &mut PrefixLru, store: &mut FakeStore, prompt: &[u32], reply: &[u32]) -> PrefixPick {
        let pick = lru.prepare(store, prompt, false).unwrap();
        store.live.truncate(pick.reuse);
        store.live.extend_from_slice(&prompt[pick.reuse..]);
        store.live.extend_from_slice(reply);
        pick
    }

    #[test]
    fn interleaved_conversations_hit_their_slots() {
        let mut lru = PrefixLru::new(2);
        let mut st = FakeStore { slots: vec![Vec::new()], ..Default::default() };
        let a1: Vec<u32> = vec![1, 2, 3];
        let b1: Vec<u32> = vec![9, 8];
        assert_eq!(request(&mut lru, &mut st, &a1, &[4]).reuse, 0);
        // B misses; A moves to the stored slot.
        let p = request(&mut lru, &mut st, &b1, &[7]);
        assert_eq!((p.reuse, p.evicted_slot), (0, Some(0)));
        assert_eq!(st.slots[0], vec![1, 2, 3, 4]);
        // A turn 2 extends A's history: restored from the slot, B becomes stored.
        let a2: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
        let p = request(&mut lru, &mut st, &a2, &[0]);
        assert_eq!((p.reuse, p.restored_slot), (4, Some(0)));
        assert_eq!(st.slots[0], vec![9, 8, 7]);
        // B turn 2 hits too.
        let b2: Vec<u32> = vec![9, 8, 7, 6];
        assert_eq!(request(&mut lru, &mut st, &b2, &[1]).reuse, 3);
    }

    #[test]
    fn restored_conversation_keeps_its_own_position_and_requires_an_extension() {
        let mut lru = PrefixLru::new(2);
        let mut st = FakeStore { slots: vec![Vec::new()], ..Default::default() };
        request(&mut lru, &mut st, &[101, 102], &[103, 104, 105]);
        request(&mut lru, &mut st, &[201], &[202]);
        // Qwen still needs at least one prompt token to produce fresh logits.
        assert_eq!(st.slot_reuse(0, &[101, 102, 103, 104, 105], false), 0);
        assert_eq!(st.slot_reuse(0, &[101, 102, 999, 104, 105, 106], false), 0);

        let pick = lru.prepare(&mut st, &[101, 102, 103, 104, 105, 106], false).unwrap();
        assert_eq!((pick.reuse, pick.restored_slot), (5, Some(0)));
        assert_eq!(st.live, [101, 102, 103, 104, 105]);
        assert_eq!(st.slots[0], [201, 202]);

        let pick = lru.prepare(&mut st, &[201, 202, 203], false).unwrap();
        assert_eq!((pick.reuse, pick.restored_slot), (2, Some(0)));
        assert_eq!(st.live, [201, 202]);
        assert_eq!(st.slots[0], [101, 102, 103, 104, 105]);
    }

    #[test]
    fn evicts_least_recently_used() {
        let mut lru = PrefixLru::new(3);
        let mut st = FakeStore { slots: vec![Vec::new(), Vec::new()], ..Default::default() };
        request(&mut lru, &mut st, &[1, 1], &[1]); // A live
        request(&mut lru, &mut st, &[2, 2], &[2]); // B live, A stored
        request(&mut lru, &mut st, &[3, 3], &[3]); // C live, A + B stored
        // Touch A so B becomes the LRU stored conversation.
        assert_eq!(request(&mut lru, &mut st, &[1, 1, 1, 5], &[5]).reuse, 3);
        // D misses: the live conversation (A) goes to the LRU slot, evicting B.
        request(&mut lru, &mut st, &[4, 4], &[4]);
        assert_eq!(request(&mut lru, &mut st, &[2, 2, 2, 9], &[]).reuse, 0, "B was evicted");
        assert!(st.slots.iter().any(|s| s.starts_with(&[1, 1, 1, 5])) || st.live.starts_with(&[1, 1, 1, 5]));
    }

    #[test]
    fn single_slot_matches_legacy_behavior_and_zero_disables() {
        let mut lru = PrefixLru::new(1);
        let mut st = FakeStore::default();
        request(&mut lru, &mut st, &[1, 2], &[3]);
        assert_eq!(request(&mut lru, &mut st, &[1, 2, 3, 4], &[]).reuse, 3);
        assert_eq!(request(&mut lru, &mut st, &[7, 7], &[]).reuse, 0);
        assert_eq!(st.swaps, 0);

        let mut off = PrefixLru::new(0);
        let mut st = FakeStore::default();
        request(&mut off, &mut st, &[1, 2], &[3]);
        assert_eq!(request(&mut off, &mut st, &[1, 2, 3, 4], &[]).reuse, 0);
    }
}
