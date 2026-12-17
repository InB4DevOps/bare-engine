use super::*;

struct Checkpoint {
    pos: usize, // zero denotes an unused buffer
    state: DeviceBuffer,
    logits: Vec<f32>,
}

pub(super) struct PrefixCache {
    headroom: u64,
    slots: Vec<Checkpoint>,
    // Empty while a request is in flight, including after any early return.
    pub(super) tokens: Vec<u32>,
}

impl PrefixCache {
    pub(super) fn new(headroom: u64) -> Self {
        Self {
            headroom,
            slots: Vec::new(),
            tokens: Vec::new(),
        }
    }

    pub(super) fn clear(&mut self) {
        self.tokens.clear();
        for slot in &mut self.slots {
            slot.pos = 0;
        }
    }
}

// Unlike attention KV, a recurrent state cannot be shortened by moving a
// cursor. Only complete snapshots and the live committed cursor are usable.
fn matching_prefix(
    tokens: &[u32],
    prompt: &[u32],
    live: bool,
    checkpoints: impl Iterator<Item = usize>,
) -> usize {
    let common = tokens
        .iter()
        .zip(prompt)
        .take_while(|(a, b)| a == b)
        .count();
    if live && common == tokens.len() && common < prompt.len() {
        common
    } else {
        checkpoints.filter(|&pos| pos <= common).max().unwrap_or(0)
    }
}

fn slot_count(requested: Option<usize>, available: u64, bytes: u64) -> Result<usize, String> {
    let fits = (available / bytes) as usize;
    let count = requested.unwrap_or_else(|| fits.min(4));
    if count > fits {
        return Err(format!(
            "--prefix-slots {count} exceeds Qwen35 memory budget: {fits} fit at {bytes} bytes each"
        ));
    }
    Ok(count)
}

impl Qwen35Engine {
    /// Reserve after the upload peak has passed. None selects up to four
    /// checkpoints within the same guarded budget used for model loading.
    pub fn configure_prefix_cache(&mut self, requested: Option<usize>) -> Result<(), String> {
        let bytes: usize = self.prefix_regions(self.capacity).iter().map(|r| r.1).sum();
        let per_slot = bytes + size_of_val(self.logits.as_slice());
        let count = slot_count(requested, self.prefix.headroom, per_slot as u64)?;
        self.ctx.set_current().map_err(cuda)?;
        // Slot counts use the full headroom after required allocations. If
        // both cannot fit, release the optional layout and any captured
        // launches that reference it before allocating checkpoint buffers.
        let remaining = self.prefix.headroom - (count * per_slot) as u64;
        if self.decode_cache.as_ref().is_some_and(|c| c.arena.len_bytes() as u64 > remaining) {
            self.stream.synchronize().map_err(cuda)?;
            for graph in &mut self.decode_graphs {
                graph.take();
            }
            self.decode_cache = None;
        }
        self.prefix.clear();
        self.prefix.slots.clear();
        self.prefix.slots = (0..count)
            .map(|_| {
                Ok(Checkpoint {
                    pos: 0,
                    state: DeviceBuffer::alloc(bytes).map_err(cuda)?,
                    logits: vec![0.; self.logits.len()],
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(())
    }

    pub fn prefix_slots(&self) -> usize {
        self.prefix.slots.len()
    }

    // Target and MTP KV rows before the cursor stay in place. Resolve the
    // current buffer addresses each time: MTP swaps recurrent state buffers.
    fn prefix_regions(&self, pos: usize) -> Vec<(u64, usize)> {
        let mut regions = vec![
            (self.matrices.as_device_ptr(), self.matrices.len_bytes()),
            (self.histories.as_device_ptr(), self.histories.len_bytes()),
        ];
        if let Some(d) = &self.draft {
            regions.push((d.hidden.as_device_ptr(), draft::ROW as usize));
        }
        if let Some(f) = &self.flash {
            regions.extend(f.context_regions(pos));
        }
        regions
    }

    fn copy_prefix(&self, slot: &Checkpoint, pos: usize, restore: bool) -> Result<(), String> {
        let mut ptr = slot.state.as_device_ptr();
        for (live, bytes) in self.prefix_regions(pos) {
            let (dst, src) = if restore { (live, ptr) } else { (ptr, live) };
            copy_device_async(dst, src, bytes, &self.stream).map_err(cuda)?;
            ptr += bytes as u64;
        }
        Ok(())
    }

    pub(super) fn clear_verifiers(&mut self) {
        if let Some(s) = &mut self.solo {
            s.clear();
        }
        if let Some(f) = &mut self.flash {
            f.clear();
        }
        if let Some(d) = &mut self.draft {
            d.pending.clear();
            d.prepared = None;
            d.proposed.fill(0);
            d.accepted.fill(0);
        }
    }

    pub(super) fn live_prefix(&self) -> bool {
        self.valid
            && self.position > 0
            && self.position == self.prefix.tokens.len()
            && self
                .flash
                .as_ref()
                .is_none_or(|f| f.context_committed(self.position))
    }

    /// Select a committed boundary and return the number of prompt tokens
    /// already processed. Only finish_request publishes the new sequence.
    pub fn begin_request(&mut self, prompt: &[u32], greedy: bool) -> Result<usize, String> {
        let missing_draft = greedy
            && ((self.draft.is_some() && !self.draft_active)
                || (self.flash.is_some() && !self.flash_active));
        let live = self.live_prefix();
        let reuse = if self.valid && !missing_draft {
            matching_prefix(
                &self.prefix.tokens,
                prompt,
                live,
                self.prefix.slots.iter().map(|s| s.pos),
            )
        } else {
            0
        };
        if reuse == 0 {
            self.reset_caches()?;
        } else {
            self.prefix.tokens.clear();
            self.valid = false;
            self.ctx.set_current().map_err(cuda)?;
            if live && reuse == self.position && reuse < prompt.len() {
                self.finish_solo_block()?;
            } else {
                let slot = self.prefix.slots.iter().find(|s| s.pos == reuse).unwrap();
                self.copy_prefix(slot, reuse, true)?;
                self.logits.copy_from_slice(&slot.logits);
                self.position = reuse;
                for slot in &mut self.prefix.slots {
                    if slot.pos > reuse {
                        slot.pos = 0;
                    }
                }
            }
            self.clear_verifiers();
            if let Some(s) = &mut self.solo {
                s.history.extend_from_slice(&prompt[..reuse]);
            }
            self.valid = true;
        }
        self.prepare_generation(greedy);
        Ok(reuse)
    }

    /// Save a completed prefill chunk, replacing the oldest boundary first.
    pub fn checkpoint(&mut self) -> Result<(), String> {
        let Some((index, slot)) = self
            .prefix
            .slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.pos)
        else {
            return Ok(());
        };
        self.copy_prefix(slot, self.position, false)?;
        let slot = &mut self.prefix.slots[index];
        slot.logits.copy_from_slice(&self.logits);
        slot.pos = self.position;
        Ok(())
    }

    pub fn finish_request(&mut self, prompt: &[u32], output: &[u32]) -> Result<(), String> {
        if self.valid && self.prefix_slots() > 0 {
            // A rejected draft may require target replay to commit the accepted
            // rows. Complete it now, before counting those rows as reusable.
            // If the ring ran ahead of the cursor, only checkpoints are safe.
            if let Some(logits) = self
                .flash
                .as_ref()
                .filter(|f| f.context_committed(self.position))
                .and_then(|f| f.logits_at(self.position))
            {
                self.valid = false;
                self.logits.copy_from_slice(logits);
                self.ctx.set_current().map_err(cuda)?;
                self.finish_flash_block()?;
                self.stream.synchronize().map_err(cuda)?;
                self.valid = true;
            }
            // Generation emits the last token without feeding it back.
            let consumed = self.position - prompt.len();
            self.prefix.tokens.extend_from_slice(prompt);
            self.prefix.tokens.extend_from_slice(&output[..consumed]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_stops_at_a_committed_boundary() {
        let tokens = [1, 2, 3, 4, 5, 6];
        let best =
            |prompt: &[u32], live| matching_prefix(&tokens, prompt, live, [2, 4].into_iter());
        assert_eq!(best(&[1, 2, 3, 4, 5, 6, 7], true), 6);
        assert_eq!(best(&[1, 2, 3, 4, 5, 6, 7], false), 4);
        assert_eq!(best(&[1, 2, 3, 4], true), 4);
        assert_eq!(best(&[1, 2, 3, 9], true), 2);
        assert_eq!(best(&[1], true), 0);
        assert_eq!(best(&[9, 2, 3, 4, 5, 6, 7], true), 0);
    }

    #[test]
    #[ignore = "requires GB10 and pinned Qwen target"]
    fn prefix_slots_take_priority_over_decode_cache() {
        use bare_cuda::CudaDevice;
        use bare_runtime::mem_guard::MemoryGuardConfig;

        // Only 61 MiB would remain with the optional layout, less than one slot.
        let guard = MemoryGuard::new(MemoryGuardConfig {
            max_mem_bytes: Some(38 << 30),
            ..Default::default()
        });
        let model = std::env::var("BARE_QWEN35_MODEL").unwrap();
        let ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
        let mut engine = Qwen35Engine::load(Path::new(&model), ctx, &guard, 40960).unwrap();
        let run = |engine: &mut Qwen35Engine| {
            engine.reset_caches().unwrap();
            engine.prefill(&[17, 42]).unwrap();
            engine.decode_step(19).unwrap();
            engine.logits().to_vec()
        };
        let cached = run(&mut engine);
        assert!(engine.decode_cache.is_some());
        engine.configure_prefix_cache(None).unwrap();
        assert!(engine.decode_cache.is_none());
        assert_eq!(engine.prefix_slots(), 4);
        engine.configure_prefix_cache(Some(5)).unwrap();
        assert_eq!(engine.prefix_slots(), 5);
        assert!(run(&mut engine) == cached);
    }

    #[test]
    fn automatic_slots_respect_headroom_and_explicit_slots_must_fit() {
        assert_eq!(slot_count(None, 100, 25).unwrap(), 4);
        assert_eq!(slot_count(None, 99, 25).unwrap(), 3);
        assert_eq!(slot_count(None, 24, 25).unwrap(), 0);
        assert_eq!(slot_count(Some(0), 100, 25).unwrap(), 0);
        assert_eq!(slot_count(Some(2), 50, 25).unwrap(), 2);
        assert!(slot_count(Some(usize::MAX), 100, 25).is_err());
    }
}
