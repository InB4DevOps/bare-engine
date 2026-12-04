use bare_cuda::{CudaContext, CudaDevice};
use bare_model::{generate_stream, SamplingParams};
use bare_model::{qwen35::Qwen35Engine, BareModelEngine};
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};
use std::path::PathBuf;

// Script a verified first/bonus pair so both rare stop IDs and a disconnect
// after the first callback are deterministic. Device-state rollback is
// exercised separately by verify_matches_serial_after_accept_and_reject.
struct PairStream {
    pos: usize,
    capacity: usize,
    first: u32,
    consumed: Vec<u32>,
}
impl BareModelEngine for PairStream {
    fn model_type(&self) -> &'static str {
        "qwen3_5"
    }
    fn pos(&self) -> usize {
        self.pos
    }
    fn max_seq_len(&self) -> usize {
        self.capacity
    }
    fn eos_token_id(&self) -> u32 {
        248044
    }
    fn is_stop_token(&self, id: u32) -> bool {
        bare_model::qwen35::is_generation_eos(id)
    }
    fn vocab_size(&self) -> usize {
        248077
    }
    fn reset_caches(&mut self) -> Result<(), String> {
        self.pos = 0;
        Ok(())
    }
    fn prefix_reuse_len(&self, _: &[u32]) -> usize {
        0
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<u32, String> {
        self.pos += ids.len();
        Ok(42)
    }
    fn decode_step(&mut self, id: u32) -> Result<u32, String> {
        self.pos += 1;
        self.consumed.push(id);
        Ok(if self.consumed.len() == 1 {
            self.first
        } else {
            99
        })
    }
    fn logits(&self) -> &[f32] {
        &[]
    }
}

#[test]
fn full_kv_cache_can_emit_the_prefill_prediction() {
    let mut e = PairStream { pos: 0, capacity: 4, first: 12, consumed: vec![] };
    let out = generate_stream(&mut e, &[1, 2, 3, 4], 2, &SamplingParams::default(), &mut |_| true).unwrap();
    assert_eq!(out.token_ids, [42]);
    assert_eq!(e.pos(), 4);
}

#[test]
fn emission_stops_before_pending_bonus() {
    for (capacity, first, cancel, expected) in [
        (3, 12, 99, vec![42, 12]),
        (8, 248044, 99, vec![42, 248044]),
        (8, 248046, 99, vec![42, 248046]),
        (8, 12, 2, vec![42, 12]),
    ] {
        let mut e = PairStream {
            pos: 0,
            capacity,
            first,
            consumed: vec![],
        };
        let mut seen = Vec::new();
        let result = generate_stream(&mut e, &[3, 4], 3, &SamplingParams::default(), &mut |ids| {
            seen.extend_from_slice(ids);
            seen.len() < cancel
        })
        .unwrap();
        assert_eq!(seen, expected);
        assert_eq!(seen, result.token_ids);
        assert_eq!(e.consumed, [42]);
        assert_eq!(e.pos(), 3);
    }
}

fn engine(mtp: bool) -> Qwen35Engine {
    let model = PathBuf::from(std::env::var("BARE_QWEN35_MODEL").unwrap());
    let dev = CudaDevice::get(0).unwrap();
    let load = if mtp {
        Qwen35Engine::load_with_mtp
    } else {
        Qwen35Engine::load
    };
    load(
        &model,
        CudaContext::primary(&dev).unwrap(),
        &MemoryGuard::new(MemoryGuardConfig::default()),
        96,
    )
    .unwrap()
}

#[test]
#[ignore = "requires GB10 and pinned Qwen checkpoint"]
fn verify_matches_serial_after_accept_and_reject() {
    let mut e = engine(true);
    let mut t = engine(false);
    let limit = t.max_seq_len();
    let full = generate_stream(&mut t, &vec![42; limit], 1, &SamplingParams::default(), &mut |_| true).unwrap();
    assert!(full.token_ids.is_empty());
    t.reset_caches().unwrap();
    let mut current = e.prefill(&[42, 314, 26]).unwrap();
    assert_eq!(current, t.prefill(&[42, 314, 26]).unwrap());
    for accept in [false, true, true, false] {
        let actual = t.decode_step(current).unwrap();
        let first = t.logits().to_vec();
        let draft = if accept { actual } else { (actual + 1) % 1000 };
        assert_eq!(e.verify_pair(current, draft).unwrap(), actual);
        assert_eq!(e.logits(), first);
        assert_eq!(e.pos(), t.pos());
        current = actual;
        if accept {
            current = e.decode_greedy_step(actual, 1).unwrap();
            assert_eq!(current, t.decode_step(actual).unwrap());
            assert_eq!(e.logits(), t.logits());
        }
    }

    for (budget, cancel, greedy) in [
        (0, 9, true),
        (1, 9, true),
        (2, 9, true),
        (8, 2, true),
        (4, 9, false),
        (5, 9, true),
    ] {
        let sampling = if greedy {
            SamplingParams::default()
        } else {
            SamplingParams {
                temperature: 0.8,
                top_p: 0.9,
                seed: Some(17),
                ..SamplingParams::default()
            }
        };
        let mut results = Vec::new();
        for engine in [&mut t, &mut e] {
            engine.reset_caches().unwrap();
            assert_eq!(engine.mtp_counts(), (0, 0));
            let mut observed = Vec::new();
            let result = generate_stream(engine, &[42], budget, &sampling, &mut |ids| {
                observed.extend_from_slice(ids);
                observed.len() < cancel
            })
            .unwrap();
            assert_eq!(observed, result.token_ids);
            assert_eq!(engine.pos(), 1 + observed.len().saturating_sub(1));
            if !greedy || budget < 3 {
                assert_eq!(engine.mtp_counts(), (0, 0));
            }
            results.push(observed);
        }
        assert_eq!(results[0], results[1]);
    }
    // Low-level callers may go straight from reset to prefill and propose.
    // A previous sampled request must not silently disable the loaded head.
    e.reset_caches().unwrap();
    e.prepare_generation(false);
    e.prefill(&[42]).unwrap();
    e.reset_caches().unwrap();
    e.prefill(&[42]).unwrap();
    assert_eq!(e.propose(198).unwrap(), 44);
}
