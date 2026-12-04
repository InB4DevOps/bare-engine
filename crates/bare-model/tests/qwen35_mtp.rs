use bare_cuda::{CudaContext, CudaDevice};
use bare_model::{generate_stream, SamplingParams};
use bare_model::{qwen35::Qwen35Engine, BareModelEngine};
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};
use std::path::PathBuf;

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
}

#[test]
#[ignore = "requires GB10 and pinned Qwen checkpoint"]
fn native_draft_matches_reference() {
    let mut engine = engine(true);
    let capture: serde_json::Value = serde_json::from_slice(
        &std::fs::read(std::env::var("BARE_QWEN35_MTP_REFERENCE").unwrap()).unwrap(),
    )
    .unwrap();
    for case in capture.as_array().unwrap() {
        let ids: Vec<u32> = serde_json::from_value(case["prompt"].clone()).unwrap();
        engine.reset_caches().unwrap();
        engine.prefill(&ids).unwrap();
        for pair in case["steps"].as_array().unwrap() {
            let token = pair[0].as_u64().unwrap() as u32;
            let draft = engine.propose(token).unwrap();
            assert_eq!(u64::from(draft), pair[1].as_u64().unwrap());
            engine.decode_step(token).unwrap();
        }
    }
}
