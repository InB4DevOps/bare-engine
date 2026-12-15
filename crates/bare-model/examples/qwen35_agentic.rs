//! Greedy coding turns. Run from the repository root with the pinned recipe checkpoints.
use bare_cuda::{CudaContext, CudaDevice};
use bare_model::{
    model_engine::generate_prefilled_stream, qwen35::Qwen35Engine, BareModelEngine, BareTokenizer,
    GenOutput,
};
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{env, path::PathBuf, time::Instant};

#[path = "qwen35_agentic/fixtures.rs"]
mod fixtures;

fn hash(ids: &[u32]) -> String {
    let mut h = Sha256::new();
    for id in ids {
        h.update(id.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

fn load(solo: bool) -> Result<Qwen35Engine, Box<dyn std::error::Error>> {
    let model = PathBuf::from(env::var("BARE_QWEN35_MODEL")?);
    let ctx = CudaContext::primary(&CudaDevice::get(0)?)?;
    let guard = MemoryGuard::new(MemoryGuardConfig {
        max_mem_bytes: Some(64 << 30),
        ..Default::default()
    });
    let mut e = if solo {
        Qwen35Engine::load_with_solospec(
            &model,
            ctx,
            &guard,
            262144,
            &PathBuf::from(env::var("BARE_QWEN35_SOLOSPEC")?),
        )?
    } else {
        Qwen35Engine::load_with_mtp_depth(&model, ctx, &guard, 262144, 0)?
    };
    e.configure_prefix_cache(Some(2))?;
    Ok(e)
}

fn turn(
    e: &mut Qwen35Engine,
    ids: &[u32],
    common: usize,
    saved: Option<&(u32, Vec<f32>)>,
    budget: usize,
) -> Result<(GenOutput, (u32, Vec<f32>)), String> {
    let started = Instant::now();
    let mut used = e.begin_request(ids, true)?;
    assert_eq!(e.solospec_counts(), (0, 0));
    assert_eq!(e.solospec_lookup_hits(), 0);
    let first = if let Some((id, logits)) = saved {
        assert_eq!(used, ids.len());
        assert_eq!(e.logits(), logits);
        *id
    } else {
        if used == 0 && common > 0 {
            e.prefill(&ids[..common])?;
            e.checkpoint()?;
            used = common;
        }
        assert_eq!(used, common);
        let prediction = e.prefill(&ids[used..])?;
        e.checkpoint()?;
        prediction
    };
    let logits = e.logits().to_vec();
    let out = generate_prefilled_stream(
        e,
        first,
        budget,
        &Default::default(),
        &mut |_| true,
        started,
    )?;
    e.finish_request(ids, &out.token_ids)?;
    Ok((out, (first, logits)))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let mode = args.next().ok_or("expected target|solospec")?;
    let n = args.next().ok_or("expected length|controls")?;
    let repeats: usize = args.next().ok_or("expected replays")?.parse()?;
    let model = PathBuf::from(env::var("BARE_QWEN35_MODEL")?);
    let tok = BareTokenizer::from_dir(&model)?;
    let cases = if n == "controls" {
        let rust = vec![
            8556, 2542, 625, 39507, 51532, 25, 43112, 72, 18, 17, 2387, 1411, 585, 18, 17, 313,
            198, 262, 11604, 18879, 363,
        ];
        let prose = vec![5836, 279, 10849, 11, 279, 2545, 13159, 4661, 279, 6522];
        let repeat = prose
            .into_iter()
            .chain(rust.iter().copied())
            .cycle()
            .take(32768)
            .collect();
        vec![("rust".to_string(), rust), ("repeat".to_string(), repeat)]
    } else {
        fixtures::cases(&model, n.parse()?)?
    };
    let common = cases
        .iter()
        .skip(1)
        .map(|(_, b)| cases[0].1.iter().zip(b).take_while(|(x, y)| x == y).count())
        .min()
        .unwrap_or(0)
        / 2048
        * 2048;
    let mut engine = load(match mode.as_str() {
        "solospec" => true,
        "target" => false,
        _ => return Err("expected target|solospec".into()),
    })?;
    for (case, ids) in cases {
        let budget = if case == "rust" { 64 } else { 256 };
        let mut saved = None;
        for run in 0..=repeats {
            let (out, first) = turn(&mut engine, &ids, common, saved.as_ref(), budget)?;
            saved = Some(first);
            let trees = engine.solospec_trees().unwrap_or(0);
            let hits = engine.solospec_lookup_hits();
            let stop = if engine.is_stop_token(*out.token_ids.last().unwrap()) {
                "eos"
            } else {
                assert_eq!(out.token_ids.len(), budget);
                "length"
            };
            if run == 0 {
                eprintln!(
                    "{case} {}: {}",
                    ids.len(),
                    tok.decode(&out.token_ids, false)?
                );
            }
            println!(
                "{}",
                json!({
                    "mode": mode, "case": case, "hash": hash(&ids), "length": ids.len(),
                    "run": run, "warmup": run == 0, "stop": stop, "ids": out.token_ids,
                    "decode_ms": out.decode_ms, "decode_tok_s": out.decode_tok_s,
                    "trees": trees, "accepted": engine.solospec_counts().1,
                    "hits": hits, "adapter_calls": trees - hits
                })
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "pinned tokenizer, source revision"]
    fn fixture_lengths_and_turns() {
        let model = PathBuf::from(env::var("BARE_QWEN35_MODEL").unwrap());
        let tok = BareTokenizer::from_dir(&model).unwrap();
        let mut manifest = Sha256::new();
        for n in [32768, 65536, 131072, 196608, 261856] {
            let cases = fixtures::cases(&model, n).unwrap();
            let again = fixtures::cases(&model, n).unwrap();
            assert_eq!(cases.len(), 4);
            for ((_, ids), (_, other)) in cases.iter().zip(again) {
                assert_eq!(ids.len(), n);
                assert_eq!(hash(ids), hash(&other));
                manifest.update(hash(ids));
                let text = tok.decode(ids, false).unwrap();
                assert_eq!(text.matches("<function=shell>").count(), 5);
                assert_eq!(text.matches("<tool_response>").count(), 5);
                assert_eq!(text.matches("</tool_response>").count(), 5);
                assert!(text.contains("error[E"));
            }
            assert!(cases.windows(2).all(|p| p[0].1 != p[1].1));
        }
        assert_eq!(
            format!("{:x}", manifest.finalize()),
            "2b7d56ef9c0e5ef9d194f3e06f328b7dea38488da6f17e2125624aec6a3f0fc8"
        );
    }

    #[test]
    #[ignore = "pinned GB10 SoloSpec"]
    fn cold_and_restored_turns() {
        let mut engine = load(true).unwrap();
        let mut ids: Vec<u32> = (0..2400).collect();
        let (cold, first) = turn(&mut engine, &ids, 2048, None, 45).unwrap();
        assert!(engine.solospec_lookup_hits() <= engine.solospec_trees().unwrap());
        let (replay, _) = turn(&mut engine, &ids, 2048, Some(&first), 45).unwrap();
        assert_eq!(cold.token_ids, replay.token_ids);
        ids[2300] = 99;
        let (edited, _) = turn(&mut engine, &ids, 2048, None, 20).unwrap();
        engine.reset_caches().unwrap();
        let reference =
            bare_model::generate_stream(&mut engine, &ids, 20, &Default::default(), &mut |_| true)
                .unwrap();
        assert_eq!(edited.token_ids, reference.token_ids);
    }
}
