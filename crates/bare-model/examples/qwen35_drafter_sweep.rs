//! Warmed, exact-ID comparison for the pinned Qwen3.8-27B recipe.
use bare_cuda::{CudaContext, CudaDevice};
use bare_model::{generate_stream, qwen35::Qwen35Engine, BareModelEngine, SamplingParams};
use bare_runtime::mem_guard::MemoryGuard;
use serde_json::json;
use std::{env, path::PathBuf};

// Raw Rust and prose prompts from recipes/qwen3.8-27b-nvfp4.md.
const RUST: &[u32] = &[
    8556, 2542, 625, 39507, 51532, 25, 43112, 72, 18, 17, 2387, 1411, 585, 18, 17, 313, 198, 262,
    11604, 18879, 363,
];
const PROSE: &[u32] = &[5836, 279, 10849, 11, 279, 2545, 13159, 4661, 279, 6522];
const LENGTHS: [usize; 3] = [16384, 32768, 131072];
const BUDGET: usize = 256;
// Keep a full tree free even on the last step of the longest request.
const CAPACITY: usize = LENGTHS[2] + BUDGET + 32;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mode = env::args()
        .nth(1)
        .ok_or("expected target|dflash2|solospec")?;
    let model = PathBuf::from(env::var("BARE_QWEN35_MODEL")?);
    let ctx = CudaContext::primary(&CudaDevice::get(0)?)?;
    let guard = MemoryGuard::new(Default::default());
    let mut engine = match mode.as_str() {
        "target" => Qwen35Engine::load_with_mtp_depth(&model, ctx, &guard, CAPACITY, 0)?,
        "dflash2" => Qwen35Engine::load_with_dflash2(
            &model,
            ctx,
            &guard,
            CAPACITY,
            &PathBuf::from(env::var("BARE_QWEN35_DFLASH2")?),
        )?,
        "solospec" => Qwen35Engine::load_with_solospec(
            &model,
            ctx,
            &guard,
            CAPACITY,
            &PathBuf::from(env::var("BARE_QWEN35_SOLOSPEC")?),
        )?,
        _ => return Err("expected target|dflash2|solospec".into()),
    };
    let greedy = SamplingParams::default();
    generate_stream(&mut engine, RUST, 40, &greedy, &mut |_| true)?;
    let mut run = |ids: &[u32], budget| -> Result<(), String> {
        engine.reset_caches()?;
        assert_eq!(engine.pos(), 0);
        let out = generate_stream(&mut engine, ids, budget, &greedy, &mut |_| true)?;
        assert_eq!(engine.pos(), ids.len() + out.token_ids.len() - 1);
        assert!(
            out.token_ids.len() == budget || engine.is_stop_token(*out.token_ids.last().unwrap())
        );
        let (proposed, accepted) = if mode == "solospec" {
            engine.solospec_counts()
        } else {
            engine.dflash2_counts()
        };
        println!(
            "{}",
            json!({
                "mode": mode, "prompt": ids.len(), "budget": budget, "cap": CAPACITY,
                "prefill_ms": out.prefill_ms, "decode_ms": out.decode_ms,
                "decode_tok_s": out.decode_tok_s, "proposed": proposed,
                "accepted": accepted, "output_ids": out.token_ids
            })
        );
        Ok(())
    };
    run(RUST, 64)?;
    run(PROSE, 64)?;
    for n in LENGTHS {
        let ids: Vec<_> = PROSE.iter().chain(RUST).copied().cycle().take(n).collect();
        run(&ids, BUDGET)?;
    }
    Ok(())
}
