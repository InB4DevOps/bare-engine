//! Benchmark one exact-length JSON array of token IDs with the release generation loop.
use bare_cuda::{CudaContext, CudaDevice};
use bare_model::{generate_stream, qwen35::Qwen35Engine, BareModelEngine, SamplingParams};
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};
use serde_json::json;
use std::{env, fs, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<_> = env::args().skip(1).collect();
    let mtp = args
        .get(3..)
        .and_then(|flags| flags.iter().position(|v| v == "--mtp"));
    if let Some(i) = mtp {
        args.remove(i + 3);
    }
    let mut mem = MemoryGuardConfig::default();
    match args.get(3..) {
        Some([]) => {}
        Some([flag, value]) if flag == "--max-mem-gb" => {
            mem.max_mem_bytes = Some(
                value
                    .parse::<u64>()?
                    .checked_mul(1 << 30)
                    .ok_or("GiB overflow")?,
            );
        }
        _ => {
            return Err(
                "usage: qwen35_bench_ids MODEL IDS.json EXPECTED_LENGTH [--max-mem-gb N] [--mtp]"
                    .into(),
            )
        }
    }
    let ids: Vec<u32> = serde_json::from_slice(&fs::read(&args[1])?)?;
    let expected: usize = args[2].parse()?;
    if ids.is_empty() || ids.len() != expected {
        return Err(format!("expected {expected} prompt tokens; read {}", ids.len()).into());
    }
    const BUDGET: usize = 256;
    let cap = expected.checked_add(BUDGET).ok_or("capacity overflow")?;
    let device = CudaDevice::get(0)?;
    let ctx = CudaContext::primary(&device)?;
    let load = if mtp.is_some() {
        Qwen35Engine::load_with_mtp
    } else {
        Qwen35Engine::load
    };
    let mut engine = load(Path::new(&args[0]), ctx, &MemoryGuard::new(mem), cap)?;
    let greedy = SamplingParams::default();
    generate_stream(
        &mut engine,
        &ids[..ids.len().min(16)],
        2,
        &greedy,
        &mut |_| true,
    )?;
    engine.reset_caches()?;
    assert_eq!(engine.pos(), 0);
    eprintln!("starting prefill: {} IDs, capacity {cap}", ids.len());
    let out = generate_stream(&mut engine, &ids, BUDGET, &greedy, &mut |_| true)?;
    let timed = out.token_ids.len() - 1;
    assert_eq!(engine.pos(), expected + timed);
    let eos = engine.is_stop_token(out.token_ids[timed]);
    let (proposed, accepted) = engine.mtp_counts();
    assert!(eos || out.token_ids.len() == BUDGET);
    println!(
        "{}",
        json!({
            "prompt": ids.len(), "cap": engine.max_seq_len(), "budget": BUDGET,
            "mtp":mtp.is_some(), "proposed":proposed,"accepted":accepted,
            "emitted": out.token_ids.len(), "timed": timed, "eos": eos,
            "prefill_ms": out.prefill_ms, "decode_ms": out.decode_ms,
            "decode_tok_s": out.decode_tok_s, "output_ids": out.token_ids
        })
    );
    Ok(())
}
