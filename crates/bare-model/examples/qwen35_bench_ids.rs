//! Benchmark one exact-length JSON array of token IDs with the release generation loop.
use bare_cuda::{CudaContext, CudaDevice};
use bare_model::{generate_stream, qwen35::Qwen35Engine, BareModelEngine, SamplingParams};
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};
use serde_json::json;
use std::{env, fs, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<_> = env::args().skip(1).collect();
    let full_warmup = if let Some(i) = args.iter().enumerate().skip(3)
        .find_map(|(i, s)| (s == "--full-warmup").then_some(i)) {
        args.remove(i);
        true
    } else {
        false
    };
    let mut depth = 0;
    if let Some(i) = args
        .iter()
        .enumerate()
        .skip(3)
        .find_map(|(i, s)| matches!(s.as_str(), "--mtp" | "-mtp").then_some(i))
    {
        let flag = args.remove(i);
        depth = if flag == "--mtp" && args.get(i).is_none_or(|s| s.starts_with("--")) {
            1
        } else {
            let value = args.get(i).ok_or("missing MTP depth")?;
            let depth = bare_model::qwen35::parse_mtp_depth(value)?;
            args.remove(i);
            depth
        };
    }
    let drafter = if let Some(i) = args
        .iter()
        .skip(3)
        .position(|s| s == "--drafter")
        .map(|i| i + 3)
    {
        if depth != 0 || i + 1 >= args.len() {
            return Err("expected --drafter DIR without MTP".into());
        }
        args.remove(i);
        Some(args.remove(i))
    } else {
        None
    };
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
                "usage: qwen35_bench_ids MODEL IDS.json EXPECTED_LENGTH [--max-mem-gb N] [--mtp | --drafter DIR] [--full-warmup]"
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
    let load_start = std::time::Instant::now();
    let guard = MemoryGuard::new(mem);
    let mut engine = match &drafter {
        Some(dir) => {
            Qwen35Engine::load_with_dflash2(Path::new(&args[0]), ctx, &guard, cap, Path::new(dir))?
        }
        None => Qwen35Engine::load_with_mtp_depth(Path::new(&args[0]), ctx, &guard, cap, depth)?,
    };
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.;
    let greedy = SamplingParams::default();
    generate_stream(
        &mut engine,
        if full_warmup { &ids } else { &ids[..ids.len().min(16)] },
        if full_warmup { BUDGET } else { 2 },
        &greedy,
        &mut |_| true,
    )?;
    engine.reset_caches()?;
    assert_eq!(engine.pos(), 0);
    eprintln!("starting prefill: {} IDs, capacity {cap}", ids.len());
    let mut ttft_ms = None;
    let start = std::time::Instant::now();
    let out = generate_stream(&mut engine, &ids, BUDGET, &greedy, &mut |tokens| {
        if ttft_ms.is_none() && !tokens.is_empty() {
            ttft_ms = Some(start.elapsed().as_secs_f64() * 1000.);
        }
        true
    })?;
    let timed = out.token_ids.len() - 1;
    assert_eq!(engine.pos(), expected + timed);
    let eos = engine.is_stop_token(out.token_ids[timed]);
    let (proposed, accepted) = if drafter.is_some() {
        engine.dflash2_counts()
    } else {
        engine.mtp_counts()
    };
    assert!(eos || out.token_ids.len() == BUDGET);
    println!(
        "{}",
        json!({
            "prompt": ids.len(), "cap": engine.max_seq_len(), "budget": BUDGET, "load_ms":load_ms,
            "dflash2":drafter.is_some(),"mtp":depth>0,"depth":depth,"verified_by_position":engine.mtp_counts_by_position(), "proposed":proposed,"accepted":accepted,
            "emitted": out.token_ids.len(), "timed": timed, "eos": eos,
            "ttft_ms": ttft_ms.ok_or("no first token")?, "full_warmup":full_warmup,
            "prefill_ms": out.prefill_ms, "decode_ms": out.decode_ms,
            "decode_tok_s": out.decode_tok_s, "output_ids": out.token_ids
        })
    );
    Ok(())
}
