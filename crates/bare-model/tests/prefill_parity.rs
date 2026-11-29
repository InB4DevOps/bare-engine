//! Batched-prefill parity on the real model (needs a GB10 GPU and Inkling-2-Mini weights).
//!
//! Run with: `cargo test --release -p bare-model --test prefill_parity -- --ignored --nocapture`
//! Model directory: `$BARE_MODEL_DIR`, else the first complete Hugging Face cache snapshot.

use std::path::PathBuf;
use std::sync::Arc;

use bare_cuda::{CudaContext, CudaDevice};
use bare_model::{
    BareTokenizer, InklingEngine, InklingModelConfig, InklingTextWeights, QuantConfig,
    SafetensorsArchive, ShardConfig, MAX_PREFILL_B,
};
use bare_runtime::comm::NoopCommunicator;
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};

fn model_dir() -> Option<PathBuf> {
    if let Ok(d) = std::env::var("BARE_MODEL_DIR") {
        return Some(PathBuf::from(d));
    }
    let home = std::env::var("HOME").ok()?;
    let snaps = PathBuf::from(home)
        .join(".cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots");
    std::fs::read_dir(snaps).ok()?.flatten().map(|e| e.path()).find(|p| {
        p.join("config.json").exists() && p.join("model-00001-of-00001.safetensors").exists()
    })
}

struct Run {
    first_tok: u32,
    prefill_logits: Vec<f32>,
    verify_logits: Vec<Vec<f32>>,
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
#[ignore = "needs GPU + Inkling-2-Mini weights"]
fn batched_prefill_matches_m8_prefill() {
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
    let mut eng =
        InklingEngine::new(ctx, &st, &tw, cfg.clone(), &guard, Arc::new(NoopCommunicator), 4096).unwrap();

    let para = "Sparse mixture-of-experts inference on unified memory is bound by weight \
                traffic: every routed expert a batch touches must stream from LPDDR5x, so \
                batching tokens amortizes those reads while sliding-window attention keeps \
                local KV bounded and global layers grow with context. ";
    let mut text = String::new();
    while tok.encode(&text, false).unwrap().len() < 1400 {
        text.push_str(para);
    }
    // ~1400 tokens: crosses the 1024-token sliding window, not a multiple of 8 or 64.
    let mut ids = tok.encode(&text, false).unwrap();
    ids.truncate(1403);
    let verify_block: Vec<u32> = ids[..8].to_vec();

    let mut run = |chunk: usize| -> Run {
        eng.reset_caches().unwrap();
        eng.set_prefill_chunk(chunk);
        let first_tok = eng.prefill_chunked(&ids, &[], |_, _, _, _| Ok(())).unwrap();
        let prefill_logits = eng.prefill_logits().to_vec();
        // A verify pass on top reads every KV / conv state the prefill wrote.
        eng.verify_block_argmax(&verify_block).unwrap();
        let verify_logits = (0..8).map(|r| eng.logits_row_slice(r).to_vec()).collect();
        Run { first_tok, prefill_logits, verify_logits }
    };

    let reference = run(8);
    for chunk in [13usize, 64, MAX_PREFILL_B] {
        let got = run(chunk);
        let d_prefill = max_abs_diff(&reference.prefill_logits, &got.prefill_logits);
        let d_verify = (0..8)
            .map(|r| max_abs_diff(&reference.verify_logits[r], &got.verify_logits[r]))
            .fold(0.0, f32::max);
        eprintln!("chunk={chunk}: prefill max_abs_diff={d_prefill:e}, verify max_abs_diff={d_verify:e}");
        assert_eq!(got.first_tok, reference.first_tok, "chunk={chunk}: first token differs");
        assert!(d_prefill < 1e-3 && d_verify < 1e-3, "chunk={chunk}: logits diverge");
        // Stronger than the 1e-3 bound: batched prefill is designed to be bit-identical.
        assert!(
            reference.prefill_logits.iter().zip(&got.prefill_logits).all(|(a, b)| a.to_bits() == b.to_bits()),
            "chunk={chunk}: prefill logits not bit-identical"
        );
        for r in 0..8 {
            assert!(
                reference.verify_logits[r].iter().zip(&got.verify_logits[r]).all(|(a, b)| a.to_bits() == b.to_bits()),
                "chunk={chunk}: verify row {r} not bit-identical"
            );
        }
    }
}
