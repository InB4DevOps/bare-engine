//! Batched-prefill parity on the real model (needs a GB10 GPU and Inkling-2-Mini weights).
//!
//! Run with: `cargo test --release -p bare-model --test prefill_parity -- --ignored --nocapture`
//! Model directory: `$BARE_MODEL_DIR`, else the first complete Hugging Face cache snapshot.
//!
//! - Exact prefill (`set_exact_prefill(true)`) must be bit-identical to 8-token chunks.
//! - BF16-activation tensor-core prefill must give the same next-token distributions: identical
//!   top-1, softmax-probability cosine > 0.999 and KL(exact || mma) < 5e-2 nats on the final
//!   prefill logits and on every row of a speculative verify pass run on top (which reads
//!   all KV / conv state prefill wrote).
//! - Native tensor-core prefill quantizes the expert activations. Check chunk invariance
//!   at that precision and top-1 / probability cosine against exact. The separate
//!   `native_moe_prefill_parity` test reports cross-precision next-token NLL.
//!
//!   Raw-logit cosine is reported but not gated: across 48 effective layers this model
//!   amplifies any rounding change into large shifts of low-probability tail logits. Even
//!   dense-only MMA (4e-6 relative GEMM error, MoE exact) gives raw-logit cosine ~0.92 on
//!   some rows while KL stays <= 3.5e-3 and every top-1 agrees.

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
    rows: Vec<Vec<f32>>, // [prefill logits, verify row 0..8]
}

fn assert_same_rows(reference: &Run, got: &Run, name: &str, mode: &str, chunk: usize) {
    let d = reference.rows.iter().zip(&got.rows).map(|(a, b)| max_abs_diff(a, b)).fold(0.0, f32::max);
    eprintln!("[{name}] {mode} chunk={chunk}: max_abs_diff={d:e}");
    assert_eq!(got.first_tok, reference.first_tok);
    assert_eq!(reference.rows.len(), got.rows.len());
    for (r, (a, b)) in reference.rows.iter().zip(&got.rows).enumerate() {
        assert!(a.iter().map(|x| x.to_bits()).eq(b.iter().map(|x| x.to_bits())),
            "[{name}] {mode} chunk={chunk}: row {r} not bit-identical");
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x as f64, y as f64);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa.sqrt() * bb.sqrt())
}

fn argmax(a: &[f32]) -> usize {
    a.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0
}

fn softmax(x: &[f32]) -> Vec<f64> {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let e: Vec<f64> = x.iter().map(|&v| ((v as f64) - m).exp()).collect();
    let z: f64 = e.iter().sum();
    e.into_iter().map(|v| v / z).collect()
}

fn cosine_f64(a: &[f64], b: &[f64]) -> f64 {
    let ab: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let aa: f64 = a.iter().map(|x| x * x).sum();
    let bb: f64 = b.iter().map(|x| x * x).sum();
    ab / (aa.sqrt() * bb.sqrt())
}

/// KL(p_ref || p) of softmax distributions over the first `vocab` logits.
fn kl(reference: &[f32], other: &[f32], vocab: usize) -> f64 {
    let lse = |x: &[f32]| {
        let m = x[..vocab].iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + x[..vocab].iter().map(|&v| ((v as f64) - m).exp()).sum::<f64>().ln()
    };
    let (lr, lo) = (lse(reference), lse(other));
    reference[..vocab]
        .iter()
        .zip(&other[..vocab])
        .map(|(&r, &o)| {
            let lp = r as f64 - lr;
            lp.exp() * (lp - (o as f64 - lo))
        })
        .sum()
}

#[test]
#[ignore = "needs GPU + Inkling-2-Mini weights"]
fn batched_prefill_parity() {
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
    let vocab = cfg.text_config.unpadded_vocab_size;
    let mut eng =
        InklingEngine::new(ctx, &st, &tw, cfg.clone(), &guard, Arc::new(NoopCommunicator), 4096).unwrap();

    let prose = "Sparse mixture-of-experts inference on unified memory is bound by weight \
                 traffic: every routed expert a batch touches must stream from LPDDR5x, so \
                 batching tokens amortizes those reads while sliding-window attention keeps \
                 local KV bounded and global layers grow with context. ";
    let code = "fn verify(draft: &[u32], target: &[u32]) -> usize {\n    draft.iter().zip(target)\
                .take_while(|(a, b)| a == b).count()\n}\n\nimpl RingKvCache {\n    pub fn push(&mut \
                self, pos: usize, k: &[u16]) {\n        let slot = pos % self.cap;\n        self.k[slot \
                * self.row..][..self.row].copy_from_slice(k);\n    }\n}\n";

    for (name, unit, len) in [("prose", prose, 1403usize), ("code", code, 1531usize)] {
        let mut text = String::new();
        while tok.encode(&text, false).unwrap().len() < len {
            text.push_str(unit);
        }
        // Crosses the 1024-token sliding window; not a multiple of 8, 64 or 256.
        let mut ids = tok.encode(&text, false).unwrap();
        ids.truncate(len);
        let verify_block: Vec<u32> = ids[..8].to_vec();

        let mut run = |chunk: usize, exact: bool, native_moe: bool| -> Run {
            eng.reset_caches().unwrap();
            eng.set_prefill_chunk(chunk);
            eng.set_exact_prefill(exact);
            eng.set_native_moe_prefill(native_moe);
            let first_tok = eng.prefill_chunked(&ids, &[], |_, _, _, _| Ok(())).unwrap();
            let mut rows = vec![eng.prefill_logits().to_vec()];
            eng.verify_block_argmax(&verify_block).unwrap();
            rows.extend((0..8).map(|r| eng.logits_row_slice(r).to_vec()));
            Run { first_tok, rows }
        };

        let reference = run(8, true, false);

        // Chunk 14 leaves a verify-sized tail (3 prose rows / 5 code rows).
        for chunk in [13usize, 14, 64, MAX_PREFILL_B] {
            assert_same_rows(&reference, &run(chunk, true, false), name, "exact", chunk);
        }

        for chunk in [64usize, MAX_PREFILL_B] {
            let got = run(chunk, false, false);
            let mut min_cos = 1.0f64;
            let mut min_pcos = 1.0f64;
            let mut max_kl = 0.0f64;
            let mut max_d = 0.0f32;
            for r in 0..9 {
                let (a, b) = (&reference.rows[r][..vocab], &got.rows[r][..vocab]);
                let c = cosine(a, b);
                let pc = cosine_f64(&softmax(a), &softmax(b));
                min_cos = min_cos.min(c);
                min_pcos = min_pcos.min(pc);
                max_kl = max_kl.max(kl(a, b, vocab));
                max_d = max_d.max(max_abs_diff(a, b));
                if std::env::var("BARE_PARITY_VERBOSE").is_ok() {
                    eprintln!("  row {r}: logit cos={c:.6} prob cos={pc:.6} kl={:.2e} maxd={:.3} top1 {} vs {}", kl(a, b, vocab), max_abs_diff(a, b), argmax(a), argmax(b));
                }
                assert_eq!(argmax(a), argmax(b), "[{name}] mma chunk={chunk}: top-1 differs on row {r}");
            }
            eprintln!(
                "[{name}] mma chunk={chunk}: min prob cosine={min_pcos:.6}, max KL={max_kl:.2e}, \
                 min logit cosine={min_cos:.4}, max_abs_diff={max_d:.3}, top-1 9/9"
            );
            assert_eq!(got.first_tok, reference.first_tok, "[{name}] mma chunk={chunk}: first token");
            assert!(min_pcos > 0.999, "[{name}] mma chunk={chunk}: probability cosine {min_pcos}");
            assert!(max_kl < 5e-2, "[{name}] mma chunk={chunk}: KL {max_kl}");
        }

        // Both layouts use native MoE on every prompt row (no verify-sized tail).
        let native = run(MAX_PREFILL_B, false, true);
        assert_same_rows(&native, &run(64, false, true), name, "native", 64);
        assert_eq!(native.first_tok, reference.first_tok);
        for (r, (a, b)) in reference.rows.iter().zip(&native.rows).enumerate() {
            let (a, b) = (&a[..vocab], &b[..vocab]);
            assert_eq!(argmax(a), argmax(b), "[{name}] native row {r}: top-1");
            let pc = cosine_f64(&softmax(a), &softmax(b));
            assert!(pc > 0.999, "[{name}] native row {r}: probability cosine {pc}");
        }
    }
}
