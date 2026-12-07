//! Text target of the RadixArk Qwen4-35B-A3B-NVFP4 checkpoint.
use std::path::Path;

use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig, GIB};
use serde_json::{json, Value};

mod weights;
mod tokenizer;
mod memory;
mod attention;
mod engine;
mod gdn_libm;
mod layers;
mod ops;
pub mod dflash2;
pub use engine::{Qwen4Engine, Qwen4VerifiedBlock};
pub use memory::Qwen4MemoryPlan;
pub use tokenizer::Qwen4Tokenizer;
pub use weights::Qwen4Weights;

pub(super) fn read_json(dir: &Path, file: &str) -> Result<Value, String> {
    let path = dir.join(file);
    let data = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&data).map_err(|e| format!("{}: {e}", path.display()))
}

/// This first backend supports exactly the RadixArk 35B text layout. Reject
/// other configurations before binding weights to dimension-specific kernels.
pub struct Qwen4Config {
    pub max_position_embeddings: usize,
}

impl Qwen4Config {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let cfg = read_json(dir, "config.json")?;
        let text = &cfg["text_config"];
        if cfg["model_type"] != "qwen4_moe" || text["model_type"] != "qwen4_moe_text" {
            return Err("expected qwen4_moe with nested qwen4_moe_text config".into());
        }
        let expected = json!({
            "hidden_size":2048, "num_hidden_layers":40, "hc_count":4, "hc_lowrank":256,
            "num_attention_heads":16, "num_key_value_heads":2, "head_dim":256,
            "num_experts":256, "num_experts_per_tok":8, "moe_intermediate_size":512,
            "shared_expert_intermediate_size":512, "vocab_size":248320,
            "linear_key_head_dim":128, "linear_value_head_dim":128, "linear_num_key_heads":16,
            "linear_num_value_heads":32, "linear_conv_kernel_dim":4, "hidden_act":"silu",
            "output_gate_type":"sigmoid", "indexer_budget":2048, "indexer_compress_ratio":4,
            "indexer_n_heads":4, "indexer_head_dim":128, "indexer_kv_heads":1,
            "ngram_size":3, "heads_per_ngram":8, "ple_embed_dim":2048, "ple_layer_ids":[2],
            "ple_conv_kernel_size":4, "split_ngram_parts":128, "partial_rotary_factor":0.25,
            "rms_norm_eps":1e-6, "eos_token_id":248044, "mamba_ssm_dtype":"float32"
        });
        for (k, v) in expected.as_object().unwrap() {
            if &text[k] != v {
                return Err(format!("unsupported Qwen4 text_config.{k}: {}", text[k]));
            }
        }
        if text.get("norm_topk_prob").is_some_and(|v| v.as_bool() != Some(true)) {
            return Err("unsupported Qwen4 router without top-k normalization".into());
        }
        if text["rope_parameters"]["rope_theta"].as_f64() != Some(10_000_000.0) {
            return Err("unsupported Qwen4 rope_theta".into());
        }
        let layers = text["layer_types"].as_array().ok_or("missing Qwen4 layer_types")?;
        if layers.len() != 40 || layers.iter().enumerate().any(|(i,l)| {
            l != if i % 4 == 3 { "full_attention" } else { "linear_attention" }
        }) {
            return Err("unsupported Qwen4 attention schedule".into());
        }
        let max_position_embeddings = text["max_position_embeddings"].as_u64()
            .filter(|&n| n > 0 && n <= 1_048_576).ok_or("invalid max_position_embeddings")? as usize;
        Ok(Self { max_position_embeddings })
    }
}

pub fn inspect(dir: &Path, cfg: MemoryGuardConfig) -> Result<(), String> {
    let config = Qwen4Config::from_dir(dir)?;
    let weights = Qwen4Weights::open(dir, &config)?;
    let budget = MemoryGuard::new(cfg).compute_budget(weights.bytes).map_err(|e| e.to_string())?;
    let plan = Qwen4MemoryPlan::new(config.max_position_embeddings, budget.kv_arena_bytes, None)?;
    println!("qwen4_moe: 30 Gated DeltaNet + 10 QSA layers; 256 experts, top 8");
    println!("Text weights: {} bytes; {:.2} GiB available for state and scratch",
             weights.bytes, budget.kv_arena_bytes as f64 / GIB as f64);
    println!("Planned context: {} tokens; runtime allowance: {} bytes", plan.context, plan.runtime_bytes());
    Ok(())
}
