//! Qwen4-35B-A3B (MoE) target and DFlash2 drafter configuration, plus a lightweight
//! checkpoint validator.
//!
//! Validation uses safetensors headers plus the PLE head offsets and vocabulary
//! sizes (256 bytes per PLE layer) to check lookup bounds without loading weights.
//!
//! The checkpoint is a text-only Qwen4 MoE stack (40 layers: 30 Gated DeltaNet
//! `linear_attention` layers and 10 QSA `full_attention` layers at 3, 7, ..., 39) with
//! 4-stream hyper-connections, a 256-expert NVFP4 MoE, and a PLE (parallel lookup
//! embedding) block at layer 1 (1-indexed layer 2). The multimodal `model.visual.*` and the
//! speculative `mtp.*` tensors are counted, reported, and skipped.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::qwen3_moe::ShardedSafetensors;
use crate::safetensors::{DType, SafetensorsArchive, TensorMeta, TensorView};

/// Prefix shared by every text tensor in the checkpoint.
pub const TEXT_PREFIX: &str = "model.language_model.";
/// Multimodal tower prefix (skipped).
pub const VISION_PREFIX: &str = "model.visual";
/// Multi-token-prediction prefix (skipped).
pub const MTP_PREFIX: &str = "mtp.";
/// Number of rows in each PLE n-gram embedding shard.
pub const PLE_NGRAM_SHARD_ROWS: usize = 1_250_028;
/// Expected routed-expert tensor count (40 layers x 256 experts x 12 tensors).
pub const EXPECTED_EXPERT_TENSORS: u64 = 122_880;
/// Expected multimodal tensor count.
pub const EXPECTED_VISION_TENSORS: u64 = 333;
/// Expected MTP tensor count.
pub const EXPECTED_MTP_TENSORS: u64 = 31;
/// Exact payload bytes of the bundled target checkpoint (sum of tensor lengths).
pub const QWEN4_TARGET_PAYLOAD_BYTES: u64 = 46_861_194_748;
/// Exact payload bytes of the bundled DFlash2 drafter.
pub const QWEN4_DRAFTER_PAYLOAD_BYTES: u64 = 790_317_568;
/// Message returned when a vision/video request reaches the text-only Qwen4 path.
pub const MULTIMODAL_REJECT_MESSAGE: &str =
    "Qwen4 vision/video inputs are not supported in BARE text-only mode";

#[cfg(test)]
const EXPECTED_TARGET_FULL_ATTENTION: [usize; 10] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39];
#[cfg(test)]
const EXPECTED_DRAFTER_TARGET_LAYERS: [usize; 5] = [19, 23, 27, 31, 35];

// ---------------------------------------------------------------------------------------
// config.json / generation_config.json / hf_quant_config.json
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4LayerKind {
    LinearAttention,
    FullAttention,
}

impl Qwen4LayerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Qwen4LayerKind::LinearAttention => "linear_attention",
            Qwen4LayerKind::FullAttention => "full_attention",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub model_type: String,
    pub text_model_type: String,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub layer_kinds: Vec<Qwen4LayerKind>,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub indexer_n_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_budget: usize,
    pub rope_theta: f64,
    pub partial_rotary_factor: f32,
    pub rms_norm_eps: f32,
    pub shared_expert_intermediate_size: usize,
    pub ple_layer_ids: Vec<usize>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub ple_conv_kernel_size: usize,
    pub ple_embed_dim: usize,
    pub split_ngram_parts: usize,
    pub ple_eos_token_id: u32,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub eos_token_ids: Vec<u32>,
    pub quant_algo: String,
    pub nvfp4_expert_layers: usize,
    pub nvfp4_dense_layers: usize,
    /// ModelOpt E4M3 attention and shared-expert weights with one scale per output row.
    pub native_fp8_projections: usize,
    pub fp8_ple_layers: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct RawConfig {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    text_config: RawTextConfig,
    #[serde(default)]
    quantization_config: Option<RawQuant>,
}

#[derive(Debug, Default, Deserialize)]
struct RawRopeParameters {
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct RawTextConfig {
    #[serde(default)]
    model_type: Option<String>,
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    layer_types: Vec<String>,
    hc_count: usize,
    hc_lowrank: usize,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    #[serde(default = "default_linear_key_heads")]
    linear_num_key_heads: usize,
    #[serde(default = "default_linear_value_heads")]
    linear_num_value_heads: usize,
    #[serde(default = "default_128")]
    linear_key_head_dim: usize,
    #[serde(default = "default_128")]
    linear_value_head_dim: usize,
    #[serde(default = "default_4")]
    linear_conv_kernel_dim: usize,
    #[serde(default = "default_4")]
    indexer_n_heads: usize,
    #[serde(default = "default_128")]
    indexer_head_dim: usize,
    #[serde(default = "default_4")]
    indexer_compress_ratio: usize,
    #[serde(default = "default_indexer_budget")]
    indexer_budget: usize,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
    #[serde(default)]
    rope_parameters: Option<RawRopeParameters>,
    #[serde(default = "default_rms_norm_eps")]
    rms_norm_eps: f32,
    #[serde(default)]
    shared_expert_intermediate_size: usize,
    #[serde(default)]
    ple_layer_ids: Vec<usize>,
    #[serde(default = "default_ngram_size")]
    ngram_size: usize,
    #[serde(default = "default_heads_per_ngram")]
    heads_per_ngram: usize,
    #[serde(default)]
    ngram_vocab_size_base: usize,
    #[serde(default = "default_4")]
    ple_conv_kernel_size: usize,
    #[serde(default)]
    ple_embed_dim: usize,
    #[serde(default)]
    split_ngram_parts: usize,
    #[serde(default)]
    max_position_embeddings: usize,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    #[serde(default)]
    eos_token_id: Option<EosValue>,
}

fn default_ngram_size() -> usize {
    3
}
fn default_heads_per_ngram() -> usize {
    8
}
fn default_linear_key_heads() -> usize {
    16
}
fn default_linear_value_heads() -> usize {
    32
}
fn default_128() -> usize {
    128
}
fn default_4() -> usize {
    4
}
fn default_indexer_budget() -> usize {
    2048
}
fn default_rms_norm_eps() -> f32 {
    1e-6
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EosValue {
    One(u32),
    Many(Vec<u32>),
}

#[derive(Debug, Deserialize)]
struct RawGenerationConfig {
    #[serde(default)]
    eos_token_id: Option<EosValue>,
}

#[derive(Debug, Deserialize)]
struct RawQuantFile {
    quantization: RawQuant,
}

#[derive(Debug, Deserialize)]
struct RawQuant {
    quant_algo: String,
    #[serde(default)]
    quantized_layers: BTreeMap<String, RawQuantLayer>,
}

#[derive(Debug, Deserialize)]
struct RawQuantLayer {
    quant_algo: String,
    #[serde(default)]
    group_size: Option<usize>,
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, String> {
    let text =
        fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("invalid {}: {e}", path.display()))
}

/// True when `dir` looks like a Qwen4 MoE checkpoint. Cheap: only `config.json` is read.
pub fn is_qwen4_dir(dir: &Path) -> bool {
    let Ok(text) = fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    let top = v.get("model_type").and_then(|m| m.as_str());
    let text_type = v
        .get("text_config")
        .and_then(|t| t.get("model_type"))
        .and_then(|m| m.as_str());
    top == Some("qwen4_moe") || text_type == Some("qwen4_moe_text")
}

impl Qwen4Config {
    /// Associated form of [`is_qwen4_dir`], for symmetry with `ModelKind::detect`.
    pub fn is_qwen4_dir(dir: &Path) -> bool {
        is_qwen4_dir(dir)
    }

    /// Parses `config.json`, `generation_config.json` and `hf_quant_config.json` and
    /// validates the architectural invariants declared by the config files.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let raw: RawConfig = read_json(&dir.join("config.json"))?;
        let text = raw.text_config;

        let model_type = raw.model_type.unwrap_or_default();
        let text_model_type = text.model_type.clone().unwrap_or_default();
        if model_type != "qwen4_moe" {
            return Err(format!(
                "config.json model_type is {model_type:?}, expected \"qwen4_moe\""
            ));
        }
        if text_model_type != "qwen4_moe_text" {
            return Err(format!(
                "text_config.model_type is {text_model_type:?}, expected \"qwen4_moe_text\""
            ));
        }
        if text.num_hidden_layers == 0 {
            return Err(String::from("num_hidden_layers must be >= 1"));
        }
        if text.layer_types.len() != text.num_hidden_layers {
            return Err(format!(
                "layer_types has {} entries for {} layers",
                text.layer_types.len(),
                text.num_hidden_layers
            ));
        }
        let mut layer_kinds = Vec::with_capacity(text.layer_types.len());
        for (i, kind) in text.layer_types.iter().enumerate() {
            let parsed = match kind.as_str() {
                "linear_attention" => Qwen4LayerKind::LinearAttention,
                "full_attention" => Qwen4LayerKind::FullAttention,
                other => return Err(format!("layer {i} has unknown layer type {other:?}")),
            };
            layer_kinds.push(parsed);
        }
        if !layer_kinds.contains(&Qwen4LayerKind::FullAttention) {
            return Err(String::from("expected at least one full_attention layer"));
        }
        if text.hidden_size != 2048 {
            return Err(format!("hidden_size {}, expected 2048", text.hidden_size));
        }
        if text.vocab_size == 0 || text.vocab_size > 262_144 {
            return Err(format!(
                "vocab_size {}, expected 1..=262144",
                text.vocab_size
            ));
        }
        if text.hc_count != 4 || text.hc_lowrank != 256 {
            return Err(format!(
                "hyper-connections hc_count={} hc_lowrank={}, expected 4 / 256",
                text.hc_count, text.hc_lowrank
            ));
        }
        if text.num_experts == 0
            || text.num_experts > 256
            || text.num_experts_per_tok == 0
            || text.num_experts_per_tok > text.num_experts
        {
            return Err(format!(
                "invalid MoE experts={} top_k={}",
                text.num_experts, text.num_experts_per_tok
            ));
        }
        if text.moe_intermediate_size != 512 {
            return Err(format!(
                "moe_intermediate_size {}, expected 512",
                text.moe_intermediate_size
            ));
        }
        for &ple_one_based in &text.ple_layer_ids {
            if ple_one_based == 0 || ple_one_based > text.num_hidden_layers {
                return Err(format!(
                    "ple_layer_ids {:?} out of 1..={} range",
                    text.ple_layer_ids, text.num_hidden_layers
                ));
            }
        }
        if !text.ple_layer_ids.is_empty() {
            if text.ngram_size != 3 || text.heads_per_ngram != 8 {
                return Err("Qwen4 PLE requires ngram_size=3 and heads_per_ngram=8".into());
            }
            if text.ple_embed_dim != 2048 {
                return Err(format!(
                    "ple_embed_dim {}, expected 2048",
                    text.ple_embed_dim
                ));
            }
            if text.split_ngram_parts == 0 {
                return Err(String::from("split_ngram_parts must be >= 1 when PLE is enabled"));
            }
        }

        let tie = raw
            .tie_word_embeddings
            .or(text.tie_word_embeddings)
            .unwrap_or(false);
        if tie {
            return Err(String::from(
                "tie_word_embeddings must be false (embed_tokens and lm_head are untied)",
            ));
        }

        let ple_eos_token_id = match text.eos_token_id.as_ref() {
            Some(EosValue::One(id)) => *id,
            Some(EosValue::Many(ids)) if !ids.is_empty() => *ids.last().unwrap(),
            _ => 248_044,
        };

        let gen: Option<RawGenerationConfig> = read_json(&dir.join("generation_config.json")).ok();
        let eos_token_ids = gen
            .and_then(|g| g.eos_token_id)
            .or(text.eos_token_id)
            .map(|e| match e {
                EosValue::One(id) => vec![id],
                EosValue::Many(ids) => ids,
            })
            .unwrap_or_default();
        if eos_token_ids.is_empty()
            || eos_token_ids
                .iter()
                .any(|&id| (id as usize) >= text.vocab_size)
        {
            return Err(format!(
                "generation eos_token_id {eos_token_ids:?} invalid for vocab_size {}",
                text.vocab_size
            ));
        }

        let hf_quant_path = dir.join("hf_quant_config.json");
        let quant = if hf_quant_path.is_file() {
            read_json::<RawQuantFile>(&hf_quant_path)?.quantization
        } else if let Some(q) = raw.quantization_config {
            q
        } else {
            return Err(format!(
                "missing hf_quant_config.json and config.json quantization_config in {}",
                dir.display()
            ));
        };
        if quant.quant_algo != "MIXED_PRECISION" {
            return Err(format!(
                "quant_algo {:?}, expected \"MIXED_PRECISION\"",
                quant.quant_algo
            ));
        }
        let mut nvfp4_expert_layers = 0usize;
        let mut fp8_ple_layers = Vec::new();
        for layer in 0..text.num_hidden_layers {
            let name = format!("model.language_model.layers.{layer}.mlp.experts");
            let Some(q) = quant.quantized_layers.get(&name) else {
                return Err(format!("quantization config is missing {name}"));
            };
            if q.quant_algo != "NVFP4" || q.group_size != Some(16) {
                return Err(format!(
                    "{name} is {:?} group_size {:?}, expected NVFP4 group_size 16",
                    q.quant_algo, q.group_size
                ));
            }
            nvfp4_expert_layers += 1;
        }
        const ROWWISE: &str = "FP8_PER_CHANNEL_PER_TOKEN";
        let native_fp8_projections = quant
            .quantized_layers
            .iter()
            .filter(|(k, v)| k.starts_with(TEXT_PREFIX) && v.quant_algo == ROWWISE)
            .count();
        for (idx, ple_one_based) in text.ple_layer_ids.iter().enumerate() {
            let layer = ple_one_based.saturating_sub(1);
            let name =
                format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding");
            if native_fp8_projections != 0 {
                if quant.quantized_layers.contains_key(&name) {
                    return Err(format!(
                        "{name}: expected unquantized BF16 PLE with {ROWWISE}"
                    ));
                }
                continue;
            }
            let Some(q) = quant.quantized_layers.get(&name) else {
                return Err(format!("quantization config is missing {name}"));
            };
            if q.quant_algo != "FP8" {
                return Err(format!("{name} is {:?}, expected FP8", q.quant_algo));
            }
            fp8_ple_layers.push(idx);
        }
        let nvfp4_dense_layers = quant
            .quantized_layers
            .iter()
            .filter(|(k, v)| {
                !k.ends_with(".mlp.experts")
                    && !k.ends_with(".ngram_embedding")
                    && v.quant_algo == "NVFP4"
            })
            .count();

        let rope_theta = text
            .rope_theta
            .or_else(|| text.rope_parameters.as_ref().and_then(|r| r.rope_theta))
            .unwrap_or(10_000_000.0);
        let partial_rotary_factor = text
            .partial_rotary_factor
            .or_else(|| {
                text.rope_parameters
                    .as_ref()
                    .and_then(|r| r.partial_rotary_factor)
            })
            .unwrap_or(0.25);

        let cfg = Self {
            model_type,
            text_model_type,
            hidden_size: text.hidden_size,
            vocab_size: text.vocab_size,
            num_hidden_layers: text.num_hidden_layers,
            layer_kinds,
            hc_count: text.hc_count,
            hc_lowrank: text.hc_lowrank,
            num_experts: text.num_experts,
            num_experts_per_tok: text.num_experts_per_tok,
            moe_intermediate_size: text.moe_intermediate_size,
            num_attention_heads: text.num_attention_heads,
            num_key_value_heads: text.num_key_value_heads,
            head_dim: text.head_dim,
            linear_num_key_heads: text.linear_num_key_heads,
            linear_num_value_heads: text.linear_num_value_heads,
            linear_key_head_dim: text.linear_key_head_dim,
            linear_value_head_dim: text.linear_value_head_dim,
            linear_conv_kernel_dim: text.linear_conv_kernel_dim,
            indexer_n_heads: text.indexer_n_heads,
            indexer_head_dim: text.indexer_head_dim,
            indexer_compress_ratio: text.indexer_compress_ratio,
            indexer_budget: text.indexer_budget,
            rope_theta,
            partial_rotary_factor,
            rms_norm_eps: text.rms_norm_eps,
            shared_expert_intermediate_size: text.shared_expert_intermediate_size,
            ple_layer_ids: text.ple_layer_ids,
            ngram_size: text.ngram_size,
            heads_per_ngram: text.heads_per_ngram,
            ngram_vocab_size_base: text.ngram_vocab_size_base,
            ple_conv_kernel_size: text.ple_conv_kernel_size,
            ple_embed_dim: text.ple_embed_dim,
            split_ngram_parts: text.split_ngram_parts,
            ple_eos_token_id,
            max_position_embeddings: text.max_position_embeddings,
            tie_word_embeddings: tie,
            eos_token_ids,
            quant_algo: quant.quant_algo,
            nvfp4_expert_layers,
            nvfp4_dense_layers,
            native_fp8_projections,
            fp8_ple_layers,
        };
        if native_fp8_projections != 0 {
            let mut expected = 0;
            for layer in 0..cfg.num_hidden_layers {
                for (path, _, _) in cfg.projections(layer) {
                    let name = format!("{TEXT_PREFIX}layers.{layer}.{path}");
                    if !quant
                        .quantized_layers
                        .get(&name)
                        .is_some_and(|q| q.quant_algo == ROWWISE)
                    {
                        return Err(format!("{name}: expected {ROWWISE} in quantization config"));
                    }
                    expected += 1;
                }
            }
            if native_fp8_projections != expected {
                return Err(format!(
                    "expected {expected} {ROWWISE} projections, got {native_fp8_projections}"
                ));
            }
        }
        Ok(cfg)
    }

    pub fn ple_dtype(&self) -> DType {
        if self.native_fp8_projections > 0 {
            DType::BF16
        } else {
            DType::F8E4M3
        }
    }

    pub fn dense_label(&self, fp8_dense: bool) -> &'static str {
        if fp8_dense {
            "fp8"
        } else if self.native_fp8_projections > 0 {
            "fp8+bf16"
        } else {
            "bf16"
        }
    }

    /// (path, output rows, input columns) for the ModelOpt projection set.
    fn projections(&self, layer: usize) -> impl Iterator<Item = (&'static str, usize, usize)> {
        let h = self.hidden_size;
        let s = self.shared_expert_intermediate_size;
        let attn = match self.layer_kinds[layer] {
            Qwen4LayerKind::FullAttention => {
                let q = self.num_attention_heads * self.head_dim;
                let kv = self.num_key_value_heads * self.head_dim;
                let ix = (self.indexer_n_heads + 1) * self.indexer_head_dim;
                [
                    ("self_attn.q_proj", 2 * q, h),
                    ("self_attn.k_proj", kv, h),
                    ("self_attn.v_proj", kv, h),
                    ("self_attn.o_proj", h, q),
                    ("self_attn.indexer.index_qk_proj", ix, h),
                ]
            }
            Qwen4LayerKind::LinearAttention => {
                let k = self.linear_num_key_heads * self.linear_key_head_dim;
                let n = self.linear_num_value_heads;
                let v = n * self.linear_value_head_dim;
                [
                    ("linear_attn.in_proj_qkv", 2 * k + v, h),
                    ("linear_attn.in_proj_z", v, h),
                    ("linear_attn.in_proj_a", n, h),
                    ("linear_attn.in_proj_b", n, h),
                    ("linear_attn.out_proj", h, v),
                ]
            }
        };
        attn.into_iter().chain([
            ("mlp.shared_expert.gate_proj", s, h),
            ("mlp.shared_expert.up_proj", s, h),
            ("mlp.shared_expert.down_proj", h, s),
        ])
    }

    pub fn full_attention_layers(&self) -> Vec<usize> {
        self.layer_kinds
            .iter()
            .enumerate()
            .filter(|(_, k)| **k == Qwen4LayerKind::FullAttention)
            .map(|(i, _)| i)
            .collect()
    }

    pub fn linear_attention_layers(&self) -> Vec<usize> {
        self.layer_kinds
            .iter()
            .enumerate()
            .filter(|(_, k)| **k == Qwen4LayerKind::LinearAttention)
            .map(|(i, _)| i)
            .collect()
    }

    /// The PLE block layer indexes (0-based) derived from the 1-indexed `ple_layer_ids`.
    pub fn ple_layers_zero_based(&self) -> Vec<usize> {
        self.ple_layer_ids
            .iter()
            .map(|one_based| one_based.saturating_sub(1))
            .collect()
    }
}

/// Rejects any vision/video request routed at the text-only Qwen4 stack.
pub fn reject_multimodal_inputs(image_count: usize, video_count: usize) -> Result<(), String> {
    if image_count > 0 || video_count > 0 {
        Err(MULTIMODAL_REJECT_MESSAGE.to_string())
    } else {
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// Checkpoint validation
// ---------------------------------------------------------------------------------------

/// Per-group byte totals gathered from tensor headers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Qwen4TensorGroup {
    pub tensors: u64,
    pub bytes: u64,
}

/// A validated view of the target checkpoint.
#[derive(Debug, Clone)]
pub struct Qwen4Inspect {
    pub config: Qwen4Config,
    pub shards: usize,
    pub total_tensors: u64,
    pub total_payload_bytes: u64,
    pub dense: Qwen4TensorGroup,
    pub experts: Qwen4TensorGroup,
    pub ple_shards: Qwen4TensorGroup,
    pub vision: Qwen4TensorGroup,
    pub mtp: Qwen4TensorGroup,
    pub file_bytes: u64,
}

fn expect(
    st: &ShardedSafetensors,
    name: &str,
    dtype: DType,
    shape: &[usize],
) -> Result<(), String> {
    let (_, view) = st.get(name)?;
    view.expect_dtype(dtype)
        .map_err(|e| format!("{name}: {e}"))?;
    view.expect_shape(shape).map_err(|e| format!("{name}: {e}"))
}

pub(crate) fn validate_ple_ranges(
    offsets: &[i64],
    sizes: &[i64],
    rows: usize,
    shards: usize,
) -> Result<(), String> {
    let capacity = rows
        .checked_mul(shards)
        .and_then(|n| i64::try_from(n).ok())
        .ok_or("PLE table capacity overflow")?;
    if offsets.len() != 16 || sizes.len() != 16 {
        return Err("PLE requires 16 offsets and vocabulary sizes".into());
    }
    for (head, (&offset, &size)) in offsets.iter().zip(sizes).enumerate() {
        if offset < 0 || size <= 0 || offset.checked_add(size).is_none_or(|end| end > capacity) {
            return Err(format!(
                "invalid PLE head {head}: offset {offset}, size {size}, capacity {capacity}"
            ));
        }
    }
    Ok(())
}

pub(crate) fn validate_row_scale(meta: &TensorMeta, rows: usize) -> Result<(), String> {
    let shape = meta.shape.as_slice();
    if meta.dtype != DType::F32 || (shape != [rows] && shape != [rows, 1]) {
        return Err(format!(
            "{}: expected F32 [{rows}] or [{rows}, 1], got {:?} {shape:?}",
            meta.name, meta.dtype
        ));
    }
    Ok(())
}

fn expect_scalar(st: &ShardedSafetensors, name: &str, dtype: DType) -> Result<(), String> {
    let (_, view): (_, TensorView<'_>) = st.get(name)?;
    view.expect_dtype(dtype)
        .map_err(|e| format!("{name}: {e}"))?;
    if view.numel() != 1 {
        return Err(format!(
            "{name}: expected a scalar, got shape {:?}",
            view.meta.shape
        ));
    }
    Ok(())
}

/// All tensor names declared in `model.safetensors.index.json`.
fn index_tensor_names(dir: &Path) -> Result<Vec<String>, String> {
    #[derive(Deserialize)]
    struct Index {
        weight_map: BTreeMap<String, String>,
    }
    let index = dir.join("model.safetensors.index.json");
    let idx: Index = read_json(&index)?;
    Ok(idx.weight_map.into_keys().collect())
}

fn classify(name: &str) -> &'static str {
    if name.starts_with(VISION_PREFIX) {
        "vision"
    } else if name.starts_with(MTP_PREFIX) {
        "mtp"
    } else if name.contains(".mlp.experts.") {
        "experts"
    } else if name.contains("ngram_embedding.shard_") {
        "ple_shards"
    } else {
        "dense"
    }
}

impl Qwen4Inspect {
    /// Validates the checkpoint's tensor headers and PLE lookup bounds.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let config = Qwen4Config::from_dir(dir)?;
        let names = index_tensor_names(dir)?;

        // Opening the sharded archive validates the index and every shard header.
        let sharded = ShardedSafetensors::open_dir(dir)?;

        let mut total_tensors = 0u64;
        let mut total_payload_bytes = 0u64;
        let mut dense = Qwen4TensorGroup::default();
        let mut experts = Qwen4TensorGroup::default();
        let mut ple_shards = Qwen4TensorGroup::default();
        let mut vision = Qwen4TensorGroup::default();
        let mut mtp = Qwen4TensorGroup::default();
        for name in &names {
            let (_, view) = sharded.get(name)?;
            let bytes = view.byte_len() as u64;
            total_tensors += 1;
            total_payload_bytes += bytes;
            match classify(name) {
                "vision" => {
                    vision.tensors += 1;
                    vision.bytes += bytes;
                }
                "mtp" => {
                    mtp.tensors += 1;
                    mtp.bytes += bytes;
                }
                "experts" => {
                    experts.tensors += 1;
                    experts.bytes += bytes;
                }
                "ple_shards" => {
                    ple_shards.tensors += 1;
                    ple_shards.bytes += bytes;
                }
                _ => {
                    dense.tensors += 1;
                    dense.bytes += bytes;
                }
            }
        }

        Self::validate_globals(&sharded, &config)?;
        Self::validate_layers(&sharded, &config)?;
        Self::validate_experts(&sharded, &config)?;
        for layer in config.ple_layers_zero_based() {
            Self::validate_ple(&sharded, &config, layer)?;
        }

        let expected_expert_tensors =
            (config.num_hidden_layers * config.num_experts * 12) as u64;
        if experts.tensors != expected_expert_tensors {
            return Err(format!(
                "found {} routed-expert tensors, expected {expected_expert_tensors}",
                experts.tensors
            ));
        }
        if vision.tensors != 0 && vision.tensors != EXPECTED_VISION_TENSORS {
            return Err(format!(
                "found {} model.visual.* tensors, expected 0 or {EXPECTED_VISION_TENSORS}",
                vision.tensors
            ));
        }
        if mtp.tensors != 0 && mtp.tensors != EXPECTED_MTP_TENSORS {
            return Err(format!(
                "found {} mtp.* tensors, expected 0 or {EXPECTED_MTP_TENSORS}",
                mtp.tensors
            ));
        }

        let shards = sharded_shard_count(dir)?;
        let file_bytes = sharded.total_file_bytes();
        Ok(Self {
            config,
            shards,
            total_tensors,
            total_payload_bytes,
            dense,
            experts,
            ple_shards,
            vision,
            mtp,
            file_bytes,
        })
    }

    /// Bytes of the text-only (non-vision, non-MTP) weights.
    pub fn text_payload_bytes(&self) -> u64 {
        self.dense.bytes + self.experts.bytes + self.ple_shards.bytes
    }

    fn validate_globals(st: &ShardedSafetensors, cfg: &Qwen4Config) -> Result<(), String> {
        let h = cfg.hidden_size;
        let v = cfg.vocab_size;
        expect(
            st,
            &format!("{TEXT_PREFIX}embed_tokens.weight"),
            DType::BF16,
            &[v, h],
        )?;
        expect(st, "lm_head.weight", DType::BF16, &[v, h])?;
        let hc = format!("{TEXT_PREFIX}hyper_connection_mixer");
        expect(st, &format!("{hc}.hc_norm.weight"), DType::BF16, &[4 * h])?;
        expect(
            st,
            &format!("{hc}.input_mix_weight_down.weight"),
            DType::BF16,
            &[cfg.hc_lowrank, 4 * h],
        )?;
        expect(
            st,
            &format!("{hc}.input_mix_weight_up.weight"),
            DType::BF16,
            &[4 * h, cfg.hc_lowrank],
        )?;
        Ok(())
    }

    fn validate_layers(st: &ShardedSafetensors, cfg: &Qwen4Config) -> Result<(), String> {
        let h = cfg.hidden_size;
        for layer in 0..cfg.num_hidden_layers {
            let p = format!("{TEXT_PREFIX}layers.{layer}");
            for stream in ["attn_hyper_connection", "mlp_hyper_connection"] {
                let hc = format!("{p}.{stream}");
                expect(
                    st,
                    &format!("{hc}.block_inject_weight.weight"),
                    DType::BF16,
                    &[4, 4 * h],
                )?;
                expect(st, &format!("{hc}.hc_norm.weight"), DType::BF16, &[4 * h])?;
                expect(
                    st,
                    &format!("{hc}.input_mix_weight_down.weight"),
                    DType::BF16,
                    &[cfg.hc_lowrank, 4 * h],
                )?;
                expect(
                    st,
                    &format!("{hc}.input_mix_weight_up.weight"),
                    DType::BF16,
                    &[4 * h, cfg.hc_lowrank],
                )?;
            }
            for (path, rows, cols) in cfg.projections(layer) {
                let name = format!("{p}.{path}.weight");
                if cfg.native_fp8_projections > 0 {
                    expect(st, &name, DType::F8E4M3, &[rows, cols])?;
                    let (_, scale) = st.get(&format!("{name}_scale"))?;
                    validate_row_scale(scale.meta, rows)?;
                } else {
                    expect(st, &name, DType::BF16, &[rows, cols])?;
                }
            }
            if cfg.layer_kinds[layer] == Qwen4LayerKind::LinearAttention {
                expect(
                    st,
                    &format!("{p}.linear_attn.conv1d.weight"),
                    DType::BF16,
                    &[4 * h, 1, 4],
                )?;
            }
            expect(
                st,
                &format!("{p}.mlp.gate.weight"),
                DType::BF16,
                &[cfg.num_experts, h],
            )?;
            expect(
                st,
                &format!("{p}.mlp.shared_expert_gate.weight"),
                DType::BF16,
                &[1, h],
            )?;
        }
        Ok(())
    }

    fn validate_experts(st: &ShardedSafetensors, cfg: &Qwen4Config) -> Result<(), String> {
        let h = cfg.hidden_size;
        let moe = cfg.moe_intermediate_size;
        for layer in [0usize, cfg.num_hidden_layers - 1] {
            let experts = format!("{TEXT_PREFIX}layers.{layer}.mlp.experts");
            for expert in [0usize, cfg.num_experts - 1] {
                let p = format!("{experts}.{expert}");
                expect(
                    st,
                    &format!("{p}.gate_proj.weight"),
                    DType::U8,
                    &[moe, h / 2],
                )?;
                expect(
                    st,
                    &format!("{p}.gate_proj.weight_scale"),
                    DType::F8E4M3,
                    &[moe, h / 16],
                )?;
                expect_scalar(st, &format!("{p}.gate_proj.weight_scale_2"), DType::F32)?;
                expect(st, &format!("{p}.up_proj.weight"), DType::U8, &[moe, h / 2])?;
                expect(
                    st,
                    &format!("{p}.up_proj.weight_scale"),
                    DType::F8E4M3,
                    &[moe, h / 16],
                )?;
                expect_scalar(st, &format!("{p}.up_proj.weight_scale_2"), DType::F32)?;
                expect(
                    st,
                    &format!("{p}.down_proj.weight"),
                    DType::U8,
                    &[h, moe / 2],
                )?;
                expect(
                    st,
                    &format!("{p}.down_proj.weight_scale"),
                    DType::F8E4M3,
                    &[h, moe / 16],
                )?;
                expect_scalar(st, &format!("{p}.down_proj.weight_scale_2"), DType::F32)?;
                expect_scalar(st, &format!("{p}.gate_proj.input_scale"), DType::F32)?;
                expect_scalar(st, &format!("{p}.up_proj.input_scale"), DType::F32)?;
                expect_scalar(st, &format!("{p}.down_proj.input_scale"), DType::F32)?;
            }
        }
        Ok(())
    }

    fn validate_ple(
        st: &ShardedSafetensors,
        cfg: &Qwen4Config,
        layer: usize,
    ) -> Result<(), String> {
        let h = cfg.hidden_size;
        let ple = format!("{TEXT_PREFIX}layers.{layer}.ple");
        let emb = format!("{ple}.ple_embedding");
        let (_, shard0) = st.get(&format!("{emb}.ngram_embedding.shard_0.weight"))?;
        let shard_rows = shard0
            .meta
            .shape
            .first()
            .copied()
            .unwrap_or(PLE_NGRAM_SHARD_ROWS);
        if shard_rows == 0 {
            return Err(format!("{emb}.ngram_embedding.shard_0.weight has 0 rows"));
        }
        for shard in 0..cfg.split_ngram_parts {
            expect(
                st,
                &format!("{emb}.ngram_embedding.shard_{shard}.weight"),
                cfg.ple_dtype(),
                &[shard_rows, h / 16],
            )?;
        }
        let scale = format!("{emb}.ngram_embedding.weight_scale");
        if cfg.ple_dtype() == DType::F8E4M3 {
            expect_scalar(st, &scale, DType::F32)?;
        } else if st.get(&scale).is_ok() {
            return Err(format!("unexpected {scale} for BF16 PLE"));
        }
        let heads = |suffix: &str| -> Result<Vec<i64>, String> {
            let name = format!("{emb}.ngram_heads_{suffix}");
            expect(st, &name, DType::I64, &[16])?;
            Ok(st
                .get(&name)?
                .1
                .data
                .as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(i64::from_le_bytes)
                .collect())
        };
        validate_ple_ranges(
            &heads("offsets")?,
            &heads("vocab_sizes")?,
            shard_rows,
            cfg.split_ngram_parts,
        )?;
        expect(st, &format!("{emb}.layer_multipliers"), DType::I64, &[3])?;
        expect(
            st,
            &format!("{ple}.conv1d.weight"),
            DType::BF16,
            &[4 * h, 1, cfg.ngram_size + 1],
        )?;
        expect(
            st,
            &format!("{ple}.key_proj.weight"),
            DType::BF16,
            &[4 * h, h],
        )?;
        expect(
            st,
            &format!("{ple}.value_proj.weight"),
            DType::BF16,
            &[h, h],
        )?;
        for norm in ["norm_key", "norm_query", "norm_conv"] {
            expect(st, &format!("{ple}.{norm}.weight"), DType::BF16, &[4 * h])?;
        }
        Ok(())
    }
}

fn sharded_shard_count(dir: &Path) -> Result<usize, String> {
    #[derive(Deserialize)]
    struct Index {
        weight_map: BTreeMap<String, String>,
    }
    let idx: Index = read_json(&dir.join("model.safetensors.index.json"))?;
    let mut files: Vec<&String> = idx.weight_map.values().collect();
    files.sort();
    files.dedup();
    Ok(files.len())
}

// ---------------------------------------------------------------------------------------
// DFlash2 drafter
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Qwen4DrafterInspect {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub target_layer_ids: Vec<usize>,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub sliding_window: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub final_logit_softcapping: Option<f32>,
    pub tensor_count: u64,
    pub payload_bytes: u64,
    pub fc_shape: Vec<usize>,
    pub dtype: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawDrafterConfig {
    hidden_size: usize,
    vocab_size: usize,
    num_hidden_layers: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    #[serde(default)]
    sliding_window: usize,
    #[serde(default)]
    dtype: Option<String>,
    dflash_config: RawDflashConfig,
}

#[derive(Debug, Deserialize)]
struct RawDflashConfig {
    block_size: usize,
    target_layer_ids: Vec<usize>,
    mask_token_id: u32,
    selector_rank: usize,
    selector_top_k: usize,
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
}

impl Qwen4DrafterInspect {
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        let cfg: RawDrafterConfig = read_json(&dir.join("config.json"))?;
        let d = &cfg.dflash_config;
        if d.target_layer_ids.is_empty() {
            return Err(String::from("dflash target_layer_ids cannot be empty"));
        }
        if d.block_size != 8 {
            return Err(format!("dflash block_size {}, expected 8", d.block_size));
        }
        if (d.mask_token_id as usize) >= cfg.vocab_size {
            return Err(format!(
                "dflash mask_token_id {} >= vocab_size {}",
                d.mask_token_id, cfg.vocab_size
            ));
        }
        if cfg.sliding_window == 0 {
            return Err(String::from("drafter sliding_window must be >= 1"));
        }
        if d.selector_rank != 256 || d.selector_top_k != 16 {
            return Err(format!(
                "selector_rank={} selector_top_k={}, expected 256 / 16",
                d.selector_rank, d.selector_top_k
            ));
        }
        if cfg.num_hidden_layers == 0 {
            return Err(String::from("drafter num_hidden_layers must be >= 1"));
        }

        let st = SafetensorsArchive::open(dir.join("model.safetensors"))?;
        let h = cfg.hidden_size;
        let v = cfg.vocab_size;
        let inter = cfg.intermediate_size;
        let heads = cfg.num_attention_heads;
        let kv_heads = cfg.num_key_value_heads;
        let hd = cfg.head_dim;

        // Global tensors.
        expect_drafter(&st, "fc.weight", &[h, d.target_layer_ids.len() * h])?;
        expect_drafter(&st, "hidden_norm.weight", &[h])?;
        expect_drafter(&st, "norm.weight", &[h])?;
        expect_drafter(
            &st,
            "candidate_selector.hidden_projection.weight",
            &[d.selector_rank, h],
        )?;
        expect_drafter(
            &st,
            "candidate_selector.predecessor_codebook",
            &[v, d.selector_rank],
        )?;
        expect_drafter(
            &st,
            "candidate_selector.successor_codebook",
            &[v, d.selector_rank],
        )?;

        for layer in 0..cfg.num_hidden_layers {
            let p = format!("layers.{layer}");
            expect_drafter(&st, &format!("{p}.input_layernorm.weight"), &[h])?;
            expect_drafter(&st, &format!("{p}.post_attention_layernorm.weight"), &[h])?;
            expect_drafter(
                &st,
                &format!("{p}.self_attn.q_proj.weight"),
                &[heads * hd, h],
            )?;
            expect_drafter(
                &st,
                &format!("{p}.self_attn.k_proj.weight"),
                &[kv_heads * hd, h],
            )?;
            expect_drafter(
                &st,
                &format!("{p}.self_attn.v_proj.weight"),
                &[kv_heads * hd, h],
            )?;
            expect_drafter(
                &st,
                &format!("{p}.self_attn.o_proj.weight"),
                &[h, heads * hd],
            )?;
            expect_drafter(&st, &format!("{p}.self_attn.q_norm.weight"), &[hd])?;
            expect_drafter(&st, &format!("{p}.self_attn.k_norm.weight"), &[hd])?;
            expect_drafter(&st, &format!("{p}.attention_conv.base_kernel"), &[2, 2, h])?;
            expect_drafter(
                &st,
                &format!("{p}.attention_conv.kernel_projection.weight"),
                &[2 * 256, h],
            )?;
            expect_drafter(&st, &format!("{p}.mlp.gate_proj.weight"), &[inter, h])?;
            expect_drafter(&st, &format!("{p}.mlp.up_proj.weight"), &[inter, h])?;
            expect_drafter(&st, &format!("{p}.mlp.down_proj.weight"), &[h, inter])?;
            expect_drafter(&st, &format!("{p}.mlp_conv.base_kernel"), &[2, 2, h])?;
            expect_drafter(
                &st,
                &format!("{p}.mlp_conv.kernel_projection.weight"),
                &[2 * 256, h],
            )?;
        }

        let mut tensor_count = 0u64;
        let mut payload_bytes = 0u64;
        for name in st.names() {
            let view = st.get(name)?;
            view.expect_dtype(DType::BF16)
                .map_err(|e| format!("drafter tensor {name}: {e}"))?;
            tensor_count += 1;
            payload_bytes += view.byte_len() as u64;
        }
        let expected_tensors = (6 + 15 * cfg.num_hidden_layers) as u64;
        if tensor_count != expected_tensors {
            return Err(format!(
                "drafter has {tensor_count} tensors, expected {expected_tensors}"
            ));
        }
        let fc_shape = st.get("fc.weight")?.meta.shape.clone();

        Ok(Self {
            hidden_size: h,
            vocab_size: v,
            num_hidden_layers: cfg.num_hidden_layers,
            intermediate_size: inter,
            num_attention_heads: heads,
            num_key_value_heads: kv_heads,
            head_dim: hd,
            target_layer_ids: d.target_layer_ids.clone(),
            block_size: d.block_size,
            mask_token_id: d.mask_token_id,
            sliding_window: cfg.sliding_window,
            selector_rank: d.selector_rank,
            selector_top_k: d.selector_top_k,
            final_logit_softcapping: d.final_logit_softcapping,
            tensor_count,
            payload_bytes,
            fc_shape,
            dtype: cfg.dtype.clone(),
        })
    }
}

fn expect_drafter(st: &SafetensorsArchive, name: &str, shape: &[usize]) -> Result<(), String> {
    let view = st.get(name)?;
    view.expect_dtype(DType::BF16)
        .map_err(|e| format!("{name}: {e}"))?;
    view.expect_shape(shape).map_err(|e| format!("{name}: {e}"))
}

/// Convenience: the bundled drafter directory next to a target checkpoint.
pub fn drafter_dir_for(target_dir: &Path) -> PathBuf {
    target_dir.join("Dflash2")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_multimodal_inputs_with_clear_message() {
        assert!(reject_multimodal_inputs(0, 0).is_ok());
        let err = reject_multimodal_inputs(1, 0).unwrap_err();
        assert_eq!(err, MULTIMODAL_REJECT_MESSAGE);
        assert_eq!(
            reject_multimodal_inputs(0, 1).unwrap_err(),
            MULTIMODAL_REJECT_MESSAGE
        );
    }

    #[test]
    fn ple_head_ranges_must_fit_shards() {
        assert!(validate_ple_ranges(&[6; 16], &[2; 16], 4, 2).is_ok());
        for (offset, size) in [(0, 0), (0, -1), (-1, 1), (6, 3), (i64::MAX, 1)] {
            assert!(validate_ple_ranges(&[offset; 16], &[size; 16], 4, 2).is_err());
        }
    }

    #[test]
    fn row_scales_require_one_f32_per_output_channel() {
        let mut scale = TensorMeta {
            name: "q_proj.weight_scale".into(),
            dtype: DType::F32,
            shape: vec![32],
            data_offsets: (0, 128),
        };
        validate_row_scale(&scale, 32).unwrap();
        scale.shape = vec![32, 1];
        validate_row_scale(&scale, 32).unwrap();
        scale.dtype = DType::BF16;
        assert!(validate_row_scale(&scale, 32).is_err());
        scale.dtype = DType::F32;
        for shape in [vec![1, 32], vec![31], vec![32, 2], vec![]] {
            scale.shape = shape;
            assert!(validate_row_scale(&scale, 32)
                .unwrap_err()
                .contains(&scale.name));
        }
    }

    #[test]
    fn parses_synthetic_qwen4_config() {
        let dir = std::env::temp_dir().join(format!(
            "bare-qwen4-config-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir).unwrap();
        let layer_types: Vec<&str> = (0..40)
            .map(|i| {
                if i % 4 == 3 {
                    "full_attention"
                } else {
                    "linear_attention"
                }
            })
            .collect();
        let config = serde_json::json!({
            "model_type": "qwen4_moe",
            "tie_word_embeddings": false,
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "vocab_size": 248320,
                "num_hidden_layers": 40,
                "layer_types": layer_types,
                "hc_count": 4,
                "hc_lowrank": 256,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "shared_expert_intermediate_size": 512,
                "ple_layer_ids": [2],
                "ngram_size": 3,
                "ple_embed_dim": 2048,
                "split_ngram_parts": 128,
                "max_position_embeddings": 1048576,
                "tie_word_embeddings": false,
                "eos_token_id": 248044
            }
        });
        fs::write(dir.join("config.json"), config.to_string()).unwrap();
        fs::write(
            dir.join("generation_config.json"),
            serde_json::json!({"eos_token_id": [248046, 248044]}).to_string(),
        )
        .unwrap();
        let mut layers = serde_json::Map::new();
        for i in 0..40 {
            layers.insert(
                format!("model.language_model.layers.{i}.mlp.experts"),
                serde_json::json!({"quant_algo": "NVFP4", "group_size": 16}),
            );
        }
        layers.insert(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding".into(),
            serde_json::json!({"quant_algo": "FP8"}),
        );
        fs::write(
            dir.join("hf_quant_config.json"),
            serde_json::json!({"quantization": {"quant_algo": "MIXED_PRECISION", "quantized_layers": layers}})
                .to_string(),
        )
        .unwrap();

        assert!(is_qwen4_dir(&dir));
        let cfg = Qwen4Config::from_dir(&dir).unwrap();
        assert_eq!(cfg.num_hidden_layers, 40);
        assert_eq!(
            cfg.full_attention_layers(),
            EXPECTED_TARGET_FULL_ATTENTION.to_vec()
        );
        assert_eq!(cfg.linear_attention_layers().len(), 30);
        assert_eq!(cfg.ple_layers_zero_based(), vec![1]);
        assert_eq!(cfg.nvfp4_expert_layers, 40);
        assert_eq!(cfg.eos_token_ids, vec![248046, 248044]);

        // A missing PLE declaration alone must not silently change the table dtype.
        layers.remove("model.language_model.layers.1.ple.ple_embedding.ngram_embedding");
        let parse = |layers: &serde_json::Map<String, serde_json::Value>| {
            fs::write(
                dir.join("hf_quant_config.json"),
                serde_json::json!({"quantization": {"quant_algo": "MIXED_PRECISION", "quantized_layers": layers}})
                    .to_string(),
            ).unwrap();
            Qwen4Config::from_dir(&dir)
        };
        assert!(parse(&layers).is_err());
        for i in 0..40 {
            let attn = if i % 4 == 3 {
                [
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "self_attn.indexer.index_qk_proj",
                ]
            } else {
                [
                    "linear_attn.in_proj_qkv",
                    "linear_attn.in_proj_z",
                    "linear_attn.in_proj_a",
                    "linear_attn.in_proj_b",
                    "linear_attn.out_proj",
                ]
            };
            for path in attn.into_iter().chain([
                "mlp.shared_expert.gate_proj",
                "mlp.shared_expert.up_proj",
                "mlp.shared_expert.down_proj",
            ]) {
                layers.insert(
                    format!("model.language_model.layers.{i}.{path}"),
                    serde_json::json!({"quant_algo": "FP8_PER_CHANNEL_PER_TOKEN"}),
                );
            }
        }
        let native = parse(&layers).unwrap();
        assert!(native.fp8_ple_layers.is_empty());
        for (field, invalid) in [("heads_per_ngram", 4), ("ngram_size", 2)] {
            let mut bad = config.clone();
            bad["text_config"][field] = invalid.into();
            fs::write(dir.join("config.json"), bad.to_string()).unwrap();
            assert!(parse(&layers).is_err(), "accepted invalid {field}");
        }
        fs::write(dir.join("config.json"), config.to_string()).unwrap();
        layers.remove("model.language_model.layers.39.self_attn.indexer.index_qk_proj");
        assert!(parse(&layers).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validates_bundled_checkpoint_headers_if_present() {
        let dir = Path::new("/home/decapostos/Qwen4-35B-A3B");
        if !dir.join("config.json").is_file() {
            return;
        }
        let ddir = drafter_dir_for(dir);
        if ddir.join("model.safetensors").is_file() && !ddir.join("model.safetensors.aria2").is_file() {
            let drafter = Qwen4DrafterInspect::from_dir(&ddir)
                .expect("drafter checkpoint headers");
            assert_eq!(drafter.tensor_count, 81);
            assert_eq!(drafter.payload_bytes, QWEN4_DRAFTER_PAYLOAD_BYTES);
            assert_eq!(drafter.fc_shape, vec![2048, 10_240]);
            assert_eq!(
                drafter.target_layer_ids,
                EXPECTED_DRAFTER_TARGET_LAYERS.to_vec()
            );
            assert_eq!(drafter.block_size, 8);
            assert_eq!(drafter.mask_token_id, 248_077);
            assert_eq!(drafter.sliding_window, 2048);
            assert_eq!(drafter.selector_rank, 256);
            assert_eq!(drafter.selector_top_k, 16);
            assert_eq!(drafter.final_logit_softcapping, None);
        }

        // Skip target shard header scan while shards are still downloading.
        for i in 1..=11 {
            let shard = dir.join(format!("model-{i:05}-of-00011.safetensors"));
            let aria2 = dir.join(format!("model-{i:05}-of-00011.safetensors.aria2"));
            if !shard.is_file() || aria2.is_file() {
                return;
            }
        }
        let inspect = Qwen4Inspect::from_dir(dir).expect("target checkpoint headers");
        assert_eq!(inspect.shards, 11);
        assert_eq!(inspect.total_tensors, 124_267);
        assert_eq!(inspect.total_payload_bytes, QWEN4_TARGET_PAYLOAD_BYTES);
        assert_eq!(inspect.experts.tensors, EXPECTED_EXPERT_TENSORS);
        assert_eq!(inspect.vision.tensors, EXPECTED_VISION_TENSORS);
        assert_eq!(inspect.mtp.tensors, EXPECTED_MTP_TENSORS);
        assert_eq!(inspect.ple_shards.tensors, 128);
        assert_eq!(inspect.ple_shards.bytes, 20_480_458_752);
        assert_eq!(
            inspect.config.full_attention_layers(),
            EXPECTED_TARGET_FULL_ATTENTION.to_vec()
        );
        assert_eq!(inspect.config.linear_attention_layers().len(), 30);
    }
}
