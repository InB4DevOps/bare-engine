use serde::Deserialize;
use serde_json::{json, Value};
use std::path::Path;

// Geometry of the supported 27B layout. Validate it before using any of
// these widths for address calculations (hidden_size != Q projection width).
pub const HIDDEN: usize = 5120;
pub const INTERMEDIATE: usize = 17408;
pub const VOCAB: usize = 248320;
pub const QUERY_HEADS: usize = 24;
pub const KV_HEADS: usize = 4;
pub const HEAD_DIM: usize = 256;
pub const ROTARY_DIM: usize = 64;
pub const LINEAR_KEY_HEADS: usize = 16;
pub const LINEAR_VALUE_HEADS: usize = 48;
pub const LINEAR_KEY_DIM: usize = 128;
pub const LINEAR_VALUE_DIM: usize = 128;
pub const CONV_TAPS: usize = 4;
pub const LINEAR_VALUES: usize = LINEAR_VALUE_HEADS * LINEAR_VALUE_DIM;
pub const CONV_CHANNELS: usize = 2 * LINEAR_KEY_HEADS * LINEAR_KEY_DIM + LINEAR_VALUES;
pub const LAYERS: usize = 64;
pub const FIRST_FP8_MLP: usize = 56;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    LinearAttention,
    FullAttention,
}

#[derive(Debug, Clone)]
pub struct Qwen35Config {
    layer_types: Vec<LayerType>,
    pub max_position_embeddings: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
}

fn fields(object: &Value, path: &str, expected: Value) -> Result<(), String> {
    for (field, value) in expected.as_object().unwrap() {
        if object.get(field) != Some(value) {
            return Err(format!(
                "{path}.{field}: expected {value}, got {}",
                object[field]
            ));
        }
    }
    Ok(())
}

fn quantization(q: &Value) -> Result<(), String> {
    fields(
        q,
        "quantization_config",
        json!({
            "format":"mixed-precision","quant_method":"compressed-tensors","quantization_status":"compressed",
            "sparsity_config":{}, "transform_config":{}
        }),
    )?;
    let groups = q["config_groups"]
        .as_object()
        .filter(|g| g.len() == 2)
        .ok_or("quantization_config.config_groups: expected two projection groups")?;
    for (format, expected_targets) in [
        (
            "float-quantized",
            &[
                r"re:.*self_attn\.(q|k|v|o)_proj$",
                r"re:.*linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$",
                r"re:.*lm_head",
                r"re:.*layers\.(56|57|58|59|60|61|62|63)\.mlp\.(gate|up|down)_proj$",
            ][..],
        ),
        (
            "nvfp4-pack-quantized",
            &[r"re:.*mlp\.(gate|up|down)_proj$"][..],
        ),
    ] {
        let (name, group) = groups
            .iter()
            .find(|(_, g)| g["format"] == format)
            .ok_or_else(|| format!("quantization_config.config_groups: missing {format}"))?;
        let targets = group["targets"]
            .as_array()
            .ok_or_else(|| format!("{name}.targets missing"))?;
        if targets.len() != expected_targets.len()
            || !expected_targets
                .iter()
                .all(|t| targets.iter().any(|v| v.as_str() == Some(t)))
        {
            return Err(format!(
                "{name}.targets: unsupported {format} projection selection"
            ));
        }
        fields(group, name, json!({"output_activations":null}))?;
        let packed = format == "nvfp4-pack-quantized";
        for component in ["weights", "input_activations"] {
            let input = component == "input_activations";
            let dynamic = match (input, packed) {
                (true, true) => json!("local"),
                (true, false) => json!(true),
                _ => json!(false),
            };
            let strategy = if packed {
                "tensor_group"
            } else if input {
                "token"
            } else {
                "channel"
            };
            fields(
                &group[component],
                &format!("{name}.{component}"),
                json!({
                    "num_bits":if packed {4} else {8}, "strategy":strategy, "dynamic":dynamic,
                    "type":"float", "symmetric":true, "group_size":packed.then_some(16),
                    "scale_dtype":packed.then_some("torch.float8_e4m3fn"), "zp_dtype":null,
                    "actorder":(packed && !input).then_some("static"), "block_structure":null
                }),
            )?;
        }
    }
    fields(
        &q["kv_cache_scheme"],
        "kv_cache_scheme",
        json!({
            "num_bits":8,"dynamic":false,"strategy":"tensor","symmetric":true,"type":"float",
            "group_size":null,"scale_dtype":null,"block_structure":null,"zp_dtype":null,"actorder":null
        }),
    )?;
    // The pinned ignore list exempts the visual branch, MTP and the linear
    // attention module itself plus its unquantized children (not its FP8 projections).
    for target in q["ignore"]
        .as_array()
        .ok_or("quantization_config.ignore: expected array")?
    {
        let name = target
            .as_str()
            .ok_or("quantization_config.ignore: expected string")?;
        if name.starts_with("model.visual.") || name == "re:^mtp.*" {
            continue;
        }
        let allowed = name
            .strip_prefix("model.language_model.layers.")
            .and_then(|s| s.split_once('.'))
            .is_some_and(|(i, suffix)| {
                i.parse::<usize>().is_ok_and(|i| i < LAYERS && i % 4 != 3)
                    && matches!(
                        suffix,
                        "linear_attn"
                            | "linear_attn.norm"
                            | "linear_attn.in_proj_a"
                            | "linear_attn.in_proj_b"
                    )
            });
        if !allowed {
            return Err(format!(
                "quantization_config.ignore: unsupported target {name}"
            ));
        }
    }
    Ok(())
}

impl Qwen35Config {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let doc: Value =
            serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        fields(
            &doc,
            "config",
            json!({"model_type":"qwen3_5","tie_word_embeddings":false}),
        )?;
        let t = &doc["text_config"];
        fields(
            t,
            "text_config",
            json!({
                "model_type":"qwen3_5_text", "num_hidden_layers":LAYERS, "full_attention_interval":4,
                "hidden_size":HIDDEN,"intermediate_size":INTERMEDIATE,"vocab_size":VOCAB,
                "num_attention_heads":QUERY_HEADS,"num_key_value_heads":KV_HEADS,"head_dim":HEAD_DIM,
                "linear_key_head_dim":LINEAR_KEY_DIM,"linear_value_head_dim":LINEAR_VALUE_DIM,
                "linear_num_key_heads":LINEAR_KEY_HEADS,"linear_num_value_heads":LINEAR_VALUE_HEADS,
                "linear_conv_kernel_dim":CONV_TAPS,"attention_bias":false,"attn_output_gate":true,
                "hidden_act":"silu","output_gate_type":"swish","mamba_ssm_dtype":"float32",
                "dtype":"bfloat16","tie_word_embeddings":false,"partial_rotary_factor":0.25
            }),
        )?;
        for field in ["head_dim", "num_attention_heads", "num_key_value_heads"] {
            if doc.get(field).is_some_and(|v| v != &t[field]) {
                return Err(format!("config.{field} contradicts text_config.{field}"));
            }
        }
        fields(
            &t["rope_parameters"],
            "rope_parameters",
            json!({
                "rope_type":"default","mrope_interleaved":true,"partial_rotary_factor":0.25,"mrope_section":[11,11,10]
            }),
        )?;
        let layer_types: Vec<LayerType> = serde_json::from_value(t["layer_types"].clone())
            .map_err(|e| format!("layer_types: {e}"))?;
        if layer_types.len() != LAYERS {
            return Err(format!("layer_types: expected {LAYERS} entries"));
        }
        for (i, &kind) in layer_types.iter().enumerate() {
            if (kind == LayerType::FullAttention) != (i % 4 == 3) {
                return Err(format!(
                    "layer_types[{i}]: contradicts full_attention_interval"
                ));
            }
        }
        quantization(&doc["quantization_config"])?;
        let positive_f32 = |v: &Value, name: &str| {
            v.as_f64()
                .map(|n| n as f32)
                .filter(|n| n.is_finite() && *n > 0.)
                .ok_or_else(|| format!("{name}: expected positive finite value"))
        };
        Ok(Self {
            layer_types,
            max_position_embeddings: t["max_position_embeddings"]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .filter(|v| *v > 0)
                .ok_or("max_position_embeddings: expected positive size")?,
            rope_theta: positive_f32(&t["rope_parameters"]["rope_theta"], "rope_theta")?,
            rms_norm_eps: positive_f32(&t["rms_norm_eps"], "rms_norm_eps")?,
        })
    }

    pub fn layer_types(&self) -> &[LayerType] {
        &self.layer_types
    }
}
