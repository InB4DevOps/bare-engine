use crate::safetensors::{DType, SafetensorsArchive, TensorView};
use serde_json::{json, Value};
use std::path::Path;

use super::{HIDDEN, TAP_LAYERS, VOCAB};

fn require(config: &Value, fields: Value, where_: &str) -> Result<(), String> {
    for (field, expected) in fields.as_object().unwrap() {
        if config.get(field) != Some(expected) {
            return Err(format!(
                "unsupported Qwen4 DFlash2 {where_}.{field}: {}",
                config[field]
            ));
        }
    }
    Ok(())
}

pub(super) fn check_config(c: &Value) -> Result<(), String> {
    let rope = json!({"rope_theta":10000000,"partial_rotary_factor":1.0,"rope_type":"default","use_fope":false});
    require(
        c,
        json!({
            "architectures":["DFlash2DraftModel"], "model_type":"qwen3", "hidden_size":HIDDEN,
            "vocab_size":VOCAB,"draft_vocab_size":VOCAB,"max_position_embeddings":1048576,
            "has_embed_tokens":false,"tie_word_embeddings":false,"num_hidden_layers":5,
            "intermediate_size":6144,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,
            "hidden_act":"silu","rms_norm_eps":1e-6,"use_gemma_norm":false,"attention_bias":false,
            "is_causal":true,"layer_types":vec!["sliding_attention";5],"use_sliding_window":true,
            "sliding_window":2048,"max_window_layers":5,"rope_parameters":rope,"rope_scaling":rope,
            "rope_theta":10000000,"partial_rotary_factor":1.0,"is_neox_style":true,
            "rope_is_neox_style":true,"attention_sink_bias":false,"block_size":8,"dtype":"bfloat16"
        }),
        "config",
    )?;
    require(
        &c["dflash_config"],
        json!({
            "target_layer_ids":TAP_LAYERS,"block_size":8,"mask_token_id":248077,
            "attention_mode":"gqa","conv_kernel_size":2,"conv_group_size":16,
            "selector_rank":256,"selector_top_k":16,"output_multiplier":1.0,
            "final_logit_softcapping":null,"projector_type":null,"attention_sink_bias":false,
            "attention_value_scale":null
        }),
        "dflash_config",
    )
}

pub(super) fn check_tensor(v: TensorView<'_>, shape: &[usize]) -> Result<(), String> {
    v.expect_dtype(DType::BF16)?;
    v.expect_shape(shape)?;
    if v.data.len() != 2 * shape.iter().product::<usize>() {
        return Err(format!("invalid BF16 payload: {}", v.meta.name));
    }
    Ok(())
}

pub(super) struct Conv<T> {
    pub base: T,
    pub project: T,
}

pub(super) struct Layer<T> {
    pub input_norm: T,
    pub post_norm: T,
    pub attention_conv: Conv<T>,
    pub mlp_conv: Conv<T>,
    pub q: T,
    pub k: T,
    pub v: T,
    pub o: T,
    pub q_norm: T,
    pub k_norm: T,
    pub gate: T,
    pub up: T,
    pub down: T,
}

pub(super) struct Weights<T> {
    pub fc: T,
    pub hidden_norm: T,
    pub final_norm: T,
    pub selector: T,
    pub pred: T,
    pub succ: T,
    pub layers: Vec<Layer<T>>,
}

impl<T> Weights<T> {
    pub fn bind(
        archive: &SafetensorsArchive,
        mut put: impl FnMut(TensorView<'_>) -> Result<T, String>,
    ) -> Result<Self, String> {
        let mut bind = |name: &str, dims: &[usize]| {
            let view = archive.get(name)?;
            check_tensor(view, dims)?;
            put(view)
        };
        let mut layers = Vec::new();
        for i in 0..5 {
            let mut weight =
                |suffix: &str, shape: &[usize]| bind(&format!("layers.{i}.{suffix}"), shape);
            let mut conv = |branch: &str| -> Result<Conv<T>, String> {
                Ok(Conv {
                    base: weight(&format!("{branch}_conv.base_kernel"), &[2, 2, 2048])?,
                    project: weight(
                        &format!("{branch}_conv.kernel_projection.weight"),
                        &[512, 2048],
                    )?,
                })
            };
            layers.push(Layer {
                attention_conv: conv("attention")?,
                mlp_conv: conv("mlp")?,
                input_norm: weight("input_layernorm.weight", &[2048])?,
                post_norm: weight("post_attention_layernorm.weight", &[2048])?,
                q: weight("self_attn.q_proj.weight", &[2048, 2048])?,
                k: weight("self_attn.k_proj.weight", &[256, 2048])?,
                v: weight("self_attn.v_proj.weight", &[256, 2048])?,
                o: weight("self_attn.o_proj.weight", &[2048, 2048])?,
                q_norm: weight("self_attn.q_norm.weight", &[128])?,
                k_norm: weight("self_attn.k_norm.weight", &[128])?,
                gate: weight("mlp.gate_proj.weight", &[6144, 2048])?,
                up: weight("mlp.up_proj.weight", &[6144, 2048])?,
                down: weight("mlp.down_proj.weight", &[2048, 6144])?,
            });
        }
        Ok(Self {
            fc: bind("fc.weight", &[2048, 10240])?,
            hidden_norm: bind("hidden_norm.weight", &[2048])?,
            final_norm: bind("norm.weight", &[2048])?,
            selector: bind("candidate_selector.hidden_projection.weight", &[256, 2048])?,
            pred: bind("candidate_selector.predecessor_codebook", &[VOCAB, 256])?,
            succ: bind("candidate_selector.successor_codebook", &[VOCAB, 256])?,
            layers,
        })
    }
}

pub(super) fn open(dir: &Path) -> Result<SafetensorsArchive, String> {
    check_config(&super::super::read_json(dir, "config.json")?)?;
    let a = SafetensorsArchive::open(dir.join("model.safetensors"))?;
    let mut spans = Vec::new();
    for name in a.names() {
        spans.push(a.get(name)?.meta.data_offsets);
    }
    spans.sort_unstable();
    let mut end = 0;
    for (start, next) in spans {
        if start != end {
            return Err("overlapping or gapped draft bindings".into());
        }
        end = next;
    }
    let header = u64::from_le_bytes(a.raw_file_slice()[..8].try_into().unwrap());
    if a.len() != 81 || end as u64 + header + 8 != a.file_size_bytes() as u64 {
        return Err("unexpected Qwen4 DFlash2 weights or trailing data".into());
    }
    Ok(a)
}
