use std::path::Path;

use super::{read_json, Qwen4Config};
use crate::{DType, ShardedSafetensors};

pub struct Qwen4Weights {
    pub archive: ShardedSafetensors,
    pub bytes: u64,
}

impl Qwen4Weights {
    pub fn open(dir: &Path, _: &Qwen4Config) -> Result<Self, String> {
        let quant = read_json(dir, "hf_quant_config.json")?;
        let layers = &quant["quantization"]["quantized_layers"];
        for i in 0..40 {
            let name = format!("model.language_model.layers.{i}.mlp.experts");
            if layers[&name]["quant_algo"] != "NVFP4" || layers[&name]["group_size"] != 16 {
                return Err(format!("{name}: expected group-16 NVFP4"));
            }
        }
        if layers["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"]["quant_algo"] != "FP8" {
            return Err("expected FP8 PLE table".into());
        }
        let archive = ShardedSafetensors::open_dir(dir)?;
        let mut bytes = 0u64;
        visit_text_tensors(|name, dtype, shape| {
            let (_, view) = archive.get(name)?;
            view.expect_dtype(dtype)?;
            view.expect_shape(shape)?;
            if dtype == DType::F32 {
                let scale = f32::from_le_bytes(view.data.try_into().map_err(|_| format!("invalid {name}"))?);
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(format!("invalid scale {name}: {scale}"));
                }
            }
            bytes = bytes.checked_add(view.byte_len() as u64).ok_or("text weight size overflow")?;
            Ok(())
        })?;
        Ok(Self { archive, bytes })
    }
}

/// Enumerate runtime bindings independently of the untrusted index. In
/// particular `input_scale` is a scalar per projection, not per layer.
pub(super) fn visit_text_tensors(mut visit: impl FnMut(&str, DType, &[usize]) -> Result<(), String>) -> Result<(), String> {
    use DType::{BF16, F32, F8E4M3, I64, U8};
    let root = "model.language_model";
    visit("lm_head.weight", BF16, &[248320, 2048])?;
    visit(&format!("{root}.embed_tokens.weight"), BF16, &[248320, 2048])?;
    for i in 0..=40 {
        let layer = format!("{root}.layers.{i}");
        let mixers = if i < 40 {
            vec![format!("{layer}.attn_hyper_connection"), format!("{layer}.mlp_hyper_connection")]
        } else {
            vec![format!("{root}.hyper_connection_mixer")]
        };
        for mixer in mixers {
            visit(&format!("{mixer}.hc_norm.weight"), BF16, &[8192])?;
            visit(&format!("{mixer}.input_mix_weight_down.weight"), BF16, &[256,8192])?;
            visit(&format!("{mixer}.input_mix_weight_up.weight"), BF16, &[8192,256])?;
            if i < 40 {
                visit(&format!("{mixer}.block_inject_weight.weight"), BF16, &[4,8192])?;
            }
        }
        if i == 40 { break; }
        let attention: &[(&str, &[usize])] = if i % 4 == 3 {
            &[("self_attn.q_proj.weight",&[8192,2048]), ("self_attn.k_proj.weight",&[512,2048]),
              ("self_attn.v_proj.weight",&[512,2048]), ("self_attn.o_proj.weight",&[2048,4096]),
              ("self_attn.q_norm.weight",&[256]), ("self_attn.k_norm.weight",&[256]),
              ("self_attn.indexer.index_qk_proj.weight",&[640,2048]),
              ("self_attn.indexer.q_layernorm.weight",&[128]), ("self_attn.indexer.k_layernorm.weight",&[128])]
        } else {
            &[("linear_attn.A_log",&[32]), ("linear_attn.dt_bias",&[32]), ("linear_attn.norm.weight",&[128]),
              ("linear_attn.conv1d.weight",&[8192,1,4]), ("linear_attn.in_proj_qkv.weight",&[8192,2048]),
              ("linear_attn.in_proj_a.weight",&[32,2048]), ("linear_attn.in_proj_b.weight",&[32,2048]),
              ("linear_attn.in_proj_z.weight",&[4096,2048]), ("linear_attn.out_proj.weight",&[2048,4096])]
        };
        for (name, shape) in attention { visit(&format!("{layer}.{name}"), BF16, shape)?; }
        visit(&format!("{layer}.mlp.gate.weight"), BF16, &[256,2048])?;
        visit(&format!("{layer}.mlp.shared_expert_gate.weight"), BF16, &[1,2048])?;
        for (proj, rows, cols) in [("gate_proj",512,2048), ("up_proj",512,2048), ("down_proj",2048,512)] {
            visit(&format!("{layer}.mlp.shared_expert.{proj}.weight"), BF16, &[rows,cols])?;
            for expert in 0..256 {
                let p = format!("{layer}.mlp.experts.{expert}.{proj}");
                visit(&format!("{p}.weight"), U8, &[rows,cols/2])?;
                visit(&format!("{p}.weight_scale"), F8E4M3, &[rows,cols/16])?;
                visit(&format!("{p}.weight_scale_2"), F32, &[])?;
                visit(&format!("{p}.input_scale"), F32, &[])?;
            }
        }
    }
    let ple = format!("{root}.layers.1.ple");
    for (name, shape) in [
        ("key_proj", &[8192,2048][..]), ("value_proj",&[2048,2048]), ("norm_conv",&[8192]),
        ("norm_query",&[8192]), ("norm_key",&[8192]), ("conv1d",&[8192,1,4]),
    ] { visit(&format!("{ple}.{name}.weight"), BF16, shape)?; }
    for (name, n) in [("layer_multipliers",3), ("ngram_heads_offsets",16), ("ngram_heads_vocab_sizes",16)] {
        visit(&format!("{ple}.ple_embedding.{name}"), I64, &[n])?;
    }
    let table = format!("{ple}.ple_embedding.ngram_embedding");
    visit(&format!("{table}.weight_scale"), F32, &[1])?;
    for shard in 0..128 {
        visit(&format!("{table}.shard_{shard}.weight"), F8E4M3, &[1_250_028,128])?;
    }
    Ok(())
}
