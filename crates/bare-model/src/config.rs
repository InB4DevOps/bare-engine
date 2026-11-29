use std::fs;
use std::path::Path;

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub is_varloop: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f32,
    pub rms_norm_eps: f32,
    pub use_value_norm_no_gamma: bool,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub local_layer_ids: Vec<usize>,
    pub sconv_kernel_size: usize,
    pub final_logit_softcapping: f32,
    pub sliding_window_size: usize,
    pub n_layers_per_attn_res_block: usize,
    pub attn_res_normalize_values: bool,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub intermediate_size: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub use_gate_bias: bool,
    pub loop_config: LoopConfig,
}

impl TextConfig {
    pub fn is_local_layer(&self, layer: usize) -> bool {
        self.local_layer_ids.contains(&layer)
    }

    pub fn is_loop_layer(&self, layer: usize) -> bool {
        layer >= self.loop_config.core_start && layer < self.loop_config.core_end
    }

    pub fn effective_num_layers(&self) -> usize {
        let core_len = self.loop_config.core_end - self.loop_config.core_start;
        self.loop_config.core_start
            + core_len * self.loop_config.num_passes
            + (self.num_hidden_layers - self.loop_config.core_end)
    }

    pub fn effective_to_physical(&self, eff: usize) -> (usize, usize) {
        let cs = self.loop_config.core_start;
        let ce = self.loop_config.core_end;
        let core_len = ce - cs;
        let total_core_eff = core_len * self.loop_config.num_passes;

        if eff < cs {
            (eff, 0)
        } else if eff < cs + total_core_eff {
            let rel = eff - cs;
            (cs + (rel % core_len), rel / core_len)
        } else {
            (ce + (eff - cs - total_core_eff), 0)
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct MtpConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub local_layer_ids: Vec<usize>,
    pub sliding_window_size: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    pub markov_head_type: String,
    pub target_layer_ids: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    pub text_hidden_size: usize,
    pub temporal_patch_size: usize,
    pub native_patch_size: usize,
    pub adapter_merge_size: usize,
    pub projection_hidden_dim: usize,
    pub projector_bias: bool,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub mlp_ratio: f32,
    pub posemb_grid_size: usize,
    pub layer_norm_eps: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InklingModelConfig {
    pub eos_token_id: u32,
    pub text_config: TextConfig,
    pub mtp_config: MtpConfig,
    #[serde(default)]
    pub vision_config: Option<VisionConfig>,
}

impl InklingModelConfig {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        serde_json::from_str(&text)
            .map_err(|e| format!("failed to parse {}: {e}", path.display()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertQuantKind {
    Nvfp4,
    Mxfp8,
    Bf16,
}

#[derive(Debug, Clone, Deserialize)]
struct ParameterGroup {
    pub compute_dtype: String,
    #[serde(default)]
    pub tensors: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct ModelQuantSection {
    #[serde(default)]
    pub parameter_groups: Vec<ParameterGroup>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct QuantConfig {
    model: ModelQuantSection,
}

impl QuantConfig {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        serde_json::from_str(&text)
            .map_err(|e| format!("failed to parse {}: {e}", path.display()))
    }

    pub fn expert_quant_kind(&self, layer: usize) -> ExpertQuantKind {
        let needle = format!("model.llm.layers.{layer}.mlp.experts.w13_weight");
        for grp in &self.model.parameter_groups {
            if grp.tensors.iter().any(|t| t == &needle) {
                return match grp.compute_dtype.as_str() {
                    "nvfp4" => ExpertQuantKind::Nvfp4,
                    "mxfp8" => ExpertQuantKind::Mxfp8,
                    _ => ExpertQuantKind::Bf16,
                };
            }
        }
        ExpertQuantKind::Bf16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_layer_mapping_matches_48() {
        let cfg = TextConfig {
            hidden_size: 2304,
            num_hidden_layers: 24,
            vocab_size: 201024,
            unpadded_vocab_size: 200058,
            num_attention_heads: 24,
            num_key_value_heads: 8,
            head_dim: 128,
            d_rel: 16,
            rel_extent: 1024,
            log_scaling_n_floor: 8192,
            log_scaling_alpha: 0.1,
            rms_norm_eps: 1e-6,
            use_value_norm_no_gamma: true,
            qk_l2_clip_threshold: 22.627417,
            rel_l2_clip_threshold: 8.0,
            local_layer_ids: (0..24).filter(|i| i % 6 != 5).collect(),
            sconv_kernel_size: 4,
            final_logit_softcapping: 30.0,
            sliding_window_size: 1024,
            n_layers_per_attn_res_block: 6,
            attn_res_normalize_values: true,
            n_routed_experts: 128,
            num_experts_per_tok: 8,
            intermediate_size: 1152,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            route_scale: 8.0,
            use_gate_bias: true,
            loop_config: LoopConfig {
                core_start: 6,
                core_end: 18,
                num_passes: 3,
                gate_rank: 64,
                is_varloop: false,
            },
        };
        assert_eq!(cfg.effective_num_layers(), 48);
        assert_eq!(cfg.effective_to_physical(5), (5, 0));
        assert_eq!(cfg.effective_to_physical(6), (6, 0));
        assert_eq!(cfg.effective_to_physical(18), (6, 1));
        assert_eq!(cfg.effective_to_physical(30), (6, 2));
        assert_eq!(cfg.effective_to_physical(41), (17, 2));
        assert_eq!(cfg.effective_to_physical(42), (18, 0));
        assert_eq!(cfg.effective_to_physical(47), (23, 0));
    }
}
