use bare_runtime::comm::ShardConfig;

use crate::config::{ExpertQuantKind, InklingModelConfig, MtpConfig, QuantConfig};
use crate::safetensors::{DType, SafetensorsArchive, TensorView};

fn get_checked<'a>(
    archive: &'a SafetensorsArchive,
    name: &str,
    dtype: DType,
    shape: &[usize],
) -> Result<TensorView<'a>, String> {
    let view = archive.get(name)?;
    view.expect_dtype(dtype)?;
    view.expect_shape(shape)?;
    Ok(view)
}

#[derive(Clone, Copy)]
pub enum SconvWeights<'a> {
    Static {
        weight: TensorView<'a>,
    },
    Dynamic {
        static_w: TensorView<'a>,
        weight_proj: TensorView<'a>,
    },
}

impl<'a> SconvWeights<'a> {
    pub fn byte_len(&self) -> usize {
        match self {
            SconvWeights::Static { weight } => weight.byte_len(),
            SconvWeights::Dynamic {
                static_w,
                weight_proj,
            } => static_w.byte_len() + weight_proj.byte_len(),
        }
    }
}

#[derive(Clone, Copy)]
pub enum AttnNormWeights<'a> {
    Shared(TensorView<'a>),
    Split {
        q: TensorView<'a>,
        k: TensorView<'a>,
        v: TensorView<'a>,
    },
}

impl<'a> AttnNormWeights<'a> {
    pub fn byte_len(&self) -> usize {
        match self {
            AttnNormWeights::Shared(w) => w.byte_len(),
            AttnNormWeights::Split { q, k, v } => q.byte_len() + k.byte_len() + v.byte_len(),
        }
    }
}

#[derive(Clone, Copy)]
pub struct ControllerWeights<'a> {
    pub down_weight: TensorView<'a>,
    pub forget_weight: TensorView<'a>,
    pub gain_weight: TensorView<'a>,
}

impl<'a> ControllerWeights<'a> {
    fn bind(
        archive: &'a SafetensorsArchive,
        prefix: &str,
        hidden: usize,
        rank: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            down_weight: get_checked(
                archive,
                &format!("{prefix}.down_weight"),
                DType::BF16,
                &[rank, 2 * hidden],
            )?,
            forget_weight: get_checked(
                archive,
                &format!("{prefix}.forget_weight"),
                DType::BF16,
                &[hidden, rank],
            )?,
            gain_weight: get_checked(
                archive,
                &format!("{prefix}.gain_weight"),
                DType::BF16,
                &[hidden, rank],
            )?,
        })
    }

    pub fn byte_len(&self) -> usize {
        self.down_weight.byte_len() + self.forget_weight.byte_len() + self.gain_weight.byte_len()
    }
}

#[derive(Clone, Copy)]
pub struct LayerControllers<'a> {
    pub attn: ControllerWeights<'a>,
    pub mlp: ControllerWeights<'a>,
    pub k: ControllerWeights<'a>,
    pub v: ControllerWeights<'a>,
}

impl<'a> LayerControllers<'a> {
    pub fn byte_len(&self) -> usize {
        self.attn.byte_len() + self.mlp.byte_len() + self.k.byte_len() + self.v.byte_len()
    }
}

#[derive(Clone, Copy)]
pub enum ExpertWeights<'a> {
    Nvfp4 {
        w13_weight: TensorView<'a>,
        w13_scale: TensorView<'a>,
        w13_amax: TensorView<'a>,
        w13_outer_scale_denom: TensorView<'a>,
        w2_weight: TensorView<'a>,
        w2_scale: TensorView<'a>,
        w2_amax: TensorView<'a>,
        w2_outer_scale_denom: TensorView<'a>,
    },
    Mxfp8 {
        w13_weight: TensorView<'a>,
        w13_scale: TensorView<'a>,
        w2_weight: TensorView<'a>,
        w2_scale: TensorView<'a>,
    },
}

impl<'a> ExpertWeights<'a> {
    pub fn byte_len(&self) -> usize {
        match self {
            ExpertWeights::Nvfp4 {
                w13_weight,
                w13_scale,
                w13_amax,
                w13_outer_scale_denom,
                w2_weight,
                w2_scale,
                w2_amax,
                w2_outer_scale_denom,
            } => {
                w13_weight.byte_len()
                    + w13_scale.byte_len()
                    + w13_amax.byte_len()
                    + w13_outer_scale_denom.byte_len()
                    + w2_weight.byte_len()
                    + w2_scale.byte_len()
                    + w2_amax.byte_len()
                    + w2_outer_scale_denom.byte_len()
            }
            ExpertWeights::Mxfp8 {
                w13_weight,
                w13_scale,
                w2_weight,
                w2_scale,
            } => {
                w13_weight.byte_len()
                    + w13_scale.byte_len()
                    + w2_weight.byte_len()
                    + w2_scale.byte_len()
            }
        }
    }
}

pub struct LayerWeights<'a> {
    pub attn_norm: AttnNormWeights<'a>,
    pub attn_sconv: TensorView<'a>,
    pub wq_du: TensorView<'a>,
    pub wk_dv: TensorView<'a>,
    pub wv_dv: TensorView<'a>,
    pub wr_du: TensorView<'a>,
    pub wo_ud: TensorView<'a>,
    pub gate_attn: TensorView<'a>,
    pub attn_sink_proj: TensorView<'a>,
    pub k_sconv: SconvWeights<'a>,
    pub v_sconv: SconvWeights<'a>,
    pub q_l2_clip: TensorView<'a>,
    pub rel_l2_clip: TensorView<'a>,
    pub rel_logits_proj: TensorView<'a>,
    pub mlp_norm: TensorView<'a>,
    pub mlp_sconv: TensorView<'a>,
    pub gate_weight: TensorView<'a>,
    pub gate_bias: Option<TensorView<'a>>,
    pub experts: ExpertWeights<'a>,
    pub controllers: Option<LayerControllers<'a>>,
}

impl<'a> LayerWeights<'a> {
    pub fn byte_len(&self) -> usize {
        self.attn_norm.byte_len()
            + self.attn_sconv.byte_len()
            + self.wq_du.byte_len()
            + self.wk_dv.byte_len()
            + self.wv_dv.byte_len()
            + self.wr_du.byte_len()
            + self.wo_ud.byte_len()
            + self.gate_attn.byte_len()
            + self.attn_sink_proj.byte_len()
            + self.k_sconv.byte_len()
            + self.v_sconv.byte_len()
            + self.q_l2_clip.byte_len()
            + self.rel_l2_clip.byte_len()
            + self.rel_logits_proj.byte_len()
            + self.mlp_norm.byte_len()
            + self.mlp_sconv.byte_len()
            + self.gate_weight.byte_len()
            + self.gate_bias.map_or(0, |b| b.byte_len())
            + self.experts.byte_len()
            + self.controllers.map_or(0, |c| c.byte_len())
    }
}

pub struct AttnResWeights<'a> {
    pub attn_queries: Vec<TensorView<'a>>,
    pub mlp_queries: Vec<TensorView<'a>>,
    pub output_query: TensorView<'a>,
}

pub struct InklingTextWeights<'a> {
    pub shard: ShardConfig,
    pub embed: TensorView<'a>,
    pub embed_norm: TensorView<'a>,
    pub layers: Vec<LayerWeights<'a>>,
    pub norm: TensorView<'a>,
    pub unembed: TensorView<'a>,
    pub attn_res: AttnResWeights<'a>,
    pub middle_cycle_cross_pass_queries: TensorView<'a>,
    pub middle_cycle_cross_pass_kv_queries: TensorView<'a>,
    pub total_bytes: usize,
    pub tensor_count: usize,
}

impl<'a> InklingTextWeights<'a> {
    pub fn bind(
        archive: &'a SafetensorsArchive,
        cfg: &InklingModelConfig,
        quant: &QuantConfig,
        shard: ShardConfig,
    ) -> Result<Self, String> {
        let tc = &cfg.text_config;
        let h = tc.hidden_size;
        let q_dim = tc.num_attention_heads * tc.head_dim;
        let kv_dim = tc.num_key_value_heads * tc.head_dim;
        let r_dim = tc.num_attention_heads * tc.d_rel;
        let k_sconv = tc.sconv_kernel_size;
        let n_exp = tc.n_routed_experts;
        let inter = tc.intermediate_size;

        let embed = get_checked(archive, "model.llm.embed.weight", DType::BF16, &[tc.vocab_size, h])?;
        let embed_norm = get_checked(archive, "model.llm.embed_norm.weight", DType::BF16, &[h])?;
        let norm = get_checked(archive, "model.llm.norm.weight", DType::BF16, &[h])?;
        let unembed = archive.sharded_view("model.llm.unembed.weight", shard)?;
        unembed.expect_dtype(DType::BF16)?;
        unembed.expect_shape(&[tc.vocab_size, h])?;

        let middle_cycle_cross_pass_queries = get_checked(
            archive,
            "model.llm.middle_cycle_cross_pass_queries",
            DType::F32,
            &[tc.num_hidden_layers, h],
        )?;
        let middle_cycle_cross_pass_kv_queries = get_checked(
            archive,
            "model.llm.middle_cycle_cross_pass_kv_queries",
            DType::F32,
            &[tc.num_hidden_layers, h],
        )?;

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        let mut tensor_count = 6usize;

        for l in 0..tc.num_hidden_layers {
            let p = format!("model.llm.layers.{l}");
            let is_local = tc.is_local_layer(l);

            let attn_norm = if is_local {
                tensor_count += 1;
                AttnNormWeights::Shared(get_checked(
                    archive,
                    &format!("{p}.attn_norm.weight"),
                    DType::BF16,
                    &[h],
                )?)
            } else {
                tensor_count += 3;
                AttnNormWeights::Split {
                    q: get_checked(archive, &format!("{p}.q_input_norm.weight"), DType::BF16, &[h])?,
                    k: get_checked(archive, &format!("{p}.k_input_norm.weight"), DType::BF16, &[h])?,
                    v: get_checked(archive, &format!("{p}.v_input_norm.weight"), DType::BF16, &[h])?,
                }
            };

            let (k_sconv_w, v_sconv_w) = if is_local {
                tensor_count += 2;
                (
                    SconvWeights::Static {
                        weight: get_checked(
                            archive,
                            &format!("{p}.attn.k_sconv.weight"),
                            DType::BF16,
                            &[kv_dim, 1, k_sconv],
                        )?,
                    },
                    SconvWeights::Static {
                        weight: get_checked(
                            archive,
                            &format!("{p}.attn.v_sconv.weight"),
                            DType::BF16,
                            &[kv_dim, 1, k_sconv],
                        )?,
                    },
                )
            } else {
                tensor_count += 4;
                (
                    SconvWeights::Dynamic {
                        static_w: get_checked(
                            archive,
                            &format!("{p}.attn.k_sconv.static_w"),
                            DType::BF16,
                            &[k_sconv, kv_dim],
                        )?,
                        weight_proj: get_checked(
                            archive,
                            &format!("{p}.attn.k_sconv.weight_proj"),
                            DType::BF16,
                            &[32, h],
                        )?,
                    },
                    SconvWeights::Dynamic {
                        static_w: get_checked(
                            archive,
                            &format!("{p}.attn.v_sconv.static_w"),
                            DType::BF16,
                            &[k_sconv, kv_dim],
                        )?,
                        weight_proj: get_checked(
                            archive,
                            &format!("{p}.attn.v_sconv.weight_proj"),
                            DType::BF16,
                            &[32, h],
                        )?,
                    },
                )
            };

            let experts = match quant.expert_quant_kind(l) {
                ExpertQuantKind::Nvfp4 => {
                    tensor_count += 8;
                    ExpertWeights::Nvfp4 {
                        w13_weight: archive.sharded_view(
                            &format!("{p}.mlp.experts.w13_weight"),
                            shard,
                        )?,
                        w13_scale: archive.sharded_view(
                            &format!("{p}.mlp.experts.w13_weight_scale"),
                            shard,
                        )?,
                        w13_amax: archive.sharded_view(
                            &format!("{p}.mlp.experts.w13_weight_amax"),
                            shard,
                        )?,
                        w13_outer_scale_denom: get_checked(
                            archive,
                            &format!("{p}.mlp.experts.w13_weight_outer_scale_denominator"),
                            DType::F32,
                            &[1],
                        )?,
                        w2_weight: archive.sharded_view(
                            &format!("{p}.mlp.experts.w2_weight"),
                            shard,
                        )?,
                        w2_scale: archive.sharded_view(
                            &format!("{p}.mlp.experts.w2_weight_scale"),
                            shard,
                        )?,
                        w2_amax: archive.sharded_view(
                            &format!("{p}.mlp.experts.w2_weight_amax"),
                            shard,
                        )?,
                        w2_outer_scale_denom: get_checked(
                            archive,
                            &format!("{p}.mlp.experts.w2_weight_outer_scale_denominator"),
                            DType::F32,
                            &[1],
                        )?,
                    }
                }
                ExpertQuantKind::Mxfp8 => {
                    tensor_count += 4;
                    let w13_weight =
                        archive.sharded_view(&format!("{p}.mlp.experts.w13_weight"), shard)?;
                    w13_weight.expect_dtype(DType::F8E4M3)?;
                    w13_weight.expect_shape(&[n_exp, 2 * inter, h])?;
                    let w13_scale =
                        archive.sharded_view(&format!("{p}.mlp.experts.w13_weight_scale"), shard)?;
                    w13_scale.expect_dtype(DType::U8)?;
                    w13_scale.expect_shape(&[n_exp, 2 * inter, h / 32])?;
                    let w2_weight =
                        archive.sharded_view(&format!("{p}.mlp.experts.w2_weight"), shard)?;
                    w2_weight.expect_dtype(DType::F8E4M3)?;
                    w2_weight.expect_shape(&[n_exp, h, inter])?;
                    let w2_scale =
                        archive.sharded_view(&format!("{p}.mlp.experts.w2_weight_scale"), shard)?;
                    w2_scale.expect_dtype(DType::U8)?;
                    w2_scale.expect_shape(&[n_exp, h, inter / 32])?;
                    ExpertWeights::Mxfp8 {
                        w13_weight,
                        w13_scale,
                        w2_weight,
                        w2_scale,
                    }
                }
                ExpertQuantKind::Bf16 => {
                    return Err(format!("layer {l}: unexpected BF16 experts in Inkling-2-Mini"));
                }
            };

            if let ExpertWeights::Nvfp4 {
                w13_weight,
                w13_scale,
                w13_amax,
                w2_weight,
                w2_scale,
                w2_amax,
                ..
            } = &experts
            {
                w13_weight.expect_dtype(DType::U8)?;
                w13_weight.expect_shape(&[n_exp, 2 * inter, h / 2])?;
                w13_scale.expect_dtype(DType::F8E4M3)?;
                w13_scale.expect_shape(&[n_exp, 2 * inter, h / 16])?;
                w13_amax.expect_dtype(DType::F32)?;
                w13_amax.expect_shape(&[n_exp])?;
                w2_weight.expect_dtype(DType::U8)?;
                w2_weight.expect_shape(&[n_exp, h, inter / 2])?;
                w2_scale.expect_dtype(DType::F8E4M3)?;
                w2_scale.expect_shape(&[n_exp, h, inter / 16])?;
                w2_amax.expect_dtype(DType::F32)?;
                w2_amax.expect_shape(&[n_exp])?;
            }

            let controllers = if tc.is_loop_layer(l) {
                tensor_count += 12;
                let r = tc.loop_config.gate_rank;
                Some(LayerControllers {
                    attn: ControllerWeights::bind(archive, &format!("{p}.controllers.attn"), h, r)?,
                    mlp: ControllerWeights::bind(archive, &format!("{p}.controllers.mlp"), h, r)?,
                    k: ControllerWeights::bind(archive, &format!("{p}.controllers.k"), h, r)?,
                    v: ControllerWeights::bind(archive, &format!("{p}.controllers.v"), h, r)?,
                })
            } else {
                None
            };

            let gate_bias = if tc.use_gate_bias {
                tensor_count += 1;
                Some(get_checked(
                    archive,
                    &format!("{p}.mlp.gate.bias"),
                    DType::F32,
                    &[n_exp],
                )?)
            } else {
                None
            };

            // 15 common per-layer tensors
            tensor_count += 15;
            layers.push(LayerWeights {
                attn_norm,
                attn_sconv: get_checked(
                    archive,
                    &format!("{p}.attn_sconv.weight"),
                    DType::BF16,
                    &[h, 1, k_sconv],
                )?,
                wq_du: get_checked(
                    archive,
                    &format!("{p}.attn.wq_du.weight"),
                    DType::BF16,
                    &[q_dim, h],
                )?,
                wk_dv: get_checked(
                    archive,
                    &format!("{p}.attn.wk_dv.weight"),
                    DType::BF16,
                    &[kv_dim, h],
                )?,
                wv_dv: get_checked(
                    archive,
                    &format!("{p}.attn.wv_dv.weight"),
                    DType::BF16,
                    &[kv_dim, h],
                )?,
                wr_du: get_checked(
                    archive,
                    &format!("{p}.attn.wr_du.weight"),
                    DType::BF16,
                    &[r_dim, h],
                )?,
                wo_ud: get_checked(
                    archive,
                    &format!("{p}.attn.wo_ud.weight"),
                    DType::BF16,
                    &[h, q_dim],
                )?,
                gate_attn: get_checked(
                    archive,
                    &format!("{p}.attn.gate_attn.weight"),
                    DType::BF16,
                    &[q_dim, h],
                )?,
                attn_sink_proj: get_checked(
                    archive,
                    &format!("{p}.attn.attn_sink_proj.weight"),
                    DType::BF16,
                    &[tc.num_attention_heads, h],
                )?,
                k_sconv: k_sconv_w,
                v_sconv: v_sconv_w,
                q_l2_clip: get_checked(
                    archive,
                    &format!("{p}.attn.q_l2_clip.scale"),
                    DType::BF16,
                    &[tc.num_attention_heads, tc.head_dim],
                )?,
                rel_l2_clip: get_checked(
                    archive,
                    &format!("{p}.attn.rel_l2_clip.scale"),
                    DType::BF16,
                    &[tc.num_attention_heads, tc.d_rel],
                )?,
                rel_logits_proj: get_checked(
                    archive,
                    &format!("{p}.attn.rel_logits_proj.proj"),
                    DType::BF16,
                    &[tc.d_rel, tc.rel_extent],
                )?,
                mlp_norm: get_checked(
                    archive,
                    &format!("{p}.mlp_norm.weight"),
                    DType::BF16,
                    &[h],
                )?,
                mlp_sconv: get_checked(
                    archive,
                    &format!("{p}.mlp_sconv.weight"),
                    DType::BF16,
                    &[h, 1, k_sconv],
                )?,
                gate_weight: get_checked(
                    archive,
                    &format!("{p}.mlp.gate.weight"),
                    DType::BF16,
                    &[n_exp, h],
                )?,
                gate_bias,
                experts,
                controllers,
            });
        }

        let mut attn_queries = Vec::with_capacity(tc.num_hidden_layers.saturating_sub(1));
        let mut mlp_queries = Vec::with_capacity(tc.num_hidden_layers);
        for l in 0..tc.num_hidden_layers.saturating_sub(1) {
            let aq = archive.get(&format!("model.llm.attn_res.attn_queries.{l}"))?;
            aq.expect_dtype(DType::F32)?;
            if aq.meta.shape.as_slice() != [h] && aq.meta.shape.as_slice() != [tc.loop_config.num_passes, h] {
                return Err(format!(
                    "unexpected shape for attn_queries.{l}: {:?}",
                    aq.meta.shape
                ));
            }
            attn_queries.push(aq);
            tensor_count += 1;
        }
        for l in 0..tc.num_hidden_layers {
            mlp_queries.push(get_checked(
                archive,
                &format!("model.llm.attn_res.mlp_queries.{l}"),
                DType::F32,
                &[h],
            )?);
            tensor_count += 1;
        }
        let output_query = get_checked(
            archive,
            "model.llm.attn_res.output_query",
            DType::F32,
            &[h],
        )?;
        tensor_count += 1;

        let attn_res = AttnResWeights {
            attn_queries,
            mlp_queries,
            output_query,
        };

        let mut total_bytes = embed.byte_len()
            + embed_norm.byte_len()
            + norm.byte_len()
            + unembed.byte_len()
            + middle_cycle_cross_pass_queries.byte_len()
            + middle_cycle_cross_pass_kv_queries.byte_len()
            + attn_res.output_query.byte_len();
        for l in &layers {
            total_bytes += l.byte_len();
        }
        for q in &attn_res.attn_queries {
            total_bytes += q.byte_len();
        }
        for q in &attn_res.mlp_queries {
            total_bytes += q.byte_len();
        }

        Ok(Self {
            shard,
            embed,
            embed_norm,
            layers,
            norm,
            unembed,
            attn_res,
            middle_cycle_cross_pass_queries,
            middle_cycle_cross_pass_kv_queries,
            total_bytes,
            tensor_count,
        })
    }
}

pub struct DsparkLayerWeights<'a> {
    pub dflare_norm: TensorView<'a>,
    pub input_layernorm: TensorView<'a>,
    pub post_attention_layernorm: TensorView<'a>,
    pub q_proj: TensorView<'a>,
    pub k_proj: TensorView<'a>,
    pub k_proj_ctx: TensorView<'a>,
    pub v_proj: TensorView<'a>,
    pub v_proj_ctx: TensorView<'a>,
    pub o_proj: TensorView<'a>,
    pub q_norm: TensorView<'a>,
    pub k_norm: TensorView<'a>,
    pub k_norm_ctx: TensorView<'a>,
    pub gate_proj: TensorView<'a>,
    pub up_proj: TensorView<'a>,
    pub down_proj: TensorView<'a>,
}

pub struct MarkovHeadWeights<'a> {
    pub dflare_norm: TensorView<'a>,
    pub rnn_proj_weight: TensorView<'a>,
    pub rnn_proj_bias: TensorView<'a>,
    pub hidden_out_weight: TensorView<'a>,
    pub hidden_out_bias: TensorView<'a>,
    pub markov_w1: TensorView<'a>,
}

pub struct DsparkWeights<'a> {
    pub fuse_weight: TensorView<'a>,
    pub mask_embed: TensorView<'a>,
    pub norm: TensorView<'a>,
    pub layers: Vec<DsparkLayerWeights<'a>>,
    pub markov_head: MarkovHeadWeights<'a>,
    pub total_bytes: usize,
    pub tensor_count: usize,
}

impl<'a> DsparkWeights<'a> {
    pub fn bind(
        archive: &'a SafetensorsArchive,
        cfg: &MtpConfig,
        vocab_size: usize,
    ) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let mr = cfg.markov_rank;

        let fuse_weight = get_checked(
            archive,
            "fuse_weight",
            DType::BF16,
            &[cfg.target_layer_ids.len(), cfg.target_layer_ids.len()],
        )?;
        let mask_embed = get_checked(archive, "mask_embed", DType::BF16, &[h])?;
        let norm = get_checked(archive, "norm.weight", DType::BF16, &[h])?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            layers.push(DsparkLayerWeights {
                dflare_norm: get_checked(archive, &format!("{p}.dflare_norm.weight"), DType::BF16, &[h])?,
                input_layernorm: get_checked(archive, &format!("{p}.input_layernorm.weight"), DType::BF16, &[h])?,
                post_attention_layernorm: get_checked(archive, &format!("{p}.post_attention_layernorm.weight"), DType::BF16, &[h])?,
                q_proj: get_checked(archive, &format!("{p}.self_attn.q_proj.weight"), DType::BF16, &[q_dim, h])?,
                k_proj: get_checked(archive, &format!("{p}.self_attn.k_proj.weight"), DType::BF16, &[kv_dim, h])?,
                k_proj_ctx: get_checked(archive, &format!("{p}.self_attn.k_proj_ctx.weight"), DType::BF16, &[kv_dim, h])?,
                v_proj: get_checked(archive, &format!("{p}.self_attn.v_proj.weight"), DType::BF16, &[kv_dim, h])?,
                v_proj_ctx: get_checked(archive, &format!("{p}.self_attn.v_proj_ctx.weight"), DType::BF16, &[kv_dim, h])?,
                o_proj: get_checked(archive, &format!("{p}.self_attn.o_proj.weight"), DType::BF16, &[h, q_dim])?,
                q_norm: get_checked(archive, &format!("{p}.self_attn.q_norm.weight"), DType::BF16, &[cfg.head_dim])?,
                k_norm: get_checked(archive, &format!("{p}.self_attn.k_norm.weight"), DType::BF16, &[cfg.head_dim])?,
                k_norm_ctx: get_checked(archive, &format!("{p}.self_attn.k_norm_ctx.weight"), DType::BF16, &[cfg.head_dim])?,
                gate_proj: get_checked(archive, &format!("{p}.mlp.gate_proj.weight"), DType::BF16, &[inter, h])?,
                up_proj: get_checked(archive, &format!("{p}.mlp.up_proj.weight"), DType::BF16, &[inter, h])?,
                down_proj: get_checked(archive, &format!("{p}.mlp.down_proj.weight"), DType::BF16, &[h, inter])?,
            });
        }

        let markov_head = MarkovHeadWeights {
            dflare_norm: get_checked(archive, "markov_head.dflare_norm.weight", DType::BF16, &[h])?,
            rnn_proj_weight: get_checked(archive, "markov_head.rnn_proj.weight", DType::BF16, &[3 * mr, 2 * h + 2 * mr])?,
            rnn_proj_bias: get_checked(archive, "markov_head.rnn_proj.bias", DType::BF16, &[3 * mr])?,
            hidden_out_weight: get_checked(archive, "markov_head.hidden_out.weight", DType::BF16, &[h, mr])?,
            hidden_out_bias: get_checked(archive, "markov_head.hidden_out.bias", DType::BF16, &[h])?,
            markov_w1: get_checked(archive, "markov_head.markov_w1.weight", DType::BF16, &[vocab_size, mr])?,
        };

        let mut total_bytes = fuse_weight.byte_len()
            + mask_embed.byte_len()
            + norm.byte_len()
            + markov_head.dflare_norm.byte_len()
            + markov_head.rnn_proj_weight.byte_len()
            + markov_head.rnn_proj_bias.byte_len()
            + markov_head.hidden_out_weight.byte_len()
            + markov_head.hidden_out_bias.byte_len()
            + markov_head.markov_w1.byte_len();

        for l in &layers {
            total_bytes += l.dflare_norm.byte_len()
                + l.input_layernorm.byte_len()
                + l.post_attention_layernorm.byte_len()
                + l.q_proj.byte_len()
                + l.k_proj.byte_len()
                + l.k_proj_ctx.byte_len()
                + l.v_proj.byte_len()
                + l.v_proj_ctx.byte_len()
                + l.o_proj.byte_len()
                + l.q_norm.byte_len()
                + l.k_norm.byte_len()
                + l.k_norm_ctx.byte_len()
                + l.gate_proj.byte_len()
                + l.up_proj.byte_len()
                + l.down_proj.byte_len();
        }

        let tensor_count = 3 + layers.len() * 15 + 6;
        Ok(Self {
            fuse_weight,
            mask_embed,
            norm,
            layers,
            markov_head,
            total_bytes,
            tensor_count,
        })
    }
}
