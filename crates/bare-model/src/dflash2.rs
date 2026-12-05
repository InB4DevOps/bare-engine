use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use bare_cuda::dflash2_kernels::Dflash2Kernels;
use bare_cuda::dspark_kernels::DsparkKernels;
use bare_cuda::{CudaError, CudaGraphExec, DeviceBuffer};
use bare_runtime::arena::{UnifiedArena, DEFAULT_ARENA_ALIGN};
use bare_runtime::mem_guard::MemoryGuard;
use serde::Deserialize;

use crate::engine::InklingEngine;
use crate::safetensors::{SafetensorsArchive, TensorView};
use crate::sampling::{logits_to_probs, sample_from_probs, Rng, SamplingParams};

const CTX_PREFILL_BATCH: usize = 1024;
const TOPK_CHUNKS: usize = 64;
const TOP_K: usize = 16;
pub(crate) const DFLASH_UPLOAD_SLAB_BYTES: usize = 4 << 20;

#[derive(Debug, Clone, Deserialize)]
struct RawRopeParams {
    rope_type: Option<String>,
    rope_theta: f32,
}

#[derive(Debug, Clone, Deserialize)]
struct RawDflashSubConfig {
    block_size: usize,
    conv_group_size: usize,
    conv_kernel_size: usize,
    #[serde(default)]
    final_logit_softcapping: f32,
    mask_token_id: u32,
    selector_rank: usize,
    selector_top_k: usize,
    target_layer_ids: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawDflash2Config {
    is_causal: Option<bool>,
    hidden_act: Option<String>,
    attention_bias: Option<bool>,
    #[serde(default)]
    layer_types: Vec<String>,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f32,
    rope_parameters: RawRopeParams,
    sliding_window: usize,
    vocab_size: usize,
    dflash_config: RawDflashSubConfig,
}

#[derive(Debug, Clone)]
pub struct DFlash2Config {
    qwen_attention_supported: bool,
    qwen_bias_free_swiglu: bool,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub vocab_size: usize,
    pub block_size: usize,
    pub conv_group_size: usize,
    pub final_logit_softcapping: f32,
    pub mask_token_id: u32,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layer_ids: Vec<usize>,
    conv_kernel_size: usize,
}

#[test]
fn tensor_upload_reads_bounded_slabs_at_the_tensor_offset() {
    let path = std::env::temp_dir().join(format!("dflash-upload-{}", std::process::id()));
    let data: Vec<u8> = (0..35).collect();
    std::fs::write(&path, &data).unwrap();
    let file = File::open(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let mut copies = Vec::new();
    upload_tensor_slabs(&file, 3, 25, &mut [0; 8], |offset, slab| {
        copies.push((offset, slab.to_vec()));
        Ok(())
    })
    .unwrap();
    assert_eq!(
        copies,
        vec![
            (0, data[3..11].to_vec()),
            (8, data[11..19].to_vec()),
            (16, data[19..27].to_vec()),
            (24, data[27..28].to_vec()),
        ]
    );
}

#[test]
fn qwen_dflash_config_accepts_five_taps_without_softcap() {
    let raw: RawDflash2Config =
        serde_json::from_str(include_str!("qwen35/fixtures/dflash2-config.json")).unwrap();
    assert_eq!(raw.dflash_config.target_layer_ids, [5, 19, 33, 47, 61]);
    assert_eq!(raw.dflash_config.final_logit_softcapping, 0.);
}

#[test]
#[ignore = "requires the pinned BARE_QWEN35_DFLASH2 checkpoint"]
fn qwen_dflash_rejects_unsupported_attention_semantics() {
    let source = std::path::PathBuf::from(std::env::var_os("BARE_QWEN35_DFLASH2").unwrap());
    let archive = SafetensorsArchive::open(source.join("model.safetensors")).unwrap();
    let temp = std::env::temp_dir().join(format!("qwen-dflash-config-{}", std::process::id()));
    std::fs::create_dir(&temp).unwrap();
    for (field, invalid) in [
        ("/hidden_act", serde_json::json!("gelu")),
        ("/attention_bias", serde_json::json!(true)),
        ("/is_causal", serde_json::json!(true)),
        ("/layer_types/2", serde_json::json!("full_attention")),
        ("/rope_parameters/rope_type", serde_json::json!("linear")),
    ] {
        let mut cfg: serde_json::Value =
            serde_json::from_str(include_str!("qwen35/fixtures/dflash2-config.json")).unwrap();
        *cfg.pointer_mut(field).unwrap() = invalid;
        std::fs::write(temp.join("config.json"), cfg.to_string()).unwrap();
        let config = DFlash2Config::from_dir(&temp).unwrap();
        assert!(config.validate_qwen(&archive).is_err(), "accepted {field}");
    }
    std::fs::remove_file(temp.join("config.json")).unwrap();
    std::fs::remove_dir(temp).unwrap();
}

impl DFlash2Config {
    pub(crate) fn arena_bytes(
        &self,
        archive: &SafetensorsArchive,
        capacity: usize,
        valid_vocab_size: usize,
    ) -> usize {
        let kv_dim = self.num_key_value_heads * self.head_dim;
        archive.file_size_bytes()
            + self.num_hidden_layers * 2 * capacity * kv_dim * 2
            + self.block_size * valid_vocab_size * 4
            + (48 << 20)
            + (archive.len() + 48) * DEFAULT_ARENA_ALIGN
    }

    pub(crate) fn validate_qwen(&self, archive: &SafetensorsArchive) -> Result<(), String> {
        if !self.qwen_bias_free_swiglu {
            return Err("Qwen DFlash2 requires hidden_act=silu and attention_bias=false".into());
        }
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        if (h, inter, self.vocab_size, self.num_hidden_layers) != (5120, 17408, 248320, 5)
            || (
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
            ) != (32, 8, 128)
            || (self.block_size, self.mask_token_id, self.sliding_window) != (8, 248070, 2048)
            || (
                self.conv_group_size,
                self.conv_kernel_size,
                self.selector_rank,
                self.selector_top_k,
            ) != (16, 2, 256, 16)
            || !self.qwen_attention_supported
            || self.final_logit_softcapping != 0.
            || self.target_layer_ids != [5, 19, 33, 47, 61]
            || self.rope_theta != 10_000_000.
            || self.rms_norm_eps != 1e-6
        {
            return Err("unsupported Qwen3.8-27B DFlash2 configuration".into());
        }
        let check = |name: &str, shape: &[usize]| {
            let view = archive.get(name)?;
            view.expect_dtype(crate::DType::BF16)?;
            view.expect_shape(shape)
        };
        check("fc.weight", &[h, h * self.target_layer_ids.len()])?;
        for name in ["norm.weight", "hidden_norm.weight"] {
            check(name, &[h])?;
        }
        check("candidate_selector.hidden_projection.weight", &[256, h])?;
        for cb in ["predecessor_codebook", "successor_codebook"] {
            check(&format!("candidate_selector.{cb}"), &[self.vocab_size, 256])?;
        }
        for i in 0..self.num_hidden_layers {
            for (name, shape) in [
                ("input_layernorm.weight", &[h][..]),
                ("post_attention_layernorm.weight", &[h]),
                ("self_attn.q_norm.weight", &[128]),
                ("self_attn.k_norm.weight", &[128]),
                ("self_attn.q_proj.weight", &[4096, h]),
                ("self_attn.k_proj.weight", &[1024, h]),
                ("self_attn.v_proj.weight", &[1024, h]),
                ("self_attn.o_proj.weight", &[h, 4096]),
                ("mlp.gate_proj.weight", &[inter, h]),
                ("mlp.up_proj.weight", &[inter, h]),
                ("mlp.down_proj.weight", &[h, inter]),
                ("attention_conv.base_kernel", &[2, 2, h]),
                ("mlp_conv.base_kernel", &[2, 2, h]),
                ("attention_conv.kernel_projection.weight", &[1280, h]),
                ("mlp_conv.kernel_projection.weight", &[1280, h]),
            ] {
                check(&format!("layers.{i}.{name}"), shape)?;
            }
        }
        Ok(())
    }

    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let cfg_path = dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let raw: RawDflash2Config = serde_json::from_str(&text)
            .map_err(|e| format!("failed to parse {}: {e}", cfg_path.display()))?;
        Ok(Self {
            qwen_bias_free_swiglu: raw.hidden_act.as_deref() == Some("silu")
                && raw.attention_bias == Some(false),
            qwen_attention_supported: raw.is_causal == Some(false)
                && raw.layer_types.len() == raw.num_hidden_layers
                && raw.layer_types.iter().all(|kind| kind == "sliding_attention")
                && raw.rope_parameters.rope_type.as_deref() == Some("default"),
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta: raw.rope_parameters.rope_theta,
            sliding_window: raw.sliding_window,
            vocab_size: raw.vocab_size,
            block_size: raw.dflash_config.block_size,
            conv_group_size: raw.dflash_config.conv_group_size,
            final_logit_softcapping: raw.dflash_config.final_logit_softcapping,
            mask_token_id: raw.dflash_config.mask_token_id,
            selector_rank: raw.dflash_config.selector_rank,
            selector_top_k: raw.dflash_config.selector_top_k,
            target_layer_ids: raw.dflash_config.target_layer_ids,
            conv_kernel_size: raw.dflash_config.conv_kernel_size,
        })
    }
}

#[derive(Clone, Copy)]
struct DenseMat {
    bf16: u64,
    fp8: Option<(u64, u64)>,
}

struct GpuDflash2Layer {
    input_layernorm: u64,
    post_attention_layernorm: u64,
    attn_base_kernel: u64,
    attn_kernel_proj: u64,
    mlp_base_kernel: u64,
    mlp_kernel_proj: u64,
    q_proj: DenseMat,
    k_proj: DenseMat,
    v_proj: DenseMat,
    o_proj: DenseMat,
    q_norm: u64,
    k_norm: u64,
    gate_proj: DenseMat,
    up_proj: DenseMat,
    down_proj: DenseMat,
}

pub struct Dflash2Snapshot {
    _arena: UnifiedArena,
    k_ctx_caches: Vec<u64>,
    v_ctx_caches: Vec<u64>,
}

struct Nvfp4Head {
    _arena: UnifiedArena,
    packed: u64,
    block_scales: u64,
    row_scales: u64,
}

impl Nvfp4Head {
    fn load(
        engine: &InklingEngine,
        kernels: &Dflash2Kernels,
        guard: &MemoryGuard,
        n: usize,
        k: usize,
    ) -> Result<Self, String> {
        if k == 0 || !k.is_multiple_of(16) {
            return Err(format!(
                "DFlash2 NVFP4 head requires K divisible by 16, got {k}"
            ));
        }
        let weights = n.checked_mul(k).ok_or("DFlash2 NVFP4 head size overflow")?;
        let sizes = [weights / 2, weights / 16, n * size_of::<f32>()];
        let bytes = sizes
            .iter()
            .map(|n| n.next_multiple_of(DEFAULT_ARENA_ALIGN))
            .sum();
        let mut arena = UnifiedArena::allocate_device(bytes, guard).map_err(|e| e.to_string())?;
        let mut alloc = |size| {
            arena
                .alloc_aligned(size, DEFAULT_ARENA_ALIGN)
                .map(|s| s.device_ptr)
                .map_err(|e| e.to_string())
        };
        let (packed, block_scales, row_scales) =
            (alloc(sizes[0])?, alloc(sizes[1])?, alloc(sizes[2])?);
        let stream = engine.stream();
        kernels
            .quantize_bf16_to_nvfp4(
                stream,
                engine.unembed_ptr(),
                n as i32,
                k as i32,
                packed,
                block_scales,
                row_scales,
            )
            .map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        eprintln!("DFlash2 drafter NVFP4 head allocated {bytes} device bytes");
        Ok(Self {
            _arena: arena,
            packed,
            block_scales,
            row_scales,
        })
    }
}

pub struct DFlash2Engine {
    // Destroy executable graphs before releasing their modules and buffers.
    draft_graphs: [Option<CudaGraphExec>; 9],
    /// Draft graphs ending in the tree selector (`draft_tree`), by block size.
    tree_draft_graphs: [Option<CudaGraphExec>; 9],
    pub cfg: DFlash2Config,
    d2k: Dflash2Kernels,
    dk: DsparkKernels,
    _arena: UnifiedArena,
    _fp8_arena: Option<UnifiedArena>,
    nvfp4_head: Option<Nvfp4Head>,
    valid_vocab_size: usize,
    fc: DenseMat,
    hidden_norm: u64,
    final_norm: u64,
    layers: Vec<GpuDflash2Layer>,
    selector_hidden_proj: u64,
    pred_codebook: u64,
    succ_codebook: u64,
    mask_embed: u64,
    k_ctx_caches: Vec<u64>,
    v_ctx_caches: Vec<u64>,
    pos_buf: DeviceBuffer,
    draft_toks_buf: DeviceBuffer,
    // Context commit scratch
    ctx_fc_out: u64,
    ctx_k: u64,
    ctx_v: u64,
    // Draft block scratch
    blk_hidden: u64,
    blk_residual: u64,
    blk_normed: u64,
    blk_delta_w: u64,
    blk_conv: u64,
    blk_q: u64,
    blk_k: u64,
    blk_v: u64,
    blk_attn_part_out: u64,
    blk_attn_part_m: u64,
    blk_attn_part_l: u64,
    blk_attn_out: u64,
    blk_o: u64,
    blk_gate: u64,
    blk_up: u64,
    blk_mlp: u64,
    // Selector scratch
    logits_f32: u64,
    h_proj_bf16: u64,
    topk_s1_vals: u64,
    topk_s1_ids: u64,
    topk_vals: u64,
    topk_ids: u64,
    sel_scores_f32: u64,
    // Tree selector output: i32 alt [8], alt successor [8]; f32 margin [8].
    tree_out_buf: DeviceBuffer,
}

fn upload_tensor_slabs(
    file: &File,
    file_offset: u64,
    tensor_bytes: usize,
    staging: &mut [u8],
    mut copy: impl FnMut(usize, &[u8]) -> Result<(), String>,
) -> Result<(), String> {
    for offset in (0..tensor_bytes).step_by(staging.len()) {
        let len = staging.len().min(tensor_bytes - offset);
        let slab = &mut staging[..len];
        file.read_exact_at(slab, file_offset + offset as u64)
            .map_err(|e| format!("read_at failed: {e}"))?;
        copy(offset, slab)?;
    }
    Ok(())
}

/// Target-owned stream, projections and activation conventions used by the shared drafter.
#[derive(Copy, Clone)]
pub(crate) enum DraftTarget<'a> {
    Inkling(&'a InklingEngine),
    Qwen(
        &'a crate::qwen35::Qwen35Engine,
        &'a bare_cuda::kernels::InklingKernels,
    ),
}
impl<'a> DraftTarget<'a> {
    fn capacity(self) -> usize {
        match self {
            Self::Inkling(e) => e.max_seq_len,
            Self::Qwen(e, _) => crate::BareModelEngine::max_seq_len(e),
        }
    }
    fn stream(self) -> &'a bare_cuda::CudaStream {
        match self {
            Self::Inkling(e) => e.stream(),
            Self::Qwen(e, _) => e.dflash_stream(),
        }
    }
    fn inkling_kernels(self) -> &'a bare_cuda::kernels::InklingKernels {
        match self {
            Self::Inkling(e) => e.inkling_kernels(),
            Self::Qwen(_, k) => k,
        }
    }
    fn fp8_kernels(self) -> Option<&'a bare_cuda::fp8_kernels::Fp8DenseKernels> {
        match self {
            Self::Inkling(e) => e.fp8_kernels(),
            Self::Qwen(..) => None,
        }
    }
}

fn linear_bf16_or_fp8(
    engine: DraftTarget<'_>,
    mat: DenseMat,
    x: u64,
    m: i32,
    k: i32,
    n: i32,
    out: u64,
) -> Result<(), String> {
    let stream = engine.stream();
    if let (Some((w_fp8, scales)), Some(fk)) = (mat.fp8, engine.fp8_kernels()) {
        fk.linear_fp8_batched_bf16(stream, x, w_fp8, scales, m, k, n, out)
            .map_err(|e| e.to_string())
    } else if matches!(engine, DraftTarget::Qwen(..)) && m == 8 && k % 512 == 0 && n % 16 == 0 {
        engine
            .inkling_kernels()
            .linear_bf16_mma_eight(stream, x, mat.bf16, k, n, out)
            .map_err(|e| e.to_string())
    } else {
        engine
            .inkling_kernels()
            .linear_bf16_batched(stream, x, mat.bf16, m, k, n, out)
            .map_err(|e| e.to_string())
    }
}

fn linear_ctx(
    engine: DraftTarget<'_>,
    mat: DenseMat,
    x: u64,
    m: i32,
    k: i32,
    n: i32,
    out: u64,
) -> Result<(), String> {
    if m <= 8 {
        linear_bf16_or_fp8(engine, mat, x, m, k, n, out)
    } else {
        engine
            .inkling_kernels()
            .linear_bf16_batched(engine.stream(), x, mat.bf16, m, k, n, out)
            .map_err(|e| e.to_string())
    }
}

impl DFlash2Engine {
    pub fn load(
        dir: &Path,
        engine: &InklingEngine,
        guard: &MemoryGuard,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        engine.ctx().set_current().map_err(|e| e.to_string())?;
        Self::load_target(dir, DraftTarget::Inkling(engine), guard, max_seq_len)
    }

    pub(crate) fn load_target(
        dir: &Path,
        engine: DraftTarget<'_>,
        guard: &MemoryGuard,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        if max_seq_len != engine.capacity() {
            return Err(format!(
                "DFlash2 cache capacity {max_seq_len} must match target capacity {}",
                engine.capacity()
            ));
        }
        let cfg = DFlash2Config::from_dir(dir)?;
        if !(2..=8).contains(&cfg.block_size) {
            return Err(format!("DFlash2 block_size must be in 2..=8, got {}", cfg.block_size));
        }
        if cfg.selector_rank != 256 || cfg.selector_top_k != TOP_K {
            return Err(format!(
                "DFlash2 expects selector_rank=256 and selector_top_k=16, got {} and {}",
                cfg.selector_rank, cfg.selector_top_k
            ));
        }

        let d2k = Dflash2Kernels::load().map_err(|e| e.to_string())?;
        let dk = DsparkKernels::load().map_err(|e| e.to_string())?;
        let model_path = dir.join("model.safetensors");
        let archive = SafetensorsArchive::open(&model_path)?;

        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let blk = cfg.block_size;
        let valid_vocab_size = match engine {
            DraftTarget::Inkling(e) => {
                if h != e.config().text_config.hidden_size || cfg.target_layer_ids.len() != 4 {
                    return Err("DFlash2 checkpoint does not match Inkling target".into());
                }
                e.config().text_config.unpadded_vocab_size
            }
            DraftTarget::Qwen(e, _) => {
                cfg.validate_qwen(&archive)?;
                crate::BareModelEngine::vocab_size(e)
            }
        };

        let arena_bytes = cfg.arena_bytes(&archive, max_seq_len, valid_vocab_size);
        guard
            .check_headroom(arena_bytes as u64 + DFLASH_UPLOAD_SLAB_BYTES as u64)
            .map_err(|e| e.to_string())?;
        let mut arena =
            UnifiedArena::allocate_device(arena_bytes, guard).map_err(|e| e.to_string())?;
        let file = File::open(&model_path)
            .map_err(|e| format!("failed to open {}: {e}", model_path.display()))?;
        let mut stage = vec![0; DFLASH_UPLOAD_SLAB_BYTES];

        let mut load_tensor = |name: &str| -> Result<u64, String> {
            let view: TensorView<'_> = archive.get(name)?;
            let s = arena
                .alloc_aligned(view.data.len(), DEFAULT_ARENA_ALIGN)
                .map_err(|e| e.to_string())?;
            let off = archive.tensor_file_offset(&view);
            upload_tensor_slabs(&file, off, view.data.len(), &mut stage, |offset, slab| {
                bare_cuda::copy_to_device_sync(s.device_ptr + offset as u64, slab)
                    .map_err(|e| format!("uploading {name}: {e}"))
            })?;
            Ok(s.device_ptr)
        };

        let fc_bf16 = load_tensor("fc.weight")?;
        let hidden_norm = load_tensor("hidden_norm.weight")?;
        let final_norm = load_tensor("norm.weight")?;
        let selector_hidden_proj = load_tensor("candidate_selector.hidden_projection.weight")?;
        let pred_codebook = load_tensor("candidate_selector.predecessor_codebook")?;
        let succ_codebook = load_tensor("candidate_selector.successor_codebook")?;

        let mut raw_layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("layers.{i}");
            raw_layers.push(GpuDflash2Layer {
                input_layernorm: load_tensor(&format!("{p}.input_layernorm.weight"))?,
                post_attention_layernorm: load_tensor(&format!(
                    "{p}.post_attention_layernorm.weight"
                ))?,
                attn_base_kernel: load_tensor(&format!("{p}.attention_conv.base_kernel"))?,
                attn_kernel_proj: load_tensor(&format!(
                    "{p}.attention_conv.kernel_projection.weight"
                ))?,
                mlp_base_kernel: load_tensor(&format!("{p}.mlp_conv.base_kernel"))?,
                mlp_kernel_proj: load_tensor(&format!("{p}.mlp_conv.kernel_projection.weight"))?,
                q_proj: DenseMat {
                    bf16: load_tensor(&format!("{p}.self_attn.q_proj.weight"))?,
                    fp8: None,
                },
                k_proj: DenseMat {
                    bf16: load_tensor(&format!("{p}.self_attn.k_proj.weight"))?,
                    fp8: None,
                },
                v_proj: DenseMat {
                    bf16: load_tensor(&format!("{p}.self_attn.v_proj.weight"))?,
                    fp8: None,
                },
                o_proj: DenseMat {
                    bf16: load_tensor(&format!("{p}.self_attn.o_proj.weight"))?,
                    fp8: None,
                },
                q_norm: load_tensor(&format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: load_tensor(&format!("{p}.self_attn.k_norm.weight"))?,
                gate_proj: DenseMat {
                    bf16: load_tensor(&format!("{p}.mlp.gate_proj.weight"))?,
                    fp8: None,
                },
                up_proj: DenseMat {
                    bf16: load_tensor(&format!("{p}.mlp.up_proj.weight"))?,
                    fp8: None,
                },
                down_proj: DenseMat {
                    bf16: load_tensor(&format!("{p}.mlp.down_proj.weight"))?,
                    fp8: None,
                },
            });
        }

        // Staging is live alongside the BF16 arena, but not the managed control
        // buffers, optional Inkling quantization arenas, or Qwen verifier state.
        drop(stage);
        let mut fc = DenseMat {
            bf16: fc_bf16,
            fp8: None,
        };

        // Optional FP8 quantization of fc + 5-layer dense weights when --fp8-dense is active.
        let fp8_arena = if let Some(fk) = engine.fp8_kernels() {
            let fc_n = h;
            let fc_k = cfg.target_layer_ids.len() * h;
            let per_layer_fp8 =
                q_dim * h + kv_dim * h + kv_dim * h + h * q_dim + inter * h + inter * h + h * inter;
            let per_layer_scales = (q_dim + kv_dim + kv_dim + h + inter + inter + h) * 4;
            let total_fp8_bytes = fc_n * fc_k
                + fc_n * 4
                + cfg.num_hidden_layers * (per_layer_fp8 + per_layer_scales)
                + (2 + cfg.num_hidden_layers * 14) * DEFAULT_ARENA_ALIGN;
            let mut fa =
                UnifiedArena::allocate_device(total_fp8_bytes, guard).map_err(|e| e.to_string())?;
            let stream = engine.stream();
            let mut quant = |w_bf16: u64, n: usize, k: usize| -> Result<(u64, u64), String> {
                let w_fp8 = fa
                    .alloc_aligned(n * k, DEFAULT_ARENA_ALIGN)
                    .map_err(|e| e.to_string())?
                    .device_ptr;
                let scales = fa
                    .alloc_aligned(n * 4, DEFAULT_ARENA_ALIGN)
                    .map_err(|e| e.to_string())?
                    .device_ptr;
                fk.quantize_bf16_to_fp8_rowwise(stream, w_bf16, n as i32, k as i32, w_fp8, scales)
                    .map_err(|e| e.to_string())?;
                Ok((w_fp8, scales))
            };
            fc.fp8 = Some(quant(fc.bf16, fc_n, fc_k)?);
            for l in &mut raw_layers {
                l.q_proj.fp8 = Some(quant(l.q_proj.bf16, q_dim, h)?);
                l.k_proj.fp8 = Some(quant(l.k_proj.bf16, kv_dim, h)?);
                l.v_proj.fp8 = Some(quant(l.v_proj.bf16, kv_dim, h)?);
                l.o_proj.fp8 = Some(quant(l.o_proj.bf16, h, q_dim)?);
                l.gate_proj.fp8 = Some(quant(l.gate_proj.bf16, inter, h)?);
                l.up_proj.fp8 = Some(quant(l.up_proj.bf16, inter, h)?);
                l.down_proj.fp8 = Some(quant(l.down_proj.bf16, h, inter)?);
            }
            stream.synchronize().map_err(|e| e.to_string())?;
            Some(fa)
        } else {
            None
        };

        let nvfp4_head = match engine {
            DraftTarget::Inkling(e)
                if e.fp8_unembed().is_some()
                    && std::env::var("BARE_DFLASH2_FP4_HEAD").as_deref() != Ok("0") =>
            {
                Some(Nvfp4Head::load(e, &d2k, guard, valid_vocab_size, h)?)
            }
            _ => None,
        };
        let mut alloc = |bytes: usize| -> Result<u64, String> {
            arena
                .alloc_aligned(bytes.max(16), DEFAULT_ARENA_ALIGN)
                .map(|s| s.device_ptr)
                .map_err(|e| e.to_string())
        };

        let mut k_ctx_caches = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_ctx_caches = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            k_ctx_caches.push(alloc(max_seq_len * kv_dim * 2)?);
            v_ctx_caches.push(alloc(max_seq_len * kv_dim * 2)?);
        }

        let mask_embed = alloc(h * 2)?;
        let pos_buf = DeviceBuffer::alloc_managed(4).map_err(|e| e.to_string())?;
        let tree_out_buf = DeviceBuffer::alloc_managed(24 * 4).map_err(|e| e.to_string())?;
        let mut draft_toks_buf = DeviceBuffer::alloc_managed(blk * 4).map_err(|e| e.to_string())?;
        unsafe {
            draft_toks_buf.as_host_slice_mut::<i32>()[0] = cfg.mask_token_id as i32;
        }
        // Precompute mask_embed using InklingEngine's embed + embed_norm convention.
        match engine {
            DraftTarget::Inkling(e) => e.inkling_kernels().embed_lookup(
                e.stream(),
                e.embed_ptr(),
                e.embed_norm_ptr(),
                draft_toks_buf.as_device_ptr(),
                h as i32,
                e.config().text_config.rms_norm_eps,
                mask_embed,
            ),
            DraftTarget::Qwen(e, _) => e.dflash_embedding(cfg.mask_token_id, mask_embed),
        }
        .map_err(|e| e.to_string())?;
        engine.stream().synchronize().map_err(|e| e.to_string())?;

        let ctx_fc_out = alloc(CTX_PREFILL_BATCH * h * 2)?;
        let ctx_k = alloc(CTX_PREFILL_BATCH * kv_dim * 2)?;
        let ctx_v = alloc(CTX_PREFILL_BATCH * kv_dim * 2)?;

        let dw_dim = 2 * 2 * (h / cfg.conv_group_size);
        let blk_hidden = alloc(blk * h * 2)?;
        let blk_residual = alloc(blk * h * 2)?;
        let blk_normed = alloc(blk * h * 2)?;
        let blk_delta_w = alloc(blk * dw_dim * 2)?;
        let blk_conv = alloc(blk * h * 2)?;
        let blk_q = alloc(blk * q_dim * 2)?;
        let blk_k = alloc(blk * kv_dim * 2)?;
        let blk_v = alloc(blk * kv_dim * 2)?;
        const NUM_SPLITS: usize = 8;
        let blk_attn_part_out = alloc(blk * cfg.num_attention_heads * NUM_SPLITS * cfg.head_dim * 4)?;
        let blk_attn_part_m = alloc(blk * cfg.num_attention_heads * NUM_SPLITS * 4)?;
        let blk_attn_part_l = alloc(blk * cfg.num_attention_heads * NUM_SPLITS * 4)?;
        let blk_attn_out = alloc(blk * q_dim * 2)?;
        let blk_o = alloc(blk * h * 2)?;
        let blk_gate = alloc(blk * inter * 2)?;
        let blk_up = alloc(blk * inter * 2)?;
        let blk_mlp = alloc(blk * h * 2)?;

        let m_draft = blk - 1;
        let logits_f32 = alloc(m_draft * valid_vocab_size * 4)?;
        let h_proj_bf16 = alloc(m_draft * cfg.selector_rank * 2)?;
        let topk_s1_vals = alloc(m_draft * TOPK_CHUNKS * TOP_K * 4)?;
        let topk_s1_ids = alloc(m_draft * TOPK_CHUNKS * TOP_K * 4)?;
        let topk_vals = alloc(m_draft * TOP_K * 4)?;
        let topk_ids = alloc(m_draft * TOP_K * 4)?;
        let sel_scores_f32 = alloc(m_draft * TOP_K * 4)?;

        Ok(Self {
            draft_graphs: std::array::from_fn(|_| None),
            tree_draft_graphs: std::array::from_fn(|_| None),
            tree_out_buf,
            cfg,
            d2k,
            dk,
            _arena: arena,
            _fp8_arena: fp8_arena,
            nvfp4_head,
            valid_vocab_size,
            fc,
            hidden_norm,
            final_norm,
            layers: raw_layers,
            selector_hidden_proj,
            pred_codebook,
            succ_codebook,
            mask_embed,
            k_ctx_caches,
            v_ctx_caches,
            pos_buf,
            draft_toks_buf,
            ctx_fc_out,
            ctx_k,
            ctx_v,
            blk_hidden,
            blk_residual,
            blk_normed,
            blk_delta_w,
            blk_conv,
            blk_q,
            blk_k,
            blk_v,
            blk_attn_part_out,
            blk_attn_part_m,
            blk_attn_part_l,
            blk_attn_out,
            blk_o,
            blk_gate,
            blk_up,
            blk_mlp,
            logits_f32,
            h_proj_bf16,
            topk_s1_vals,
            topk_s1_ids,
            topk_vals,
            topk_ids,
            sel_scores_f32,
        })
    }

    fn ctx_row_bytes(&self) -> usize {
        self.cfg.num_key_value_heads * self.cfg.head_dim * 2
    }

    pub fn ctx_snapshot_bytes(&self, engine: &InklingEngine) -> usize {
        2 * self.k_ctx_caches.len()
            * (engine.max_seq_len * self.ctx_row_bytes() + DEFAULT_ARENA_ALIGN)
    }

    pub fn alloc_ctx_snapshot(
        &self,
        engine: &InklingEngine,
        guard: &MemoryGuard,
    ) -> Result<Dflash2Snapshot, String> {
        let layer_bytes = engine.max_seq_len * self.ctx_row_bytes();
        let n = self.k_ctx_caches.len();
        let mut arena = UnifiedArena::allocate_device(self.ctx_snapshot_bytes(engine), guard)
            .map_err(|e| e.to_string())?;
        let mut alloc = |bytes: usize| -> Result<u64, String> {
            arena
                .alloc_aligned(bytes.max(16), DEFAULT_ARENA_ALIGN)
                .map(|s| s.device_ptr)
                .map_err(|e| e.to_string())
        };
        let mut k = Vec::with_capacity(n);
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            k.push(alloc(layer_bytes)?);
            v.push(alloc(layer_bytes)?);
        }
        Ok(Dflash2Snapshot {
            _arena: arena,
            k_ctx_caches: k,
            v_ctx_caches: v,
        })
    }

    pub fn swap_ctx(
        &self,
        engine: &InklingEngine,
        snap: &mut Dflash2Snapshot,
        rows: usize,
    ) -> Result<(), String> {
        let ik = engine.inkling_kernels();
        let stream = engine.stream();
        let bytes = rows.min(engine.max_seq_len) * self.ctx_row_bytes();
        for i in 0..self.k_ctx_caches.len() {
            ik.swap_bytes(stream, self.k_ctx_caches[i], snap.k_ctx_caches[i], bytes)
                .map_err(|e| e.to_string())?;
            ik.swap_bytes(stream, self.v_ctx_caches[i], snap.v_ctx_caches[i], bytes)
                .map_err(|e| e.to_string())?;
        }
        stream.synchronize().map_err(|e| e.to_string())
    }

    pub(crate) fn ssd_ctx_geom(&self) -> String {
        format!("dflash2 layers={} row={}", self.k_ctx_caches.len(), self.ctx_row_bytes())
    }

    pub(crate) fn ssd_ctx_regions(&self, max_seq_len: usize, pos: usize) -> Vec<(u64, usize)> {
        let bytes = pos.min(max_seq_len) * self.ctx_row_bytes();
        let mut r = Vec::with_capacity(2 * self.k_ctx_caches.len());
        for i in 0..self.k_ctx_caches.len() {
            r.push((self.k_ctx_caches[i], bytes));
            r.push((self.v_ctx_caches[i], bytes));
        }
        r
    }

    pub fn commit_context(
        &mut self,
        engine: &InklingEngine,
        taps_bf16: u64,
        start_pos: usize,
        count: usize,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        self.enqueue_context(DraftTarget::Inkling(engine), taps_bf16, start_pos, count)?;
        engine.stream().synchronize().map_err(|e| e.to_string())
    }

    pub(crate) fn enqueue_context(
        &self,
        engine: DraftTarget<'_>,
        taps_bf16: u64,
        start_pos: usize,
        count: usize,
    ) -> Result<(), String> {
        let stream = engine.stream();
        let ik = engine.inkling_kernels();
        let h = self.cfg.hidden_size as i32;
        let kv_dim = (self.cfg.num_key_value_heads * self.cfg.head_dim) as i32;
        let eps = self.cfg.rms_norm_eps;

        let mut done = 0usize;
        while done < count {
            let m_usize = (count - done).min(CTX_PREFILL_BATCH);
            let m = m_usize as i32;
            let m_u32 = m_usize as u32;
            let pos = start_pos + done;
            let features = self.cfg.target_layer_ids.len();
            let taps_chunk = taps_bf16 + (done * features * self.cfg.hidden_size * 2) as u64;

            linear_ctx(
                engine,
                self.fc,
                taps_chunk,
                m,
                features as i32 * h,
                h,
                self.ctx_fc_out,
            )?;
            ik.rms_norm_bf16(
                stream,
                m_u32,
                self.ctx_fc_out,
                self.hidden_norm,
                h,
                eps,
                self.ctx_fc_out,
            )
            .map_err(|e| e.to_string())?;

            for (i, l) in self.layers.iter().enumerate() {
                linear_ctx(engine, l.k_proj, self.ctx_fc_out, m, h, kv_dim, self.ctx_k)?;
                linear_ctx(engine, l.v_proj, self.ctx_fc_out, m, h, kv_dim, self.ctx_v)?;
                ik.rms_norm_bf16(
                    stream,
                    m_u32 * self.cfg.num_key_value_heads as u32,
                    self.ctx_k,
                    l.k_norm,
                    self.cfg.head_dim as i32,
                    eps,
                    self.ctx_k,
                )
                .map_err(|e| e.to_string())?;
                self.dk
                    .rope_neox(
                        stream,
                        self.ctx_k,
                        pos as i32,
                        m,
                        self.cfg.num_key_value_heads as i32,
                        self.cfg.head_dim as i32,
                        self.cfg.rope_theta,
                    )
                    .map_err(|e| e.to_string())?;
                self.d2k
                    .write_context_kv(
                        stream,
                        self.ctx_k,
                        self.ctx_v,
                        self.k_ctx_caches[i],
                        self.v_ctx_caches[i],
                        pos as i32,
                        m,
                        kv_dim,
                        engine.capacity() as i32,
                    )
                    .map_err(|e| e.to_string())?;
            }

            done += m_usize;
        }

        Ok(())
    }

    fn run_draft_block_backbone(&self, engine: DraftTarget<'_>, blk: usize) -> Result<(), String> {
        let stream = engine.stream();
        let ik = engine.inkling_kernels();
        let m = blk as i32;
        let m_u32 = blk as u32;
        let h = self.cfg.hidden_size as i32;
        let q_dim = (self.cfg.num_attention_heads * self.cfg.head_dim) as i32;
        let kv_dim = (self.cfg.num_key_value_heads * self.cfg.head_dim) as i32;
        let inter = self.cfg.intermediate_size as i32;
        let eps = self.cfg.rms_norm_eps;
        let group_size = self.cfg.conv_group_size as i32;
        let groups = (self.cfg.hidden_size / self.cfg.conv_group_size) as i32;
        let dw_dim = 2 * 2 * groups;
        let attn_scale = (self.cfg.head_dim as f32).powf(-0.5);
        let win = self.cfg.sliding_window as i32;

        if let DraftTarget::Inkling(engine) = engine {
            ik.embed_lookup(
                stream,
                engine.embed_ptr(),
                engine.embed_norm_ptr(),
                self.draft_toks_buf.as_device_ptr(),
                h,
                eps,
                self.blk_hidden,
            )
            .map_err(|e| e.to_string())?;
        }
        for b in 1..blk {
            ik.copy_bf16(
                stream,
                self.mask_embed,
                self.blk_hidden + (b * self.cfg.hidden_size * 2) as u64,
                h,
            )
            .map_err(|e| e.to_string())?;
        }

        ik.copy_bf16(stream, self.blk_hidden, self.blk_residual, m * h)
            .map_err(|e| e.to_string())?;

        for (i, l) in self.layers.iter().enumerate() {
            ik.rms_norm_bf16(
                stream,
                m_u32,
                self.blk_residual,
                l.input_layernorm,
                h,
                eps,
                self.blk_normed,
            )
            .map_err(|e| e.to_string())?;

            ik.linear_bf16_batched(
                stream,
                self.blk_normed,
                l.attn_kernel_proj,
                m,
                h,
                dw_dim,
                self.blk_delta_w,
            )
            .map_err(|e| e.to_string())?;
            self.d2k
                .dyn_conv(
                    stream,
                    self.blk_conv,
                    self.blk_normed,
                    l.attn_base_kernel,
                    self.blk_delta_w,
                    m,
                    h,
                    groups,
                    group_size,
                    0,
                )
                .map_err(|e| e.to_string())?;

            linear_bf16_or_fp8(engine, l.q_proj, self.blk_conv, m, h, q_dim, self.blk_q)?;
            linear_bf16_or_fp8(engine, l.k_proj, self.blk_conv, m, h, kv_dim, self.blk_k)?;
            linear_bf16_or_fp8(engine, l.v_proj, self.blk_conv, m, h, kv_dim, self.blk_v)?;

            ik.rms_norm_bf16(
                stream,
                m_u32 * self.cfg.num_attention_heads as u32,
                self.blk_q,
                l.q_norm,
                self.cfg.head_dim as i32,
                eps,
                self.blk_q,
            )
            .map_err(|e| e.to_string())?;
            ik.rms_norm_bf16(
                stream,
                m_u32 * self.cfg.num_key_value_heads as u32,
                self.blk_k,
                l.k_norm,
                self.cfg.head_dim as i32,
                eps,
                self.blk_k,
            )
            .map_err(|e| e.to_string())?;

            self.d2k
                .rope_neox_posptr(
                    stream,
                    self.blk_q,
                    self.pos_buf.as_device_ptr(),
                    m,
                    self.cfg.num_attention_heads as i32,
                    self.cfg.head_dim as i32,
                    self.cfg.rope_theta,
                )
                .map_err(|e| e.to_string())?;
            self.d2k
                .rope_neox_posptr(
                    stream,
                    self.blk_k,
                    self.pos_buf.as_device_ptr(),
                    m,
                    self.cfg.num_key_value_heads as i32,
                    self.cfg.head_dim as i32,
                    self.cfg.rope_theta,
                )
                .map_err(|e| e.to_string())?;

            const NUM_SPLITS: i32 = 8;
            self.d2k
                .attn_flash_splitk_window(
                    stream,
                    self.blk_q,
                    self.k_ctx_caches[i],
                    self.v_ctx_caches[i],
                    self.blk_k,
                    self.blk_v,
                    self.pos_buf.as_device_ptr(),
                    m,
                    self.cfg.num_attention_heads as i32,
                    self.cfg.num_key_value_heads as i32,
                    win,
                    NUM_SPLITS,
                    attn_scale,
                    self.blk_attn_part_out,
                    self.blk_attn_part_m,
                    self.blk_attn_part_l,
                    matches!(engine, DraftTarget::Qwen(..)),
                )
                .map_err(|e| e.to_string())?;
            self.dk
                .dspark_attn_splitk_reduce(
                    stream,
                    self.blk_attn_part_out,
                    self.blk_attn_part_m,
                    self.blk_attn_part_l,
                    self.cfg.num_attention_heads as i32,
                    m,
                    NUM_SPLITS,
                    self.blk_attn_out,
                )
                .map_err(|e| e.to_string())?;

            linear_bf16_or_fp8(engine, l.o_proj, self.blk_attn_out, m, q_dim, h, self.blk_o)?;
            self.d2k
                .dyn_conv(
                    stream,
                    self.blk_conv,
                    self.blk_o,
                    l.attn_base_kernel,
                    self.blk_delta_w,
                    m,
                    h,
                    groups,
                    group_size,
                    1,
                )
                .map_err(|e| e.to_string())?;
            ik.residual_add2(
                stream,
                self.blk_residual,
                self.blk_conv,
                m * h,
                self.blk_residual,
            )
            .map_err(|e| e.to_string())?;

            ik.rms_norm_bf16(
                stream,
                m_u32,
                self.blk_residual,
                l.post_attention_layernorm,
                h,
                eps,
                self.blk_normed,
            )
            .map_err(|e| e.to_string())?;
            ik.linear_bf16_batched(
                stream,
                self.blk_normed,
                l.mlp_kernel_proj,
                m,
                h,
                dw_dim,
                self.blk_delta_w,
            )
            .map_err(|e| e.to_string())?;
            self.d2k
                .dyn_conv(
                    stream,
                    self.blk_conv,
                    self.blk_normed,
                    l.mlp_base_kernel,
                    self.blk_delta_w,
                    m,
                    h,
                    groups,
                    group_size,
                    0,
                )
                .map_err(|e| e.to_string())?;

            linear_bf16_or_fp8(engine, l.gate_proj, self.blk_conv, m, h, inter, self.blk_gate)?;
            linear_bf16_or_fp8(engine, l.up_proj, self.blk_conv, m, h, inter, self.blk_up)?;
            self.dk
                .swiglu(stream, self.blk_gate, self.blk_up, m * inter, self.blk_gate)
                .map_err(|e| e.to_string())?;
            linear_bf16_or_fp8(engine, l.down_proj, self.blk_gate, m, inter, h, self.blk_mlp)?;
            self.d2k
                .dyn_conv(
                    stream,
                    self.blk_conv,
                    self.blk_mlp,
                    l.mlp_base_kernel,
                    self.blk_delta_w,
                    m,
                    h,
                    groups,
                    group_size,
                    1,
                )
                .map_err(|e| e.to_string())?;
            ik.residual_add2(
                stream,
                self.blk_residual,
                self.blk_conv,
                m * h,
                self.blk_residual,
            )
            .map_err(|e| e.to_string())?;
        }

        ik.rms_norm_bf16(
            stream,
            m_u32,
            self.blk_residual,
            self.final_norm,
            h,
            eps,
            self.blk_normed,
        )
        .map_err(|e| e.to_string())?;

        // Project rows 1..blk-1 through the draft head and selector.
        let m_draft = (blk - 1) as i32;
        let h_draft = self.blk_normed + (self.cfg.hidden_size * 2) as u64;
        if let DraftTarget::Qwen(e, _) = engine {
            e.dflash_project_head(h_draft, m_draft as usize, self.logits_f32)?;
        } else if let DraftTarget::Inkling(engine) = engine {
            if let Some(head) = &self.nvfp4_head {
                self.d2k
                    .linear_nvfp4_batched_f32(
                        stream,
                        h_draft,
                        head.packed,
                        head.block_scales,
                        head.row_scales,
                        m_draft,
                        h,
                        self.valid_vocab_size as i32,
                        self.logits_f32,
                    )
                    .map_err(|e| e.to_string())?;
            } else if let (Some((u_fp8, u_scales)), Some(fk)) =
                (engine.fp8_unembed(), engine.fp8_kernels())
            {
                fk.linear_fp8_batched_f32(
                    stream,
                    h_draft,
                    u_fp8,
                    u_scales,
                    m_draft,
                    h,
                    self.valid_vocab_size as i32,
                    self.logits_f32,
                )
                .map_err(|e| e.to_string())?;
            } else {
                ik.linear_f32_batched(
                    stream,
                    h_draft,
                    engine.unembed_ptr(),
                    m_draft,
                    h,
                    self.valid_vocab_size as i32,
                    self.logits_f32,
                )
                .map_err(|e| e.to_string())?;
            }
        }
        ik.linear_bf16_batched(
            stream,
            h_draft,
            self.selector_hidden_proj,
            m_draft,
            h,
            self.cfg.selector_rank as i32,
            self.h_proj_bf16,
        )
        .map_err(|e| e.to_string())?;

        self.d2k
            .topk16(
                stream,
                self.topk_vals,
                self.topk_ids,
                self.topk_s1_vals,
                self.topk_s1_ids,
                self.logits_f32,
                m_draft,
                self.valid_vocab_size as i32,
                TOPK_CHUNKS as i32,
            )
            .map_err(|e| e.to_string())
    }

    fn ensure_draft_graph(&mut self, engine: DraftTarget<'_>, blk: usize) -> Result<(), String> {
        if self.draft_graphs[blk].is_some() {
            return Ok(());
        }
        let stream = engine.stream();
        let mut launch_error = None;
        let graph = CudaGraphExec::capture(stream, || {
            if let Err(err) = self.run_draft_block_backbone(engine, blk) {
                launch_error = Some(err);
                return Err(CudaError {
                    code: -1,
                    name: "CAPTURE_ABORT".into(),
                    message: "DFlash2 draft capture failed".into(),
                    op: "run_draft_block_backbone",
                });
            }
            self.d2k.select_step(
                stream,
                self.draft_toks_buf.as_device_ptr(),
                self.sel_scores_f32,
                self.topk_ids,
                self.topk_vals,
                self.h_proj_bf16,
                self.pred_codebook,
                self.succ_codebook,
                self.cfg.final_logit_softcapping,
                (blk - 1) as i32,
            )
        }).map_err(|e| launch_error.unwrap_or_else(|| e.to_string()))?;
        self.draft_graphs[blk] = Some(graph);
        Ok(())
    }

    fn launch_draft_graph(
        &mut self,
        engine: DraftTarget<'_>,
        anchor_tok: u32,
        start_pos: usize,
        blk: usize,
    ) -> Result<(), String> {
        if let DraftTarget::Qwen(e, _) = engine {
            e.dflash_embedding(anchor_tok, self.blk_hidden)
                .map_err(|e| e.to_string())?;
        }
        self.ensure_draft_graph(engine, blk)?;
        // Only the preceding draft graph touches these buffers, and it was
        // synchronized before its tokens were read. Commits use value positions.
        unsafe {
            self.draft_toks_buf.as_host_slice_mut::<i32>()[0] = anchor_tok as i32;
            self.pos_buf.as_host_slice_mut::<i32>()[0] = start_pos as i32;
        }
        let stream = engine.stream();
        self.draft_graphs[blk].as_ref().unwrap().launch(stream).map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())
    }

    pub fn draft_block(
        &mut self,
        engine: &InklingEngine,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
    ) -> Result<Vec<u32>, String> {
        self.draft_target_block(
            DraftTarget::Inkling(engine),
            anchor_tok,
            start_pos,
            draft_steps,
        )
    }
    pub(crate) fn draft_target_block(
        &mut self,
        engine: DraftTarget<'_>,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
    ) -> Result<Vec<u32>, String> {
        let k_steps = draft_steps.clamp(1, self.cfg.block_size - 1);
        let blk = k_steps + 1;
        self.launch_draft_graph(engine, anchor_tok, start_pos, blk)?;


        let mut out = Vec::with_capacity(blk);
        unsafe {
            let s = self.draft_toks_buf.as_host_slice::<i32>();
            for &tok in &s[..blk] {
                out.push(tok as u32);
            }
        }
        Ok(out)
    }

    #[cfg(test)]
    pub(crate) fn test_candidates(&self) -> Vec<i32> {
        let mut bytes = vec![0; 7 * TOP_K * 4];
        bare_cuda::copy_from_device_sync(&mut bytes, self.topk_ids).unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect()
    }

    fn ensure_tree_draft_graph(
        &mut self,
        engine: &InklingEngine,
        blk: usize,
    ) -> Result<(), String> {
        if self.tree_draft_graphs[blk].is_some() {
            return Ok(());
        }
        let stream = engine.stream();
        let mut launch_error = None;
        let graph = CudaGraphExec::capture(stream, || {
            if let Err(err) = self.run_draft_block_backbone(DraftTarget::Inkling(engine), blk) {
                launch_error = Some(err);
                return Err(CudaError {
                    code: -1,
                    name: "CAPTURE_ABORT".into(),
                    message: "DFlash2 tree draft capture failed".into(),
                    op: "run_draft_block_backbone",
                });
            }
            self.d2k.select_step_tree(
                stream,
                self.draft_toks_buf.as_device_ptr(),
                self.sel_scores_f32,
                self.tree_out_buf.as_device_ptr(),
                self.topk_ids,
                self.topk_vals,
                self.h_proj_bf16,
                self.pred_codebook,
                self.succ_codebook,
                self.cfg.final_logit_softcapping,
                (blk - 1) as i32,
            )
        })
        .map_err(|e| launch_error.unwrap_or_else(|| e.to_string()))?;
        self.tree_draft_graphs[blk] = Some(graph);
        Ok(())
    }

    /// Captures (without executing) the tree draft graphs for each draft length in `steps`.
    pub fn prewarm_tree_draft_graphs(
        &mut self,
        engine: &InklingEngine,
        steps: impl IntoIterator<Item = usize>,
    ) -> Result<(), String> {
        for k in steps {
            let blk = k.clamp(1, self.cfg.block_size - 1) + 1;
            self.ensure_tree_draft_graph(engine, blk)?;
        }
        Ok(())
    }

    /// Greedy draft block (the same tokens as `draft_block`) plus, per draft step, the
    /// selector's runner-up token, the runner-up's greedy successor and the top-1 / top-2
    /// score margin, at no extra backbone cost.
    pub fn draft_tree(
        &mut self,
        engine: &InklingEngine,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
    ) -> Result<DraftTree, String> {
        let k_steps = draft_steps.clamp(1, self.cfg.block_size - 1);
        let blk = k_steps + 1;
        self.ensure_tree_draft_graph(engine, blk)?;
        unsafe {
            self.draft_toks_buf.as_host_slice_mut::<i32>()[0] = anchor_tok as i32;
            self.pos_buf.as_host_slice_mut::<i32>()[0] = start_pos as i32;
        }
        let stream = engine.stream();
        self.tree_draft_graphs[blk].as_ref().unwrap().launch(stream).map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        unsafe {
            let toks = self.draft_toks_buf.as_host_slice::<i32>();
            let out = self.tree_out_buf.as_host_slice::<i32>();
            let margins = self.tree_out_buf.as_host_slice::<f32>();
            Ok(DraftTree {
                chain: toks[..blk].iter().map(|&t| t as u32).collect(),
                alt: out[..k_steps].iter().map(|&t| t as u32).collect(),
                alt_next: out[8..8 + k_steps].iter().map(|&t| (t >= 0).then_some(t as u32)).collect(),
                margin: margins[16..16 + k_steps].to_vec(),
            })
        }
    }

    pub fn draft_block_sampled(
        &mut self,
        engine: &InklingEngine,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
        sampling: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), String> {
        let k_steps = draft_steps.clamp(1, self.cfg.block_size - 1);
        let blk = k_steps + 1;
        self.launch_draft_graph(DraftTarget::Inkling(engine), anchor_tok, start_pos, blk)?;


        let mut top_ids = vec![0i32; k_steps * TOP_K];
        let mut sel_scores = vec![0.0f32; k_steps * TOP_K];
        unsafe {
            let ids_bytes = std::slice::from_raw_parts_mut(
                top_ids.as_mut_ptr() as *mut u8,
                top_ids.len() * 4,
            );
            bare_cuda::copy_from_device_sync(ids_bytes, self.topk_ids)
                .map_err(|e| e.to_string())?;
            let sc_bytes = std::slice::from_raw_parts_mut(
                sel_scores.as_mut_ptr() as *mut u8,
                sel_scores.len() * 4,
            );
            bare_cuda::copy_from_device_sync(sc_bytes, self.sel_scores_f32)
                .map_err(|e| e.to_string())?;
        }

        let mut tokens = Vec::with_capacity(blk);
        tokens.push(anchor_tok);
        let mut q_probs = Vec::with_capacity(k_steps);
        let mut step_logits = vec![f32::NEG_INFINITY; self.valid_vocab_size];

        for step in 0..k_steps {
            step_logits.fill(f32::NEG_INFINITY);
            for j in 0..TOP_K {
                let id = top_ids[step * TOP_K + j] as usize;
                if id < self.valid_vocab_size {
                    step_logits[id] = sel_scores[step * TOP_K + j];
                }
            }
            let q = logits_to_probs(
                &step_logits,
                self.valid_vocab_size,
                sampling.temperature,
                sampling.top_p,
            );
            let next_tok = sample_from_probs(&q, rng);
            tokens.push(next_tok);
            q_probs.push(q);
        }

        Ok((tokens, q_probs))
    }
}

pub enum SpecSnapshot {
    Dspark(crate::dspark::DsparkSnapshot),
    Dflash2(Dflash2Snapshot),
}

pub enum SpecDrafter {
    Dspark(Box<crate::dspark::DsparkEngine>),
    Dflash2(Box<DFlash2Engine>),
}

impl SpecDrafter {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Dspark(_) => "dspark",
            Self::Dflash2(_) => "dflash2",
        }
    }

    pub(crate) fn prewarm_draft_graphs(
        &mut self,
        engine: &InklingEngine,
        steps: impl IntoIterator<Item = usize>,
    ) -> Result<(), String> {
        if let Self::Dflash2(d) = self {
            for k in steps {
                let blk = k.clamp(1, d.cfg.block_size - 1) + 1;
                d.ensure_draft_graph(DraftTarget::Inkling(engine), blk)?;
            }
        }
        Ok(())
    }

    pub(crate) fn commit_decode_context(
        &mut self,
        engine: &InklingEngine,
        taps_bf16: u64,
        start_pos: usize,
        count: usize,
        final_step: bool,
    ) -> Result<(), String> {
        match self {
            Self::Dspark(d) => d.commit_context(engine, taps_bf16, start_pos, count),
            Self::Dflash2(d) if final_step => d.commit_context(engine, taps_bf16, start_pos, count),
            Self::Dflash2(d) => {
                d.enqueue_context(DraftTarget::Inkling(engine), taps_bf16, start_pos, count)
            }
        }
    }

    pub fn commit_context(
        &mut self,
        engine: &InklingEngine,
        taps_bf16: u64,
        start_pos: usize,
        count: usize,
    ) -> Result<(), String> {
        match self {
            Self::Dspark(d) => d.commit_context(engine, taps_bf16, start_pos, count),
            Self::Dflash2(d) => d.commit_context(engine, taps_bf16, start_pos, count),
        }
    }

    pub fn draft_block(
        &mut self,
        engine: &InklingEngine,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
    ) -> Result<Vec<u32>, String> {
        match self {
            Self::Dspark(d) => d.draft_block(engine, anchor_tok, start_pos, draft_steps),
            Self::Dflash2(d) => d.draft_block(engine, anchor_tok, start_pos, draft_steps),
        }
    }

    /// Greedy draft block with tree-drafting side information (DFlash2 only).
    pub fn draft_tree(
        &mut self,
        engine: &InklingEngine,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
    ) -> Result<DraftTree, String> {
        match self {
            Self::Dspark(_) => Err(String::from("tree drafting needs the DFlash2 drafter")),
            Self::Dflash2(d) => d.draft_tree(engine, anchor_tok, start_pos, draft_steps),
        }
    }

    pub fn draft_block_sampled(
        &mut self,
        engine: &InklingEngine,
        anchor_tok: u32,
        start_pos: usize,
        draft_steps: usize,
        sampling: &SamplingParams,
        rng: &mut Rng,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), String> {
        match self {
            Self::Dspark(d) => {
                d.draft_block_sampled(engine, anchor_tok, start_pos, draft_steps, sampling, rng)
            }
            Self::Dflash2(d) => {
                d.draft_block_sampled(engine, anchor_tok, start_pos, draft_steps, sampling, rng)
            }
        }
    }

    pub fn ctx_snapshot_bytes(&self, engine: &InklingEngine) -> usize {
        match self {
            Self::Dspark(d) => d.ctx_snapshot_bytes(engine),
            Self::Dflash2(d) => d.ctx_snapshot_bytes(engine),
        }
    }

    pub fn alloc_ctx_snapshot(
        &self,
        engine: &InklingEngine,
        guard: &MemoryGuard,
    ) -> Result<SpecSnapshot, String> {
        match self {
            Self::Dspark(d) => d.alloc_ctx_snapshot(engine, guard).map(SpecSnapshot::Dspark),
            Self::Dflash2(d) => d.alloc_ctx_snapshot(engine, guard).map(SpecSnapshot::Dflash2),
        }
    }

    pub fn swap_ctx(
        &self,
        engine: &InklingEngine,
        snap: &mut SpecSnapshot,
        rows: usize,
    ) -> Result<(), String> {
        match (self, snap) {
            (Self::Dspark(d), SpecSnapshot::Dspark(s)) => d.swap_ctx(engine, s, rows),
            (Self::Dflash2(d), SpecSnapshot::Dflash2(s)) => d.swap_ctx(engine, s, rows),
            _ => Err(String::from("mismatched drafter and snapshot types")),
        }
    }

    pub(crate) fn ssd_ctx_geom(&self) -> String {
        match self {
            Self::Dspark(d) => d.ssd_ctx_geom(),
            Self::Dflash2(d) => d.ssd_ctx_geom(),
        }
    }

    pub(crate) fn ssd_ctx_regions(&self, max_seq_len: usize, pos: usize) -> Vec<(u64, usize)> {
        match self {
            Self::Dspark(d) => d.ssd_ctx_regions(max_seq_len, pos),
            Self::Dflash2(d) => d.ssd_ctx_regions(max_seq_len, pos),
        }
    }
}

/// One DFlash2 draft block with tree-drafting side information (see `draft_tree`).
#[derive(Debug, Clone)]
pub struct DraftTree {
    /// Anchor followed by the greedy draft tokens (`draft_steps + 1` entries).
    pub chain: Vec<u32>,
    /// Per draft step: the selector's runner-up token.
    pub alt: Vec<u32>,
    /// Per draft step: greedy successor of `alt` at the next step (None for the last step).
    pub alt_next: Vec<Option<u32>>,
    /// Per draft step: top-1 minus top-2 selector score.
    pub margin: Vec<f32>,
}

/// How `generate_speculative_tree_greedy` shapes each verify block.
#[derive(Debug, Clone, Copy)]
pub struct TreeDraftPolicy {
    /// Fork at the earliest draft step whose top-1 / top-2 margin is below this.
    pub margin_threshold: f32,
    /// Alternate-branch tokens (0 = plain chain, 1 = runner-up, 2 = runner-up + successor).
    pub branch_len: usize,
    /// Verify-block node budget (<= 8).
    pub max_nodes: usize,
    /// Shorten the chain to make room for the branch only while the recent draft
    /// acceptance rate is below this; otherwise (a draft that is nearly always right, e.g.
    /// copying) the branch shrinks or is dropped when the full chain fills the budget.
    pub truncate_below_accept: f64,
}

impl Default for TreeDraftPolicy {
    fn default() -> Self {
        Self { margin_threshold: 2.0, branch_len: 2, max_nodes: 8, truncate_below_accept: 0.98 }
    }
}

impl TreeDraftPolicy {
    /// Default policy overridden by `BARE_TREE_MARGIN`, `BARE_TREE_BRANCH`, `BARE_TREE_NODES`.
    pub fn from_env() -> Self {
        let mut p = Self::default();
        if let Some(v) = std::env::var("BARE_TREE_MARGIN").ok().and_then(|v| v.parse().ok()) {
            p.margin_threshold = v;
        }
        if let Some(v) = std::env::var("BARE_TREE_BRANCH").ok().and_then(|v| v.parse().ok()) {
            p.branch_len = v;
        }
        if let Some(v) = std::env::var("BARE_TREE_NODES").ok().and_then(|v| v.parse().ok()) {
            p.max_nodes = v;
        }
        if let Some(v) = std::env::var("BARE_TREE_TRUNC_ACCEPT").ok().and_then(|v| v.parse().ok()) {
            p.truncate_below_accept = v;
        }
        p.max_nodes = p.max_nodes.clamp(2, 8);
        p.branch_len = p.branch_len.min(2);
        p
    }

    /// Token tree for a draft block: the chain, plus (when some step is uncertain) the
    /// runner-up branch forking at the earliest such step. `recent_accept` is the recent
    /// draft acceptance rate (0..=1). Returns `(tokens, parents)`.
    pub fn build(&self, d: &DraftTree, recent_accept: f64) -> (Vec<u32>, Vec<i32>) {
        let k = d.chain.len() - 1;
        let chain = |n: usize| -> (Vec<u32>, Vec<i32>) {
            (d.chain[..=n].to_vec(), (0..=n as i32).map(|j| j - 1).collect())
        };
        let fork = if self.branch_len == 0 || k < 5 || (recent_accept > 0.0 && recent_accept < 0.40) {
            None
        } else {
            (0..k).find(|&b| d.margin[b] < self.margin_threshold)
        };
        let Some(b) = fork else {
            return chain(k.min(self.max_nodes - 1));
        };
        let truncate = recent_accept < self.truncate_below_accept;
        let room = self.max_nodes.saturating_sub(k + 1);
        if !truncate && room == 0 {
            return chain(k.min(self.max_nodes - 1));
        }
        let mut with_next = self.branch_len >= 2 && d.alt_next[b].is_some();
        if !truncate && room < 2 {
            with_next = false;
        }
        let branch = 1 + with_next as usize;
        let keep = k.min(self.max_nodes - 1 - branch);
        if b >= keep {
            return chain(k.min(self.max_nodes - 1));
        }
        let (mut toks, mut parents) = chain(keep);
        toks.push(d.alt[b]);
        parents.push(b as i32);
        if with_next {
            toks.push(d.alt_next[b].unwrap());
            parents.push(toks.len() as i32 - 2);
        }
        (toks, parents)
    }
}

/// Tree-specific counters of `generate_speculative_tree_greedy`.
#[derive(Debug, Clone, Default)]
pub struct TreeGenStats {
    /// Verify steps that carried an alternate branch.
    pub tree_steps: usize,
    /// Steps whose accepted path went through the alternate branch.
    pub branch_hits: usize,
    /// Mean verify-block node count.
    pub mean_nodes: f64,
}

/// Greedy speculative decoding with depth-1 branching draft trees (DFlash2 only). Every
/// emitted token is the target's argmax at an exactly verified position (each tree node
/// is bit-identical to the sequential forward of its root path, see
/// `InklingEngine::verify_tree_argmax`), so the output equals chain speculative decoding
/// and plain greedy decoding token for token.
pub fn generate_speculative_tree_greedy(
    engine: &mut InklingEngine,
    drafter: &mut SpecDrafter,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    draft_steps: usize,
    policy: TreeDraftPolicy,
) -> Result<(crate::dspark::SpecGenOutput, TreeGenStats), String> {
    use crate::dspark::{DraftLenController, SpecGenOutput, DRAFT_STEPS_AUTO};
    use std::time::Instant;

    if prompt_ids.is_empty() {
        return Err(String::from("prompt_ids cannot be empty"));
    }
    if !matches!(drafter, SpecDrafter::Dflash2(_)) {
        return Err(String::from("tree drafting needs the DFlash2 drafter"));
    }
    let mut kctl = DraftLenController::new(draft_steps);
    let cfg_draft_steps = if kctl.is_adaptive() { DRAFT_STEPS_AUTO } else { kctl.current() };
    let eos = engine.config().eos_token_id;

    let t_pre = Instant::now();
    let first_tok = engine.prefill_chunked(prompt_ids, &[], |eng, base_pos, taps, count| {
        drafter.commit_context(eng, taps, base_pos, count)
    })?;
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let mut generated = Vec::with_capacity(max_new_tokens);
    generated.push(first_tok);
    let mut stats = TreeGenStats::default();
    if first_tok == eos || max_new_tokens <= 1 {
        return Ok((
            SpecGenOutput {
                token_ids: generated,
                prefill_ms,
                decode_ms: 0.0,
                decode_tok_s: 0.0,
                steps: 0,
                lookup_steps: None,
                draft_steps: cfg_draft_steps,
                mean_draft_steps: 0.0,
                k_switches: 0,
                mean_accept_len: 1.0,
                accept_rate_pct: 0.0,
                mean_tpot_ms: 0.0,
                median_tpot_ms: 0.0,
                mean_unique_experts_per_layer: 0.0,
                draft_ms: 0.0,
                verify_ms: 0.0,
                commit_ms: 0.0,
            },
            stats,
        ));
    }

    engine.reset_unique_experts_counter();
    let ks = kctl.possible_ks();
    engine.prewarm_verify_graphs(ks.iter().map(|k| (k + 1).min(policy.max_nodes)))?;
    engine.prewarm_tree_graphs(ks.iter().flat_map(|&k| (k + 2).min(policy.max_nodes)..=(k + 3).min(policy.max_nodes)))?;
    if let SpecDrafter::Dflash2(d) = drafter {
        d.prewarm_tree_draft_graphs(engine, ks.iter().copied())?;
    }

    let host_accept = std::env::var("BARE_HOST_ACCEPT").as_deref() == Ok("1");
    if !host_accept {
        engine.prewarm_accept_graphs(ks.iter().flat_map(|&k| {
            let chain = (k + 1).min(policy.max_nodes);
            let trees = (k + 2).min(policy.max_nodes)..=(k + 3).min(policy.max_nodes);
            std::iter::once((chain, false)).chain(trees.map(|m| (m, true)))
        }))?;
    }
    let mut cur_tok = first_tok;
    let (mut steps, mut sum_k, mut sum_nodes) = (0usize, 0usize, 0usize);
    let (mut total_accepted_draft, mut total_drafted) = (0usize, 0usize);
    let (mut draft_ms, mut verify_ms, mut commit_ms) = (0.0, 0.0, 0.0);
    let mut tpot_samples_ms: Vec<f64> = Vec::new();
    // (accepted, examined) draft tokens of the last 8 steps.
    let mut recent: Vec<(usize, usize)> = Vec::with_capacity(8);
    let t_dec = Instant::now();

    while generated.len() < max_new_tokens {
        let base_pos = engine.pos;
        let t_step = Instant::now();
        let k_steps = kctl.current();

        let t0 = Instant::now();
        let dt = drafter.draft_tree(engine, cur_tok, base_pos, k_steps)?;
        let recent_accept = if recent.is_empty() {
            0.0
        } else {
            let (a, e) = recent.iter().fold((0, 0), |(a, e), &(x, y)| (a + x, e + y));
            if e == 0 { 1.0 } else { a as f64 / e as f64 }
        };
        let (toks, parents) = policy.build(&dt, recent_accept);
        draft_ms += t0.elapsed().as_secs_f64() * 1000.0;
        let is_tree = parents.iter().enumerate().any(|(j, &p)| p != j as i32 - 1);

        // Verify + greedy acceptance + commit: one fused graph with a single host sync
        // (BARE_HOST_ACCEPT=1: separate verify, host walk and commit launches).
        let step_start = generated.len();
        let (path, taps, hit_eos, accepted, examined) = if host_accept {
            let t1 = Instant::now();
            let (argmax, taps) = if is_tree {
                engine.verify_tree_argmax(&toks, &parents)?
            } else {
                engine.verify_block_argmax(&toks)?
            };
            verify_ms += t1.elapsed().as_secs_f64() * 1000.0;
            // Walk the tree along the target's argmax.
            let mut path = vec![0usize];
            let (mut accepted, mut examined) = (0usize, 0usize);
            let mut hit_eos = false;
            loop {
                let cur = *path.last().unwrap();
                let t = argmax[cur];
                generated.push(t);
                if t == eos || generated.len() >= max_new_tokens {
                    hit_eos = true;
                    break;
                }
                let children: Vec<usize> = (0..toks.len()).filter(|&c| parents[c] == cur as i32).collect();
                if children.is_empty() {
                    break;
                }
                examined += 1;
                match children.into_iter().find(|&c| toks[c] == t) {
                    Some(c) => {
                        accepted += 1;
                        path.push(c);
                    }
                    None => break,
                }
            }
            let t2 = Instant::now();
            if is_tree {
                engine.commit_verified_tree(&path)?;
            } else {
                engine.commit_verified(path.len())?;
            }
            let committed: Vec<u32> = path.iter().map(|&n| toks[n]).collect();
            engine.record_committed_tokens(&committed, false);
            commit_ms += t2.elapsed().as_secs_f64() * 1000.0;
            (path, taps, hit_eos, accepted, examined)
        } else {
            let t1 = Instant::now();
            let out = engine.verify_accept_commit(&toks, Some(&parents), eos, max_new_tokens - generated.len())?;
            verify_ms += t1.elapsed().as_secs_f64() * 1000.0;
            generated.extend_from_slice(&out.emitted);
            // Draft tokens examined: one per node whose emitted token was checked against
            // its children (every emitted token but a stop / leaf one).
            let accepted = out.path.len() - 1;
            let last = *out.path.last().unwrap();
            let last_has_children = parents.contains(&(last as i32));
            let examined = accepted + usize::from(!out.hit_stop && last_has_children);
            (out.path, out.taps, out.hit_stop, accepted, examined)
        };
        let n_commit = path.len();
        if is_tree {
            stats.tree_steps += 1;
            if path.iter().enumerate().any(|(d, &n)| n != d) {
                stats.branch_hits += 1;
            }
        }

        let t2 = Instant::now();
        drafter.commit_decode_context(engine, taps, base_pos, n_commit, hit_eos)?;
        commit_ms += t2.elapsed().as_secs_f64() * 1000.0;

        let emitted = generated.len() - step_start;
        let per_tok_ms = t_step.elapsed().as_secs_f64() * 1000.0 / emitted.max(1) as f64;
        tpot_samples_ms.extend(std::iter::repeat_n(per_tok_ms, emitted));
        total_accepted_draft += accepted;
        total_drafted += examined;
        kctl.observe(accepted, examined);
        if recent.len() == 8 {
            recent.remove(0);
        }
        recent.push((accepted, examined));
        sum_k += k_steps;
        sum_nodes += toks.len();
        steps += 1;
        cur_tok = *generated.last().unwrap();
        if hit_eos {
            break;
        }
    }

    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let decode_toks = generated.len().saturating_sub(1);
    tpot_samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_tpot_ms = match tpot_samples_ms.len() {
        0 => 0.0,
        n if n % 2 == 0 => 0.5 * (tpot_samples_ms[n / 2 - 1] + tpot_samples_ms[n / 2]),
        n => tpot_samples_ms[n / 2],
    };
    let eff_layers = engine.config().text_config.effective_num_layers();
    stats.mean_nodes = if steps > 0 { sum_nodes as f64 / steps as f64 } else { 0.0 };
    let out = SpecGenOutput {
        token_ids: generated,
        prefill_ms,
        decode_ms,
        decode_tok_s: if decode_ms > 0.0 { decode_toks as f64 / (decode_ms / 1000.0) } else { 0.0 },
        steps,
        lookup_steps: None,
        draft_steps: cfg_draft_steps,
        mean_draft_steps: if steps > 0 { sum_k as f64 / steps as f64 } else { 0.0 },
        k_switches: kctl.switches(),
        mean_accept_len: if steps > 0 { decode_toks as f64 / steps as f64 } else { 0.0 },
        accept_rate_pct: if total_drafted > 0 {
            total_accepted_draft as f64 * 100.0 / total_drafted as f64
        } else {
            0.0
        },
        mean_tpot_ms: if decode_toks > 0 { decode_ms / decode_toks as f64 } else { 0.0 },
        median_tpot_ms,
        mean_unique_experts_per_layer: if steps > 0 && eff_layers > 0 {
            engine.unique_experts_total() as f64 / (steps * eff_layers) as f64
        } else {
            0.0
        },
        draft_ms,
        verify_ms,
        commit_ms,
    };
    Ok((out, stats))
}

/// Chain vs tree speculative decoding on the real model (GB10 + Inkling-2-Mini + DFlash2):
/// `BARE_TREE_PROMPTS=a.txt,b.txt cargo test --release -p bare-model --lib tree_bench -- --ignored --nocapture`
/// Optional: `BARE_TREE_TOKENS` (512), `BARE_TREE_K` (auto), `BARE_TREE_RUNS` (1),
/// `BARE_TREE_MODES` (chain,tree), `BARE_TREE_M1=1` (also K=1 speculative and plain M = 1
/// greedy decode through the verify path, the FP8-dense reference),
/// `BARE_TREE_MARGIN` / `BARE_TREE_BRANCH` / `BARE_TREE_NODES` (policy).
#[cfg(test)]
mod tree_bench {
    use std::path::PathBuf;
    use std::sync::Arc;

    use bare_cuda::{CudaContext, CudaDevice};
    use bare_runtime::comm::NoopCommunicator;
    use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};

    use super::{generate_speculative_tree_greedy, DFlash2Engine, SpecDrafter, TreeDraftPolicy};
    use crate::{
        generate_speculative_multimodal_stream, BareTokenizer, InklingEngine, InklingModelConfig, InklingTextWeights,
        QuantConfig, SafetensorsArchive, ShardConfig, DRAFT_STEPS_AUTO,
    };

    fn snapshot(repo: &str, file: &str) -> Option<PathBuf> {
        let home = std::env::var("HOME").ok()?;
        let snaps = PathBuf::from(home).join(format!(".cache/huggingface/hub/models--{repo}/snapshots"));
        std::fs::read_dir(snaps).ok()?.flatten().map(|e| e.path()).find(|p| p.join(file).exists())
    }

    fn fnv1a(ids: &[u32]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for id in ids {
            for b in id.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        h
    }

    #[test]
    #[ignore = "needs GPU + Inkling-2-Mini + DFlash2 weights"]
    fn tree_bench() {
        let (Some(dir), Some(d2_dir)) = (
            std::env::var("BARE_MODEL_DIR")
                .ok()
                .map(PathBuf::from)
                .or_else(|| snapshot("thinkingmachines--Inkling-2-Mini", "model-00001-of-00001.safetensors")),
            snapshot("incoai--Inkling-2-Mini-DFlash2", "model.safetensors"),
        ) else {
            eprintln!("skipping: model directories not found");
            return;
        };
        let Ok(prompts) = std::env::var("BARE_TREE_PROMPTS") else {
            eprintln!("skipping: BARE_TREE_PROMPTS not set");
            return;
        };
        let env_usize = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let n_tokens = env_usize("BARE_TREE_TOKENS", 512);
        let runs = env_usize("BARE_TREE_RUNS", 1);
        let k = match std::env::var("BARE_TREE_K").as_deref() {
            Ok("auto") | Err(_) => DRAFT_STEPS_AUTO,
            Ok(v) => v.parse().unwrap(),
        };
        let modes = std::env::var("BARE_TREE_MODES").unwrap_or_else(|_| String::from("chain,tree"));
        let policy = TreeDraftPolicy::from_env();

        let cfg = InklingModelConfig::from_file(dir.join("config.json")).unwrap();
        let quant = QuantConfig::from_file(dir.join("hf_quant_config.json")).unwrap();
        let st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors")).unwrap();
        let tw = InklingTextWeights::bind(&st, &cfg, &quant, ShardConfig::default()).unwrap();
        let tok = BareTokenizer::from_dir(&dir).unwrap();
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let dev = CudaDevice::get(0).unwrap();
        let ctx = CudaContext::primary(&dev).unwrap();
        let max_seq = 16384;
        let mut eng = InklingEngine::new(ctx, &st, &tw, cfg.clone(), &guard, Arc::new(NoopCommunicator), max_seq).unwrap();
        eng.enable_fp8_dense(&guard).unwrap();
        let d2 = DFlash2Engine::load(&d2_dir, &eng, &guard, max_seq).unwrap();
        let mut drafter = SpecDrafter::Dflash2(Box::new(d2));
        eprintln!("policy {policy:?} K={k} tokens={n_tokens}");

        for path in prompts.split(',') {
            let name = std::path::Path::new(path).file_stem().unwrap().to_string_lossy().to_string();
            let ids = tok.encode(&std::fs::read_to_string(path).unwrap(), false).unwrap();
            let mut hashes = Vec::new();
            for _ in 0..runs {
                for mode in modes.split(',') {
                    eng.reset_caches().unwrap();
                    let (out, extra) = match mode {
                        "chain" => {
                            let o = generate_speculative_multimodal_stream(
                                &mut eng, &mut drafter, &ids, &[], n_tokens, k, &mut |_| true,
                            )
                            .unwrap();
                            (o, String::new())
                        }
                        "tree" => {
                            let (o, s) =
                                generate_speculative_tree_greedy(&mut eng, &mut drafter, &ids, n_tokens, k, policy).unwrap();
                            let e = format!(
                                " | nodes={:.2} tree_steps={} branch_hits={}",
                                s.mean_nodes, s.tree_steps, s.branch_hits
                            );
                            (o, e)
                        }
                        other => panic!("unknown mode {other}"),
                    };
                    let h = fnv1a(&out.token_ids);
                    hashes.push(h);
                    eprintln!(
                        "{name} {mode:5} {:7.2} tok/s | tokens/step={:.2} steps={} mean_K={:.2} | draft={:.0} verify={:.0} commit={:.0} ms | verify/step={:.2} ms | hash={h:016x}{extra}",
                        out.decode_tok_s,
                        out.mean_accept_len,
                        out.steps,
                        out.mean_draft_steps,
                        out.draft_ms,
                        out.verify_ms,
                        out.commit_ms,
                        out.verify_ms / out.steps.max(1) as f64,
                    );
                }
            }
            if std::env::var("BARE_TREE_M1").is_ok() {
                eng.reset_caches().unwrap();
                let o = generate_speculative_multimodal_stream(&mut eng, &mut drafter, &ids, &[], n_tokens, 1, &mut |_| true)
                    .unwrap();
                let h = fnv1a(&o.token_ids);
                eprintln!("{name} K=1 speculative hash={h:016x}");
                hashes.push(h);
                // Target-only greedy, one M = 1 verify forward per token (same FP8-dense
                // numerics as the speculative paths; the single-token step_one_token path
                // ignores --fp8-dense and runs BF16 dense GEMMs).
                eng.reset_caches().unwrap();
                let eos = eng.config().eos_token_id;
                let mut out = vec![eng.prefill_chunked(&ids, &[], |_, _, _, _| Ok(())).unwrap()];
                while out.len() < n_tokens && *out.last().unwrap() != eos {
                    let (am, _) = eng.verify_block_argmax(&[*out.last().unwrap()]).unwrap();
                    eng.commit_verified(1).unwrap();
                    out.push(am[0]);
                }
                let h = fnv1a(&out);
                eprintln!("{name} M=1 greedy hash={h:016x}");
                hashes.push(h);
            }
            assert!(hashes.windows(2).all(|w| w[0] == w[1]), "{name}: output hashes differ: {hashes:x?}");
            eprintln!("{name}: all {} runs identical ({:016x})", hashes.len(), hashes[0]);
        }
    }
}
