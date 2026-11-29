//! Qwen3-MoE backend (`model_type: "qwen3_moe"`, e.g. Qwen3-30B-A3B) with ModelOpt NVFP4
//! weights: RMSNorm, NeoX RoPE, GQA with per-head q/k RMSNorm, softmax top-8 MoE.
//!
//! Every linear except the router (`mlp.gate`) and `lm_head` is NVFP4 (`U8 [out, in/2]`
//! e2m1 pairs, `F8_E4M3 [out, in/16]` block scales, an `F32` per-tensor `weight_scale_2`).
//! Activations and the KV cache stay BF16 (the checkpoint's FP4 `input_scale` and FP8
//! `k_scale` / `v_scale` are not used).

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use bare_cuda::kernels::InklingKernels;
use bare_cuda::qwen_kernels::QwenKernels;
use bare_cuda::{CudaContext, CudaGraphExec, CudaStream, DeviceBuffer};
use bare_runtime::arena::{UnifiedArena, DEFAULT_ARENA_ALIGN};
use bare_runtime::mem_guard::MemoryGuard;
use serde::Deserialize;

use crate::engine::{argmax_f32, compute_prefix_reuse_len, MAX_PREFILL_B, MAX_VERIFY_B};
use crate::safetensors::{DType, SafetensorsArchive, TensorView};

// ---------------------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3MoeConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub vocab_size: usize,
    #[serde(default)]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub eos_token_id: u32,
    #[serde(default)]
    pub mlp_only_layers: Vec<usize>,
    #[serde(default = "default_one")]
    pub decoder_sparse_step: usize,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub use_sliding_window: bool,
}

fn default_head_dim() -> usize {
    128
}
fn default_true() -> bool {
    true
}
fn default_one() -> usize {
    1
}

impl Qwen3MoeConfig {
    pub fn from_json(text: &str) -> Result<Self, String> {
        let cfg: Self = serde_json::from_str(text).map_err(|e| format!("invalid qwen3_moe config.json: {e}"))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let text = std::fs::read_to_string(p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
        Self::from_json(&text)
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    /// Rejects configurations the kernels do not implement.
    pub fn validate(&self) -> Result<(), String> {
        let fail = |m: String| Err(format!("unsupported qwen3_moe config: {m}"));
        if self.model_type != "qwen3_moe" {
            return fail(format!("model_type {:?}", self.model_type));
        }
        if self.head_dim != 128 {
            return fail(format!("head_dim {} (attention kernels need 128)", self.head_dim));
        }
        if self.num_experts_per_tok != 8 {
            return fail(format!("num_experts_per_tok {} (MoE kernels route top-8)", self.num_experts_per_tok));
        }
        if self.num_experts == 0 || self.num_experts > 256 {
            return fail(format!("num_experts {} (1..=256)", self.num_experts));
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            return fail(String::from("num_attention_heads must be a multiple of num_key_value_heads"));
        }
        if !self.mlp_only_layers.is_empty() || self.decoder_sparse_step != 1 {
            return fail(String::from("dense MLP layers (mlp_only_layers / decoder_sparse_step)"));
        }
        if self.attention_bias || self.use_sliding_window {
            return fail(String::from("attention bias / sliding window"));
        }
        if self.tie_word_embeddings {
            return fail(String::from("tied word embeddings"));
        }
        for (name, v, m) in [
            ("hidden_size", self.hidden_size, 128),
            ("moe_intermediate_size", self.moe_intermediate_size, 64),
            ("q_dim", self.q_dim(), 128),
            ("kv_dim", self.kv_dim(), 128),
        ] {
            if v == 0 || v % m != 0 {
                return fail(format!("{name} {v} must be a positive multiple of {m}"));
            }
        }
        Ok(())
    }
}

/// `hf_quant_config.json` (ModelOpt): only NVFP4 with 16-element groups is supported.
pub fn check_quant_config(path: impl AsRef<Path>) -> Result<Vec<String>, String> {
    #[derive(Deserialize)]
    struct Quant {
        quant_algo: String,
        #[serde(default)]
        group_size: Option<usize>,
        #[serde(default)]
        exclude_modules: Vec<String>,
    }
    #[derive(Deserialize)]
    struct Root {
        quantization: Quant,
    }
    let p = path.as_ref();
    let text = std::fs::read_to_string(p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
    let root: Root = serde_json::from_str(&text).map_err(|e| format!("invalid {}: {e}", p.display()))?;
    if root.quantization.quant_algo != "NVFP4" || root.quantization.group_size.unwrap_or(16) != 16 {
        return Err(format!(
            "unsupported quantization {} (group {:?}); qwen3_moe needs ModelOpt NVFP4 / 16",
            root.quantization.quant_algo, root.quantization.group_size
        ));
    }
    Ok(root.quantization.exclude_modules)
}

// ---------------------------------------------------------------------------------------
// Sharded safetensors
// ---------------------------------------------------------------------------------------

/// One or more safetensors files addressed by tensor name (`model.safetensors.index.json`
/// weight map, or a single `model.safetensors`).
pub struct ShardedSafetensors {
    archives: Vec<SafetensorsArchive>,
    by_name: HashMap<String, usize>,
}

impl ShardedSafetensors {
    pub fn open_dir(dir: &Path) -> Result<Self, String> {
        let index = dir.join("model.safetensors.index.json");
        let files: Vec<PathBuf> = if index.is_file() {
            #[derive(Deserialize)]
            struct Index {
                weight_map: HashMap<String, String>,
            }
            let text = std::fs::read_to_string(&index).map_err(|e| format!("failed to read {}: {e}", index.display()))?;
            let idx: Index = serde_json::from_str(&text).map_err(|e| format!("invalid {}: {e}", index.display()))?;
            let mut names: Vec<String> = idx.weight_map.into_values().collect();
            names.sort();
            names.dedup();
            names.into_iter().map(|f| dir.join(f)).collect()
        } else {
            vec![dir.join("model.safetensors")]
        };
        let mut archives = Vec::with_capacity(files.len());
        let mut by_name = HashMap::new();
        for (i, f) in files.iter().enumerate() {
            let a = SafetensorsArchive::open(f)?;
            for n in a.names() {
                by_name.insert(n.to_string(), i);
            }
            archives.push(a);
        }
        Ok(Self { archives, by_name })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Result<(usize, TensorView<'_>), String> {
        let i = *self.by_name.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        Ok((i, self.archives[i].get(name)?))
    }

    pub fn archive(&self, i: usize) -> &SafetensorsArchive {
        &self.archives[i]
    }

    /// Total bytes of all shard files.
    pub fn total_file_bytes(&self) -> u64 {
        self.archives.iter().map(|a| a.file_size_bytes() as u64).sum()
    }
}

// ---------------------------------------------------------------------------------------
// Weight binding (names + shapes, CPU only)
// ---------------------------------------------------------------------------------------

/// Tensor names of one NVFP4 linear (`out_features x in_features`).
#[derive(Debug, Clone)]
pub struct Nvfp4Names {
    pub weight: String,
    pub weight_scale: String,
    pub weight_scale_2: String,
    pub out_features: usize,
    pub in_features: usize,
}

#[derive(Debug, Clone)]
pub struct QwenLayerNames {
    pub input_layernorm: String,
    pub post_attention_layernorm: String,
    pub q_norm: String,
    pub k_norm: String,
    pub q: Nvfp4Names,
    pub k: Nvfp4Names,
    pub v: Nvfp4Names,
    pub o: Nvfp4Names,
    pub router: String,
    /// Per expert: (gate, up, down).
    pub experts: Vec<(Nvfp4Names, Nvfp4Names, Nvfp4Names)>,
}

#[derive(Debug, Clone)]
pub struct QwenBinding {
    pub embed: String,
    pub final_norm: String,
    pub lm_head: String,
    pub layers: Vec<QwenLayerNames>,
}

fn expect(st: &ShardedSafetensors, name: &str, dtype: DType, shape: &[usize]) -> Result<(), String> {
    let (_, v) = st.get(name)?;
    v.expect_dtype(dtype).map_err(|e| format!("{name}: {e}"))?;
    v.expect_shape(shape).map_err(|e| format!("{name}: {e}"))
}

fn bind_nvfp4(st: &ShardedSafetensors, prefix: &str, out_f: usize, in_f: usize) -> Result<Nvfp4Names, String> {
    let n = Nvfp4Names {
        weight: format!("{prefix}.weight"),
        weight_scale: format!("{prefix}.weight_scale"),
        weight_scale_2: format!("{prefix}.weight_scale_2"),
        out_features: out_f,
        in_features: in_f,
    };
    expect(st, &n.weight, DType::U8, &[out_f, in_f / 2])?;
    expect(st, &n.weight_scale, DType::F8E4M3, &[out_f, in_f / 16])?;
    let (_, s2) = st.get(&n.weight_scale_2)?;
    s2.expect_dtype(DType::F32).map_err(|e| format!("{}: {e}", n.weight_scale_2))?;
    if s2.numel() != 1 {
        return Err(format!("{}: expected a scalar", n.weight_scale_2));
    }
    Ok(n)
}

impl QwenBinding {
    pub fn bind(cfg: &Qwen3MoeConfig, st: &ShardedSafetensors) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let embed = String::from("model.embed_tokens.weight");
        expect(st, &embed, DType::BF16, &[cfg.vocab_size, h])?;
        let final_norm = String::from("model.norm.weight");
        expect(st, &final_norm, DType::BF16, &[h])?;
        let lm_head = String::from("lm_head.weight");
        expect(st, &lm_head, DType::BF16, &[cfg.vocab_size, h])?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{l}");
            let ln = |s: &str| format!("{p}.{s}.weight");
            let names = QwenLayerNames {
                input_layernorm: ln("input_layernorm"),
                post_attention_layernorm: ln("post_attention_layernorm"),
                q_norm: ln("self_attn.q_norm"),
                k_norm: ln("self_attn.k_norm"),
                q: bind_nvfp4(st, &format!("{p}.self_attn.q_proj"), cfg.q_dim(), h)?,
                k: bind_nvfp4(st, &format!("{p}.self_attn.k_proj"), cfg.kv_dim(), h)?,
                v: bind_nvfp4(st, &format!("{p}.self_attn.v_proj"), cfg.kv_dim(), h)?,
                o: bind_nvfp4(st, &format!("{p}.self_attn.o_proj"), h, cfg.q_dim())?,
                router: ln("mlp.gate"),
                experts: (0..cfg.num_experts)
                    .map(|e| {
                        let ep = format!("{p}.mlp.experts.{e}");
                        let i = cfg.moe_intermediate_size;
                        Ok((
                            bind_nvfp4(st, &format!("{ep}.gate_proj"), i, h)?,
                            bind_nvfp4(st, &format!("{ep}.up_proj"), i, h)?,
                            bind_nvfp4(st, &format!("{ep}.down_proj"), h, i)?,
                        ))
                    })
                    .collect::<Result<_, String>>()?,
            };
            for n in [&names.input_layernorm, &names.post_attention_layernorm] {
                expect(st, n, DType::BF16, &[h])?;
            }
            for n in [&names.q_norm, &names.k_norm] {
                expect(st, n, DType::BF16, &[cfg.head_dim])?;
            }
            expect(st, &names.router, DType::BF16, &[cfg.num_experts, h])?;
            layers.push(names);
        }
        Ok(Self { embed, final_norm, lm_head, layers })
    }
}

// ---------------------------------------------------------------------------------------
// GPU weights
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct GpuNvfp4 {
    w: u64,
    scale: u64,
    gscale: u64, // device f32 [1]
}

struct GpuQwenLayer {
    input_ln: u64,
    post_ln: u64,
    q_norm: u64,
    k_norm: u64,
    q: GpuNvfp4,
    k: GpuNvfp4,
    v: GpuNvfp4,
    o: GpuNvfp4,
    router: u64,
    w13: u64,       // [E][2*inter][hidden/2], rows interleaved gate j / up j
    w13_scale: u64, // [E][2*inter][hidden/16]
    w13_gs: u64,    // [E] f32 (gate == up global scale)
    w2: u64,        // [E][hidden][inter/2]
    w2_scale: u64,  // [E][hidden][inter/16]
    w2_gs: u64,     // [E] f32
}

/// Streams tensors from shard files into an arena through a staging buffer.
struct Uploader<'a> {
    st: &'a ShardedSafetensors,
    files: Vec<File>,
    stage: Vec<u8>,
}

impl<'a> Uploader<'a> {
    fn new(st: &'a ShardedSafetensors) -> Result<Self, String> {
        let files = st
            .archives
            .iter()
            .map(|a| File::open(a.file_path()).map_err(|e| format!("failed to open {}: {e}", a.file_path().display())))
            .collect::<Result<_, _>>()?;
        Ok(Self { st, files, stage: Vec::new() })
    }

    /// Reads a tensor's bytes into `buf`.
    fn read(&self, name: &str, buf: &mut Vec<u8>) -> Result<(), String> {
        let (i, v) = self.st.get(name)?;
        let off = self.st.archive(i).tensor_file_offset(&v);
        buf.resize(v.data.len(), 0);
        self.files[i].read_exact_at(buf, off).map_err(|e| format!("read {name}: {e}"))
    }

    fn scalar_f32(&mut self, name: &str) -> Result<f32, String> {
        let mut b = std::mem::take(&mut self.stage);
        self.read(name, &mut b)?;
        let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        self.stage = b;
        Ok(v)
    }

    fn upload(&mut self, arena: &mut UnifiedArena, name: &str) -> Result<u64, String> {
        let mut b = std::mem::take(&mut self.stage);
        self.read(name, &mut b)?;
        let ptr = upload_bytes(arena, &b)?;
        self.stage = b;
        Ok(ptr)
    }
}

fn upload_bytes(arena: &mut UnifiedArena, bytes: &[u8]) -> Result<u64, String> {
    let s = arena.alloc_aligned(bytes.len().max(16), DEFAULT_ARENA_ALIGN).map_err(|e| e.to_string())?;
    bare_cuda::copy_to_device_sync(s.device_ptr, bytes).map_err(|e| e.to_string())?;
    Ok(s.device_ptr)
}

fn upload_f32(arena: &mut UnifiedArena, vals: &[f32]) -> Result<u64, String> {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload_bytes(arena, &bytes)
}

fn binding_bytes(cfg: &Qwen3MoeConfig, st: &ShardedSafetensors, b: &QwenBinding) -> Result<usize, String> {
    let mut total = 0usize;
    let mut add = |name: &str| -> Result<(), String> {
        total += st.get(name)?.1.data.len() + DEFAULT_ARENA_ALIGN;
        Ok(())
    };
    add(&b.embed)?;
    add(&b.final_norm)?;
    add(&b.lm_head)?;
    for l in &b.layers {
        for n in [&l.input_layernorm, &l.post_attention_layernorm, &l.q_norm, &l.k_norm, &l.router] {
            add(n)?;
        }
        for p in [&l.q, &l.k, &l.v, &l.o] {
            add(&p.weight)?;
            add(&p.weight_scale)?;
        }
        for (g, u, d) in &l.experts {
            for p in [g, u, d] {
                add(&p.weight)?;
                add(&p.weight_scale)?;
            }
        }
    }
    // Per-tensor scalars and per-expert global scales.
    total += cfg.num_hidden_layers * (4 + 2 * cfg.num_experts) * 4 + cfg.num_hidden_layers * 16 * DEFAULT_ARENA_ALIGN;
    Ok(total)
}

// ---------------------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------------------

pub struct Qwen3MoeEngine {
    stream: CudaStream,
    ik: InklingKernels,
    qk: QwenKernels,
    cfg: Qwen3MoeConfig,
    _weights_arena: UnifiedArena,
    _arena: UnifiedArena,
    embed: u64,
    final_norm: u64,
    lm_head: u64,
    w2_denom: u64, // device f32 [1] = 1.0 (global scale = per-expert gs / 1)
    layers: Vec<GpuQwenLayer>,
    k_caches: Vec<u64>,
    v_caches: Vec<u64>,

    tok_ids: DeviceBuffer,   // [MAX_PREFILL_B] i32
    base_pos: DeviceBuffer,  // [1] i32
    tile_pos: DeviceBuffer,  // [MAX_PREFILL_B / ATTN_TILE] i32: base_pos + i * ATTN_TILE
    argmax_ids: DeviceBuffer, // [MAX_VERIFY_B] i32
    logits_host: DeviceBuffer, // [1][vocab] f32
    hidden: u64,
    normed: u64,
    q: u64,
    k: u64,
    v: u64,
    attn_out_f32: u64,
    lse_f32: u64,
    attn_part_out: u64,
    attn_part_m: u64,
    attn_part_l: u64,
    attn_bf16: u64,
    proj_out: u64,
    router_logits: u64,
    topk_ids: u64,
    topk_weights: u64,
    moe_act: u64,
    moe_part: u64,
    moe_perm: u64,
    moe_unique_e: u64,
    moe_counts: u64,
    moe_slots: u64,
    moe_num: u64,
    moe_sorted: u64,
    moe_work: u64,
    final_normed: u64,

    decode_graph: Option<CudaGraphExec>,
    pub pos: usize,
    pub max_seq_len: usize,
    prefill_chunk: usize,
    resident_tokens: Vec<u32>,
    // Dropped last: every buffer, module and stream above needs the context alive.
    ctx: CudaContext,
}

const ATTN_SPLITS: i32 = 12;
/// Tokens per launch of the decode split-K attention kernel on the exact prefill path:
/// it uses 32 * G * m threads, and Qwen3-MoE's GQA group G = 8 caps m at 4.
const ATTN_TILE: usize = 4;

impl Qwen3MoeEngine {
    /// Loads a Qwen3-MoE NVFP4 checkpoint directory onto the GPU.
    pub fn load(dir: &Path, ctx: CudaContext, guard: &MemoryGuard, max_seq_len: usize) -> Result<Self, String> {
        let cfg = Qwen3MoeConfig::from_file(dir.join("config.json"))?;
        let excluded = check_quant_config(dir.join("hf_quant_config.json"))?;
        if !excluded.iter().any(|m| m == "lm_head") {
            return Err(String::from("expected lm_head to be excluded from NVFP4 quantization"));
        }
        let st = ShardedSafetensors::open_dir(dir)?;
        let binding = QwenBinding::bind(&cfg, &st)?;
        Self::from_binding(cfg, &st, &binding, ctx, guard, max_seq_len)
    }

    pub fn from_binding(
        cfg: Qwen3MoeConfig,
        st: &ShardedSafetensors,
        b: &QwenBinding,
        ctx: CudaContext,
        guard: &MemoryGuard,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        ctx.set_current().map_err(|e| e.to_string())?;
        let stream = CudaStream::new().map_err(|e| e.to_string())?;
        let ik = InklingKernels::load().map_err(|e| e.to_string())?;
        let qk = QwenKernels::load().map_err(|e| e.to_string())?;
        let h = cfg.hidden_size;
        let inter = cfg.moe_intermediate_size;
        let e_n = cfg.num_experts;

        // ---- weights ----
        let mut warena =
            UnifiedArena::allocate_device(binding_bytes(&cfg, st, b)?, guard).map_err(|e| e.to_string())?;
        let mut up = Uploader::new(st)?;
        let embed = up.upload(&mut warena, &b.embed)?;
        let final_norm = up.upload(&mut warena, &b.final_norm)?;
        let lm_head = up.upload(&mut warena, &b.lm_head)?;
        let w2_denom = upload_f32(&mut warena, &[1.0])?;
        let mut layers = Vec::with_capacity(b.layers.len());
        let mut gate = Vec::new();
        let mut upw = Vec::new();
        for l in &b.layers {
            let nv = |p: &Nvfp4Names, up: &mut Uploader<'_>, a: &mut UnifiedArena| -> Result<GpuNvfp4, String> {
                let w = up.upload(a, &p.weight)?;
                let scale = up.upload(a, &p.weight_scale)?;
                let gs = up.scalar_f32(&p.weight_scale_2)?;
                Ok(GpuNvfp4 { w, scale, gscale: upload_f32(a, &[gs])? })
            };
            let q = nv(&l.q, &mut up, &mut warena)?;
            let k = nv(&l.k, &mut up, &mut warena)?;
            let v = nv(&l.v, &mut up, &mut warena)?;
            let o = nv(&l.o, &mut up, &mut warena)?;

            // Experts: pack W13 with interleaved gate/up rows (row 2j = gate j, 2j + 1 = up j)
            // as the shared MoE kernels expect, then W2 as-is.
            let w13_row = h / 2;
            let s13_row = h / 16;
            let w13 = warena.alloc_aligned(e_n * 2 * inter * w13_row, DEFAULT_ARENA_ALIGN).map_err(|e| e.to_string())?.device_ptr;
            let w13_scale = warena.alloc_aligned(e_n * 2 * inter * s13_row, DEFAULT_ARENA_ALIGN).map_err(|e| e.to_string())?.device_ptr;
            let w2_row = inter / 2;
            let s2_row = inter / 16;
            let w2 = warena.alloc_aligned(e_n * h * w2_row, DEFAULT_ARENA_ALIGN).map_err(|e| e.to_string())?.device_ptr;
            let w2_scale = warena.alloc_aligned(e_n * h * s2_row, DEFAULT_ARENA_ALIGN).map_err(|e| e.to_string())?.device_ptr;
            let mut g13 = Vec::with_capacity(e_n);
            let mut g2 = Vec::with_capacity(e_n);
            let mut packed = Vec::new();
            for (e, (gp, upp, dp)) in l.experts.iter().enumerate() {
                let gs_g = up.scalar_f32(&gp.weight_scale_2)?;
                let gs_u = up.scalar_f32(&upp.weight_scale_2)?;
                if gs_g != gs_u {
                    return Err(format!(
                        "{} and {} have different global scales ({gs_g} vs {gs_u}); fused W13 needs them equal",
                        gp.weight_scale_2, upp.weight_scale_2
                    ));
                }
                g13.push(gs_g);
                g2.push(up.scalar_f32(&dp.weight_scale_2)?);
                for (wname, uname, row, base) in [
                    (&gp.weight, &upp.weight, w13_row, w13),
                    (&gp.weight_scale, &upp.weight_scale, s13_row, w13_scale),
                ] {
                    up.read(wname, &mut gate)?;
                    up.read(uname, &mut upw)?;
                    packed.clear();
                    packed.reserve(2 * inter * row);
                    for j in 0..inter {
                        packed.extend_from_slice(&gate[j * row..(j + 1) * row]);
                        packed.extend_from_slice(&upw[j * row..(j + 1) * row]);
                    }
                    bare_cuda::copy_to_device_sync(base + (e * 2 * inter * row) as u64, &packed)
                        .map_err(|e| e.to_string())?;
                }
                up.read(&dp.weight, &mut gate)?;
                bare_cuda::copy_to_device_sync(w2 + (e * h * w2_row) as u64, &gate).map_err(|e| e.to_string())?;
                up.read(&dp.weight_scale, &mut gate)?;
                bare_cuda::copy_to_device_sync(w2_scale + (e * h * s2_row) as u64, &gate).map_err(|e| e.to_string())?;
            }
            layers.push(GpuQwenLayer {
                input_ln: up.upload(&mut warena, &l.input_layernorm)?,
                post_ln: up.upload(&mut warena, &l.post_attention_layernorm)?,
                q_norm: up.upload(&mut warena, &l.q_norm)?,
                k_norm: up.upload(&mut warena, &l.k_norm)?,
                q,
                k,
                v,
                o,
                router: up.upload(&mut warena, &l.router)?,
                w13,
                w13_scale,
                w13_gs: upload_f32(&mut warena, &g13)?,
                w2,
                w2_scale,
                w2_gs: upload_f32(&mut warena, &g2)?,
            });
        }

        // ---- KV caches + scratch ----
        let mb = MAX_PREFILL_B;
        let heads = cfg.num_attention_heads;
        let kv_row = cfg.kv_dim() * 2;
        let topk = 8usize;
        let max_groups = (e_n + mb).min(mb * 8).max(64);
        let max_work = InklingKernels::moe_mma_max_work(e_n, mb);
        let scratch_sizes = [
            mb * h * 2,                     // hidden
            mb * h * 2,                     // normed
            mb * cfg.q_dim() * 2,           // q
            mb * cfg.kv_dim() * 2,          // k
            mb * cfg.kv_dim() * 2,          // v
            mb * cfg.q_dim() * 4,           // attn_out_f32
            mb * heads * 4,                 // lse
            MAX_VERIFY_B * heads * ATTN_SPLITS as usize * cfg.head_dim * 4, // split-K partials (<= 8 tokens)
            MAX_VERIFY_B * heads * ATTN_SPLITS as usize * 4,
            MAX_VERIFY_B * heads * ATTN_SPLITS as usize * 4,
            mb * cfg.q_dim() * 2,           // attn_bf16
            mb * h * 2,                     // proj_out
            mb * e_n * 4,                   // router logits
            mb * topk * 4,                  // topk ids
            mb * topk * 4,                  // topk weights
            mb * topk * inter * 2,          // moe act
            mb * topk * h * 4,              // moe partials
            mb * topk * 4,                  // tok perm
            max_groups * 4,
            max_groups * 4,
            max_groups * 8 * 4,
            16,
            mb * topk * 4,                  // sorted slots
            max_work * 16,                  // work items
            mb * h * 2,                     // final normed
        ];
        let arena_bytes = 2 * cfg.num_hidden_layers * (max_seq_len * kv_row + DEFAULT_ARENA_ALIGN)
            + scratch_sizes.iter().map(|s| s + DEFAULT_ARENA_ALIGN).sum::<usize>();
        let mut arena = UnifiedArena::allocate_device(arena_bytes, guard).map_err(|e| e.to_string())?;
        let mut alloc = |bytes: usize| -> Result<u64, String> {
            arena.alloc_aligned(bytes.max(16), DEFAULT_ARENA_ALIGN).map(|s| s.device_ptr).map_err(|e| e.to_string())
        };
        let mut k_caches = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_caches = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            k_caches.push(alloc(max_seq_len * kv_row)?);
            v_caches.push(alloc(max_seq_len * kv_row)?);
        }
        let mut sp = scratch_sizes.iter().map(|&s| alloc(s)).collect::<Result<Vec<_>, _>>()?.into_iter();
        let mut nx = || sp.next().unwrap();
        let (hidden, normed, q, k, v) = (nx(), nx(), nx(), nx(), nx());
        let (attn_out_f32, lse_f32, attn_part_out, attn_part_m, attn_part_l) = (nx(), nx(), nx(), nx(), nx());
        let (attn_bf16, proj_out, router_logits, topk_ids, topk_weights) = (nx(), nx(), nx(), nx(), nx());
        let (moe_act, moe_part, moe_perm, moe_unique_e, moe_counts) = (nx(), nx(), nx(), nx(), nx());
        let (moe_slots, moe_num, moe_sorted, moe_work, final_normed) = (nx(), nx(), nx(), nx(), nx());

        let alloc_managed = |bytes: usize| DeviceBuffer::alloc_managed(bytes).map_err(|e| e.to_string());
        Ok(Self {
            tok_ids: alloc_managed(mb * 4)?,
            base_pos: alloc_managed(4)?,
            tile_pos: alloc_managed(MAX_PREFILL_B.div_ceil(ATTN_TILE) * 4)?,
            argmax_ids: alloc_managed(MAX_VERIFY_B * 4)?,
            logits_host: alloc_managed(cfg.vocab_size * 4)?,
            ctx,
            stream,
            ik,
            qk,
            cfg,
            _weights_arena: warena,
            _arena: arena,
            embed,
            final_norm,
            lm_head,
            w2_denom,
            layers,
            k_caches,
            v_caches,
            hidden,
            normed,
            q,
            k,
            v,
            attn_out_f32,
            lse_f32,
            attn_part_out,
            attn_part_m,
            attn_part_l,
            attn_bf16,
            proj_out,
            router_logits,
            topk_ids,
            topk_weights,
            moe_act,
            moe_part,
            moe_perm,
            moe_unique_e,
            moe_counts,
            moe_slots,
            moe_num,
            moe_sorted,
            moe_work,
            final_normed,
            decode_graph: None,
            pos: 0,
            max_seq_len,
            prefill_chunk: MAX_PREFILL_B,
            resident_tokens: Vec::new(),
        })
    }

    pub fn config(&self) -> &Qwen3MoeConfig {
        &self.cfg
    }

    pub fn set_prefill_chunk(&mut self, n: usize) {
        self.prefill_chunk = n.clamp(1, MAX_PREFILL_B);
    }

    /// `true` runs prefill on the CUDA-core kernels (8-token tiles, identical arithmetic to
    /// decode); `false` (default) uses tensor-core MMA kernels for batches > 8 tokens.
    pub fn set_exact_prefill(&mut self, exact: bool) {
        self.ik.set_mma_prefill(!exact);
    }

    /// NVFP4 linear for `m` tokens: warp kernel (m <= 8), tensor cores (m > 8), or 8-token
    /// tiles of the warp kernel under exact prefill.
    fn linear_nvfp4(&self, x: u64, wt: &GpuNvfp4, m: usize, k: usize, n: usize, out: u64) -> Result<(), String> {
        let e = |e: bare_cuda::CudaError| e.to_string();
        if m > MAX_VERIFY_B && self.ik.mma_prefill() {
            return self
                .ik
                .linear_nvfp4_mma_prefill(&self.stream, x, wt.w, wt.scale, wt.gscale, m as i32, k as i32, n as i32, out)
                .map_err(e);
        }
        let mut t0 = 0;
        while t0 < m {
            let mt = (m - t0).min(MAX_VERIFY_B);
            self.qk
                .linear_nvfp4_batched(
                    &self.stream,
                    x + (t0 * k * 2) as u64,
                    wt.w,
                    wt.scale,
                    wt.gscale,
                    mt as i32,
                    k as i32,
                    n as i32,
                    out + (t0 * n * 2) as u64,
                )
                .map_err(e)?;
            t0 += mt;
        }
        Ok(())
    }

    /// Forward pass for `m` tokens whose ids / base position are already in `tok_ids` /
    /// `base_pos`. Writes KV for positions base..base+m. With `lm_head`, writes the last
    /// row's logits to `logits_host` and its argmax to `argmax_ids[0]`.
    fn enqueue_forward(&self, m: usize, lm_head: bool) -> Result<(), String> {
        let c = &self.cfg;
        let e = |e: bare_cuda::CudaError| e.to_string();
        let s = &self.stream;
        let h = c.hidden_size;
        let (qd, kvd) = (c.q_dim(), c.kv_dim());
        let heads = c.num_attention_heads as i32;
        let kv_heads = c.num_key_value_heads as i32;
        let hd = c.head_dim as i32;
        let eps = c.rms_norm_eps;
        let inter = c.moe_intermediate_size as i32;
        let e_n = c.num_experts;
        let base_pos_ptr = self.base_pos.as_device_ptr();
        let mma = m > MAX_VERIFY_B && self.ik.mma_prefill();
        let attn_scale = (c.head_dim as f32).powf(-0.5);

        self.qk.embed_rows(s, m as u32, self.embed, self.tok_ids.as_device_ptr(), h as i32, self.hidden).map_err(e)?;
        for (li, l) in self.layers.iter().enumerate() {
            // ---- attention ----
            self.ik.rms_norm_bf16(s, m as u32, self.hidden, l.input_ln, h as i32, eps, self.normed).map_err(e)?;
            self.linear_nvfp4(self.normed, &l.q, m, h, qd, self.q)?;
            self.linear_nvfp4(self.normed, &l.k, m, h, kvd, self.k)?;
            self.linear_nvfp4(self.normed, &l.v, m, h, kvd, self.v)?;
            self.ik.rms_norm_bf16(s, (m * c.num_attention_heads) as u32, self.q, l.q_norm, hd, eps, self.q).map_err(e)?;
            self.ik.rms_norm_bf16(s, (m * c.num_key_value_heads) as u32, self.k, l.k_norm, hd, eps, self.k).map_err(e)?;
            self.qk.rope_neox(s, m as u32, self.q, base_pos_ptr, heads, hd, c.rope_theta).map_err(e)?;
            self.qk.rope_neox(s, m as u32, self.k, base_pos_ptr, kv_heads, hd, c.rope_theta).map_err(e)?;
            self.ik
                .kv_cache_write_batch(s, self.k, self.v, self.k_caches[li], self.v_caches[li], base_pos_ptr, m as i32, kvd as i32, self.max_seq_len as i32)
                .map_err(e)?;
            if mma {
                self.ik
                    .attention_prefill_mma(
                        s, m as i32, self.q, self.k_caches[li], self.v_caches[li], self.q, base_pos_ptr, heads, kv_heads, 0, -1,
                        self.max_seq_len as i32, attn_scale, self.attn_out_f32, self.lse_f32,
                    )
                    .map_err(e)?;
            } else {
                // Decode-path split-K kernel; exact prefill runs it in ATTN_TILE-token tiles,
                // each reading its own base position from `tile_pos`.
                let mut t0 = 0;
                while t0 < m {
                    let mt = (m - t0).min(ATTN_TILE);
                    let pos_ptr = if m == 1 { base_pos_ptr } else { self.tile_pos.as_device_ptr() + (t0 / ATTN_TILE * 4) as u64 };
                    self.ik
                        .attention_gqa_flash_splitk(
                            s, mt as i32, self.q + (t0 * qd * 2) as u64, self.k_caches[li], self.v_caches[li], self.q, pos_ptr,
                            heads, kv_heads, 0, -1, self.max_seq_len as i32, ATTN_SPLITS, attn_scale, self.attn_part_out,
                            self.attn_part_m, self.attn_part_l,
                        )
                        .map_err(e)?;
                    self.ik
                        .attention_gqa_splitk_reduce(
                            s, mt as u32, self.attn_part_out, self.attn_part_m, self.attn_part_l, heads, ATTN_SPLITS,
                            self.attn_out_f32 + (t0 * qd * 4) as u64, self.lse_f32,
                        )
                        .map_err(e)?;
                    t0 += mt;
                }
            }
            self.ik.f32_to_bf16(s, self.attn_out_f32, (m * qd) as i32, self.attn_bf16).map_err(e)?;
            self.linear_nvfp4(self.attn_bf16, &l.o, m, qd, h, self.proj_out)?;
            self.qk.residual_add(s, self.hidden, self.proj_out, (m * h) as i32).map_err(e)?;

            // ---- MoE ----
            self.ik.rms_norm_bf16(s, m as u32, self.hidden, l.post_ln, h as i32, eps, self.normed).map_err(e)?;
            self.ik.linear_f32_batched(s, self.normed, l.router, m as i32, h as i32, e_n as i32, self.router_logits).map_err(e)?;
            self.qk
                .route_softmax_topk8(s, m as u32, self.router_logits, e_n as i32, c.norm_topk_prob, self.topk_ids, self.topk_weights)
                .map_err(e)?;
            if mma {
                let max_work = InklingKernels::moe_mma_max_work(e_n, m) as u32;
                self.ik
                    .moe_group_experts_mma(s, self.topk_ids, m as i32, e_n as i32, self.moe_sorted, self.moe_work, self.moe_num)
                    .map_err(e)?;
                self.ik
                    .moe_w13_mma(
                        s, false, max_work, self.normed, l.w13, l.w13_scale, l.w13_gs, self.w2_denom, self.moe_sorted, self.moe_work,
                        self.moe_num, self.topk_weights, h as i32, inter, 0.0, 0.0, self.moe_act,
                    )
                    .map_err(e)?;
                self.ik
                    .moe_w2_mma(
                        s, false, max_work, self.moe_act, l.w2, l.w2_scale, l.w2_gs, self.w2_denom, self.moe_sorted, self.moe_work,
                        self.moe_num, h as i32, inter, self.moe_part,
                    )
                    .map_err(e)?;
            } else {
                let max_groups = if m <= MAX_VERIFY_B {
                    self.ik
                        .moe_group_experts(s, self.topk_ids, m as i32, self.moe_unique_e, self.moe_counts, self.moe_slots, self.moe_num, self.moe_perm, 0)
                        .map_err(e)?;
                    64
                } else {
                    self.ik
                        .moe_group_experts_prefill(s, self.topk_ids, m as i32, e_n as i32, self.moe_unique_e, self.moe_counts, self.moe_slots, self.moe_num)
                        .map_err(e)?;
                    (e_n + m).min(m * 8) as u32
                };
                let stage = m > MAX_VERIFY_B
                    && InklingKernels::moe_stage_fits(h as i32)
                    && InklingKernels::moe_stage_fits(inter);
                self.ik
                    .moe_nvfp4_w13_grouped(
                        s, max_groups, stage, self.normed, l.w13, l.w13_scale, l.w13_gs, self.w2_denom, self.moe_unique_e, self.moe_counts,
                        self.moe_slots, self.moe_num, self.topk_weights, h as i32, inter, 0.0, 0.0, self.moe_act,
                    )
                    .map_err(e)?;
                self.ik
                    .moe_nvfp4_w2_grouped(
                        s, max_groups, stage, self.moe_act, l.w2, l.w2_scale, l.w2_gs, self.w2_denom, self.moe_unique_e, self.moe_counts,
                        self.moe_slots, self.moe_num, h as i32, inter, self.moe_part,
                    )
                    .map_err(e)?;
            }
            self.ik.moe_w2_reduce(s, self.moe_part, self.moe_perm, m as i32, h as i32, self.proj_out).map_err(e)?;
            self.qk.residual_add(s, self.hidden, self.proj_out, (m * h) as i32).map_err(e)?;
        }

        if lm_head {
            let last = self.hidden + ((m - 1) * h * 2) as u64;
            self.ik.rms_norm_bf16(s, 1, last, self.final_norm, h as i32, eps, self.final_normed).map_err(e)?;
            self.ik
                .linear_f32_batched(s, self.final_normed, self.lm_head, 1, h as i32, c.vocab_size as i32, self.logits_host.as_device_ptr())
                .map_err(e)?;
            self.ik
                .argmax_rows_f32(s, 1, self.logits_host.as_device_ptr(), c.vocab_size as i32, self.argmax_ids.as_device_ptr())
                .map_err(e)?;
        }
        Ok(())
    }

    fn set_batch(&mut self, tokens: &[u32]) -> Result<(), String> {
        if self.pos + tokens.len() > self.max_seq_len {
            return Err(format!("sequence length {} exceeded max_seq_len {}", self.pos + tokens.len(), self.max_seq_len));
        }
        unsafe {
            let ids = self.tok_ids.as_host_slice_mut::<i32>();
            for (i, &t) in tokens.iter().enumerate() {
                ids[i] = t as i32;
            }
            self.base_pos.as_host_slice_mut::<i32>()[0] = self.pos as i32;
            for (i, p) in self.tile_pos.as_host_slice_mut::<i32>().iter_mut().enumerate() {
                *p = (self.pos + i * ATTN_TILE) as i32;
            }
        }
        Ok(())
    }

    /// Prefills `tokens` after the current position; returns the greedy next token.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        if tokens.is_empty() {
            return Err(String::from("prefill: empty tokens"));
        }
        self.ctx.set_current().map_err(|e| e.to_string())?;
        let n_chunks = tokens.len().div_ceil(self.prefill_chunk);
        for (ci, chunk) in tokens.chunks(self.prefill_chunk).enumerate() {
            self.set_batch(chunk)?;
            self.enqueue_forward(chunk.len(), ci + 1 == n_chunks)?;
            self.stream.synchronize().map_err(|e| e.to_string())?;
            self.pos += chunk.len();
            self.resident_tokens.extend_from_slice(chunk);
        }
        Ok(unsafe { self.argmax_ids.as_host_slice::<i32>()[0] as u32 })
    }

    /// Feeds one token (CUDA-graphed); returns the greedy next token.
    pub fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.ctx.set_current().map_err(|e| e.to_string())?;
        self.set_batch(&[token])?;
        if self.decode_graph.is_none() {
            let mut err: Option<String> = None;
            let graph = CudaGraphExec::capture(&self.stream, || {
                if let Err(e) = self.enqueue_forward(1, true) {
                    err = Some(e);
                    return Err(bare_cuda::CudaError {
                        code: -1,
                        name: String::from("CAPTURE_ABORT"),
                        message: String::from("qwen3_moe decode capture failed"),
                        op: "enqueue_forward",
                    });
                }
                Ok(())
            })
            .map_err(|e| err.unwrap_or_else(|| e.to_string()))?;
            self.decode_graph = Some(graph);
        }
        self.decode_graph.as_ref().unwrap().launch(&self.stream).map_err(|e| e.to_string())?;
        self.stream.synchronize().map_err(|e| e.to_string())?;
        self.pos += 1;
        self.resident_tokens.push(token);
        Ok(unsafe { self.argmax_ids.as_host_slice::<i32>()[0] as u32 })
    }

    /// Logits of the most recent prefill / decode step.
    pub fn logits(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.logits_host.as_device_ptr() as *const f32, self.cfg.vocab_size) }
    }

    pub fn reset_caches(&mut self) -> Result<(), String> {
        self.pos = 0;
        self.resident_tokens.clear();
        Ok(())
    }

    pub fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        compute_prefix_reuse_len(&self.resident_tokens, false, self.pos, prompt, false)
    }

    /// Greedy reference loop (used by tests): `max_new` tokens after `prompt`.
    pub fn generate_greedy(&mut self, prompt: &[u32], max_new: usize) -> Result<Vec<u32>, String> {
        self.reset_caches()?;
        let mut out = vec![self.prefill(prompt)?];
        while out.len() < max_new && *out.last().unwrap() != self.cfg.eos_token_id {
            let next = self.decode_step(*out.last().unwrap())?;
            out.push(next);
        }
        debug_assert_eq!(argmax_f32(self.logits()) as u32, *out.last().unwrap());
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------
// Chat template (ChatML)
// ---------------------------------------------------------------------------------------

fn message_text(content: Option<&serde_json::Value>) -> String {
    match content {
        Some(serde_json::Value::String(t)) => t.clone(),
        Some(serde_json::Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

/// Renders OpenAI-style chat messages with Qwen3's ChatML template and opens the
/// assistant turn. Assistant history carries its `reasoning_content` back inside
/// `<think>` tags so a follow-up prompt reproduces exactly the tokens that were generated
/// (keeping the prefix KV cache hit). `reasoning_effort <= 0` disables thinking with an
/// empty think block, as Qwen3's `enable_thinking=False` does.
pub fn render_qwen_chat(messages: &[serde_json::Value], reasoning_effort: f32) -> String {
    let mut out = String::new();
    for m in messages {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let text = message_text(m.get("content"));
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        if role == "assistant" {
            if let Some(r) = m.get("reasoning_content").and_then(|r| r.as_str()) {
                out.push_str("<think>\n");
                out.push_str(r.trim_matches('\n'));
                out.push_str("\n</think>\n\n");
            }
        }
        out.push_str(&text);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    if reasoning_effort <= 0.0 {
        out.push_str("<think>\n\n</think>\n\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_chatml() {
        let msgs = vec![
            serde_json::json!({"role": "system", "content": "Be brief."}),
            serde_json::json!({"role": "user", "content": [{"type": "text", "text": "Hi"}]}),
            serde_json::json!({"role": "assistant", "content": "Hello!", "reasoning_content": "\nGreet back.\n"}),
            serde_json::json!({"role": "user", "content": "Bye"}),
        ];
        assert_eq!(
            render_qwen_chat(&msgs, 0.9),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n<think>\nGreet back.\n</think>\n\nHello!<|im_end|>\n\
             <|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n"
        );
        assert!(render_qwen_chat(&msgs[..2], 0.0).ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    const REAL_CONFIG: &str = r#"{
        "architectures": ["Qwen3MoeForCausalLM"], "attention_bias": false, "bos_token_id": 151643,
        "decoder_sparse_step": 1, "eos_token_id": 151645, "head_dim": 128, "hidden_act": "silu",
        "hidden_size": 2048, "intermediate_size": 6144, "max_position_embeddings": 40960,
        "mlp_only_layers": [], "model_type": "qwen3_moe", "moe_intermediate_size": 768,
        "norm_topk_prob": true, "num_attention_heads": 32, "num_experts": 128,
        "num_experts_per_tok": 8, "num_hidden_layers": 48, "num_key_value_heads": 4,
        "rms_norm_eps": 1e-06, "rope_scaling": null, "rope_theta": 1000000.0,
        "tie_word_embeddings": false, "use_sliding_window": false, "vocab_size": 151936
    }"#;

    #[test]
    fn parses_qwen3_30b_a3b_config() {
        let c = Qwen3MoeConfig::from_json(REAL_CONFIG).unwrap();
        assert_eq!((c.hidden_size, c.num_hidden_layers, c.num_experts, c.moe_intermediate_size), (2048, 48, 128, 768));
        assert_eq!((c.q_dim(), c.kv_dim(), c.eos_token_id, c.vocab_size), (4096, 512, 151645, 151936));
        assert!(c.norm_topk_prob);
        assert_eq!(c.rope_theta, 1e6);
    }

    #[test]
    fn rejects_unsupported_configs() {
        let bad = |from: &str, to: &str| {
            let e = Qwen3MoeConfig::from_json(&REAL_CONFIG.replace(from, to)).unwrap_err();
            assert!(e.contains("unsupported"), "{e}");
        };
        bad(r#""num_experts_per_tok": 8"#, r#""num_experts_per_tok": 4"#);
        bad(r#""head_dim": 128"#, r#""head_dim": 64"#);
        bad(r#""mlp_only_layers": []"#, r#""mlp_only_layers": [0]"#);
        bad(r#""tie_word_embeddings": false"#, r#""tie_word_embeddings": true"#);
        bad(r#""model_type": "qwen3_moe""#, r#""model_type": "qwen3""#);
    }
}
