//! PEFT LoRA adapters: shared types and fingerprint contract, header inspection, the full
//! `.safetensors` loader (PEFT / Unsloth / Axolotl / LlamaFactory / MS-SWIFT prefixes), and
//! the GPU [`LoraBank`] that engines use for dynamic (graph-safe, zero-recapture) or
//! statically merged adapters.
//!
//! Engines describe their adaptable linears as a [`LoraHookRegistry`] (canonical module key
//! -> geometry, optional merge target). Canonical keys drop `base_model.model.` and the model
//! prefix (`model.language_model.`, `model.llm.`, `model.`), e.g.
//! `layers.3.linear_attn.in_proj_qkv`, `layers.0.attn.wq_du`, `lm_head`, `unembed`.
//!
//! Dynamic mode uploads each adapter's BF16 `A` / `B` slabs and a per-hook
//! [`GpuLoraLinearSlot`] table; the engine's captured graphs read the device-resident
//! `d_active_lora` table, and [`LoraBank::select`] only copies another table into it.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use bare_cuda::lora_kernels::{
    pad_rank, slots_as_bytes, GpuLoraLinearSlot, LoraKernels, LoraOut, LoraScratch,
};
use bare_cuda::{CudaError, CudaStream, DeviceBuffer};
use serde::Deserialize;

/// 128-bit content + scale fingerprint identifying an active LoRA adapter in L1 / `.bssd` caches.
/// All-zero (`BASE_ADAPTER_FP`) denotes the unadapted base model (`slot 0`).
pub type AdapterFingerprint = [u8; 16];

/// Fingerprint of the unadapted base checkpoint (`0` overhead, backward-compatible with v0.5 `.bssd`).
pub const BASE_ADAPTER_FP: AdapterFingerprint = [0u8; 16];

/// Maximum supported LoRA rank per module in Wave 1.
pub const MAX_LORA_RANK: usize = 128;

/// CLI / server specification for one named LoRA adapter.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraAdapterSpec {
    pub name: String,
    pub dir: PathBuf,
    pub scale: f32,
}

/// Validated metadata for a loaded or inspected LoRA adapter.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraAdapterInfo {
    pub name: String,
    pub dir: PathBuf,
    pub base_model: Option<String>,
    pub rank: usize,
    pub alpha: f32,
    pub use_rslora: bool,
    pub user_scale: f32,
    pub num_modules: usize,
    pub gpu_bytes: usize,
    pub fingerprint: AdapterFingerprint,
}

#[derive(Debug, Deserialize)]
struct MinimalPeftConfig {
    #[serde(default)]
    peft_type: Option<String>,
    #[serde(default)]
    base_model_name_or_path: Option<String>,
    r: usize,
    lora_alpha: f32,
    #[serde(default)]
    use_rslora: bool,
}

/// Computes a deterministic 128-bit dual-lane FNV-1a fingerprint over `adapter_config.json`,
/// the `adapter_model.safetensors` header, and `user_scale.to_bits()`.
pub fn compute_adapter_fingerprint(dir: &Path, user_scale: f32) -> Result<AdapterFingerprint, String> {
    let cfg_bytes = fs::read(dir.join("adapter_config.json"))
        .map_err(|e| format!("missing adapter_config.json in {}: {e}", dir.display()))?;
    let st_path = dir.join("adapter_model.safetensors");
    let st_meta = fs::metadata(&st_path)
        .map_err(|e| format!("missing adapter_model.safetensors in {}: {e}", dir.display()))?;
    if st_meta.len() < 8 {
        return Err(format!("truncated adapter_model.safetensors in {}", dir.display()));
    }
    let st_prefix = {
        use std::io::Read;
        let mut f = fs::File::open(&st_path).map_err(|e| e.to_string())?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
        let hdr_len = u64::from_le_bytes(len_buf).min(4 * 1024 * 1024) as usize;
        let mut hdr = vec![0u8; hdr_len];
        f.read_exact(&mut hdr).map_err(|e| e.to_string())?;
        hdr
    };

    let mut h0: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h1: u64 = 0x8422_2325_cbf2_9ce4;
    for &b in cfg_bytes
        .iter()
        .chain(st_prefix.iter())
        .chain(st_meta.len().to_le_bytes().iter())
        .chain(user_scale.to_bits().to_le_bytes().iter())
    {
        h0 = (h0 ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        h1 = (h1.wrapping_add(b as u64 ^ 0x9e37_79b9_7f4a_7c15)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&h0.to_le_bytes());
    out[8..].copy_from_slice(&h1.to_le_bytes());
    if out == BASE_ADAPTER_FP {
        out[0] = 1;
    }
    Ok(out)
}

/// Header-only PEFT LoRA inspection used by `bare inspect` and pre-flight validation.
pub fn inspect_lora_dir(dir: &Path, name: &str, user_scale: f32) -> Result<LoraAdapterInfo, String> {
    let raw = fs::read_to_string(dir.join("adapter_config.json"))
        .map_err(|e| format!("failed reading {}/adapter_config.json: {e}", dir.display()))?;
    let cfg: MinimalPeftConfig = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid adapter_config.json in {}: {e}", dir.display()))?;
    if let Some(kind) = cfg.peft_type.as_deref() {
        if !kind.eq_ignore_ascii_case("LORA") {
            return Err(format!("unsupported peft_type {kind:?} (expected \"LORA\")"));
        }
    }
    if cfg.r == 0 || cfg.r > MAX_LORA_RANK {
        return Err(format!("LoRA rank r={} out of supported range 1..={MAX_LORA_RANK}", cfg.r));
    }
    let archive = crate::safetensors::SafetensorsArchive::open(dir.join("adapter_model.safetensors"))?;
    let num_a = archive
        .names()
        .filter(|n| n.contains(".lora_A."))
        .count();
    let gpu_bytes: usize = archive
        .names()
        .filter_map(|n| archive.get(n).ok())
        .map(|v| v.meta.shape.iter().product::<usize>() * 2)
        .sum();
    let fingerprint = compute_adapter_fingerprint(dir, user_scale)?;
    Ok(LoraAdapterInfo {
        name: name.to_owned(),
        dir: dir.to_path_buf(),
        base_model: cfg.base_model_name_or_path,
        rank: cfg.r,
        alpha: cfg.lora_alpha,
        use_rslora: cfg.use_rslora,
        user_scale,
        num_modules: num_a,
        gpu_bytes,
        fingerprint,
    })
}

// =========================================================================================
// Full PEFT config
// =========================================================================================

#[derive(Debug, Clone, Deserialize)]
pub struct PeftConfig {
    #[serde(default)]
    pub peft_type: Option<String>,
    #[serde(default)]
    pub base_model_name_or_path: Option<String>,
    pub r: usize,
    pub lora_alpha: f32,
    #[serde(default)]
    pub use_rslora: bool,
    #[serde(default)]
    pub use_dora: bool,
    #[serde(default)]
    pub rank_pattern: HashMap<String, usize>,
    #[serde(default)]
    pub alpha_pattern: HashMap<String, f32>,
    #[serde(default)]
    pub fan_in_fan_out: bool,
    #[serde(default)]
    pub bias: Option<String>,
    #[serde(default)]
    pub lora_bias: bool,
}

impl PeftConfig {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(dir.join("adapter_config.json"))
            .map_err(|e| format!("failed reading {}/adapter_config.json: {e}", dir.display()))?;
        let cfg: PeftConfig = serde_json::from_str(&raw)
            .map_err(|e| format!("invalid adapter_config.json in {}: {e}", dir.display()))?;
        if let Some(kind) = cfg.peft_type.as_deref() {
            if !kind.eq_ignore_ascii_case("LORA") {
                return Err(format!("unsupported peft_type {kind:?} (expected \"LORA\")"));
            }
        }
        if cfg.use_dora {
            return Err("DoRA adapters (use_dora = true) are not supported; merge them offline".into());
        }
        if cfg.r == 0 || cfg.r > MAX_LORA_RANK {
            return Err(format!("LoRA rank r={} out of supported range 1..={MAX_LORA_RANK}", cfg.r));
        }
        Ok(cfg)
    }

    /// Longest `alpha_pattern` key matching `module` (exact, dotted suffix, then substring),
    /// else `lora_alpha`.
    pub fn alpha_for(&self, module: &str) -> f32 {
        best_pattern(&self.alpha_pattern, module).copied().unwrap_or(self.lora_alpha)
    }

    pub fn rank_for(&self, module: &str) -> usize {
        best_pattern(&self.rank_pattern, module).copied().unwrap_or(self.r)
    }

    /// `user_scale * alpha / r` (or `/ sqrt(r)` with rsLoRA).
    pub fn scale_for(&self, module: &str, rank: usize, user_scale: f32) -> f32 {
        let alpha = self.alpha_for(module);
        let denom = if self.use_rslora {
            (rank as f32).sqrt()
        } else {
            rank as f32
        };
        user_scale * alpha / denom
    }
}

fn best_pattern<'a, T>(pats: &'a HashMap<String, T>, module: &str) -> Option<&'a T> {
    let rank = |p: &str| -> Option<(u8, usize)> {
        if module == p {
            Some((3, p.len()))
        } else if module.ends_with(&format!(".{p}")) {
            Some((2, p.len()))
        } else if module.contains(p) {
            Some((1, p.len()))
        } else {
            None
        }
    };
    pats.iter()
        .filter_map(|(p, v)| rank(p).map(|r| (r, v)))
        .max_by_key(|(r, _)| *r)
        .map(|(_, v)| v)
}

// =========================================================================================
// Tensor-name normalization
// =========================================================================================

/// Which LoRA tensor of a module a safetensors entry is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoraPart {
    A,
    B,
    BBias,
}

const MODEL_PREFIXES: &[&str] = &[
    "model.language_model.",
    "language_model.model.",
    "language_model.",
    "model.llm.",
    "model.",
];

/// Maps an adapter tensor name to `(canonical module key, part)`.
pub fn normalize_lora_tensor(name: &str) -> Result<(String, LoraPart), String> {
    if name.contains("lora_magnitude_vector") {
        return Err(format!("DoRA tensor {name:?} is not supported (lora_magnitude_vector)"));
    }
    let mut n = name;
    for pre in ["base_model.model.", "base_model."] {
        if let Some(rest) = n.strip_prefix(pre) {
            n = rest;
            break;
        }
    }
    let suffixes: [(&str, LoraPart); 6] = [
        (".lora_A.default.weight", LoraPart::A),
        (".lora_A.weight", LoraPart::A),
        (".lora_B.default.weight", LoraPart::B),
        (".lora_B.weight", LoraPart::B),
        (".lora_B.default.bias", LoraPart::BBias),
        (".lora_B.bias", LoraPart::BBias),
    ];
    let Some((module, part)) = suffixes
        .iter()
        .find_map(|(suf, part)| n.strip_suffix(suf).map(|m| (m, *part)))
    else {
        return Err(format!(
            "unsupported adapter tensor {name:?} (expected <module>.lora_A/.lora_B weights; \
             modules_to_save and embedding LoRA are not supported)"
        ));
    };
    let mut key = module;
    for pre in MODEL_PREFIXES {
        if let Some(rest) = key.strip_prefix(pre) {
            key = rest;
            break;
        }
    }
    if key.contains(".mlp.experts.") || key.contains(".experts.") {
        return Err(format!(
            "routed MoE expert LoRA tensors are not supported in Wave 1 ({name:?})"
        ));
    }
    Ok((key.to_string(), part))
}

// =========================================================================================
// Hook registry
// =========================================================================================

/// Static-merge destination of a hook: a `[rows_total, in_features]` weight (BF16, or
/// rowwise E4M3 with `[rows_total]` f32 scales).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoraMergeTarget {
    pub weight: u64,
    /// 0 = BF16 weights.
    pub fp8_scale: u64,
    pub rows_total: usize,
    /// First weight row of this module inside `weight` (independent of the dynamic
    /// output placement, e.g. split q / k / v inside a fused `in_proj_qkv`).
    pub row_offset: usize,
}

/// One adaptable linear of an engine.
#[derive(Clone, Debug)]
pub struct LoraHookDesc {
    pub key: String,
    pub in_features: usize,
    /// Largest `out_rows` an adapter may have for this hook.
    pub out_rows: usize,
    pub row_offset: usize,
    /// Row stride of the destination activation (elements).
    pub ld_out: usize,
    /// Runtime (dynamic) side-branch supported.
    pub dynamic: bool,
    pub merge: Option<LoraMergeTarget>,
}

#[derive(Default, Clone, Debug)]
pub struct LoraHookRegistry {
    pub hooks: Vec<LoraHookDesc>,
    by_key: HashMap<String, usize>,
    /// Extra launch geometries fed by the same adapter module (e.g. a decode delta scratch
    /// and a prefill activation buffer with different strides).
    twins: HashMap<usize, Vec<usize>>,
}

impl LoraHookRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a hook and returns its id.
    pub fn add(&mut self, desc: LoraHookDesc) -> usize {
        let id = self.hooks.len();
        self.by_key.insert(desc.key.clone(), id);
        self.hooks.push(desc);
        id
    }

    /// Registers a twin of `primary`: same adapter module, its own launch geometry (never
    /// resolved by key, never merged).
    pub fn add_twin(&mut self, primary: usize, mut desc: LoraHookDesc) -> usize {
        let id = self.hooks.len();
        desc.merge = None;
        self.hooks.push(desc);
        self.twins.entry(primary).or_default().push(id);
        id
    }

    /// The primary hook followed by its twins.
    pub fn with_twins(&self, primary: usize) -> Vec<usize> {
        let mut v = vec![primary];
        if let Some(t) = self.twins.get(&primary) {
            v.extend_from_slice(t);
        }
        v
    }

    /// Makes `alias` resolve to the hook registered as `key`.
    pub fn alias(&mut self, alias: &str, key: &str) {
        if let Some(&id) = self.by_key.get(key) {
            self.by_key.insert(alias.to_string(), id);
        }
    }

    pub fn find(&self, key: &str) -> Option<usize> {
        self.by_key.get(key).copied()
    }

    pub fn len(&self) -> usize {
        self.hooks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hooks.is_empty()
    }
}

// =========================================================================================
// Adapter parsing
// =========================================================================================

/// One adapter module resolved to a hook, in padded BF16 layout.
#[derive(Clone, Debug)]
pub struct ParsedLoraModule {
    pub key: String,
    pub hook: usize,
    pub rank: usize,
    /// `[r_pad, in_features]` BF16 bits (rows `rank..r_pad` zero).
    pub a: Vec<u16>,
    /// `[out_rows, r_pad]` BF16 bits (cols `rank..r_pad` zero).
    pub b: Vec<u16>,
    pub bias: Option<Vec<u16>>,
    pub out_rows: usize,
    pub scale: f32,
}

#[derive(Clone, Debug)]
pub struct ParsedLoraAdapter {
    pub info: LoraAdapterInfo,
    pub modules: Vec<ParsedLoraModule>,
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    if v.is_nan() {
        return 0x7FC0;
    }
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1F) as i32;
    let m = (h & 0x3FF) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal: normalise
            let mut e2 = -14i32;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | (((e2 + 127) as u32) << 23) | ((m2 & 0x3FF) << 13)
        }
    } else if e == 31 {
        s | 0x7F80_0000 | (m << 13)
    } else {
        s | (((e - 15 + 127) as u32) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// Any supported float tensor -> row-major BF16 bits.
fn to_bf16_bits(view: &crate::safetensors::TensorView<'_>) -> Result<Vec<u16>, String> {
    use crate::safetensors::DType;
    let d = view.data;
    Ok(match view.meta.dtype {
        DType::BF16 => d.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect(),
        DType::F16 => d
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f32_to_bf16_bits(f16_to_f32(u16::from_le_bytes(c))))
            .collect(),
        DType::F32 => d
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32_to_bf16_bits(f32::from_le_bytes(c)))
            .collect(),
        other => {
            return Err(format!(
                "LoRA tensor {} has unsupported dtype {other:?} (BF16 / F16 / F32)",
                view.meta.name
            ))
        }
    })
}

fn transpose(v: &[u16], rows: usize, cols: usize) -> Vec<u16> {
    let mut t = vec![0u16; v.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = v[r * cols + c];
        }
    }
    t
}

#[derive(Default)]
struct RawModule {
    a: Option<(Vec<usize>, Vec<u16>)>,
    b: Option<(Vec<usize>, Vec<u16>)>,
    bias: Option<Vec<u16>>,
}

/// Parses and validates an adapter directory against `registry`. `merge` selects the
/// static-merge requirements (every target needs a merge destination, no `lora_B.bias`).
pub fn parse_lora_adapter(
    spec: &LoraAdapterSpec,
    registry: &LoraHookRegistry,
    merge: bool,
) -> Result<ParsedLoraAdapter, String> {
    let dir = &spec.dir;
    let cfg = PeftConfig::from_dir(dir)?;
    let archive =
        crate::safetensors::SafetensorsArchive::open(dir.join("adapter_model.safetensors"))?;
    let mut raw: HashMap<String, RawModule> = HashMap::new();
    let mut names: Vec<&str> = archive.names().collect();
    names.sort_unstable();
    for name in names {
        let (key, part) = normalize_lora_tensor(name)?;
        let view = archive.get(name)?;
        let bits = to_bf16_bits(&view)?;
        let shape = view.meta.shape.clone();
        let m = raw.entry(key).or_default();
        match part {
            LoraPart::A => m.a = Some((shape, bits)),
            LoraPart::B => m.b = Some((shape, bits)),
            LoraPart::BBias => m.bias = Some(bits),
        }
    }
    // fused shared-expert gate_up_proj -> gate_proj + up_proj (shared A, split B rows)
    let fused: Vec<String> = raw
        .keys()
        .filter(|k| k.ends_with(".gate_up_proj") && registry.find(k).is_none())
        .cloned()
        .collect();
    for key in fused {
        let m = raw.remove(&key).expect("present");
        let base = key.trim_end_matches("gate_up_proj");
        let (Some((ashape, a)), Some((bshape, b))) = (m.a, m.b) else {
            return Err(format!("LoRA module {key:?} is missing lora_A or lora_B"));
        };
        if bshape.len() != 2 || bshape[0] % 2 != 0 {
            return Err(format!("fused {key:?} lora_B shape {bshape:?} is not [2 I, r]"));
        }
        let half = bshape[0] / 2;
        let cols = bshape[1];
        for (i, name) in ["gate_proj", "up_proj"].iter().enumerate() {
            let rows = b[i * half * cols..(i + 1) * half * cols].to_vec();
            let bias = m.bias.as_ref().map(|v| v[i * half..(i + 1) * half].to_vec());
            raw.insert(
                format!("{base}{name}"),
                RawModule {
                    a: Some((ashape.clone(), a.clone())),
                    b: Some((vec![half, cols], rows)),
                    bias,
                },
            );
        }
    }
    let mut keys: Vec<String> = raw.keys().cloned().collect();
    keys.sort();
    let mut modules = Vec::with_capacity(keys.len());
    let mut max_rank = 0usize;
    let mut gpu_bytes = 0usize;
    for key in keys {
        let m = &raw[&key];
        let Some(hook) = registry.find(&key) else {
            return Err(format!(
                "LoRA target module {key:?} is not supported by this model (adapter {:?})",
                spec.name
            ));
        };
        let desc = &registry.hooks[hook];
        if merge && desc.merge.is_none() {
            return Err(format!("LoRA target {key:?} cannot be statically merged (--lora-merge)"));
        }
        if !merge && !desc.dynamic {
            return Err(format!(
                "LoRA target {key:?} is only supported statically merged: load with --lora-merge"
            ));
        }
        let (Some((ashape, a)), Some((bshape, b))) = (&m.a, &m.b) else {
            return Err(format!("LoRA module {key:?} is missing lora_A or lora_B"));
        };
        if ashape.len() != 2 || bshape.len() != 2 {
            return Err(format!("LoRA module {key:?} has non-2D lora_A / lora_B"));
        }
        let k = desc.in_features;
        // lora_A is [r, K]; fan_in_fan_out checkpoints may store [K, r] (and B as [r, N]).
        let (rank, a) = if ashape[1] == k {
            (ashape[0], a.clone())
        } else if cfg.fan_in_fan_out && ashape[0] == k {
            (ashape[1], transpose(a, ashape[0], ashape[1]))
        } else {
            return Err(format!(
                "LoRA module {key:?} lora_A shape {ashape:?} does not match in_features {k}"
            ));
        };
        let (out_rows, b) = if bshape[1] == rank {
            (bshape[0], b.clone())
        } else if cfg.fan_in_fan_out && bshape[0] == rank {
            (bshape[1], transpose(b, bshape[0], bshape[1]))
        } else {
            return Err(format!("LoRA module {key:?} lora_B shape {bshape:?} does not match rank {rank}"));
        };
        if rank == 0 || rank > MAX_LORA_RANK {
            return Err(format!("LoRA module {key:?} rank {rank} out of range 1..={MAX_LORA_RANK}"));
        }
        if out_rows == 0 || out_rows > desc.out_rows {
            return Err(format!(
                "LoRA module {key:?} has {out_rows} output rows (target allows {})",
                desc.out_rows
            ));
        }
        if let Some(bias) = &m.bias {
            if bias.len() != out_rows {
                return Err(format!("LoRA module {key:?} lora_B.bias length {} != {out_rows}", bias.len()));
            }
            if merge {
                return Err(format!(
                    "LoRA module {key:?} has lora_B.bias, which cannot be merged into a bias-free \
                     linear; load it dynamically (without --lora-merge)"
                ));
            }
        }
        let rp = pad_rank(rank);
        let mut ap = vec![0u16; rp * k];
        ap[..rank * k].copy_from_slice(&a);
        let mut bp = vec![0u16; out_rows * rp];
        for n in 0..out_rows {
            bp[n * rp..n * rp + rank].copy_from_slice(&b[n * rank..(n + 1) * rank]);
        }
        max_rank = max_rank.max(rank);
        gpu_bytes += (ap.len() + bp.len() + m.bias.as_ref().map_or(0, |v| v.len())) * 2;
        modules.push(ParsedLoraModule {
            scale: cfg.scale_for(&key, rank, spec.scale),
            key,
            hook,
            rank,
            a: ap,
            b: bp,
            bias: m.bias.clone(),
            out_rows,
        });
    }
    if modules.is_empty() {
        return Err(format!("LoRA adapter {:?} has no lora_A / lora_B tensors", spec.name));
    }
    let info = LoraAdapterInfo {
        name: spec.name.clone(),
        dir: dir.clone(),
        base_model: cfg.base_model_name_or_path.clone(),
        rank: max_rank,
        alpha: cfg.lora_alpha,
        use_rslora: cfg.use_rslora,
        user_scale: spec.scale,
        num_modules: modules.len(),
        gpu_bytes,
        fingerprint: compute_adapter_fingerprint(dir, spec.scale)?,
    };
    Ok(ParsedLoraAdapter { info, modules })
}

// =========================================================================================
// GPU bank
// =========================================================================================

struct LoadedAdapter {
    table: Vec<GpuLoraLinearSlot>,
    _slab: DeviceBuffer,
}

/// Device-resident LoRA adapters of one engine.
pub struct LoraBank {
    kernels: LoraKernels,
    hooks: Vec<LoraHookDesc>,
    base_table: Vec<GpuLoraLinearSlot>,
    adapters: Vec<LoadedAdapter>,
    infos: Vec<LoraAdapterInfo>,
    /// `d_active_lora`: `[hooks]` slots read by every LoRA launch.
    active: DeviceBuffer,
    /// Largest rank any loaded adapter has per hook (0 = hook never launched).
    hook_rmax: Vec<usize>,
    tmp_f32: DeviceBuffer,
    tmp_bf16: DeviceBuffer,
    max_rows: usize,
    active_fp: AdapterFingerprint,
    merged: bool,
}

fn ce(err: CudaError) -> String {
    err.to_string()
}

fn u16_bytes(v: &[u16]) -> &[u8] {
    // SAFETY: plain u16 scalars, read-only view.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

impl LoraBank {
    /// Parses every adapter and either uploads them for dynamic use (active adapter: base)
    /// or, with `merge_static` (exactly one adapter), merges it into the registry's merge
    /// targets on `stream` and keeps no side branch.
    pub fn load(
        registry: &LoraHookRegistry,
        specs: &[LoraAdapterSpec],
        merge_static: bool,
        stream: &CudaStream,
        max_rows: usize,
    ) -> Result<Self, String> {
        if merge_static && specs.len() != 1 {
            return Err(format!(
                "--lora-merge statically merges exactly one adapter ({} given)",
                specs.len()
            ));
        }
        let mut seen = std::collections::HashSet::new();
        for s in specs {
            if !seen.insert(s.name.as_str()) {
                return Err(format!("duplicate LoRA adapter name {:?}", s.name));
            }
        }
        let kernels = LoraKernels::load().map_err(ce)?;
        let hooks = registry.hooks.clone();
        let base_table: Vec<GpuLoraLinearSlot> = hooks
            .iter()
            .map(|h| GpuLoraLinearSlot::inactive(h.in_features, h.row_offset, h.out_rows, h.ld_out))
            .collect();
        let parsed: Vec<ParsedLoraAdapter> = specs
            .iter()
            .map(|s| parse_lora_adapter(s, registry, merge_static))
            .collect::<Result<_, _>>()?;
        let mut hook_rmax = vec![0usize; hooks.len()];
        let mut adapters = Vec::new();
        let mut infos = Vec::new();
        let mut active_fp = BASE_ADAPTER_FP;
        if merge_static {
            let p = &parsed[0];
            for m in &p.modules {
                merge_module(&kernels, stream, &hooks[m.hook], m)?;
            }
            stream.synchronize().map_err(ce)?;
            active_fp = p.info.fingerprint;
            infos.push(p.info.clone());
        } else {
            for p in &parsed {
                // one slab per adapter: [A | B | bias] per module, 256-byte aligned
                let align = |x: usize| x.div_ceil(256) * 256;
                let mut offs = Vec::with_capacity(p.modules.len());
                let mut total = 0usize;
                for m in &p.modules {
                    let a_off = total;
                    total = align(total + m.a.len() * 2);
                    let b_off = total;
                    total = align(total + m.b.len() * 2);
                    let bias_off = total;
                    total = align(total + m.bias.as_ref().map_or(0, |v| v.len() * 2));
                    offs.push((a_off, b_off, bias_off));
                }
                let mut host = vec![0u8; total.max(256)];
                for (m, &(ao, bo, bio)) in p.modules.iter().zip(&offs) {
                    host[ao..ao + m.a.len() * 2].copy_from_slice(u16_bytes(&m.a));
                    host[bo..bo + m.b.len() * 2].copy_from_slice(u16_bytes(&m.b));
                    if let Some(bias) = &m.bias {
                        host[bio..bio + bias.len() * 2].copy_from_slice(u16_bytes(bias));
                    }
                }
                let mut slab = DeviceBuffer::alloc(host.len()).map_err(ce)?;
                slab.copy_from_host(&host, stream).map_err(ce)?;
                stream.synchronize().map_err(ce)?;
                let base = slab.as_device_ptr();
                let mut table = base_table.clone();
                for (m, &(ao, bo, bio)) in p.modules.iter().zip(&offs) {
                    for hid in registry.with_twins(m.hook) {
                        let h = &hooks[hid];
                        table[hid] = GpuLoraLinearSlot {
                            a_ptr: base + ao as u64,
                            b_ptr: base + bo as u64,
                            bias_ptr: if m.bias.is_some() { base + bio as u64 } else { 0 },
                            rank: m.rank as i32,
                            in_features: h.in_features as i32,
                            row_offset: h.row_offset as i32,
                            out_rows: m.out_rows as i32,
                            ld_out: h.ld_out as i32,
                            scale: m.scale,
                        };
                        hook_rmax[hid] = hook_rmax[hid].max(m.rank);
                    }
                }
                adapters.push(LoadedAdapter { table, _slab: slab });
                infos.push(p.info.clone());
            }
        }
        let mut active = DeviceBuffer::alloc((hooks.len() * 48).max(48)).map_err(ce)?;
        active
            .copy_from_host(slots_as_bytes(&base_table), stream)
            .map_err(ce)?;
        let any = hook_rmax.iter().any(|&r| r > 0);
        let tmp_f32 = DeviceBuffer::alloc(LoraScratch::f32_bytes()).map_err(ce)?;
        let rows = if any { max_rows } else { 1 };
        let tmp_bf16 = DeviceBuffer::alloc(LoraScratch::bf16_bytes(rows)).map_err(ce)?;
        stream.synchronize().map_err(ce)?;
        Ok(Self {
            kernels,
            hooks,
            base_table,
            adapters,
            infos,
            active,
            hook_rmax,
            tmp_f32,
            tmp_bf16,
            max_rows: rows,
            active_fp,
            merged: merge_static,
        })
    }

    pub fn kernels(&self) -> &LoraKernels {
        &self.kernels
    }

    pub fn infos(&self) -> &[LoraAdapterInfo] {
        &self.infos
    }

    pub fn is_merged(&self) -> bool {
        self.merged
    }

    pub fn active_fingerprint(&self) -> AdapterFingerprint {
        self.active_fp
    }

    /// Whether any loaded adapter adapts `hook` (only those hooks launch kernels).
    pub fn is_hooked(&self, hook: usize) -> bool {
        self.hook_rmax.get(hook).is_some_and(|&r| r > 0)
    }

    /// Whether any hook is adapted (dynamic mode with at least one module).
    pub fn any_hooked(&self) -> bool {
        self.hook_rmax.iter().any(|&r| r > 0)
    }

    /// Device address of `hook`'s active slot.
    pub fn slot_ptr(&self, hook: usize) -> u64 {
        self.active.as_device_ptr() + (hook * 48) as u64
    }

    pub fn scratch(&self) -> LoraScratch {
        LoraScratch {
            tmp_f32: self.tmp_f32.as_device_ptr(),
            tmp_bf16: self.tmp_bf16.as_device_ptr(),
            max_rows: self.max_rows,
        }
    }

    /// `y[m, off + n] (+)= scale (B A x_m + bias)` through the active slot of `hook`
    /// (no launch when no adapter adapts `hook`).
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &self,
        stream: &CudaStream,
        hook: usize,
        x: u64,
        ldx: usize,
        y: u64,
        m: usize,
        out: LoraOut,
    ) -> Result<(), CudaError> {
        if !self.is_hooked(hook) {
            return Ok(());
        }
        let h = &self.hooks[hook];
        let sc = self.scratch();
        self.kernels.apply(
            stream,
            self.slot_ptr(hook),
            x,
            ldx,
            y,
            m,
            self.hook_rmax[hook],
            h.out_rows,
            out,
            &sc,
        )
    }

    /// Activates `name` (`None` = base) by copying its slot table into `d_active_lora` on
    /// `stream`. Captured graphs stay valid.
    pub fn select(&mut self, name: Option<&str>, stream: &CudaStream) -> Result<AdapterFingerprint, String> {
        if self.merged {
            return match name {
                None => Err("cannot deselect a statically merged LoRA".into()),
                Some(n) if n == self.infos[0].name => Ok(self.active_fp),
                Some(n) => Err(format!("model_not_found: LoRA adapter {n:?} is not loaded")),
            };
        }
        let (table, fp) = match name {
            None => (&self.base_table, BASE_ADAPTER_FP),
            Some(n) => {
                let Some(i) = self.infos.iter().position(|a| a.name == n) else {
                    return Err(format!("model_not_found: LoRA adapter {n:?} is not loaded"));
                };
                (&self.adapters[i].table, self.infos[i].fingerprint)
            }
        };
        if fp != self.active_fp {
            self.active
                .copy_from_host(slots_as_bytes(table), stream)
                .map_err(ce)?;
            self.active_fp = fp;
        }
        Ok(fp)
    }
}

fn merge_module(
    k: &LoraKernels,
    stream: &CudaStream,
    hook: &LoraHookDesc,
    m: &ParsedLoraModule,
) -> Result<(), String> {
    let t = hook.merge.expect("validated merge target");
    if t.row_offset + m.out_rows > t.rows_total {
        return Err(format!("LoRA merge of {:?} exceeds the weight rows", m.key));
    }
    let mut a = DeviceBuffer::alloc(m.a.len() * 2).map_err(ce)?;
    a.copy_from_host(u16_bytes(&m.a), stream).map_err(ce)?;
    let mut b = DeviceBuffer::alloc(m.b.len() * 2).map_err(ce)?;
    b.copy_from_host(u16_bytes(&m.b), stream).map_err(ce)?;
    let kk = hook.in_features;
    if t.fp8_scale == 0 {
        k.merge_bf16(
            stream,
            t.weight,
            kk,
            a.as_device_ptr(),
            b.as_device_ptr(),
            m.rank,
            m.out_rows,
            kk,
            t.row_offset,
            m.scale,
        )
    } else {
        k.merge_fp8_rowwise(
            stream,
            t.weight,
            kk,
            t.fp8_scale,
            a.as_device_ptr(),
            b.as_device_ptr(),
            m.rank,
            m.out_rows,
            kk,
            t.row_offset,
            m.scale,
        )
    }
    .map_err(ce)?;
    // the temporaries must outlive the queued kernels
    stream.synchronize().map_err(ce)
}

/// Test helpers: synthetic PEFT adapter directories.
#[cfg(test)]
pub(crate) mod test_util {
    use std::path::Path;

    /// Deterministic uniform values in `[-amp, amp)`.
    pub fn values(seed: u64, n: usize, amp: f32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                ((x >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amp
            })
            .collect()
    }

    /// Writes `adapter_config.json` + `adapter_model.safetensors` (F32 tensors).
    pub fn write_adapter(dir: &Path, config_json: &str, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("adapter_config.json"), config_json).unwrap();
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, vals) in tensors {
            assert_eq!(shape.iter().product::<usize>(), vals.len(), "{name}");
            let start = data.len();
            for v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            header.insert(
                name.clone(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
            );
        }
        let mut h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        while !h.len().is_multiple_of(8) {
            h.push(b' ');
        }
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&h);
        out.extend_from_slice(&data);
        std::fs::write(dir.join("adapter_model.safetensors"), out).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_common_prefixes() {
        let cases = [
            (
                "base_model.model.model.language_model.layers.3.linear_attn.in_proj_qkv.lora_A.weight",
                "layers.3.linear_attn.in_proj_qkv",
                LoraPart::A,
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight",
                "layers.0.self_attn.q_proj",
                LoraPart::B,
            ),
            ("base_model.model.lm_head.lora_B.bias", "lm_head", LoraPart::BBias),
            (
                "base_model.model.model.llm.layers.7.attn.wq_du.lora_A.default.weight",
                "layers.7.attn.wq_du",
                LoraPart::A,
            ),
            ("model.llm.unembed.lora_A.weight", "unembed", LoraPart::A),
            ("layers.2.mlp.shared_expert.gate_proj.lora_A.weight", "layers.2.mlp.shared_expert.gate_proj", LoraPart::A),
        ];
        for (name, key, part) in cases {
            assert_eq!(normalize_lora_tensor(name).unwrap(), (key.to_string(), part), "{name}");
        }
        let e = normalize_lora_tensor("base_model.model.model.layers.1.mlp.experts.3.up_proj.lora_A.weight")
            .unwrap_err();
        assert!(e.contains("routed MoE expert LoRA tensors are not supported in Wave 1"), "{e}");
        let e = normalize_lora_tensor("base_model.model.model.layers.1.self_attn.q_proj.lora_magnitude_vector")
            .unwrap_err();
        assert!(e.contains("DoRA"), "{e}");
    }

    #[test]
    fn scales_and_patterns() {
        let cfg: PeftConfig = serde_json::from_str(
            r#"{"peft_type":"LORA","r":8,"lora_alpha":16,"use_rslora":true,
                "alpha_pattern":{"q_proj":4.0,"layers.1.self_attn.q_proj":2.0},"rank_pattern":{"v_proj":32}}"#,
        )
        .unwrap();
        assert_eq!(cfg.alpha_for("layers.0.self_attn.q_proj"), 4.0);
        assert_eq!(cfg.alpha_for("layers.1.self_attn.q_proj"), 2.0);
        assert_eq!(cfg.alpha_for("layers.1.self_attn.k_proj"), 16.0);
        assert_eq!(cfg.rank_for("layers.1.self_attn.v_proj"), 32);
        let s = cfg.scale_for("layers.1.self_attn.k_proj", 16, 0.5);
        assert!((s - 0.5 * 16.0 / 4.0).abs() < 1e-6);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
    }
}
