//! Shared PEFT LoRA adapter types, fingerprint contract, and header inspection.
//!
//! Full streaming `.safetensors` loading, prefix normalization, and GPU `LoraPool`
//! upload are implemented in Wave 1 (`feat/lora-cuda-and-engines`).

use std::fs;
use std::path::{Path, PathBuf};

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
