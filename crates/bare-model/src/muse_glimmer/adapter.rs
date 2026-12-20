//! Validated startup projection edit for the Muse Glimmer target.
use super::{H, L};
use crate::safetensors::{DType, SafetensorsArchive};
use bare_runtime::arena::DEFAULT_ARENA_ALIGN;
use sha2::{Digest, Sha256};
use std::{collections::HashSet, fmt::Write, path::Path};

const PAIR_BYTES: usize = (H + 1) * size_of::<f32>();

/// Device addresses of the attention and MLP pairs in one packed upload.
pub(super) fn layer_pairs(base: u64, index: usize) -> [u64; 2] {
    let attn = base + (index * 2 * PAIR_BYTES) as u64;
    [attn, attn + PAIR_BYTES as u64]
}

/// One immutable, densely packed (direction, strength) pair per sublayer.
pub struct MuseAdapter {
    payload: Vec<u8>,
    id: [u8; 32],
}

impl MuseAdapter {
    pub fn open(path: &Path) -> Result<Self, String> {
        // Strict inventory: reject duplicate names before a map can hide them.
        let archive = SafetensorsArchive::open_selected(path, &|_| Ok(true))?;
        // All ranges are in bounds and disjoint, so their total (including
        // auxiliary tensors) covers the payload iff there are no holes or tail.
        let mut indexed = 0;
        let mut remaining = HashSet::new();
        for name in archive.names() {
            indexed += archive.get(name)?.data.len();
            if name.starts_with("V.") {
                remaining.insert(name);
            }
        }
        if indexed != archive.payload_len() {
            return Err("unindexed bytes in projection adapter payload".into());
        }
        let mut payload = Vec::with_capacity(L * 2 * PAIR_BYTES);
        for layer in 0..L {
            for branch in ["attn", "mlp"] {
                for (suffix, shape) in [("V", &[H, 1][..]), ("s", &[1][..])] {
                    let name = format!("V.layers.{layer}.{branch}.{suffix}");
                    let tensor = archive.get(&name)?;
                    remaining.remove(name.as_str());
                    tensor.expect_dtype(DType::F32)?;
                    tensor.expect_shape(shape)?;

                    // Keep the original little-endian bytes for both upload and identity.
                    let start = payload.len();
                    payload.extend_from_slice(tensor.data);
                    validate_values(&name, &payload[start..], suffix == "V")?;
                }
            }
        }
        if let Some(name) = remaining.into_iter().next() {
            return Err(format!("unexpected projection tensor '{name}'"));
        }
        let id = Sha256::new()
            .chain_update(b"bare:muse:projection:v1\0")
            .chain_update(&payload)
            .finalize()
            .into();
        Ok(Self { payload, id })
    }

    pub fn id(&self) -> [u8; 32] {
        self.id
    }

    pub fn short_id(&self) -> String {
        let mut hex = String::with_capacity(12);
        for b in &self.id[..6] {
            write!(hex, "{b:02x}").unwrap();
        }
        hex
    }

    pub fn arena_bytes(&self) -> usize {
        self.payload().len().next_multiple_of(DEFAULT_ARENA_ALIGN)
    }

    pub(super) fn payload(&self) -> &[u8] {
        &self.payload
    }
}

fn validate_values(name: &str, data: &[u8], unit_vector: bool) -> Result<(), String> {
    let mut sum_sq = 0.0;
    for &bytes in data.as_chunks::<4>().0 {
        let x = f64::from(f32::from_le_bytes(bytes));
        if !x.is_finite() {
            return Err(format!("nonfinite value in tensor '{name}'"));
        }
        sum_sq += x * x;
    }
    if unit_vector {
        let norm = sum_sq.sqrt();
        if (norm - 1.0).abs() > 1e-4 {
            return Err(format!("tensor '{name}' has non-unit norm {norm}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::MuseAdapter;
    use serde_json::{json, Value};
    use std::{fs, io::Write, path::Path};

    const FIRST_STRENGTH: usize = 4 + 6656 * 4;

    // Pair i has the i-th basis vector and strength i - 0.5. Vary physical
    // order independently of layer order, and keep auxiliary data first.
    fn archive(path: &Path, reverse: bool, edit: impl FnOnce(&mut Value, &mut Vec<u8>)) {
        let mut header = json!({"direction": {"dtype":"F32","shape":[1],"data_offsets":[0,4]}});
        let mut data = 1f32.to_le_bytes().to_vec();
        for n in 0..104 {
            let i = if reverse { 103 - n } else { n };
            let branch = ["attn", "mlp"][i % 2];
            let prefix = format!("V.layers.{}.{branch}", i / 2);
            let start = data.len();
            let end = start + 6656 * 4;
            data.resize(end, 0);
            let unit = start + 4 * i;
            data[unit..unit + 4].copy_from_slice(&1f32.to_le_bytes());
            data.extend_from_slice(&(i as f32 - 0.5).to_le_bytes());
            header[format!("{prefix}.V")] =
                json!({"dtype":"F32","shape":[6656,1],"data_offsets":[start,end]});
            header[format!("{prefix}.s")] =
                json!({"dtype":"F32","shape":[1],"data_offsets":[end,end+4]});
        }
        edit(&mut header, &mut data);
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = fs::File::create_new(path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        file.write_all(&data).unwrap();
    }

    fn load(
        path: &Path,
        reverse: bool,
        edit: impl FnOnce(&mut Value, &mut Vec<u8>),
    ) -> Result<MuseAdapter, String> {
        archive(path, reverse, edit);
        let result = MuseAdapter::open(path);
        fs::remove_file(path).unwrap();
        result
    }

    #[test]
    fn muse_adapter_validates_pairs() {
        let path = std::env::temp_dir().join(format!("bare-muse-edit-{}", std::process::id()));
        let original = load(&path, false, |_, _| {}).unwrap();
        assert_eq!(original.payload().len(), 2_769_312);
        assert_eq!(original.arena_bytes(), 2_769_408);
        assert_eq!(original.short_id(), "c108892f84ff");
        let reordered_with_different_auxiliary_data = load(&path, true, |_, data| {
            data[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        })
        .unwrap();
        assert_eq!(original.id(), reordered_with_different_auxiliary_data.id());
        let changed_strength = load(&path, false, |_, data| {
            data[FIRST_STRENGTH..FIRST_STRENGTH + 4].copy_from_slice(&0.5f32.to_le_bytes());
        })
        .unwrap();
        assert_ne!(original.id(), changed_strength.id());
        // The tolerance applies to the norm, not its square. Preserve the
        // input bytes rather than renormalizing an accepted vector.
        let near_unit = load(&path, false, |_, data| {
            data[4..8].copy_from_slice(&1.00009f32.to_le_bytes());
        })
        .unwrap();
        assert_eq!(&near_unit.payload()[..4], &1.00009f32.to_le_bytes());
        assert_ne!(original.id(), near_unit.id());

        let missing_last = path;
        archive(&missing_last, false, |header, data| {
            header.as_object_mut().unwrap().remove("V.layers.51.mlp.s");
            data.truncate(data.len() - 4);
        });
        assert!(MuseAdapter::open(&missing_last)
            .err()
            .unwrap()
            .contains("V.layers.51.mlp.s"));
        fs::remove_file(missing_last).unwrap();
    }

    #[test]
    fn muse_adapter_rejects_duplicate_tensor_key() {
        let path = std::env::temp_dir().join(format!("bare-muse-duplicate-{}", std::process::id()));
        archive(&path, false, |_, _| {});
        // Insert a second occurrence in raw JSON: a map would keep only the
        // last value and leave an otherwise valid adapter.
        let mut bytes = fs::read(&path).unwrap();
        let extra = br#""V.layers.0.attn.s":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"#;
        let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) + extra.len() as u64;
        bytes[..8].copy_from_slice(&len.to_le_bytes());
        bytes.splice(9..9, extra.iter().copied());
        fs::write(&path, bytes).unwrap();
        let result = MuseAdapter::open(&path);
        fs::remove_file(path).unwrap();
        let error = result.err().expect("duplicate adapter tensor accepted");
        assert!(
            error.contains("duplicate tensor V.layers.0.attn.s"),
            "{error}"
        );
    }

    #[test]
    fn muse_adapter_rejects_unindexed_payload() {
        let path = std::env::temp_dir().join(format!("bare-muse-unindexed-{}", std::process::id()));
        // Relocate a valid strength, leaving its original bytes in the middle.
        let gap = load(&path, false, |header, data| {
            let end = data.len();
            data.extend_from_within(FIRST_STRENGTH..FIRST_STRENGTH + 4);
            header["V.layers.0.attn.s"]["data_offsets"] = json!([end, end + 4]);
        });
        let trailing = load(&path, false, |_, data| data.push(0));
        for (case, result) in [("gap", gap), ("trailing byte", trailing)] {
            let error = result.err().unwrap_or_else(|| panic!("accepted {case}"));
            assert!(error.contains("unindexed"), "{error}");
        }
    }

    #[test]
    fn muse_adapter_rejects_malformed_tensors() {
        let path = std::env::temp_dir().join(format!("bare-muse-invalid-{}", std::process::id()));
        let reject = |name: &str, edit: fn(&mut Value, &mut Vec<u8>)| {
            let error = load(&path, false, edit)
                .err()
                .expect("invalid adapter accepted");
            assert!(error.contains(name), "{error}");
        };
        reject("V.extra", |header, _| {
            header["V.extra"] = header.as_object_mut().unwrap().remove("direction").unwrap();
        });
        reject("V.layers.0.attn.V", |header, _| {
            header["V.layers.0.attn.V"]["shape"] = json!([6656]);
        });
        reject("V.layers.0.attn.s", |header, _| {
            header["V.layers.0.attn.s"]["shape"] = json!([]);
        });
        reject("V.layers.0.attn.V", |header, _| {
            header["V.layers.0.attn.V"]["dtype"] = json!("I32");
        });
        reject("V.layers.0.attn.s", |header, _| {
            header["V.layers.0.attn.s"]["dtype"] = json!("I32");
        });
        reject("V.layers.0.attn.V", |_, data| {
            data[4..8].copy_from_slice(&f32::NAN.to_le_bytes());
        });
        reject("V.layers.0.attn.V", |_, data| {
            data[4..8].copy_from_slice(&0.9998f32.to_le_bytes());
        });
        reject("V.layers.0.attn.s", |_, data| {
            data[FIRST_STRENGTH..FIRST_STRENGTH + 4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        });
        reject("V.layers.51.mlp.s", |_, data| {
            data.pop();
        });
    }

    #[test]
    fn muse_adapter_cache_identity() {
        use crate::muse_glimmer::cache::{target_checkpoint, MuseCacheIdentity};
        let path = std::env::temp_dir().join(format!("bare-muse-cache-{}", std::process::id()));
        let other = path.with_extension("relocated");
        let edited = load(&path, false, |_, _| {}).unwrap();
        let relocated = load(&other, false, |_, _| {}).unwrap();
        let replaced = load(&path, false, |_, data| {
            data[FIRST_STRENGTH..FIRST_STRENGTH + 4].copy_from_slice(&0.5f32.to_le_bytes());
        })
        .unwrap();
        let fingerprint = |checkpoint| {
            MuseCacheIdentity {
                checkpoint,
                max_seq_len: 4096,
                local_capacity: 2175,
                exec_mode: crate::ExecMode::Exact,
                nvfp4_kv: false,
                drafter: None,
            }
            .fingerprint()
        };
        let checkpoint = [7; 16];
        let legacy_fp = fingerprint(checkpoint);
        let base_fp = fingerprint(target_checkpoint(checkpoint, None));
        let adapted = |id| fingerprint(target_checkpoint(checkpoint, Some(id)));
        let edited_fp = adapted(edited.id());
        let relocated_fp = adapted(relocated.id());
        let replaced_fp = adapted(replaced.id());
        assert_eq!(base_fp, legacy_fp);
        assert_ne!(base_fp, edited_fp);
        assert_eq!(edited_fp, relocated_fp);
        assert_ne!(edited_fp, replaced_fp);
        let mut same_prefix = edited.id();
        same_prefix[31] ^= 1;
        assert_ne!(edited_fp, adapted(same_prefix));
        assert_ne!(
            edited_fp,
            fingerprint(target_checkpoint([8; 16], Some(edited.id())))
        );
    }

    #[test]
    #[ignore = "requires GB10 and the pinned MUSE_GLIMMER_ADAPTER"]
    fn muse_adapter_published_pair_post_norm() {
        use super::H;
        use crate::qwen3_moe::upload_bytes;
        use bare_cuda::muse_glimmer_kernels::{MuseGlimmerKernels, NormOut};
        use bare_cuda::{CudaContext, CudaDevice, CudaStream};
        use bare_runtime::arena::UnifiedArena;
        use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig, GIB};

        let path = std::env::var_os("MUSE_GLIMMER_ADAPTER").unwrap();
        let adapter = MuseAdapter::open(Path::new(&path)).unwrap();
        // Read the reference by name, independently of packing and device offsets.
        let file = crate::SafetensorsArchive::open(&path).unwrap();
        let tensor = |name| {
            file.get(name)
                .unwrap()
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect::<Vec<_>>()
        };
        let v = tensor("V.layers.51.mlp.V");
        let strength = tensor("V.layers.51.mlp.s")[0];
        // Exactly representable BF16 inputs, nonuniform post gains, zero residual.
        let branch: Vec<_> = (0..H)
            .map(|j| ((j * 71 % 251) as f32 - 125.) / 64.)
            .collect();
        let post: Vec<_> = (0..H).map(|j| (j % 17) as f32 / 32.).collect();
        let dot = branch.iter().zip(&v).map(|(a, b)| a * b).sum::<f32>();
        let edited: Vec<_> = branch
            .iter()
            .zip(v)
            .map(|(x, y)| x - y * (strength * dot))
            .collect();
        let inv = (edited.iter().map(|x| x * x).sum::<f32>() / H as f32 + 1e-8)
            .sqrt()
            .recip();

        let _ctx = CudaContext::primary(&CudaDevice::get(0).unwrap()).unwrap();
        let stream = CudaStream::new().unwrap();
        let mg = MuseGlimmerKernels::load().unwrap();
        let guard = MemoryGuard::new(MemoryGuardConfig {
            max_mem_bytes: Some(64 * GIB),
            ..Default::default()
        });
        let mut arena =
            UnifiedArena::allocate_device(adapter.arena_bytes() + 3 * H * 2, &guard).unwrap();
        let base = upload_bytes(&mut arena, adapter.payload()).unwrap();
        let [_, pair] = super::layer_pairs(base, 51);
        let bf16 = |xs: &[f32]| {
            xs.iter()
                .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
                .collect::<Vec<_>>()
        };
        let b = upload_bytes(&mut arena, &bf16(&branch)).unwrap();
        let p = upload_bytes(&mut arena, &bf16(&post)).unwrap();
        let mut residual = vec![0; H * 2];
        let x = upload_bytes(&mut arena, &residual).unwrap();
        let out = NormOut {
            w: p,
            ..Default::default()
        };
        mg.edited_residual_norm(&stream, b, p, x, out, 1, pair)
            .unwrap();
        stream.synchronize().unwrap();
        bare_cuda::copy_from_device_sync(&mut residual, x).unwrap();
        for (j, &[lo, hi]) in residual.as_chunks::<2>().0.iter().enumerate() {
            let actual = f32::from_le_bytes([0, 0, lo, hi]);
            let expected = edited[j] * inv * (1. + post[j]);
            // Half a BF16 ULP plus FP32 reduction-order error near zero.
            assert!(
                (actual - expected).abs() <= expected.abs() / 256. + 1e-5,
                "column {j}: {actual} vs {expected}"
            );
        }
    }

    #[test]
    #[ignore = "requires the pinned OpenUncensored edit in MUSE_GLIMMER_ADAPTER"]
    fn muse_adapter_published_file() {
        let path = std::env::var_os("MUSE_GLIMMER_ADAPTER").unwrap();
        let edit = MuseAdapter::open(Path::new(&path)).unwrap();
        assert_eq!(edit.payload().len(), 2_769_312);
        assert_eq!(edit.arena_bytes(), 2_769_408);
        assert_eq!(edit.short_id(), "d7da0ab5a3bc");
    }
}
