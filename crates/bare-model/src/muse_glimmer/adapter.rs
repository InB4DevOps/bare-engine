//! Validated startup projection edit for the Muse Glimmer target.
use super::{H, L};
use crate::safetensors::{DType, SafetensorsArchive};
use bare_runtime::arena::DEFAULT_ARENA_ALIGN;
use sha2::{Digest, Sha256};
use std::{collections::HashSet, fmt::Write, path::Path};

/// One immutable, densely packed (direction, strength) pair per sublayer.
pub struct MuseAdapter {
    payload: Vec<u8>,
    id: [u8; 32],
}

impl MuseAdapter {
    pub fn open(path: &Path) -> Result<Self, String> {
        let archive = SafetensorsArchive::open(path)?;
        let mut remaining: HashSet<_> = archive.names().filter(|n| n.starts_with("V.")).collect();
        let mut payload = Vec::with_capacity(L * 2 * (H + 1) * size_of::<f32>());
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
    #[ignore = "requires the pinned OpenUncensored edit in MUSE_GLIMMER_ADAPTER"]
    fn muse_adapter_published_file() {
        let path = std::env::var_os("MUSE_GLIMMER_ADAPTER").unwrap();
        let edit = MuseAdapter::open(Path::new(&path)).unwrap();
        assert_eq!(edit.payload().len(), 2_769_312);
        assert_eq!(edit.arena_bytes(), 2_769_408);
        assert_eq!(edit.short_id(), "d7da0ab5a3bc");
    }
}
