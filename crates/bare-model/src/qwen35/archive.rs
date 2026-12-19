use crate::{SafetensorsArchive, ShardedSafetensors};
use serde::{de, Deserialize, Deserializer};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt, fs,
    path::Path,
};

/// Tensor ownership used by both Hub shard selection and archive binding.
pub fn is_text_tensor(name: &str) -> bool {
    name.starts_with("model.language_model.") || name.starts_with("lm_head.")
}

/// Validate the index spelling, leaving ordinary snapshot symlinks intact.
pub fn is_relative_shard_path(name: &str) -> bool {
    !name.is_empty() && Path::new(name).components().all(|c| matches!(c, std::path::Component::Normal(_)))
}

#[derive(Deserialize)]
pub(crate) struct TextIndex {
    #[serde(deserialize_with = "read_assignments")]
    weight_map: BTreeMap<String, String>,
}

// Deserializing straight into a map would silently overwrite repeated JSON keys.
fn read_assignments<'de, D: Deserializer<'de>>(d: D) -> Result<BTreeMap<String, String>, D::Error> {
    struct Assignments;
    impl<'de> de::Visitor<'de> for Assignments {
        type Value = BTreeMap<String, String>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a tensor name to shard filename map")
        }
        fn visit_map<A: de::MapAccess<'de>>(self, mut entries: A) -> Result<Self::Value, A::Error> {
            let mut owners = BTreeMap::new();
            while let Some((name, file)) = entries.next_entry::<String, String>()? {
                    if is_text_tensor(&name) && owners.contains_key(&name) {
                    return Err(de::Error::custom(format!(
                        "duplicate index entry for {name}"
                    )));
                }
                owners.insert(name, file);
            }
            Ok(owners)
        }
    }
    d.deserialize_map(Assignments)
}

/// Indexed archive with a single verified physical owner for every text tensor.
/// Only this checked type can be passed to `Qwen35Binding::bind`.
pub struct Qwen35Archive(ShardedSafetensors);

impl TextIndex {
    pub(crate) fn read(dir: &Path) -> Result<Self, String> {
        let index = dir.join("model.safetensors.index.json");
        let bytes = fs::read(&index).map_err(|e| format!("{}: {e}", index.display()))?;
        serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", index.display()))
    }

    pub(crate) fn text_shards(&self) -> Result<Vec<String>, String> {
        let mut files = BTreeSet::new();
        for (tensor, filename) in &self.weight_map {
            if !is_relative_shard_path(filename) {
                return Err(format!("invalid shard path {filename:?} for {tensor}"));
            }
            if is_text_tensor(tensor) {
                files.insert(filename.clone());
            }
        }
        Ok(files.into_iter().collect())
    }

    pub(crate) fn open(&self, dir: &Path, scan_extra: bool) -> Result<ShardedSafetensors, String> {
        let weight_map = &self.weight_map;
        let mut files: BTreeSet<_> = self.text_shards()?.iter().map(|f| dir.join(f)).collect();
        if scan_extra {
            files.extend(weight_map.values().map(|f| dir.join(f)).filter(|p| p.is_file()));
            // A shard omitted entirely from the index can still contain text weights.
            for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
                let path = entry.map_err(|e| format!("{}: {e}", dir.display()))?.path();
                if path.extension().is_some_and(|ext| ext == "safetensors") && path.is_file() {
                    files.insert(path);
                }
            }
        } else if files.is_empty() {
            return Err("no indexed text shards".into());
        }
        let mut archives = Vec::new();
        let select = |name: &str| {
            let selected = is_text_tensor(name);
            if selected && !weight_map.contains_key(name) {
                return Err(format!("unindexed text tensor {name}"));
            }
            Ok(selected)
        };
        for path in files {
            let shard = SafetensorsArchive::open_selected(&path, &select)?;
            if !shard.is_empty() {
                archives.push(shard);
            }
        }
        let shards = ShardedSafetensors::from_archives(archives);
        let mut actual = BTreeMap::new();
        for shard in shards.archives() {
            let path = shard.file_path();
            for name in shard.names() {
                if let Some(other) = actual.insert(name, path) {
                    return Err(format!(
                        "duplicate text tensor {name} in {} and {}",
                        other.display(),
                        path.display()
                    ));
                }
            }
        }
        for (name, declared) in weight_map.iter().filter(|(n, _)| is_text_tensor(n)) {
            let &path = actual
                .get(name.as_str())
                .ok_or_else(|| format!("missing indexed text tensor {name} in {declared}"))?;
            if path != dir.join(declared) {
                return Err(format!(
                    "text tensor {name}: index declares {declared}, found in {}",
                    path.display()
                ));
            }
        }
        Ok(shards)
    }
}

impl Qwen35Archive {
    pub fn open_dir(dir: &Path) -> Result<Self, String> {
        TextIndex::read(dir)?.open(dir, true).map(Self)
    }

    /// Archive views and source file offsets for the uploader.
    pub fn as_sharded(&self) -> &ShardedSafetensors {
        &self.0
    }

    pub(super) fn text_names(&self) -> impl Iterator<Item = &str> {
        self.0.archives().iter().flat_map(|shard| shard.names())
    }
}
