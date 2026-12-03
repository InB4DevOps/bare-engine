use crate::ShardedSafetensors;
use serde::{de, Deserialize, Deserializer};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt, fs,
    path::Path,
};

fn is_text(name: &str) -> bool {
    name.starts_with("model.language_model.") || name.starts_with("lm_head.")
}

#[derive(Deserialize)]
struct Index {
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
                if is_text(&name) && owners.contains_key(&name) {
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

impl Qwen35Archive {
    pub fn open_dir(dir: &Path) -> Result<Self, String> {
        let index = dir.join("model.safetensors.index.json");
        let bytes = fs::read(&index).map_err(|e| format!("{}: {e}", index.display()))?;
        let Index { weight_map } =
            serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", index.display()))?;
        let mut files: BTreeSet<_> = weight_map.values().map(|name| dir.join(name)).collect();
        // A shard omitted entirely from the index can still contain text weights.
        for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
            let path = entry.map_err(|e| format!("{}: {e}", dir.display()))?.path();
            if path.extension().is_some_and(|ext| ext == "safetensors") && path.is_file() {
                files.insert(path);
            }
        }
        let shards = ShardedSafetensors::open_files(&files.into_iter().collect::<Vec<_>>())?;
        let mut actual = BTreeMap::new();
        for shard in shards.archives() {
            let path = shard.file_path();
            for name in shard.names().filter(|n| is_text(n)) {
                if let Some(other) = actual.insert(name, path) {
                    return Err(format!(
                        "duplicate text tensor {name} in {} and {}",
                        other.display(),
                        path.display()
                    ));
                }
            }
        }
        for (&name, &path) in &actual {
            let declared = weight_map
                .get(name)
                .ok_or_else(|| format!("unindexed text tensor {name} in {}", path.display()))?;
            if path != dir.join(declared) {
                return Err(format!(
                    "text tensor {name}: index declares {declared}, found in {}",
                    path.display()
                ));
            }
        }
        for (name, declared) in &weight_map {
            if is_text(name) && !actual.contains_key(name.as_str()) {
                return Err(format!("missing indexed text tensor {name} in {declared}"));
            }
        }
        Ok(Self(shards))
    }

    /// Archive views and source file offsets for the uploader.
    pub fn as_sharded(&self) -> &ShardedSafetensors {
        &self.0
    }

    pub(super) fn text_names(&self) -> impl Iterator<Item = &str> {
        self.0
            .archives()
            .iter()
            .flat_map(|shard| shard.names())
            .filter(|n| is_text(n))
    }
}
