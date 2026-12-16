use super::*;
use bare_runtime::mem_guard::{HostMemInfo, MemoryGuard, MemoryGuardConfig, GIB};
use serde_json::{json, Value};
use std::{
    fs,
    io::{Seek, SeekFrom, Write},
    path::PathBuf,
};

struct Fixture(PathBuf);

#[test]
fn mtp_binding_reports_absent_or_invalid_head() {
    let f = Fixture::new();
    assert!(MtpBinding::open(&f.0)
        .err()
        .unwrap()
        .contains("model_mtp.safetensors"));
    let mut entries = serde_json::Map::new();
    entries.insert(
        "mtp.fc.weight".into(),
        json!({"dtype":"BF16","shape":[2,2]}),
    );
    f.write_shard("model_mtp.safetensors", entries.clone());
    assert!(MtpBinding::open(&f.0)
        .err()
        .unwrap()
        .contains("mtp.fc.weight"));
    entries["mtp.fc.weight"]["shape"] = json!([5120, 10240]);
    f.write_shard("model_mtp.safetensors", entries);
    assert!(MtpBinding::open(&f.0).err().unwrap().contains("norm"));
}

#[test]
#[ignore = "requires pinned model"]
fn mtp_binding_pinned() {
    let dir = PathBuf::from(std::env::var("BARE_QWEN35_MODEL").unwrap());
    let m = MtpBinding::open(&dir).unwrap();
    assert_eq!(m.arena_bytes(), 849_398_784);
    let target = Qwen35Archive::open_dir(&dir).unwrap();
    let cfg = Qwen35Config::from_file(dir.join("config.json")).unwrap();
    let mut estimate = Qwen35Binding::bind(&cfg, &target)
        .unwrap()
        .estimate(131328, 64)
        .unwrap();
    let guard = MemoryGuard::new(MemoryGuardConfig::default());
    let mut budget = guard.compute_budget(estimate.weight_arena_bytes).unwrap();
    budget.hard_ceiling_bytes = estimate.total_bytes;
    estimate.check_budget(&budget).unwrap();
    let extra = m.include_in(&mut estimate, 131328, 64).unwrap();
    assert!(extra >= 849_398_784 + 2 * 1024 * 131328 + 150_994_944 + 2_949_120);
    assert!(estimate.check_budget(&budget).is_err());
}

#[test]
fn sampleable_ids_include_added_tokens_but_not_head_padding_or_holes() {
    let f = Fixture::new();
    let load = |last_base_id: u32, width| {
        let value = json!({
            "model":{"type":"WordLevel","vocab":{"[UNK]":0,"word":last_base_id},"unk_token":"[UNK]"},
            "added_tokens":[{"id":2,"content":"<end>","single_word":false,
                "lstrip":false,"rstrip":false,"normalized":false,"special":true}]
        });
        fs::write(f.0.join("tokenizer.json"), value.to_string()).unwrap();
        crate::tokenizer::BareTokenizer::from_dir(&f.0)
            .unwrap()
            .contiguous_vocab_size(width)
    };
    assert_eq!(load(1, 4).unwrap(), 3);
    assert!(load(1, 2).is_err());
    assert!(load(7, 16).is_err());
}

impl Fixture {
    fn new() -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bare-qwen35-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn config(&self, edit: impl FnOnce(&mut Value)) -> Result<Qwen35Config, String> {
        let mut doc = serde_json::from_str(include_str!("fixtures/config.json")).unwrap();
        edit(&mut doc);
        let path = self.0.join("config.json");
        fs::write(&path, doc.to_string()).unwrap();
        Qwen35Config::from_file(&path)
    }

    // Expand representative pinned headers into a sparse, ordinary safetensors
    // file. Only scalar scales need physical payload pages.
    fn archive(&self, edit: impl FnOnce(&mut serde_json::Map<String, Value>)) -> Qwen35Archive {
        let mut h = serde_json::Map::new();
        for line in include_str!("fixtures/headers.txt").lines() {
            let mut fields = line.split_whitespace();
            let group = fields.next().unwrap();
            let name = fields.next().unwrap();
            let dtype = fields.next().unwrap();
            let shape: Vec<usize> = fields.map(|d| d.parse().unwrap()).collect();
            let entry = json!({"dtype":dtype,"shape":shape});
            if group == "global" {
                h.insert(name.into(), entry);
                continue;
            }
            for i in 0..64 {
                let include = match group {
                    "norm" => true,
                    "packed" => i < 56,
                    "fp8" => i >= 56,
                    "attention" => (i % 4 == 3) == name.starts_with("self_attn."),
                    _ => panic!("{group}"),
                };
                if include {
                    h.insert(
                        format!("model.language_model.layers.{i}.{name}"),
                        entry.clone(),
                    );
                }
            }
        }
        edit(&mut h);
        let (head, text): (serde_json::Map<_, _>, _) =
            h.into_iter().partition(|(n, _)| n.starts_with("lm_head."));
        let mut owners = serde_json::Map::new();
        for (file, tensors) in [("model.safetensors", text), ("head.safetensors", head)] {
            for name in tensors.keys() {
                owners.insert(name.clone(), json!(file));
            }
            self.write_shard(file, tensors);
        }
        self.write_index(json!(owners));
        Qwen35Archive::open_dir(&self.0).unwrap()
    }

    fn write_index(&self, owners: Value) {
        fs::write(
            self.0.join("model.safetensors.index.json"),
            json!({"weight_map":owners}).to_string(),
        )
        .unwrap();
    }

    fn write_shard(&self, filename: &str, mut h: serde_json::Map<String, Value>) {
        let mut len = 0u64;
        let mut scalars = vec![];
        for t in h.values_mut() {
            let elements = t["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_u64().unwrap())
                .product::<u64>();
            let size = match t["dtype"].as_str().unwrap() {
                "BF16" => 2,
                "F32" => 4,
                _ => 1,
            };
            if elements == 1 {
                let bits = t
                    .as_object_mut()
                    .unwrap()
                    .remove("fixture_f32_bits")
                    .map_or(1f32.to_bits(), |v| v.as_u64().unwrap() as u32);
                scalars.push((len, size, bits));
            }
            let end = len + elements * size;
            t["data_offsets"] = json!([len, end]);
            len = end;
        }
        let header = serde_json::to_vec(&h).unwrap();
        let mut file = fs::File::create(self.0.join(filename)).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header).unwrap();
        let start = 8 + header.len() as u64;
        file.set_len(start + len).unwrap();
        for (off, size, bits) in scalars {
            file.seek(SeekFrom::Start(start + off)).unwrap();
            if size == 4 {
                file.write_all(&bits.to_le_bytes()).unwrap();
            } else {
                file.write_all(&((bits >> 16) as u16).to_le_bytes())
                    .unwrap();
            }
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn malformed_configs_name_the_field() {
    let f = Fixture::new();
    for (pointer, value, field) in [
        ("/model_type", json!("qwen3_moe"), "model_type"),
        ("/text_config/model_type", json!("qwen3"), "model_type"),
        (
            "/text_config/layer_types/55",
            json!("linear_attention"),
            "layer_types",
        ),
        (
            "/text_config/num_key_value_heads",
            json!(5),
            "num_key_value_heads",
        ),
        (
            "/text_config/linear_num_value_heads",
            json!(47),
            "linear_num_value_heads",
        ),
        (
            "/quantization_config/config_groups/group_1/weights/group_size",
            json!(32),
            "group_size",
        ),
        (
            "/quantization_config/config_groups/group_0/input_activations/dynamic",
            json!(false),
            "dynamic",
        ),
        (
            "/quantization_config/config_groups/group_0/targets/3",
            json!("re:.*"),
            "targets",
        ),
        (
            "/quantization_config/kv_cache_scheme/dynamic",
            json!(true),
            "dynamic",
        ),
        (
            "/quantization_config/transform_config",
            json!({"transform_groups":{"rotate_inputs":{}}}),
            "transform_config",
        ),
    ] {
        let error = f
            .config(|c| *c.pointer_mut(pointer).unwrap() = value)
            .unwrap_err();
        assert!(error.contains(field), "{pointer}: {error}");
    }
}

#[test]
fn gate_up_reuse_depends_on_checkpoint_input_divisors() {
    let f = Fixture::new();
    let cfg = f.config(|_| {}).unwrap();
    let archive = f.archive(|h| {
        h["model.language_model.layers.0.mlp.up_proj.input_global_scale"]["fixture_f32_bits"] =
            json!(1.5f32.to_bits());
        h["model.language_model.layers.1.mlp.up_proj.weight_global_scale"]["fixture_f32_bits"] =
            json!(2.5f32.to_bits());
    });
    let binding = Qwen35Binding::bind(&cfg, &archive).unwrap();
    for (layer, reuse) in [(0, false), (1, true)] {
        let Mlp::Nvfp4(mlp) = &binding.weights().layers[layer].mlp else {
            panic!("expected an NVFP4 MLP at layer {layer}");
        };
        assert_eq!(mlp.reuse_gate_input, reuse);
    }
}

#[test]
fn calibration_scalars_require_positive_finite_payloads() {
    let f = Fixture::new();
    let cfg = f.config(|_| {}).unwrap();
    for name in [
        "model.language_model.layers.3.self_attn.k_scale",
        "model.language_model.layers.0.mlp.up_proj.weight_global_scale",
    ] {
        for value in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let st = f.archive(|h| h[name]["fixture_f32_bits"] = json!(value.to_bits()));
            let error = Qwen35Binding::bind(&cfg, &st)
                .err()
                .expect("invalid scalar accepted");
            assert!(
                error.contains(name) && error.contains("positive finite"),
                "{error}"
            );
        }
    }
}

#[test]
fn malformed_weights_name_the_tensor() {
    let f = Fixture::new();
    let cfg = f.config(|_| {}).unwrap();
    for (name, edit) in [
        (
            "model.language_model.layers.55.mlp.gate_proj.weight_packed",
            "shape",
        ),
        (
            "model.language_model.layers.55.mlp.up_proj.weight_scale",
            "dtype",
        ),
        (
            "model.language_model.layers.56.mlp.down_proj.weight_scale",
            "shape",
        ),
        (
            "model.language_model.layers.55.mlp.down_proj.weight_global_scale",
            "remove",
        ),
        (
            "model.language_model.layers.56.mlp.up_proj.weight_packed",
            "extra",
        ),
        ("model.language_model.layers.3.self_attn.k_scale", "remove"),
        (
            "model.language_model.layers.3.self_attn.q_proj.bias",
            "extra",
        ),
        ("lm_head.weight", "remove"),
    ] {
        let st = f.archive(|h| match edit {
            "shape" => h[name]["shape"] = json!([1, 2]),
            "dtype" => h[name]["dtype"] = json!("BF16"),
            "remove" => {
                h.remove(name).unwrap();
            }
            "extra" => {
                h.insert(name.into(), json!({"dtype":"U8","shape":[2]}));
            }
            _ => unreachable!(),
        });
        let error = Qwen35Binding::bind(&cfg, &st)
            .err()
            .expect("bad archive accepted");
        assert!(error.contains(name), "{name}: {error}");
    }
}

#[test]
fn unexpected_indexed_text_tensor_is_not_dropped() {
    let f = Fixture::new();
    let cfg = f.config(|_| {}).unwrap();
    for name in [
        "model.language_model.layers.0.linear_attn.conv1d.bias",
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "lm_head.adapter",
    ] {
        let st = f.archive(|h| {
            h.insert(name.into(), json!({"dtype":"U8","shape":[2]}));
        });
        let error = Qwen35Binding::bind(&cfg, &st)
            .err()
            .expect("unexpected text weight was dropped");
        assert!(error.contains(name), "{error}");
    }
}

fn shard_fixture(left: &[&str], right: &[&str], owners: Value) -> Fixture {
    let f = Fixture::new();
    for (file, names) in [("model.safetensors", left), ("head.safetensors", right)] {
        f.write_shard(
            file,
            names
                .iter()
                .map(|n| (n.to_string(), json!({"dtype":"U8","shape":[2]})))
                .collect(),
        );
    }
    f.write_index(owners);
    f
}

const EMBED: &str = "model.language_model.embed_tokens.weight";
const HEAD: &str = "lm_head.weight";

#[test]
fn shard_names_are_relative_even_for_optional_weights() {
    let f = Fixture::new();
    for name in [HEAD, "model.visual.bias"] {
        for path in ["", "/not-a-shard", "../other/model.safetensors", "parts/../head.safetensors"] {
            f.write_index(json!({name: path}));
            let err = Qwen35Archive::open_dir(&f.0).err().expect("invalid shard name accepted");
            assert!(err.contains("invalid shard path") && err.contains(name), "{err}");
        }
    }
    fs::create_dir(f.0.join("parts")).unwrap();
    raw_shard(&f, "parts/head.safetensors", r#"{"lm_head.weight":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#, &[1, 2]);
    f.write_index(json!({HEAD: "parts/head.safetensors"}));
    assert!(Qwen35Archive::open_dir(&f.0).is_ok());
}

fn raw_shard(f: &Fixture, file: &str, header: &str, payload: &[u8]) {
    let mut shard = fs::File::create(f.0.join(file)).unwrap();
    shard
        .write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    shard.write_all(header.as_bytes()).unwrap();
    shard.write_all(payload).unwrap();
}

#[test]
fn selected_tensor_ranges_must_not_overlap_within_a_shard() {
    let f = Fixture::new();
    f.write_index(json!({EMBED:"model.safetensors", HEAD:"model.safetensors"}));
    for (offsets, allowed) in [([2, 4], true), ([1, 3], false), ([0, 2], false)] {
        let header = json!({
            EMBED: {"dtype":"U8","shape":[2],"data_offsets":[0,2]},
            HEAD: {"dtype":"U8","shape":[2],"data_offsets":offsets}
        });
        raw_shard(&f, "model.safetensors", &header.to_string(), &[1, 2, 3, 4]);
        let result = Qwen35Archive::open_dir(&f.0);
        if allowed {
            assert!(result.is_ok());
        } else {
            let err = result.err().expect("overlap accepted");
            assert!(err.contains(EMBED) && err.contains(HEAD) && err.contains("overlap"), "{err}");
        }
    }
}

#[test]
fn repeated_text_key_in_one_raw_header_is_rejected() {
    let f = Fixture::new();
    let header = r#"{"lm_head.weight":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"lm_head.weight":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}}"#;
    raw_shard(&f, "head.safetensors", header, &[1, 2, 3, 4]);
    f.write_index(json!({HEAD:"head.safetensors"}));
    let err = Qwen35Archive::open_dir(&f.0)
        .err()
        .expect("last header entry hid the duplicate");
    assert!(
        err.contains("duplicate") && err.contains(HEAD) && err.contains("head.safetensors"),
        "{err}"
    );
    let legacy = crate::ShardedSafetensors::open_dir(&f.0).unwrap();
    assert_eq!(legacy.get(HEAD).unwrap().1.data, &[3, 4]);
}

#[test]
fn unindexed_i8_drafter_does_not_block_bind_or_hide_text() {
    let f = Fixture::new();
    let cfg = f.config(|_| {}).unwrap();
    drop(f.archive(|_| {}));
    raw_shard(
        &f,
        "draft.safetensors",
        r#"{"drafter.q.weight":{"dtype":"I8","shape":[2],"data_offsets":[0,2]}}"#,
        &[1, 2],
    );
    let st = Qwen35Archive::open_dir(&f.0).unwrap();
    assert_eq!(
        Qwen35Binding::bind(&cfg, &st).unwrap().tensors().len(),
        1620
    );
    drop(st);
    raw_shard(
        &f,
        "draft.safetensors",
        r#"{"drafter.q.weight":{"dtype":"I8","shape":[2],"data_offsets":[0,2]},"lm_head.extra":{"dtype":"I8","shape":[1],"data_offsets":[2,3]}}"#,
        &[1, 2, 3],
    );
    let err = Qwen35Archive::open_dir(&f.0)
        .err()
        .expect("missed unindexed text");
    assert!(
        err.contains("unindexed") && err.contains("lm_head.extra"),
        "{err}"
    );
}

#[test]
fn indexed_nontext_only_and_mixed_shards_skip_nontext_metadata() {
    let f = Fixture::new();
    raw_shard(
        &f,
        "mixed.safetensors",
        r#"{"model.visual.bias":{"dtype":"I8","shape":[1],"data_offsets":[0,1]},"lm_head.weight":{"dtype":"U8","shape":[2],"data_offsets":[1,3]}}"#,
        &[7, 8, 9],
    );
    // Unknown metadata representations in excluded branches need not be understood.
    raw_shard(
        &f,
        "mtp.safetensors",
        r#"{"mtp.fc.weight":{"other_metadata":true}}"#,
        &[],
    );
    f.write_index(json!({HEAD:"mixed.safetensors","model.visual.bias":"mixed.safetensors","mtp.fc.weight":"mtp.safetensors"}));
    let archive = Qwen35Archive::open_dir(&f.0).unwrap();
    let (_, head) = archive.as_sharded().get(HEAD).unwrap();
    assert_eq!(head.data, &[8, 9]);
    assert!(!archive.as_sharded().contains("model.visual.bias"));
    assert!(!archive.as_sharded().contains("mtp.fc.weight"));
    // A text-only local checkout need not contain the separate MTP shard.
    fs::remove_file(f.0.join("mtp.safetensors")).unwrap();
    assert!(Qwen35Archive::open_dir(&f.0).is_ok());
}

#[test]
fn strict_scan_bounds_advertised_header_size() {
    let f = Fixture::new();
    f.write_index(json!({}));
    let len = 100_000_001u64;
    let mut file = fs::File::create(f.0.join("side.safetensors")).unwrap();
    file.write_all(&len.to_le_bytes()).unwrap();
    file.set_len(8 + len).unwrap();
    let err = Qwen35Archive::open_dir(&f.0)
        .err()
        .expect("oversized header accepted");
    assert!(
        err.contains("header") && err.contains("limit") && err.contains("side.safetensors"),
        "{err}"
    );
}

#[test]
fn misassigned_text_shard_is_rejected() {
    let f = shard_fixture(
        &[EMBED],
        &[HEAD],
        json!({EMBED:"head.safetensors",HEAD:"model.safetensors"}),
    );
    let err = Qwen35Archive::open_dir(&f.0)
        .err()
        .expect("ignored swapped index assignments");
    assert!(
        (err.contains(EMBED) || err.contains(HEAD))
            && err.contains("model.safetensors")
            && err.contains("head.safetensors"),
        "{err}"
    );
}

#[test]
fn duplicate_text_owner_is_rejected() {
    let f = shard_fixture(
        &[EMBED, HEAD],
        &[HEAD],
        json!({EMBED:"model.safetensors",HEAD:"head.safetensors"}),
    );
    let err = Qwen35Archive::open_dir(&f.0)
        .err()
        .expect("chose one of two owners");
    assert!(
        err.contains("duplicate")
            && err.contains(HEAD)
            && err.contains("model.safetensors")
            && err.contains("head.safetensors"),
        "{err}"
    );
    // The existing loader used by other backends keeps its last-shard behavior.
    let legacy = crate::ShardedSafetensors::open_dir(&f.0).unwrap();
    let (owner, _) = legacy.get(HEAD).unwrap();
    assert_eq!(
        legacy.archive(owner).file_path(),
        f.0.join("model.safetensors")
    );
}

#[test]
fn nontext_names_do_not_require_unique_index_ownership() {
    let f = shard_fixture(
        &[EMBED, "model.visual.norm.weight", "mtp.fc.weight"],
        &[HEAD, "model.visual.norm.weight", "mtp.fc.weight"],
        json!({EMBED:"model.safetensors",HEAD:"head.safetensors"}),
    );
    let st = Qwen35Archive::open_dir(&f.0).unwrap();
    assert_eq!(st.text_names().count(), 2);
}

#[test]
fn unindexed_text_tensor_is_rejected() {
    for owners in [
        json!({EMBED:"model.safetensors","mtp.fc.weight":"head.safetensors"}),
        json!({EMBED:"model.safetensors"}),
    ] {
        let f = shard_fixture(&[EMBED], &[HEAD, "mtp.fc.weight"], owners);
        let err = Qwen35Archive::open_dir(&f.0)
            .err()
            .expect("unindexed text weight accepted");
        assert!(
            err.contains(HEAD) && err.contains("head.safetensors"),
            "{err}"
        );
    }
}

#[test]
fn strict_index_requires_declared_tensors_and_a_single_assignment() {
    let f = shard_fixture(
        &[EMBED],
        &[],
        json!({EMBED:"model.safetensors",HEAD:"head.safetensors"}),
    );
    let err = Qwen35Archive::open_dir(&f.0)
        .err()
        .expect("missing indexed text weight accepted");
    assert!(err.contains(HEAD), "{err}");
    let idx = f.0.join("model.safetensors.index.json");
    fs::write(
        &idx,
        format!(
            r#"{{"weight_map":{{"{EMBED}":"head.safetensors","{EMBED}":"model.safetensors"}}}}"#
        ),
    )
    .unwrap();
    let err = Qwen35Archive::open_dir(&f.0)
        .err()
        .expect("repeated index key accepted");
    assert!(err.contains("duplicate") && err.contains(EMBED), "{err}");
    fs::remove_file(idx).unwrap();
    let err = Qwen35Archive::open_dir(&f.0)
        .err()
        .expect("missing index accepted");
    assert!(err.contains("model.safetensors.index.json"), "{err}");
}

#[test]
fn context_budget_and_guard_boundary() {
    let f = Fixture::new();
    let cfg = f.config(|_| {}).unwrap();
    let st = f.archive(|_| {});
    let b = Qwen35Binding::bind(&cfg, &st).unwrap();
    let m = b.estimate(131072, 64).unwrap();
    let next = b.estimate(131073, 64).unwrap();
    assert_eq!(next.kv_bytes - m.kv_bytes, 32768);
    assert_eq!(m.recurrent_bytes, 144 << 20);
    assert_eq!(m.conv_history_bytes, 48 * 10240 * 3 * 2);
    assert_eq!(m.scratch_bytes, b.estimate(64, 64).unwrap().scratch_bytes);
    assert_eq!(m.logits_bytes, 248320 * 4);
    assert_eq!(m.host_logits_bytes, 993_280);
    assert_eq!(m.total_bytes, 26_113_477_632);
    // The widest tiled FP8 projection uses a single 512-row slab.
    assert_eq!(
        m.upload_peak_bytes,
        m.weight_arena_bytes + (512 * INTERMEDIATE) as u64
    );
    assert_eq!(m.alignment_bytes, 108_160);
    assert_eq!(
        m.total_bytes,
        m.weights_bytes
            + m.kv_bytes
            + m.recurrent_bytes
            + m.conv_history_bytes
            + m.scratch_bytes
            + m.logits_bytes
            + m.host_logits_bytes
            + m.alignment_bytes
    );
    let err = b.estimate(usize::MAX, 1).unwrap_err();
    assert!(err.contains("context") && err.contains("overflow"), "{err}");
    for (context, chunk, field) in [
        (0, 1, "context"),
        (262145, 1, "context"),
        (1, 0, "chunk"),
        (1, usize::MAX, "chunk"),
    ] {
        assert!(b.estimate(context, chunk).unwrap_err().contains(field));
    }
    let guard = MemoryGuard::new(MemoryGuardConfig {
        max_mem_bytes: Some(64 * GIB),
        os_reserve_bytes: Some(GIB),
    });
    let mut info = HostMemInfo {
        mem_total_bytes: 128 * GIB,
        mem_available_bytes: m.total_bytes + GIB,
        swap_total_bytes: 0,
        swap_free_bytes: 0,
    };
    m.check_budget(
        &guard
            .compute_budget_from_info(&info, m.weights_bytes)
            .unwrap(),
    )
    .unwrap();
    info.mem_available_bytes -= 1;
    let err = m
        .check_budget(
            &guard
                .compute_budget_from_info(&info, m.weights_bytes)
                .unwrap(),
        )
        .unwrap_err();
    assert!(
        err.contains(&m.total_bytes.to_string()) && err.contains(&(m.total_bytes - 1).to_string()),
        "{err}"
    );
    // A peak above steady state must participate in the same one-byte guard boundary.
    let mut upload_limited = m.clone();
    upload_limited.upload_peak_bytes = m.total_bytes + 1;
    info.mem_available_bytes = m.total_bytes + GIB;
    let budget = guard
        .compute_budget_from_info(&info, m.weights_bytes)
        .unwrap();
    assert!(upload_limited.check_budget(&budget).is_err());
    upload_limited.upload_peak_bytes -= 1;
    upload_limited.check_budget(&budget).unwrap();
    // Include both the verifier's extra KV rows and the host lookup history
    // before allocating adapter weights or distributing spare prefix slots.
    let (stride, solo) = b.estimate_solo(131072, 64).unwrap();
    assert_eq!(stride, 131072 + 31);
    let mut budget = budget;
    // The optional target layout must fit at both upload and steady state.
    let cache_bytes = 7_899_941_376 + 592_263_168;
    budget.hard_ceiling_bytes = m.total_bytes + cache_bytes;
    assert_eq!(b.decode_cache_bytes(&m, &budget), cache_bytes);
    upload_limited.upload_peak_bytes += 1;
    assert_eq!(b.decode_cache_bytes(&upload_limited, &budget), 0);
    budget.hard_ceiling_bytes -= 1;
    assert_eq!(b.decode_cache_bytes(&m, &budget), 0);
    m.check_budget(&budget).unwrap();
    budget.hard_ceiling_bytes = m.total_bytes + 526_417_920;
    assert_eq!(b.decode_cache_bytes(&m, &budget), 0);
    assert_eq!(m.decode_scale_bytes(&budget), Some(526_417_920));
    budget.hard_ceiling_bytes -= 1;
    assert_eq!(m.decode_scale_bytes(&budget), None);
    m.check_budget(&budget).unwrap();
    budget.hard_ceiling_bytes = m.total_bytes + 31 * 32768 + 131072 * 4;
    solo.check_budget(&budget).unwrap();
    budget.hard_ceiling_bytes -= 1;
    assert!(solo.check_budget(&budget).is_err());
    info.mem_available_bytes = 112 * GIB;
    for (cap, ceiling) in [(Some(64 * GIB), 56 * GIB), (None, 100 * GIB)] {
        let guard = MemoryGuard::new(MemoryGuardConfig {
            max_mem_bytes: cap,
            os_reserve_bytes: None,
        });
        let budget = guard
            .compute_budget_from_info(&info, m.weight_arena_bytes)
            .unwrap();
        assert_eq!(budget.hard_ceiling_bytes, ceiling);
        m.check_budget(&budget).unwrap();
    }
}

#[test]
#[ignore = "requires BARE_QWEN35_MODEL pointing to the pinned snapshot"]
fn pinned_text_binding() {
    let dir = PathBuf::from(std::env::var_os("BARE_QWEN35_MODEL").expect("set BARE_QWEN35_MODEL"));
    let cfg = Qwen35Config::from_file(dir.join("config.json")).unwrap();
    let st = Qwen35Archive::open_dir(&dir).unwrap();
    assert!(!st
        .as_sharded()
        .contains("model.visual.blocks.0.attn.proj.weight"));
    assert!(!st.as_sharded().contains("mtp.fc.weight"));
    let b = Qwen35Binding::bind(&cfg, &st).unwrap();
    assert_eq!(b.weights().layers.len(), 64);
    assert_eq!(
        b.weights()
            .layers
            .iter()
            .filter(|l| matches!(l.attention, Attention::Linear(_)))
            .count(),
        48
    );
    let Mlp::Nvfp4(low) = &b.weights().layers[55].mlp else {
        panic!("55 must be packed")
    };
    let Mlp::Fp8(high) = &b.weights().layers[56].mlp else {
        panic!("56 must be FP8")
    };
    let Attention::Full(full) = &b.weights().layers[55].attention else {
        panic!("55 must use KV")
    };
    for (slot, suffix) in [
        (low.gate.packed, "55.mlp.gate_proj.weight_packed"),
        (
            low.up.input_global_scale,
            "55.mlp.up_proj.input_global_scale",
        ),
        (
            low.up.weight_global_scale,
            "55.mlp.up_proj.weight_global_scale",
        ),
        (high.up.channel_scale, "56.mlp.up_proj.weight_scale"),
        (full.k_scale, "55.self_attn.k_scale"),
        (full.v_scale, "55.self_attn.v_scale"),
    ] {
        assert_eq!(
            b.tensor(slot).view.meta.name,
            format!("model.language_model.layers.{suffix}")
        );
    }
    assert_eq!(b.tensors().len(), 1620);
    assert_eq!(
        b.estimate(131072, 64).unwrap().weights_bytes,
        21_646_480_768
    );
    let m = b.estimate(131072, 64).unwrap();
    assert_eq!(m.total_bytes, 26_113_477_632);
    let mut end = 0;
    for t in b.tensors() {
        assert!(
            t.view.meta.name.starts_with("model.language_model.")
                || t.view.meta.name.starts_with("lm_head.")
        );
        assert_eq!(t.offset % 256, 0);
        assert!(t.offset >= end);
        end = t.offset + t.view.byte_len() as u64;
    }
    assert!(end <= m.weight_arena_bytes);
    // The device engine keeps the typed offsets after releasing the CPU maps.
    let head_offset = b.tensor(b.weights().lm_head.weight).offset;
    let weights = b.into_weights();
    drop(st);
    assert_eq!(weights.lm_head.weight.offset(), head_offset);
}
