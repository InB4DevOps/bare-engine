use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
};

const A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const C: &str = "cccccccccccccccccccccccccccccccccccccccc";
const HEAD: &str = "model_mtp.safetensors";

fn target(dir: &Path, weights: &[u8]) {
    fs::create_dir_all(dir).unwrap();
    for (name, data) in [
        (
            "config.json",
            br#"{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text"}}"#.as_slice(),
        ),
        (
            "model.safetensors.index.json",
            br#"{"weight_map":{"lm_head.weight":"text.safetensors"}}"#,
        ),
        ("tokenizer.json", b"invalid tokenizer"),
        ("chat_template.jinja", b"template"),
        ("text.safetensors", weights),
    ] {
        fs::write(dir.join(name), data).unwrap();
    }
}

struct Cache(PathBuf);

impl Cache {
    fn new(name: &str) -> Self {
        let home = std::env::temp_dir().join(format!("bare-cache-{}-{name}", std::process::id()));
        fs::create_dir_all(&home).unwrap();
        Self(home)
    }

    fn bare(&self) -> PathBuf {
        self.0.join(".cache/bare/models/test--target")
    }
    fn repo(&self) -> PathBuf {
        self.0.join("hub/models--test--target")
    }
    fn snap(&self, revision: &str) -> PathBuf {
        self.repo().join("snapshots").join(revision)
    }

    fn install_curl(&self, script: &str) {
        let curl = self.0.join("curl");
        fs::write(&curl, script).unwrap();
        fs::set_permissions(curl, fs::Permissions::from_mode(0o755)).unwrap();
    }

    fn run(&self, mtp: bool, offline: bool) -> String {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_bare"));
        cmd.args(["run", "test/target", "--raw"])
            .env("HOME", &self.0)
            .env("HF_HUB_CACHE", self.0.join("hub"))
            .env("HF_HUB_OFFLINE", if offline { "1" } else { "0" })
            .env("PATH", &self.0);
        if mtp {
            cmd.arg("--mtp");
        }
        String::from_utf8(cmd.output().unwrap().stderr).unwrap()
    }
}

impl Drop for Cache {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

// An invalid tokenizer reports the resolved directory before CUDA is needed.
fn resolved(stderr: &str) -> &Path {
    let (_, error) = stderr
        .split_once("failed to load ")
        .unwrap_or_else(|| panic!("{stderr}"));
    Path::new(error.split_once("/tokenizer.json:").unwrap().0)
}

fn qwen4_target(dir: &Path) {
    target(dir, b"weights");
    let config = serde_json::json!({
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text", "hidden_size": 2048, "vocab_size": 248320,
            "num_hidden_layers": 1, "layer_types": ["full_attention"],
            "hc_count": 4, "hc_lowrank": 256, "num_experts": 2, "num_experts_per_tok": 1,
            "moe_intermediate_size": 512, "num_attention_heads": 16,
            "num_key_value_heads": 2, "head_dim": 256, "eos_token_id": 248044
        },
        "quantization_config": {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}
            }
        }
    });
    fs::write(dir.join("config.json"), config.to_string()).unwrap();
    fs::write(dir.join("generation_config.json"), r#"{"eos_token_id":[248046,248044]}"#).unwrap();
}

#[test]
fn qwen4_offline_snapshot_accepts_embedded_quantization() {
    let cache = Cache::new("qwen4-embedded");
    let dir = cache.snap(A);
    qwen4_target(&dir);
    let output = cache.run(false, true);
    assert!(output.contains(&dir.display().to_string()), "{output}");
    assert!(!output.contains("HF_HUB_OFFLINE"), "{output}");
    assert_eq!(bare_model::Qwen4Config::from_dir(dir).unwrap().nvfp4_expert_layers, 1);
}

#[test]
fn qwen4_repairs_generation_config_with_compat_tokenizer() {
    let cache = Cache::new("qwen4-compat");
    let dir = cache.bare().join("snapshots").join(A);
    qwen4_target(&dir);
    fs::write(cache.bare().join(".bare-revision"), A).unwrap();
    fs::create_dir(dir.join("tokenizer-compat")).unwrap();
    fs::rename(dir.join("tokenizer.json"), dir.join("tokenizer-compat/tokenizer.json")).unwrap();
    fs::create_dir_all(cache.snap(A)).unwrap();
    fs::rename(dir.join("generation_config.json"), cache.snap(A).join("generation_config.json")).unwrap();
    let output = cache.run(false, true);
    let cfg = bare_model::Qwen4Config::from_dir(&dir).unwrap();
    assert_eq!(cfg.eos_token_ids, [248046, 248044], "{output}");
    assert!(!output.contains("HF_HUB_OFFLINE"), "{output}");
}

#[test]
fn qwen4_repairs_incomplete_embedded_quantization_from_sidecar() {
    let cache = Cache::new("qwen4-sidecar");
    let dir = cache.bare().join("snapshots").join(A);
    qwen4_target(&dir);
    fs::write(cache.bare().join(".bare-revision"), A).unwrap();
    fs::create_dir_all(cache.snap(A)).unwrap();
    let path = dir.join("config.json");
    let mut config: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let sidecar = serde_json::json!({"quantization": config["quantization_config"]});
    fs::write(cache.snap(A).join("hf_quant_config.json"), sidecar.to_string()).unwrap();
    config["quantization_config"]["quantized_layers"] = serde_json::json!({});
    fs::write(path, config.to_string()).unwrap();
    let output = cache.run(false, true);
    let cfg = bare_model::Qwen4Config::from_dir(&dir).unwrap_or_else(|e| panic!("{e}: {output}"));
    assert_eq!(cfg.nvfp4_expert_layers, 1);
    assert!(!output.contains("HF_HUB_OFFLINE"), "{output}");
}

#[test]
fn qwen4_snapshot_includes_native_tokenizer_and_generation_stops() {
    let cache = Cache::new("qwen4");
    let source = cache.0.join(A);
    target(&source, b"weights");
    fs::write(
        source.join("config.json"),
        r#"{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text"}}"#,
    )
    .unwrap();
    for (name, data) in [
        ("tiktoken.model", "IQ== 0\n"),
        ("tokenizer_config.json", "{}"),
        (
            "generation_config.json",
            r#"{"eos_token_id":[248046,248044]}"#,
        ),
        ("hf_quant_config.json", "{}"),
    ] {
        fs::write(source.join(name), data).unwrap();
    }
    cache.install_curl(
        r#"#!/bin/sh
while [ "$#" -gt 0 ]; do
    case "$1" in -o) shift; dst=$1 ;; https://*) url=$1 ;; esac
    shift
done
case "$url" in
    */api/models/test/target*) printf '{"sha":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}' ;;
    */resolve/*) /bin/cp "$HOME/${url#*/resolve/}" "$dst" ;;
    *) exit 2 ;;
esac
"#,
    );
    let output = cache.run(false, false);
    let dir = cache.bare().join("snapshots").join(A);
    for file in [
        "tiktoken.model",
        "tokenizer_config.json",
        "generation_config.json",
    ] {
        assert!(dir.join(file).is_file(), "{file} missing: {output}");
    }
}

#[test]
fn legacy_target_requires_matching_snapshot_for_offline_upgrade() {
    let cache = Cache::new("legacy");
    target(&cache.bare(), b"old");
    target(&cache.snap(B), b"new"); // same filenames, config, index, and shard length
    fs::write(cache.snap(B).join(HEAD), b"wrong head").unwrap();
    fs::create_dir_all(cache.repo().join("refs")).unwrap();
    fs::write(cache.repo().join("refs/main"), B).unwrap();
    assert_eq!(resolved(&cache.run(false, true)), cache.bare());
    assert!(!cache.run(true, true).contains("failed to load "));
    assert!(!cache.bare().join(HEAD).exists());

    // refs/main has identical target bytes but no head. The older complete
    // snapshot still proves which target its own head accompanies.
    target(&cache.snap(C), b"old");
    fs::write(cache.repo().join("refs/main"), C).unwrap();
    target(&cache.snap(A), b"old");
    fs::write(cache.snap(A).join(HEAD), b"right head").unwrap();
    let output = cache.run(true, true);
    assert_eq!(
        fs::read(resolved(&output).join(HEAD)).unwrap(),
        b"right head"
    );
}

#[test]
fn legacy_flat_head_is_never_used_for_mtp() {
    let cache = Cache::new("legacy-stale-head");
    target(&cache.bare(), b"old");
    fs::write(cache.bare().join(HEAD), b"stale flat head").unwrap();
    assert_eq!(resolved(&cache.run(false, true)), cache.bare());
    let missing = cache.run(true, true);
    assert!(missing.contains("no cached snapshot matches"), "{missing}");

    target(&cache.snap(A), b"old");
    fs::write(cache.snap(A).join(HEAD), b"verified head").unwrap();
    let output = cache.run(true, true);
    assert_eq!(
        fs::read(resolved(&output).join(HEAD)).unwrap(),
        b"verified head"
    );
}

#[test]
fn downloaded_target_keeps_revision_across_retries_and_offline_head_upgrade() {
    let cache = Cache::new("pinned");
    target(&cache.0.join(A), b"old");
    fs::write(cache.0.join("main"), A).unwrap();
    // Simulate interrupted legacy downloads which have no known revision.
    fs::create_dir_all(cache.bare()).unwrap();
    fs::write(cache.bare().join("text.safetensors.part"), b"stale").unwrap();
    cache.install_curl(
        r#"#!/bin/sh
while [ "$#" -gt 0 ]; do
    case "$1" in -o) shift; dst=$1 ;; https://*) url=$1 ;; esac
    shift
done
case "$url" in
    */api/models/test/target*) printf '{"sha":"%s"}' "$(/bin/cat "$HOME/main")" ;;
    */resolve/*)
        path=${url#*/resolve/}
        if [ "$path" = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/text.safetensors" ]; then
            if [ ! -e "$HOME/retry" ]; then
                [ ! -s "$dst" ] || exit 33
                printf o > "$dst"
                : > "$HOME/retry"
                exit 18
            fi
            [ "$(/bin/cat "$dst")" = o ] && printf ld >> "$dst"
            exit $?
        fi
        [ ! -s "$dst" ] && /bin/cp "$HOME/$path" "$dst" ;;
    *) exit 2 ;;
esac
"#,
    );
    assert!(!cache.run(false, false).contains("failed to load "));
    fs::write(cache.0.join("main"), B).unwrap();
    let output = cache.run(false, false);
    let dir = resolved(&output);
    assert_eq!(fs::read(dir.join("text.safetensors")).unwrap(), b"old");
    assert!(!dir.join(HEAD).exists());
    target(&cache.snap(B), b"new");
    fs::write(cache.snap(B).join(HEAD), b"wrong head").unwrap();
    assert!(!cache.run(true, true).contains("failed to load "));
    assert!(!dir.join(HEAD).exists());

    // Only the matching head is available locally, not a second full target.
    fs::create_dir_all(cache.snap(A)).unwrap();
    fs::write(cache.snap(A).join(HEAD), b"cached head").unwrap();
    let output = cache.run(true, true);
    assert_eq!(
        fs::read(resolved(&output).join(HEAD)).unwrap(),
        b"cached head"
    );
}

#[test]
fn missing_head_download_is_pinned_to_selected_hf_snapshot() {
    let cache = Cache::new("hub");
    target(&cache.snap(A), b"old");
    cache.install_curl(r#"#!/bin/sh
while [ "$#" -gt 0 ]; do
    case "$1" in -o) shift; dst=$1 ;; https://*) url=$1 ;; esac
    shift
done
[ "$url" = "https://huggingface.co/test/target/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/model_mtp.safetensors" ] || exit 22
printf 'downloaded head' > "$dst"
"#);
    assert!(!cache.run(true, true).contains("failed to load "));
    let output = cache.run(true, false);
    assert_eq!(
        fs::read(resolved(&output).join(HEAD)).unwrap(),
        b"downloaded head"
    );
    assert_eq!(
        fs::read(resolved(&output).join("text.safetensors")).unwrap(),
        b"old"
    );
}

#[test]
fn legacy_remote_upgrade_only_publishes_a_verified_target() {
    let cache = Cache::new("legacy-remote");
    target(&cache.bare(), b"old");
    target(&cache.0.join(A), b"old");
    target(&cache.0.join(B), b"new");
    fs::write(cache.0.join(A).join(HEAD), b"right head").unwrap();
    fs::write(cache.0.join(B).join(HEAD), b"wrong head").unwrap();
    cache.install_curl(
        r#"#!/bin/sh
while [ "$#" -gt 0 ]; do
    case "$1" in -o) shift; dst=$1 ;; https://*) url=$1 ;; esac
    shift
done
case "$url" in
    */api/models/test/target*) printf '{"sha":"%s"}' "$(/bin/cat "$HOME/main")" ;;
    */resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/text.safetensors)
        if [ ! -e "$dst" ]; then
            printf o > "$dst"
            exit 18
        fi
        [ "$(/bin/cat "$dst")" = o ] && printf ld >> "$dst" ;;
    */resolve/*) /bin/cp "$HOME/${url#*/resolve/}" "$dst" ;;
    *) exit 2 ;;
esac
"#,
    );
    fs::write(cache.0.join("main"), B).unwrap();
    let mismatch = cache.run(true, false);
    assert!(mismatch.contains("differs"), "{mismatch}");
    assert_eq!(resolved(&cache.run(false, true)), cache.bare());
    fs::write(cache.0.join("main"), A).unwrap();
    let interrupted = cache.run(true, false);
    assert!(
        interrupted.contains("curl download failed"),
        "{interrupted}"
    );
    assert_eq!(resolved(&cache.run(false, true)), cache.bare());
    fs::write(cache.0.join("main"), B).unwrap();
    let output = cache.run(true, false);
    assert_eq!(
        fs::read(resolved(&output).join(HEAD)).unwrap(),
        b"right head"
    );
    assert_eq!(resolved(&cache.run(true, true)), resolved(&output));
}
