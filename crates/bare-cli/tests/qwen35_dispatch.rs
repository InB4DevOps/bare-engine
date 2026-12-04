use std::{fs, process::Command};

// Neither the repository name nor an Inkling quantization file or MTP shard is required.
#[test]
fn qwen35_dispatches_local_directory_and_cached_repo() {
    let home = std::env::temp_dir().join(format!("bare-q35-dispatch-{}", std::process::id()));
    let snapshot = home.join(".cache/huggingface/hub/models--test--renamed/snapshots/pinned");
    fs::create_dir_all(&snapshot).unwrap();
    fs::write(
        snapshot.join("config.json"),
        r#"{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text"}}"#,
    )
    .unwrap();
    fs::write(
        snapshot.join("model.safetensors.index.json"),
        r#"{"weight_map":{"lm_head.weight":"text.safetensors","mtp.weight":"absent.safetensors"}}"#,
    )
    .unwrap();
    for file in ["chat_template.jinja", "tokenizer.json", "text.safetensors"] {
        fs::write(snapshot.join(file), "").unwrap();
    }
    for spec in [snapshot.to_str().unwrap(), "test/renamed"] {
        let output = Command::new(env!("CARGO_BIN_EXE_bare"))
            .args(["run", spec, "--drafter", "dflash2"])
            .env("HOME", &home)
            .env_remove("HF_HUB_CACHE")
            .env_remove("HF_HOME")
            .env("PATH", "")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success());
        assert!(
            stderr.contains("qwen3_5") && stderr.contains("--drafter"),
            "{stderr}"
        );
    }
    fs::remove_dir_all(home).unwrap();
}
