use std::{fs, process::Command};

#[test]
#[ignore = "requires GB10 and pinned BARE_QWEN35_MODEL"]
fn local_bench_identifies_native_mtp_in_shared_report() {
    let target = std::env::var("BARE_QWEN35_MODEL").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_bare"))
        .args(["bench", &target, "--mtp", "1", "--max-seq-len", "256"])
        .args(["--prompt", "Count to 100: 1, 2, 3,", "--tokens", "16", "--json"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("MTP drafts accepted:"));
    assert!(!text.contains("DFlash2") && !text.contains("spec off"), "{text}");
    assert!(text.contains(r#""drafter":"mtp""#));
}

#[test]
#[ignore = "requires GB10 and pinned BARE_QWEN35_MODEL and BARE_QWEN35_SOLOSPEC"]
fn solospec_local_bench_counts_only_measured_trees() {
    let target = std::env::var("BARE_QWEN35_MODEL").unwrap();
    let pair = std::env::var("BARE_QWEN35_SOLOSPEC").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_bare"))
        .args(["bench", &target, "--drafter", &format!("solospec:{pair}")])
        .args(["--max-seq-len", "256", "--prompt", "Count to 100: 1, 2, 3,"])
        .args(["--tokens", "16", "--warmup", "1", "--iters", "2", "--json"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    let line = text.lines().find_map(|s| s.strip_prefix("BARE_BENCH_JSON "))
        .unwrap_or_else(|| panic!("{text}"));
    let report: serde_json::Value = serde_json::from_str(line).unwrap();
    let samples = report["samples"].as_array().unwrap();
    assert_eq!(samples.len(), 2);
    let first = &samples[0]["solospec"];
    assert_eq!(*first, samples[1]["solospec"]);
    assert!(first["trees"].as_u64().unwrap() > 0);
    for key in ["trees", "proposed", "accepted"] {
        assert_eq!(report["solospec"][key], first[key].as_u64().unwrap() * 2);
    }
    let totals = &report["solospec"];
    assert!(text.contains(&format!("SoloSpec · {}/{} nodes · {} trees",
        totals["accepted"], totals["proposed"], totals["trees"])));
}

#[test]
fn rejects_silent_drafter_substitution_before_model_lookup() {
    for (cmd, flags, expected) in [
        ("chat", &["solospec", "--drafter", "dspark"][..], "conflicting --drafter"),
        (
            "run",
            &["solospec", "--drafter", "dflash2"],
            "conflicting --drafter",
        ),
        (
            "bench",
            &["dflash2", "--drafter", "solospec"],
            "conflicting --drafter",
        ),
        (
            "serve",
            &["dspark", "--drafter", "solospec"],
            "conflicting --drafter",
        ),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_bare"))
            .args([cmd, "/no/such/model", "--drafter"])
            .args(flags)
            .output()
            .unwrap();
        let error = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && error.contains(expected),
            "{cmd}: {error}"
        );
    }
}

#[test]
fn numeric_mtp_depth_parses_before_model_lookup() {
    for cmd in ["run", "bench", "inspect", "serve", "chat"] {
        for flag in ["-mtp", "--mtp"] {
            let call = |depth: &str| {
                let out = Command::new(env!("CARGO_BIN_EXE_bare"))
                    .args([cmd, "/no/such/model", flag, depth])
                    .output()
                    .unwrap();
                String::from_utf8(out.stderr).unwrap()
            };
            assert!(call("3").contains("model directory not found"));
            assert!(call("4").contains("1..=3"));
        }
    }
}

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
        for cmd in ["run", "bench", "serve", "chat"] {
            let solo = Command::new(env!("CARGO_BIN_EXE_bare"))
                .args([cmd, spec, "--drafter", "solospec"])
                .env("HOME", &home)
                .env_remove("HF_HUB_CACHE")
                .env_remove("HF_HOME")
                .env("PATH", "")
                .output()
                .unwrap();
            let error = String::from_utf8_lossy(&solo.stderr);
            assert!(
                !solo.status.success()
                    && error.contains("Qwen3.8-27B-SoloSpec")
                    && error.contains("adapter_model.safetensors"),
                "{error}"
            );
            for (flags, expected) in [
                (
                    &["solospec:/no/such/pair"][..],
                    "SoloSpec checkpoint /no/such/pair",
                ),
                (&["solospec:"][..], "expected a SoloSpec checkpoint path"),
                (&["solospec", "--mtp"][..], "cannot be combined"),
            ] {
                let out = Command::new(env!("CARGO_BIN_EXE_bare"))
                    .args([cmd, spec, "--drafter"])
                    .args(flags)
                    .env("HOME", &home)
                    .env_remove("HF_HUB_CACHE")
                    .env_remove("HF_HOME")
                    .env("PATH", "")
                    .output()
                    .unwrap();
                let error = String::from_utf8_lossy(&out.stderr);
                assert!(
                    !out.status.success() && error.contains(expected),
                    "{cmd}: {error}"
                );
            }
            let output = Command::new(env!("CARGO_BIN_EXE_bare"))
                .args([cmd, spec, "--drafter", "dflash2"])
                .env("HOME", &home)
                .env_remove("HF_HUB_CACHE")
                .env_remove("HF_HOME")
                .env("PATH", "")
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!output.status.success());
            assert!(
                stderr.contains("Qwen3.8-27B-DFlash2") && stderr.contains("model.safetensors"),
                "{stderr}"
            );
        }
    }
    for (flags, expected) in [
        (&["--draft-steps", "2"][..], "does not support --draft-steps"),
        (&["--system", "--draft-steps"][..], "SoloSpec checkpoint /absent"),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_bare"))
            .args(["chat", snapshot.to_str().unwrap(), "--drafter", "solospec:/absent"])
            .args(flags)
            .output()
            .unwrap();
        let error = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && error.contains(expected), "{error}");
    }
    for cmd in ["run", "bench", "chat"] {
        let mut call = Command::new(env!("CARGO_BIN_EXE_bare"));
        call.args([cmd, snapshot.to_str().unwrap(), "--reasoning-effort", "minimal"]);
        if cmd == "bench" {
            call.arg("--chat");
        }
        let out = call.output().unwrap();
        let error = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && error.contains("qwen3_5 supports reasoning_effort"), "{cmd}: {error}");
    }
    for slots in ["0", "1", "2", "auto"] {
        let output = Command::new(env!("CARGO_BIN_EXE_bare"))
            .args(["serve", snapshot.to_str().unwrap(), "--prefix-slots", slots])
            .output()
            .unwrap();
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success() && !error.contains("--prefix-slots"),
            "{error}"
        );
    }
    let output = Command::new(env!("CARGO_BIN_EXE_bare"))
        .args([
            "run",
            snapshot.to_str().unwrap(),
            "--mtp",
            "--draft-steps",
            "2",
        ])
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&output.stderr).contains("--draft-steps"));
    // Both snapshots satisfy file discovery. Switch refs/main twice so a
    // directory-order fallback cannot accidentally satisfy both checks.
    let snapshots = snapshot.parent().unwrap();
    let other = snapshots.join("other");
    fs::create_dir(&other).unwrap();
    for entry in fs::read_dir(&snapshot).unwrap() {
        let entry = entry.unwrap();
        fs::copy(entry.path(), other.join(entry.file_name())).unwrap();
    }
    let refs = snapshots.parent().unwrap().join("refs");
    fs::create_dir(&refs).unwrap();
    for revision in ["other", "pinned"] {
        fs::write(refs.join("main"), format!("{revision}\n")).unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_bare"))
            .args(["run", "test/renamed", "--raw"])
            .env("HOME", &home)
            .env_remove("HF_HUB_CACHE")
            .env_remove("HF_HOME")
            .env("PATH", "")
            .output()
            .unwrap();
        // The empty fixture tokenizer reports the selected file before CUDA.
        let selected = snapshots.join(revision).join("tokenizer.json");
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success() && error.contains(selected.to_str().unwrap()),
            "{error}"
        );
    }
    fs::write(other.join("model_mtp.safetensors"), "").unwrap();
    fs::write(refs.join("main"), "pinned\n").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_bare"))
        .args(["inspect", "test/renamed", "--mtp"])
        .env("HOME", &home)
        .env_remove("HF_HUB_CACHE")
        .env_remove("HF_HOME")
        .env("PATH", "")
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&output.stderr)
        .contains(snapshot.join("model_mtp.safetensors").to_str().unwrap()));
    fs::write(snapshot.join("config.json"), r#"{"model_type":"qwen3_moe"}"#).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_bare"))
        .args(["chat", snapshot.to_str().unwrap(), "--drafter", "solospec"])
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&out.stderr).contains("SoloSpec requires qwen3_5"));
    fs::remove_dir_all(home).unwrap();
}
