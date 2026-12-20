//! Muse Glimmer CLI dispatch: DFlash-2 auto-discovery, standard flags and
//! recipient streaming routing. All tests here are offline and GPU-free; they
//! use a minimal fake target directory that fails at tokenizer load, so only
//! flag parsing and assistant resolution are under test.

use std::{fs, path::Path, process::Command};

fn bare() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_bare"));
    cmd.env_remove("BARE_MUSE_GLIMMER_ASSISTANT")
        .env_remove("MUSE_GLIMMER_ASSISTANT")
        .env_remove("HF_HUB_OFFLINE");
    cmd
}

fn fake_target(root: &Path) -> std::path::PathBuf {
    let target = root.join("Muse-Glimmer-1.5-30B-NVFP4");
    fs::create_dir_all(&target).unwrap();
    fs::write(
        target.join("config.json"),
        r#"{"model_type":"muse_glimmer"}"#,
    )
    .unwrap();
    target
}

fn fake_assistant(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{"architectures":["DFlash2DraftModel"],"dflash_config":{"block_size":16}}"#,
    )
    .unwrap();
    fs::write(dir.join("model.safetensors"), "stub").unwrap();
}

#[test]
fn dflash2_autodiscovers_sibling_assistant() {
    let root = std::env::temp_dir().join(format!("muse-dispatch-{}", std::process::id()));
    let target = fake_target(&root);
    let assistant = root.join("Muse-Glimmer-1.5-30B-NVFP4-assistant");
    fake_assistant(&assistant);

    let out = bare()
        .args(["run", target.to_str().unwrap(), "--drafter", "dflash2"])
        .args(["--prompt", "hi", "--max-tokens", "4"])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "the fake checkpoint has no tokenizer");
    assert!(
        !err.contains("requires --drafter"),
        "bare --drafter dflash2 must not demand an explicit path: {err}"
    );
    assert!(
        err.contains("Muse Glimmer DFlash-2 assistant:")
            && err.contains(assistant.to_str().unwrap()),
        "sibling assistant was not auto-discovered: {err}"
    );

    for cmd in ["bench", "serve", "inspect", "chat"] {
        let out = bare()
            .args([cmd, target.to_str().unwrap(), "--drafter", "dflash2"])
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            !err.contains("requires --drafter")
                && !err.contains("requires native NVFP4 without adapters or drafters"),
            "{cmd} rejected --drafter dflash2: {err}"
        );
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn dflash2_env_override_wins_over_sibling() {
    let root = std::env::temp_dir().join(format!("muse-env-{}", std::process::id()));
    let target = fake_target(&root);
    fake_assistant(&root.join("Muse-Glimmer-1.5-30B-NVFP4-assistant"));
    let chosen = root.join("chosen-assistant");
    fake_assistant(&chosen);

    let out = bare()
        .args(["run", target.to_str().unwrap(), "--drafter", "dflash2"])
        .env("BARE_MUSE_GLIMMER_ASSISTANT", &chosen)
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains(chosen.to_str().unwrap()),
        "env assistant should win: {err}"
    );
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn standard_flags_are_accepted_and_validated_for_muse() {
    let root = std::env::temp_dir().join(format!("muse-flags-{}", std::process::id()));
    let target = fake_target(&root);

    for (flags, expected) in [
        (&["--mode", "bogus"][..], "--mode must be exact or fast"),
        (
            &["--prefix-slots", "0"][..],
            "Muse Glimmer needs at least one resident prefix",
        ),
        (
            &["--drafter", "dspark"][..],
            "Muse Glimmer requires --drafter dflash2",
        ),
        (
            &["--draft-steps", "2"][..],
            "Muse Glimmer --draft-steps requires --drafter dflash2",
        ),
    ] {
        let out = bare()
            .args(["run", target.to_str().unwrap()])
            .args(flags)
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && err.contains(expected), "{err}");
    }

    // Every newly routed flag parses and reaches model load without being
    // rejected as unsupported. The fake target stops at the tokenizer.
    let accepted = [
        "--mode",
        "fast",
        "--prefix-slots",
        "2",
        "--ssd-cache-dir",
        "/tmp/muse-ssd-cache",
        "--ssd-cache-gb",
        "0.5",
        "--shortlist-len",
        "1024",
        "--no-shortlist",
        "--prefill-chunk",
        "8",
        "--nvfp4-kv",
        "--show-thinking",
    ];
    for cmd in ["run", "bench", "chat"] {
        let flags: Vec<&str> = if cmd == "chat" {
            accepted.iter().copied().filter(|f| *f != "--prefill-chunk" && *f != "8").collect()
        } else {
            accepted.to_vec()
        };
        let out = bare()
            .args([cmd, target.to_str().unwrap()])
            .args(flags)
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            !err.contains("unexpected argument")
                && !err.contains("does not support")
                && !err.contains("--prefix-slots must")
                && !err.contains("--mode must"),
            "{cmd}: {err}"
        );
    }
    fs::remove_dir_all(root).unwrap();
}
