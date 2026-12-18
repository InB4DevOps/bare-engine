use std::process::Command;

#[test]
#[ignore = "requires scripts/gen_qwen4_synth.py --aeon4"]
fn aeon4_inspect_uses_checkpoint_geometry() {
    let dir = std::env::var_os("BARE_AEON4_SYNTH").unwrap_or_else(|| "/tmp/aeon4-synth".into());
    let output = Command::new(env!("CARGO_BIN_EXE_bare"))
        .arg("inspect")
        .arg(dir)
        .env("HF_HUB_OFFLINE", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("4 BF16 shards") && text.contains("48 native FP8 projections"));
    // Two full-attention layers, each with 2x256 BF16 K/V and a 4:1 compressed index.
    assert!(text.contains("4224 bytes/token"), "{text}");
    let draft = text
        .lines()
        .find(|line| line.starts_with("Drafter "))
        .unwrap();
    let bytes: u64 = draft.split_whitespace().nth(2).unwrap().parse().unwrap();
    assert!((122_774_528..512 * 1024 * 1024).contains(&bytes), "{draft}");
}
