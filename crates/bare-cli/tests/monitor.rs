use std::process::Command;

#[test]
fn monitor_help_works_without_a_tty_or_server() {
    let output = Command::new(env!("CARGO_BIN_EXE_bare"))
        .args(["monitor", "--help"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{:?}", output);
    let help = String::from_utf8(output.stdout).unwrap();
    assert!(
        help.contains("bare monitor") && help.contains("BARE_API_KEY"),
        "{help}"
    );
}
