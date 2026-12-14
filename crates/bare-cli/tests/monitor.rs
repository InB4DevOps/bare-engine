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

#[test]
fn plain_serve_preview_does_not_offer_keyboard_controls() {
    let output = Command::new(env!("CARGO_BIN_EXE_bare"))
        .args(["serve", "--no-color"])
        .env("BARE_SERVE_UI_PREVIEW", "1")
        .output()
        .unwrap();
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("preview ready"));
    assert!(!text.contains('\x1b') && !text.contains("monitor"));
}

#[cfg(target_os = "linux")]
#[test]
fn serve_switches_views_and_restores_input_on_interrupt() {
    use rustix::event::{poll, PollFd, PollFlags};
    use rustix::pty::{ioctl_tiocgptpeer, openpt, unlockpt, OpenptFlags};
    use rustix::termios::{tcgetattr, tcsetwinsize, Winsize};
    use std::fs::File;
    use std::io::{Read, Write};
    use std::os::unix::process::ExitStatusExt;
    use std::time::{Duration, Instant};

    let flags = OpenptFlags::RDWR | OpenptFlags::NOCTTY | OpenptFlags::CLOEXEC;
    let mut master = File::from(openpt(flags).unwrap());
    unlockpt(&master).unwrap();
    let slave = ioctl_tiocgptpeer(&master, flags).unwrap();
    let original = tcgetattr(&slave).unwrap().local_modes;
    let resize = |ws_col| {
        tcsetwinsize(&slave, Winsize { ws_row: 32, ws_col, ws_xpixel: 0, ws_ypixel: 0 }).unwrap();
    };
    resize(120);
    let config = std::env::temp_dir().join(format!("bare-toggle-{}", std::process::id()));
    std::fs::create_dir(&config).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_bare"))
        .arg("serve")
        .env("BARE_SERVE_UI_PREVIEW", "1")
        .env("XDG_CONFIG_HOME", &config)
        .env("BARE_THEME", "dark")
        .env("TERM", "xterm-256color")
        .env_remove("NO_COLOR")
        .stdin(slave.try_clone().unwrap())
        .stdout(slave.try_clone().unwrap())
        .spawn()
        .unwrap();

    // Only search bytes printed after each key, never the previous view.
    let mut expect = |keys: &[u8], needle: &str, seconds| {
        master.write_all(keys).unwrap();
        let deadline = Instant::now() + Duration::from_secs(seconds);
        let mut output = Vec::new();
        while Instant::now() < deadline {
            if poll(&mut [PollFd::new(&master, PollFlags::IN)], 100).unwrap() == 0 {
                continue;
            }
            let mut buf = [0; 8192];
            let n = master.read(&mut buf).unwrap();
            output.extend_from_slice(&buf[..n]);
            if String::from_utf8_lossy(&output).contains(needle) {
                return;
            }
        }
        let _ = child.kill();
        let _ = child.wait();
        panic!("missing {needle} after {keys:?}: {}", String::from_utf8_lossy(&output));
    };
    expect(b"", "listening", 10);
    // A split arrow sequence must not stall telemetry or signal handling.
    expect(b"\x1b[", "listening", 3);
    expect(b"A", "listening", 3);
    expect(b"m", "RECENT REQUESTS", 2);
    expect(b"t", "light theme", 2);
    expect(b"m", "listening", 2);
    resize(60);
    for key in [b"q", b"\x1b"] {
        expect(b"m", "RECENT REQUESTS", 2);
        expect(key, "listening", 2);
    }
    expect(b"m", "RECENT REQUESTS", 2);
    // Pasted text must not delay Ctrl+C by one frame per character.
    let mut paste = vec![b'x'; 200];
    paste.push(3);
    expect(&paste, "\x1b[?25h", 2);
    assert_eq!(child.wait().unwrap().signal(), Some(signal_hook::consts::SIGINT));
    assert_eq!(tcgetattr(&slave).unwrap().local_modes, original);
    std::fs::remove_dir_all(config).unwrap();
}
