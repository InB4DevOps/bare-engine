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
mod tty {
    use rustix::event::{poll, PollFd, PollFlags};
    use rustix::process::{ioctl_tiocsctty, kill_process, setsid, Pid, Signal};
    use rustix::pty::{ioctl_tiocgptpeer, openpt, unlockpt, OpenptFlags};
    use rustix::termios::{tcgetattr, tcsetwinsize, LocalModes, Winsize};
    use std::fs::File;
    use std::io::{Read, Write};
    use std::os::unix::process::{CommandExt, ExitStatusExt};
    use std::path::PathBuf;
    use std::process::{Child, Command};
    use std::thread;
    use std::time::{Duration, Instant};

    fn terminal() -> (File, File) {
        let flags = OpenptFlags::RDWR | OpenptFlags::NOCTTY | OpenptFlags::CLOEXEC;
        let master = File::from(openpt(flags).unwrap());
        unlockpt(&master).unwrap();
        let slave = File::from(ioctl_tiocgptpeer(&master, flags).unwrap());
        (master, slave)
    }

    struct Preview {
        master: File,
        slave: File,
        original: LocalModes,
        child: Child,
        config: PathBuf,
    }

    impl Preview {
        fn start(input: Option<&File>) -> Self {
            let (master, slave) = terminal();
            let original = tcgetattr(&slave).unwrap().local_modes;
            let config = std::env::temp_dir().join(format!(
                "bare-toggle-{}-{:?}", std::process::id(), thread::current().id()
            ));
            std::fs::create_dir(&config).unwrap();
            let mut command = Command::new(env!("CARGO_BIN_EXE_bare"));
            command.arg("serve")
                .env("BARE_SERVE_UI_PREVIEW", "1")
                .env("XDG_CONFIG_HOME", &config)
                .env("BARE_THEME", "dark")
                .env("TERM", "xterm-256color")
                .env("COLORTERM", "truecolor")
                .env_remove("NO_COLOR")
                .stdin(input.unwrap_or(&slave).try_clone().unwrap())
                .stdout(slave.try_clone().unwrap());
            // SAFETY: only setsid and ioctl run between fork and exec. Make
            // the display PTY the child's controlling terminal, as in a shell.
            unsafe {
                command.pre_exec(|| {
                    setsid()?;
                    ioctl_tiocsctty(rustix::stdio::stdout())?;
                    Ok(())
                });
            }
            let child = command.spawn().unwrap();
            let mut preview = Self { master, slave, original, child, config };
            preview.resize(120);
            preview.expect(b"", "listening", 10);
            preview
        }

        fn resize(&self, ws_col: u16) {
            let size = Winsize { ws_row: 32, ws_col, ws_xpixel: 0, ws_ypixel: 0 };
            tcsetwinsize(&self.slave, size).unwrap();
        }

        fn expect(&mut self, keys: &[u8], needle: &str, seconds: u64) -> String {
            self.master.write_all(keys).unwrap();
            let deadline = Instant::now() + Duration::from_secs(seconds);
            let mut output = Vec::new();
            while Instant::now() < deadline {
                if poll(&mut [PollFd::new(&self.master, PollFlags::IN)], 100).unwrap() == 0 {
                    continue;
                }
                let mut buf = [0; 8192];
                let n = self.master.read(&mut buf).unwrap();
                output.extend_from_slice(&buf[..n]);
                if String::from_utf8_lossy(&output).contains(needle) {
                    return String::from_utf8_lossy(&output).into_owned();
                }
            }
            panic!("missing {needle} after {keys:?}: {}", String::from_utf8_lossy(&output));
        }

        fn terminate(&mut self) {
            kill_process(Pid::from_child(&self.child), Signal::Term).unwrap();
            self.check_exit(signal_hook::consts::SIGTERM);
        }

        fn check_exit(&mut self, signal: i32) {
            let deadline = Instant::now() + Duration::from_secs(2);
            while self.child.try_wait().unwrap().is_none() {
                assert!(Instant::now() < deadline, "terminal blocked shutdown");
                thread::sleep(Duration::from_millis(10));
            }
            assert_eq!(self.child.wait().unwrap().signal(), Some(signal));
            assert_eq!(tcgetattr(&self.slave).unwrap().local_modes, self.original);
        }
    }

    impl Drop for Preview {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
            let _ = std::fs::remove_dir_all(&self.config);
        }
    }

    #[test]
    fn unread_terminal_does_not_block_shutdown() {
        let mut p = Preview::start(None);
        // Fill the PTY output queue with real frame changes. Leave it full
        // until after SIGTERM, including while the cursor is being restored.
        for _ in 0..6 {
            p.master.write_all(b"m").unwrap();
            thread::sleep(Duration::from_millis(150));
        }
        assert_eq!(poll(&mut [PollFd::new(&p.slave, PollFlags::OUT)], 0).unwrap(), 0);
        p.terminate();
    }

    #[test]
    fn ctrl_c_interrupts_an_unfinished_escape_sequence() {
        let mut p = Preview::start(None);
        p.expect(b"\x1b[1;", "listening", 3);
        p.expect(b"\x03", "\x1b[?25h", 2);
        p.check_exit(signal_hook::consts::SIGINT);
    }

    #[test]
    fn unrelated_input_terminal_stays_canonical() {
        let (_master, input) = terminal();
        let original = tcgetattr(&input).unwrap().local_modes;
        let mut p = Preview::start(Some(&input));
        assert_eq!(tcgetattr(&input).unwrap().local_modes, original);
        p.terminate();
    }

    #[test]
    fn serve_switches_views_and_restores_input_on_interrupt() {
        let mut p = Preview::start(None);
        // A split arrow sequence must not stall telemetry or signal handling.
        p.expect(b"\x1b[", "listening", 3);
        p.expect(b"A", "listening", 3);
        p.expect(b"m", "RECENT REQUESTS", 2);
        for (name, background) in [("light theme", "244;244;241"), ("dark theme", "14;15;17")] {
            let frame = p.expect(b"t", name, 2);
            let (style, _) = frame.split_once("\x1b[2J").expect("blank rows must be repainted");
            assert!(style.contains(&format!("48;2;{background}m")));
        }
        p.expect(b"m", "listening", 2);
        p.resize(60);
        for key in [b"q", b"\x1b"] {
            p.expect(b"m", "RECENT REQUESTS", 2);
            p.expect(key, "listening", 2);
        }
        p.expect(b"m", "RECENT REQUESTS", 2);
        // Pasted text must not delay Ctrl+C by one frame per character.
        let mut paste = vec![b'x'; 200];
        paste.push(3);
        p.expect(&paste, "\x1b[?25h", 2);
        p.check_exit(signal_hook::consts::SIGINT);
    }
}
