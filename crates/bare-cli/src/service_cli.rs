//! `bare service`: start, stop and watch the systemd user unit that runs
//! `bare serve` in the background, without typing systemctl or journalctl.
use crate::chat_cli::is_loopback_host;
use crate::monitor_cli::{self, MonitorTarget};
use crate::theme::{self, clip, Ink, Row, Tone, ACCENT, ACCENT_BOLD, ERROR, FG, MUTED, RULE, STRONG};
use std::collections::HashSet;
use std::io::{self, IsTerminal, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const DEFAULT_UNIT: &str = "bare-qwen4.service";
const MARGIN: usize = 3;
const UNIT_COL: usize = MARGIN + 17;
const KEY_COL: usize = MARGIN + 11;
const START_TIMEOUT: Duration = Duration::from_secs(300);

pub(crate) const HELP: &str = "\
USAGE
    bare service                 Show all configured bare*.service units and local servers
    bare service status          Same as bare service
    bare service start           Start one unit and wait until it answers
    bare service stop            Stop one unit (in-flight requests are dropped)
    bare service restart         Restart one unit, e.g. after installing a new bare
    bare service logs [-f] [-n N]  Show one unit's server log; -f keeps following it

OPTIONS
    --unit <name>    The systemd user unit to inspect or manage (BARE_SERVICE does the same).
                     Required for start/stop/restart/logs when several bare*.service units exist.
                     When omitted on status, all bare*.service units and any answering local
                     bare servers on ports 8080-8089 are shown.
    --theme <dark|light>, --no-color

The service is a systemd user unit, so it keeps running after you close the
terminal and starts again after a reboot when it is enabled. Run only one
server per port: stop a bare serve you started by hand before bare service start.";

/// What `systemctl --user show` says about the unit.
#[derive(Debug, Default, Clone, PartialEq)]
struct Unit {
    name: String,
    load: String,
    active: String,
    sub: String,
    pid: u32,
    since_us: u64,
    enabled: String,
    file: String,
    argv: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum State {
    Running,
    Starting,
    Stopping,
    Failed,
    Stopped,
}

impl Unit {
    fn parse(name: &str, show: &str) -> Self {
        let mut unit = Unit { name: name.to_owned(), ..Default::default() };
        for line in show.lines() {
            let Some((key, value)) = line.split_once('=') else { continue };
            match key {
                "LoadState" => unit.load = value.to_owned(),
                "ActiveState" => unit.active = value.to_owned(),
                "SubState" => unit.sub = value.to_owned(),
                "MainPID" => unit.pid = value.parse().unwrap_or(0),
                "ActiveEnterTimestampMonotonic" => unit.since_us = value.parse().unwrap_or(0),
                "UnitFileState" => unit.enabled = value.to_owned(),
                "FragmentPath" => unit.file = value.to_owned(),
                "ExecStart" => {
                    if let Some(rest) = value.split("argv[]=").nth(1) {
                        let argv = rest.split(" ;").next().unwrap_or_default();
                        unit.argv = argv.split_whitespace().map(str::to_owned).collect();
                    }
                }
                _ => {}
            }
        }
        unit
    }

    fn state(&self) -> State {
        match (self.active.as_str(), self.sub.as_str()) {
            (_, "auto-restart") | ("failed", _) => State::Failed,
            ("active", _) | ("reloading", _) => State::Running,
            ("activating", _) => State::Starting,
            ("deactivating", _) => State::Stopping,
            _ => State::Stopped,
        }
    }

    /// The value after `flag` in the server's command line (`--flag value` or `--flag=value`).
    fn flag(&self, flag: &str) -> Option<&str> {
        let mut iter = self.argv.iter();
        while let Some(arg) = iter.next() {
            if arg == flag {
                return iter.next().map(String::as_str);
            }
            if let Some(value) = arg.strip_prefix(flag).and_then(|rest| rest.strip_prefix('=')) {
                return Some(value);
            }
        }
        None
    }

    /// Where the server listens; a wildcard host is probed on loopback.
    fn endpoint(&self) -> (String, u16) {
        let host = match self.flag("--host").unwrap_or("127.0.0.1") {
            "0.0.0.0" | "::" | "[::]" => "127.0.0.1",
            host => host,
        };
        let port = self.flag("--port").and_then(|p| p.parse().ok()).unwrap_or(8080);
        (host.trim_matches(['[', ']']).to_owned(), port)
    }

    fn url(&self) -> String {
        let (host, port) = self.endpoint();
        if host.contains(':') {
            format!("http://[{host}]:{port}")
        } else {
            format!("http://{host}:{port}")
        }
    }

    /// `Qwen4-35B-A3B · hermes` from the serve command line.
    fn model(&self) -> String {
        let after_serve = self.argv.iter().skip_while(|a| *a != "serve").skip(1);
        let mut skip = false;
        let mut model = None;
        for arg in after_serve {
            if skip {
                skip = false;
            } else if arg.starts_with("--") {
                if arg.contains('=') {
                    continue;
                }
                skip = !matches!(
                    arg.as_str(),
                    "--fp8-dense"
                        | "--spec"
                        | "--no-shortlist"
                        | "--exact-prefill"
                        | "--nvfp4-kv"
                        | "--show-thinking"
                        | "--lora-merge"
                        | "--codrafter"
                        | "--codrafter-calib"
                        | "--no-codrafter"
                        | "--verify-baseline"
                        | "--no-monitor"
                        | "--verbose"
                        | "--no-color"
                );
            } else {
                model = Some(arg.as_str());
                break;
            }
        }
        let mut label = model
            .map(|m| Path::new(m).file_name().map_or(m.to_owned(), |f| f.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "unknown model".into());
        if let Some(lora) = self.flag("--default-lora") {
            label.push_str(&format!(" · {lora} LoRA"));
        }
        label
    }
}

fn systemctl(args: &[&str]) -> Result<std::process::Output, String> {
    Command::new("systemctl")
        .arg("--user")
        .args(args)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("could not run systemctl: {e}"))
}

fn show(name: &str) -> Result<Unit, String> {
    let out = systemctl(&[
        "show",
        name,
        "-p",
        "LoadState,ActiveState,SubState,MainPID,ActiveEnterTimestampMonotonic,UnitFileState,FragmentPath,ExecStart",
    ])?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_owned());
    }
    Ok(Unit::parse(name, &String::from_utf8_lossy(&out.stdout)))
}

/// `--unit`, else BARE_SERVICE, else bare-qwen4.service, else the only bare*.service.
fn resolve(flag: Option<String>) -> Result<Unit, String> {
    let wanted = flag.or_else(|| std::env::var("BARE_SERVICE").ok().filter(|s| !s.is_empty()));
    if let Some(name) = wanted {
        let name = if name.ends_with(".service") { name } else { format!("{name}.service") };
        let unit = show(&name)?;
        if unit.load != "loaded" {
            return Err(format!("no systemd user unit named {name}"));
        }
        return Ok(unit);
    }
    let unit = show(DEFAULT_UNIT)?;
    if unit.load == "loaded" {
        return Ok(unit);
    }
    let list = systemctl(&["list-unit-files", "--type=service", "--no-legend", "bare*.service"])?;
    let names: Vec<String> = String::from_utf8_lossy(&list.stdout)
        .lines()
        .filter_map(|l| l.split_whitespace().next().map(str::to_owned))
        .collect();
    match names.as_slice() {
        [one] => show(one),
        [] => Err("no bare service is set up (no bare*.service user unit); start one by hand with bare serve".into()),
        many => Err(format!("several bare services exist ({}); pick one with --unit <name>", many.join(", "))),
    }
}

/// Lists all loaded `bare*.service` user units (excluding template units), sorted by `(port, name)`.
fn list_units() -> Result<Vec<Unit>, String> {
    let list = systemctl(&["list-unit-files", "--type=service", "--no-legend", "bare*.service"])?;
    if !list.status.success() {
        return Err(String::from_utf8_lossy(&list.stderr).trim().to_owned());
    }
    let mut names: Vec<String> = String::from_utf8_lossy(&list.stdout)
        .lines()
        .filter_map(|l| l.split_whitespace().next())
        .filter(|name| !name.contains("@."))
        .map(str::to_owned)
        .collect();
    names.sort();
    names.dedup();
    let mut units = Vec::with_capacity(names.len());
    for name in names {
        let unit = show(&name)?;
        if unit.load == "loaded" {
            units.push(unit);
        }
    }
    units.sort_by(|a, b| a.endpoint().1.cmp(&b.endpoint().1).then_with(|| a.name.cmp(&b.name)));
    Ok(units)
}

/// Whether anything answers HTTP on the server's port.
fn answering(host: &str, port: u16) -> bool {
    let Some(addr): Option<SocketAddr> = (host, port).to_socket_addrs().ok().and_then(|mut a| a.next()) else {
        return false;
    };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(400)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(1500)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(400)));
    let request = format!("GET /health HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n");
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }
    // Read the whole (small) reply so the server sees a clean close.
    let mut reply = Vec::new();
    let mut buf = [0u8; 1024];
    while reply.len() < 16 * 1024 {
        match stream.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => reply.extend_from_slice(&buf[..n]),
        }
    }
    reply.starts_with(b"HTTP/")
}

/// Seconds since boot on the clock systemd's monotonic timestamps use.
fn uptime_us() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/uptime").ok()?;
    let secs: f64 = text.split_whitespace().next()?.parse().ok()?;
    Some((secs * 1e6) as u64)
}

fn duration(secs: u64) -> String {
    match secs {
        s if s < 60 => format!("{s}s"),
        s if s < 3600 => format!("{}m {:02}s", s / 60, s % 60),
        s if s < 86400 => format!("{}h {:02}m", s / 3600, s % 3600 / 60),
        s => format!("{}d {}h", s / 86400, s % 86400 / 3600),
    }
}

struct Out {
    ink: Ink,
    color: bool,
    end: usize,
}

impl Out {
    fn new(no_color: bool) -> Self {
        let color = io::stdout().is_terminal() && !no_color && std::env::var_os("NO_COLOR").is_none();
        let width = crossterm::terminal::size().map(|(w, _)| usize::from(w)).unwrap_or(80);
        Self { ink: Ink::new(theme::active(), color), color, end: width.clamp(60, 100) - MARGIN }
    }

    fn print(&self, rows: &[Row]) {
        let mut text: String = rows.iter().map(|r| format!("{}\n", r.line(&self.ink))).collect();
        text.insert_str(text.len().saturating_sub(1), self.ink.reset());
        let mut out = io::stdout().lock();
        let _ = out.write_all(text.as_bytes());
        let _ = out.flush();
    }
}

fn badge(state: State, spin: &str) -> Row {
    let (glyph, word, tone): (&str, &str, Tone) = match state {
        State::Running => ("●", "running", ACCENT),
        State::Starting => (spin, "starting", ACCENT),
        State::Stopping => (spin, "stopping", MUTED),
        State::Failed => ("●", "failed", ERROR),
        State::Stopped => ("○", "stopped", MUTED),
    };
    Row::new().text(format!("{glyph} {word}"), tone)
}

fn header(unit: &Unit, state: State, end: usize) -> Vec<Row> {
    let right = badge(state, "◌");
    let room = end.saturating_sub(UNIT_COL + right.width() + 2);
    vec![
        Row::new(),
        Row::new()
            .at(MARGIN)
            .text("BARE", ACCENT_BOLD)
            .text(" / ", MUTED)
            .text("SERVICE", MUTED)
            .at(UNIT_COL)
            .text(clip(&unit.name, room), STRONG)
            .right(right, end),
        Row::new().at(MARGIN).text("─".repeat(end - MARGIN), RULE),
    ]
}

fn kv(key: &str, value: Row) -> Row {
    Row::new().at(MARGIN).text(key, MUTED).at(KEY_COL).append(value)
}

fn hints(items: &[(&str, &str)], end: usize) -> Vec<Row> {
    let mut rows = Vec::new();
    let mut line = Row::new().at(MARGIN);
    for (cmd, label) in items {
        let mut item = Row::new().text(*cmd, ACCENT);
        if !label.is_empty() {
            item = item.text(format!(" {label}"), MUTED);
        }
        if line.width() > MARGIN && line.width() + 5 + item.width() > end {
            rows.push(line);
            line = Row::new().at(MARGIN);
        }
        if line.width() > MARGIN {
            line = line.gap(5);
        }
        line = line.append(item);
    }
    rows.push(line);
    rows
}

struct UnitStatus<'a> {
    unit: &'a Unit,
    up: Option<u64>,
    answers: bool,
}

fn unit_detail_rows(unit: &Unit, up: Option<u64>, answers: bool, end: usize, multi: bool) -> Vec<Row> {
    let state = unit.state();
    let mut rows = Vec::new();
    let mut detail = Row::new().text(
        match state {
            State::Running => "running",
            State::Starting => "starting",
            State::Stopping => "stopping",
            State::Failed => "failed",
            State::Stopped => "stopped",
        },
        match state {
            State::Failed => ERROR,
            State::Running | State::Starting => FG,
            _ => MUTED,
        },
    );
    if matches!(state, State::Running | State::Starting) {
        if let Some(up) = up {
            detail = detail.text(format!(" · up {}", duration(up)), MUTED);
        }
        if unit.pid > 0 {
            detail = detail.text(format!(" · pid {}", unit.pid), MUTED);
        }
    } else if state == State::Failed {
        let hint = if multi {
            format!(" · it keeps exiting; bare service --unit {} logs shows why", unit.name)
        } else {
            " · it keeps exiting; bare service logs shows why".to_owned()
        };
        detail = detail.text(hint, MUTED);
    }
    rows.push(kv("state", detail));
    let mut endpoint = Row::new().text(unit.url(), FG);
    endpoint = match (state, answers) {
        (_, true) => endpoint.text("   ● answering", ACCENT),
        (State::Running | State::Starting, false) => endpoint.text("   ◌ loading, not answering yet", MUTED),
        _ => endpoint,
    };
    rows.push(kv("endpoint", endpoint));
    rows.push(kv("model", Row::new().text(clip(&unit.model(), end.saturating_sub(KEY_COL)), STRONG)));
    rows.push(kv(
        "boot",
        Row::new().text(
            match unit.enabled.as_str() {
                "enabled" => "enabled · starts again after a reboot",
                "disabled" => "disabled · stays off after a reboot",
                "static" => "not set to start on its own",
                other => other,
            },
            MUTED,
        ),
    ));
    if !unit.file.is_empty() {
        rows.push(kv("unit", Row::new().text(clip(&theme::tilde(Path::new(&unit.file)), end.saturating_sub(KEY_COL)), MUTED)));
    }
    if state != State::Running && answers {
        if !multi {
            rows.push(Row::new());
        }
        rows.push(
            Row::new()
                .at(MARGIN)
                .text(
                    clip(
                        &format!("something else is serving on {} (a bare serve started by hand?)", unit.url()),
                        end.saturating_sub(MARGIN),
                    ),
                    MUTED,
                ),
        );
    }
    rows
}

/// The status card. `up` is how long the server has been active.
fn status_rows(unit: &Unit, up: Option<u64>, answers: bool, end: usize) -> Vec<Row> {
    let state = unit.state();
    let mut rows = header(unit, state, end);
    rows.extend(unit_detail_rows(unit, up, answers, end, false));
    rows.push(Row::new());
    let items: &[(&str, &str)] = match state {
        State::Running | State::Starting => &[
            ("bare service stop", ""),
            ("bare service restart", ""),
            ("bare service logs -f", "follow the log"),
        ],
        State::Failed => &[("bare service logs", "see why"), ("bare service restart", "retry"), ("bare service stop", "")],
        _ => &[("bare service start", ""), ("bare service logs", "last run")],
    };
    rows.extend(hints(items, end));
    rows.push(Row::new());
    rows
}

fn multi_status_rows(units: &[UnitStatus<'_>], manual: &[MonitorTarget], end: usize) -> Vec<Row> {
    let running = units.iter().filter(|u| u.unit.state() == State::Running).count() + manual.len();
    let total = units.len() + manual.len();
    let summary = if running == total && total > 0 {
        Row::new().text(format!("● {running} running"), ACCENT)
    } else if running > 0 {
        Row::new().text(format!("● {running}/{total} running"), ACCENT)
    } else {
        Row::new().text(format!("○ 0/{total} running"), MUTED)
    };
    let mut rows = vec![
        Row::new(),
        Row::new()
            .at(MARGIN)
            .text("BARE", ACCENT_BOLD)
            .text(" / ", MUTED)
            .text("SERVICES", MUTED)
            .right(summary, end),
        Row::new().at(MARGIN).text("─".repeat(end - MARGIN), RULE),
    ];
    for entry in units {
        let state = entry.unit.state();
        let right = badge(state, "◌");
        let room = end.saturating_sub(MARGIN + right.width() + 2);
        rows.push(Row::new());
        rows.push(
            Row::new()
                .at(MARGIN)
                .text(clip(&entry.unit.name, room), STRONG)
                .right(right, end),
        );
        rows.extend(unit_detail_rows(entry.unit, entry.up, entry.answers, end, true));
    }
    for target in manual {
        let right = badge(State::Running, "◌");
        let room = end.saturating_sub(MARGIN + right.width() + 2);
        rows.push(Row::new());
        rows.push(
            Row::new()
                .at(MARGIN)
                .text(clip(&format!("manual · {}", target.authority), room), STRONG)
                .right(right, end),
        );
        rows.push(kv(
            "endpoint",
            Row::new().text(&target.url, FG).text("   ● answering", ACCENT),
        ));
        rows.push(kv("model", Row::new().text(clip(&target.label(), end.saturating_sub(KEY_COL)), STRONG)));
        rows.push(kv("source", Row::new().text("started by hand (not a systemd unit)", MUTED)));
    }
    rows.push(Row::new());
    let items: &[(&str, &str)] = if !units.is_empty() {
        &[
            ("bare service --unit <name> restart", ""),
            ("bare service --unit <name> stop", ""),
            ("bare service --unit <name> logs -f", "follow"),
            ("bare monitor", "watch"),
        ]
    } else {
        &[("bare monitor", "watch"), ("bare bench", "benchmark")]
    };
    rows.extend(hints(items, end));
    rows.push(Row::new());
    rows
}

fn status(unit: &Unit, out: &Out) {
    let up = uptime_us().map(|now| now.saturating_sub(unit.since_us) / 1_000_000).filter(|_| unit.since_us > 0);
    let (host, port) = unit.endpoint();
    out.print(&status_rows(unit, up, answering(&host, port), out.end));
}

fn status_all(out: &Out) -> Result<(), String> {
    let api_key = std::env::var("BARE_API_KEY").ok().filter(|s| !s.is_empty());
    let (units, unit_err) = match list_units() {
        Ok(units) => (units, None),
        Err(err) => (Vec::new(), Some(err)),
    };
    let discovered = monitor_cli::discover_local_servers(api_key.as_deref(), monitor_cli::PROBE_TIMEOUT);
    let unit_ports: HashSet<u16> = units
        .iter()
        .filter_map(|unit| {
            let (host, port) = unit.endpoint();
            is_loopback_host(&host).then_some(port)
        })
        .collect();
    let manual: Vec<MonitorTarget> = discovered
        .into_iter()
        .filter(|target| !unit_ports.contains(&target.port))
        .collect();
    if units.is_empty() && manual.is_empty() {
        return Err(unit_err.unwrap_or_else(|| {
            "no bare service is set up (no bare*.service user unit) and no local bare server is answering; start one with bare serve".into()
        }));
    }
    if units.len() == 1 && manual.is_empty() {
        status(&units[0], out);
        return Ok(());
    }
    let answers: Vec<bool> = std::thread::scope(|scope| {
        let probes: Vec<_> = units
            .iter()
            .map(|unit| {
                let (host, port) = unit.endpoint();
                scope.spawn(move || answering(&host, port))
            })
            .collect();
        probes.into_iter().map(|probe| probe.join().unwrap_or(false)).collect()
    });
    let now_us = uptime_us();
    let statuses: Vec<UnitStatus<'_>> = units
        .iter()
        .zip(answers)
        .map(|(unit, ans)| UnitStatus {
            unit,
            up: now_us
                .map(|now| now.saturating_sub(unit.since_us) / 1_000_000)
                .filter(|_| unit.since_us > 0),
            answers: ans,
        })
        .collect();
    out.print(&multi_status_rows(&statuses, &manual, out.end));
    Ok(())
}

/// The newest `bare serve` startup line in the journal since `since`.
fn latest_log(unit: &str, since: u64) -> Option<String> {
    let out = Command::new("journalctl")
        .args(["--user", "-u", unit, "-o", "cat", "-n", "1", "--no-pager", "--since"])
        .arg(format!("@{since}"))
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    let line = String::from_utf8_lossy(&out.stdout).lines().last()?.trim().to_owned();
    // "[ 17.1s] lora adapters · hermes (default)" → "lora adapters · hermes (default)"
    let line = match line.strip_prefix('[').and_then(|l| l.split_once("] ")) {
        Some((_, rest)) => rest.to_owned(),
        None => line,
    };
    (!line.is_empty()).then_some(line)
}

fn journal_tail(unit: &str, since: u64, lines: usize) -> Vec<String> {
    Command::new("journalctl")
        .args(["--user", "-u", unit, "-o", "cat", "--no-pager", "-n"])
        .arg(lines.to_string())
        .arg("--since")
        .arg(format!("@{since}"))
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).lines().map(str::to_owned).collect())
        .unwrap_or_default()
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// One in-place progress line: `⠼ starting · 12.3s   target weights · NVFP4 + FP8 dense`.
fn progress(out: &Out, word: &str, started: Instant, note: Option<&str>) {
    if !out.color {
        return;
    }
    let t = started.elapsed();
    let spin = theme::SPINNER[(t.as_millis() / 80) as usize % theme::SPINNER.len()];
    let mut row = Row::new()
        .at(MARGIN)
        .text(format!("{spin} {word}"), ACCENT)
        .text(format!(" · {:.1}s", t.as_secs_f64()), MUTED);
    if let Some(note) = note {
        let room = out.end.saturating_sub(row.width() + 3);
        row = row.gap(3).text(clip(note, room), FG);
    }
    let mut stdout = io::stdout().lock();
    let _ = write!(stdout, "\r{}{}", row.line(&out.ink), out.ink.reset());
    let _ = stdout.flush();
}

fn clear_progress(out: &Out) {
    if out.color {
        let _ = write!(io::stdout().lock(), "\r\x1b[K");
    }
}

/// Waits until the server answers, fails, or the timeout passes.
fn wait_until_ready(name: &str, out: &Out, since: u64) -> Result<(Unit, Duration), String> {
    let started = Instant::now();
    let mut last_poll = Instant::now() - Duration::from_secs(5);
    let mut note = None;
    loop {
        if last_poll.elapsed() >= Duration::from_millis(700) {
            last_poll = Instant::now();
            let unit = show(name)?;
            note = latest_log(name, since);
            match unit.state() {
                State::Failed | State::Stopped => {
                    clear_progress(out);
                    let mut rows = header(&unit, State::Failed, out.end);
                    rows.push(Row::new().at(MARGIN).text("bare serve exited while starting. Last log lines:", ERROR));
                    rows.push(Row::new());
                    for line in journal_tail(name, since, 8) {
                        rows.push(Row::new().at(MARGIN).text(clip(&line, out.end - MARGIN), MUTED));
                    }
                    rows.push(Row::new());
                    rows.extend(hints(&[("bare service logs", "full log"), ("bare service stop", "stop retrying")], out.end));
                    rows.push(Row::new());
                    out.print(&rows);
                    return Err(format!("{name} failed to start"));
                }
                State::Running => {
                    let (host, port) = unit.endpoint();
                    if answering(&host, port) {
                        clear_progress(out);
                        return Ok((unit, started.elapsed()));
                    }
                }
                _ => {}
            }
            if started.elapsed() > START_TIMEOUT {
                clear_progress(out);
                return Err(format!(
                    "{name} is running but not answering after {}s; bare service logs -f shows what it is doing",
                    START_TIMEOUT.as_secs()
                ));
            }
        }
        progress(out, "starting", started, note.as_deref());
        thread::sleep(Duration::from_millis(80));
    }
}

fn ready_rows(unit: &Unit, took: Duration, end: usize) -> Vec<Row> {
    let mut rows = header(unit, State::Running, end);
    rows.push(kv(
        "ready",
        Row::new().text(unit.url(), FG).text(format!("   ● answering · {:.1}s", took.as_secs_f64()), ACCENT),
    ));
    rows.push(kv("model", Row::new().text(clip(&unit.model(), end.saturating_sub(KEY_COL)), STRONG)));
    rows.push(Row::new());
    rows.extend(hints(
        &[("bare chat", "talk"), ("bare monitor", "watch"), ("bare service logs -f", "follow the log")],
        end,
    ));
    rows.push(Row::new());
    rows
}

fn start(name: &str, restart: bool, out: &Out) -> Result<(), String> {
    let unit = show(name)?;
    let (host, port) = unit.endpoint();
    if !restart {
        if unit.state() == State::Running {
            let mut rows = header(&unit, State::Running, out.end);
            rows.push(kv("state", Row::new().text("already running", FG)));
            rows.push(kv("endpoint", Row::new().text(unit.url(), FG)));
            rows.push(Row::new());
            rows.extend(hints(&[("bare service restart", ""), ("bare service", "status")], out.end));
            rows.push(Row::new());
            out.print(&rows);
            return Ok(());
        }
        if answering(&host, port) {
            return Err(format!(
                "something is already serving on {} (a bare serve started by hand?). Stop it with Ctrl+C in its terminal, then run bare service start",
                unit.url()
            ));
        }
    }
    let since = now_secs().saturating_sub(1);
    if !out.color {
        println!("{} {name}…", if restart { "restarting" } else { "starting" });
    }
    let result = systemctl(&[if restart { "restart" } else { "start" }, name])?;
    if !result.status.success() {
        return Err(String::from_utf8_lossy(&result.stderr).trim().to_owned());
    }
    let (unit, took) = wait_until_ready(name, out, since)?;
    if out.color {
        out.print(&ready_rows(&unit, took, out.end));
    } else {
        println!("{name} is running on {} (ready in {:.1}s)", unit.url(), took.as_secs_f64());
    }
    Ok(())
}

fn stop(name: &str, out: &Out) -> Result<(), String> {
    let unit = show(name)?;
    if unit.state() == State::Stopped {
        let mut rows = header(&unit, State::Stopped, out.end);
        rows.push(kv("state", Row::new().text("already stopped", MUTED)));
        rows.push(Row::new());
        rows.extend(hints(&[("bare service start", "")], out.end));
        rows.push(Row::new());
        out.print(&rows);
        return Ok(());
    }
    let started = Instant::now();
    let owned = name.to_owned();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(systemctl(&["stop", &owned]));
    });
    let result = loop {
        match rx.recv_timeout(Duration::from_millis(80)) {
            Ok(result) => break result?,
            Err(mpsc::RecvTimeoutError::Timeout) => progress(out, "stopping", started, None),
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err("systemctl stop did not finish".into()),
        }
    };
    clear_progress(out);
    if !result.status.success() {
        return Err(String::from_utf8_lossy(&result.stderr).trim().to_owned());
    }
    let unit = show(name)?;
    let mut rows = header(&unit, State::Stopped, out.end);
    rows.push(kv(
        "state",
        Row::new().text("stopped", FG).text(format!(" · took {:.1}s", started.elapsed().as_secs_f64()), MUTED),
    ));
    if unit.enabled == "enabled" {
        rows.push(kv("boot", Row::new().text("still enabled · starts again after a reboot", MUTED)));
    }
    rows.push(Row::new());
    rows.extend(hints(&[("bare service start", "")], out.end));
    rows.push(Row::new());
    out.print(&rows);
    Ok(())
}

fn logs(name: &str, rest: &[String]) -> Result<(), String> {
    let mut follow = false;
    let mut lines = "40".to_owned();
    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "-f" | "--follow" => follow = true,
            "-n" | "--lines" => {
                lines = rest.get(i + 1).ok_or("missing value for -n")?.clone();
                lines.parse::<usize>().map_err(|_| format!("-n needs a number, got {lines}"))?;
                i += 1;
            }
            other => return Err(format!("unexpected argument for `bare service logs`: {other}")),
        }
        i += 1;
    }
    let mut cmd = Command::new("journalctl");
    cmd.args(["--user", "-u", name, "-o", "cat", "--no-pager", "-n", &lines]);
    if follow {
        cmd.arg("-f");
    }
    let status = cmd.status().map_err(|e| format!("could not run journalctl: {e}"))?;
    // journalctl -f ends on Ctrl+C; that is how you leave it, not an error.
    if status.success() || follow {
        Ok(())
    } else {
        Err(format!("journalctl exited with {status}"))
    }
}

pub(crate) fn run(args: &[String]) -> Result<(), String> {
    let mut unit_flag = None;
    let mut no_color = false;
    let mut rest = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--unit" => {
                unit_flag = Some(args.get(i + 1).ok_or("missing value for --unit")?.clone());
                i += 1;
            }
            "--no-color" => no_color = true,
            "-h" | "--help" | "help" => {
                println!("{HELP}");
                return Ok(());
            }
            _ => rest.push(args[i].clone()),
        }
        i += 1;
    }
    let (command, rest) = match rest.split_first() {
        Some((c, r)) => (c.as_str(), r),
        None => ("status", &[][..]),
    };
    let known = ["status", "start", "stop", "restart", "logs", "log"];
    if !known.contains(&command) {
        return Err(format!("unknown service command {command}; use start, stop, restart, status or logs"));
    }
    if !matches!(command, "logs" | "log") && !rest.is_empty() {
        return Err(format!("bare service {command} takes no arguments"));
    }
    let out = Out::new(no_color);
    let env_unit = std::env::var("BARE_SERVICE").ok().filter(|s| !s.is_empty());
    if command == "status" && unit_flag.is_none() && env_unit.is_none() {
        return status_all(&out);
    }
    let unit = resolve(unit_flag)?;
    match command {
        "status" => {
            status(&unit, &out);
            Ok(())
        }
        "start" => start(&unit.name, false, &out),
        "restart" => start(&unit.name, true, &out),
        "stop" => stop(&unit.name, &out),
        _ => logs(&unit.name, rest),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHOW: &str = "\
LoadState=loaded
ActiveState=active
SubState=running
MainPID=994612
ActiveEnterTimestampMonotonic=5000000
UnitFileState=enabled
FragmentPath=/home/me/.config/systemd/user/bare-qwen4.service
ExecStart={ path=/home/me/bare-engine/target/release/bare ; argv[]=/home/me/bare-engine/target/release/bare serve /home/me/Qwen4-35B-A3B --drafter dflash2 --fp8-dense --port 8080 --lora hermes=/home/me/.cache/bare/loras/x --default-lora hermes ; ignore_errors=no ; start_time=[Mon 2026-12-14 02:56:33 +04] ; stop_time=[n/a] ; pid=994612 ; code=(null) ; status=0/0 }";

    fn unit() -> Unit {
        Unit::parse("bare-qwen4.service", SHOW)
    }

    #[test]
    fn parses_systemctl_show_and_the_serve_command_line() {
        let u = unit();
        assert_eq!(u.state(), State::Running);
        assert_eq!(u.pid, 994612);
        assert_eq!(u.enabled, "enabled");
        assert_eq!(u.endpoint(), ("127.0.0.1".to_owned(), 8080));
        assert_eq!(u.url(), "http://127.0.0.1:8080");
        assert_eq!(u.model(), "Qwen4-35B-A3B · hermes LoRA");
        assert_eq!(u.argv[1], "serve");
    }

    #[test]
    fn states_cover_restart_loops_and_wildcard_hosts() {
        let mut u = unit();
        u.sub = "auto-restart".into();
        u.active = "activating".into();
        assert_eq!(u.state(), State::Failed);
        u.sub = "start".into();
        assert_eq!(u.state(), State::Starting);
        u.active = "inactive".into();
        u.sub = "dead".into();
        assert_eq!(u.state(), State::Stopped);
        u.argv = "bare serve m --host 0.0.0.0 --port 9000".split(' ').map(String::from).collect();
        assert_eq!(u.endpoint(), ("127.0.0.1".to_owned(), 9000));
        assert_eq!(u.model(), "m");
    }

    #[test]
    fn status_card_reads_like_the_other_screens() {
        let rows = status_rows(&unit(), Some(4980), true, 93);
        let text: Vec<String> = rows.iter().map(Row::plain).collect();
        assert!(text[1].starts_with("   BARE / SERVICE   bare-qwen4.service"));
        assert!(text[1].ends_with("● running"));
        assert_eq!(rows[1].width(), 93);
        assert!(text[2].trim_start().starts_with("───"));
        assert!(text.contains(&"   state      running · up 1h 23m · pid 994612".to_owned()));
        assert!(text.contains(&"   endpoint   http://127.0.0.1:8080   ● answering".to_owned()));
        assert!(text.contains(&"   model      Qwen4-35B-A3B · hermes LoRA".to_owned()));
        assert!(text.contains(&"   boot       enabled · starts again after a reboot".to_owned()));
        let joined = text.join("\n");
        assert!(joined.contains("   bare service stop     bare service restart     bare service logs -f follow the log"));
        assert!(rows.iter().all(|r| r.width() <= 93));
    }

    #[test]
    fn stopped_card_warns_about_a_hand_started_server() {
        let mut u = unit();
        u.active = "inactive".into();
        u.sub = "dead".into();
        let text = status_rows(&u, None, true, 60).iter().map(Row::plain).collect::<Vec<_>>().join("\n");
        assert!(text.contains("○ stopped"));
        assert!(text.contains("something else is serving on http://127.0.0.1:8080"));
        assert!(text.contains("   bare service start     bare service logs last run"));
        assert!(!text.contains("pid"));
    }

    #[test]
    fn durations_read_naturally() {
        assert_eq!(duration(42), "42s");
        assert_eq!(duration(192), "3m 12s");
        assert_eq!(duration(4980), "1h 23m");
        assert_eq!(duration(200_000), "2d 7h");
    }

    #[test]
    fn flag_and_model_handle_equals_and_boolean_serve_flags() {
        let mut u = unit();
        u.argv = "bare serve --nvfp4-kv --show-thinking --mode=fast --port=8082 /home/me/models/Muse-Glimmer-1.5-30B-NVFP4"
            .split(' ')
            .map(String::from)
            .collect();
        assert_eq!(u.flag("--port"), Some("8082"));
        assert_eq!(u.flag("--mode"), Some("fast"));
        assert_eq!(u.endpoint(), ("127.0.0.1".to_owned(), 8082));
        assert_eq!(u.model(), "Muse-Glimmer-1.5-30B-NVFP4");
    }

    #[test]
    fn multi_status_shows_all_units_and_manual_servers() {
        let qwen = unit();
        let muse = Unit::parse(
            "bare-muse.service",
            "LoadState=loaded\nActiveState=active\nSubState=running\nMainPID=1234\nActiveEnterTimestampMonotonic=5000000\nUnitFileState=enabled\nFragmentPath=/home/me/.config/systemd/user/bare-muse.service\nExecStart={ path=/home/me/bare ; argv[]=/home/me/bare serve /home/me/models/Muse-Glimmer-1.5-30B-NVFP4 --drafter dflash2 --mode fast --port 8082 ; }",
        );
        let statuses = [
            UnitStatus { unit: &qwen, up: Some(4980), answers: true },
            UnitStatus { unit: &muse, up: Some(120), answers: true },
        ];
        let rows = multi_status_rows(&statuses, &[], 93);
        let text: Vec<String> = rows.iter().map(Row::plain).collect();
        let joined = text.join("\n");
        assert!(text[1].starts_with("   BARE / SERVICES"), "{joined}");
        assert!(text[1].ends_with("● 2 running"), "{joined}");
        assert!(joined.contains("bare-qwen4.service"), "{joined}");
        assert!(joined.contains("http://127.0.0.1:8080   ● answering"), "{joined}");
        assert!(joined.contains("Qwen4-35B-A3B · hermes LoRA"), "{joined}");
        assert!(joined.contains("bare-muse.service"), "{joined}");
        assert!(joined.contains("http://127.0.0.1:8082   ● answering"), "{joined}");
        assert!(joined.contains("Muse-Glimmer-1.5-30B-NVFP4"), "{joined}");
        assert!(joined.contains("bare service --unit <name> restart"), "{joined}");
        assert!(rows.iter().all(|r| r.width() <= 93), "{joined}");

        let mut stopped = muse.clone();
        stopped.active = "inactive".into();
        stopped.sub = "dead".into();
        let mixed = [
            UnitStatus { unit: &qwen, up: Some(4980), answers: true },
            UnitStatus { unit: &stopped, up: None, answers: false },
        ];
        let manual = [MonitorTarget {
            url: "http://127.0.0.1:8084".into(),
            authority: "127.0.0.1:8084".into(),
            port: 8084,
            model: Some("Inkling-30B".into()),
        }];
        let mixed_rows = multi_status_rows(&mixed, &manual, 80);
        let mixed_text: Vec<String> = mixed_rows.iter().map(Row::plain).collect();
        let mixed_joined = mixed_text.join("\n");
        assert!(mixed_text[1].ends_with("● 2/3 running"), "{mixed_joined}");
        assert!(mixed_joined.contains("manual · 127.0.0.1:8084"), "{mixed_joined}");
        assert!(mixed_joined.contains("Inkling-30B"), "{mixed_joined}");
        assert!(mixed_joined.contains("started by hand (not a systemd unit)"), "{mixed_joined}");
        assert!(mixed_rows.iter().all(|r| r.width() <= 80), "{mixed_joined}");
    }
}
