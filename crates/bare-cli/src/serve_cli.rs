//! Terminal-only presentation for serve. Startup events originate on the loader
//! thread. The renderer never opens a socket or waits on the inference worker.
use crate::theme::{
    self, clip, group, width, Ink, Row, ThemeName, ACCENT, ACCENT_BOLD, FG, MUTED, RULE, STRONG,
    WARN,
};
use crate::{qwen4_cli, DrafterChoice, EngineOptions, VERSION};
use bare_model::startup::{self, Event, Step};
use bare_server::{monitor::LiveMonitor, ServeConfig};
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc,
};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const LEFT: usize = 3;

fn name(step: Step) -> &'static str {
    match step {
        Step::Plan => "Config and memory plan",
        Step::Shortlist => "Draft shortlist",
        Step::Weights => "Target weights",
        Step::Adapters => "LoRA adapters",
        Step::Dflash => "DFlash2 drafter",
        Step::Dspark => "DSpark drafter",
        Step::Graphs => "CUDA graphs",
        Step::Cache => "Prefix cache",
    }
}

fn clean(s: &str) -> String {
    s.chars().filter(|c| !c.is_control()).collect()
}

#[derive(Default)]
struct Live {
    active: usize,
    queued: usize,
    served: u64,
    seconds: u64,
    memory: Option<(u64, u64)>,
}

struct Screen {
    model: String,
    bind: String,
    auth: bool,
    lanes: usize,
    quant: String,
    adapters: Vec<(String, bool)>,
    warning: Option<String>,
    diagnostics: Vec<String>,
    steps: Vec<Step>,
    times: Vec<(Step, Duration)>,
    current: Step,
    since: Duration,
    progress: Option<(usize, usize)>,
    context: Option<usize>,
    prefill: Option<usize>,
    shortlist: Option<usize>,
    cache: Option<u64>,
    ready: Option<Duration>,
    live: Live,
}

impl Screen {
    fn new(
        model: &Path,
        bind: &str,
        opts: &EngineOptions,
        lanes: usize,
        auth: bool,
        warning: Option<String>,
    ) -> Self {
        let flags = &opts.lora_flags;
        let adapters = flags
            .specs
            .iter()
            .filter_map(|s| qwen4_cli::parse_lora_name(s).ok())
            .map(|(n, _)| (clean(&n), flags.merge || flags.default.as_ref() == Some(&n)))
            .collect();
        let short = model
            .file_name()
            .unwrap_or(model.as_os_str())
            .to_string_lossy();
        Self {
            model: clean(&short),
            bind: clean(bind),
            auth,
            lanes,
            quant: if opts.fp8_dense {
                "NVFP4 + FP8"
            } else {
                "NVFP4 + BF16"
            }
            .into(),
            adapters,
            warning,
            diagnostics: Vec::new(),
            steps: vec![Step::Plan],
            times: Vec::new(),
            current: Step::Plan,
            since: Duration::ZERO,
            progress: None,
            context: opts.max_seq_len,
            prefill: None,
            shortlist: None,
            cache: None,
            ready: None,
            live: Live::default(),
        }
    }

    fn finish_step(&mut self, now: Duration) {
        // Paged loading repeats the adapter/drafter/graph sequence per lane.
        let elapsed = now.saturating_sub(self.since);
        if let Some((_, time)) = self
            .times
            .iter_mut()
            .find(|(step, _)| *step == self.current)
        {
            *time += elapsed;
        } else {
            self.times.push((self.current, elapsed));
        }
        self.since = now;
    }

    fn update(&mut self, event: Event, now: Duration) {
        match event {
            Event::Step(step) => {
                self.finish_step(now);
                self.current = step;
                if !self.steps.contains(&step) {
                    let i = self
                        .steps
                        .iter()
                        .position(|s| matches!(s, Step::Graphs | Step::Cache))
                        .unwrap_or(self.steps.len());
                    self.steps.insert(i, step);
                }
            }
            Event::Shards(i, n) => self.progress = Some((i, n)),
            Event::Experts(kind) => self.quant = self.quant.replacen("NVFP4", kind, 1),
            Event::Context(n) => self.context = Some(n),
            Event::Prefill(n) => self.prefill = Some(n),
            Event::CacheBytes(n) => self.cache = Some(n),
            Event::Shortlist(n) => self.shortlist = Some(n),
            Event::Diagnostic(message) => {
                let message = clean(&message);
                if !self.diagnostics.contains(&message) {
                    self.diagnostics.push(message);
                }
            }
        }
    }

    fn spec(&self) -> &'static str {
        if self.steps.contains(&Step::Dflash) {
            "DFlash2 spec on"
        } else if self.steps.contains(&Step::Dspark) {
            "DSpark spec on"
        } else {
            "spec off"
        }
    }

    fn context(&self) -> String {
        self.context.map(group).unwrap_or_else(|| "auto".into())
    }

    fn hero(
        &self,
        theme_name: ThemeName,
        w: usize,
        h: usize,
        now: Duration,
        spin: &str,
    ) -> Vec<Row> {
        let end = w.saturating_sub(LEFT);
        let (icon, status, elapsed) = match self.ready {
            Some(t) => ("●", "ready", t),
            None => (spin, "loading", now),
        };
        let short = format!("{icon} {status}");
        let state = Row::new().text(format!("{short} · {:.1}s", elapsed.as_secs_f64()), ACCENT);
        let rule = || {
            Row::new()
                .at(LEFT)
                .text("─".repeat(end.saturating_sub(LEFT)), RULE)
        };
        if w < 60 || h < 22 {
            let brand = Row::new()
                .at(LEFT)
                .text("BARE", STRONG)
                .text(" / serve", ACCENT_BOLD);
            let room = end.saturating_sub(brand.width() + width(&short) + 4);
            return vec![
                brand
                    .gap(2)
                    .text(clip(&self.model, room), FG)
                    .right(Row::new().text(short, ACCENT), end),
                rule(),
            ];
        }
        let settings = format!("{} · {} · {} ctx", self.quant, self.spec(), self.context());
        let mut rows = vec![Row::new(); if h >= 30 { 3 } else { 1 }];
        if theme_name == ThemeName::Light && w >= 84 {
            for (i, logo) in theme::logo_rows().into_iter().enumerate() {
                let left = Row::new().at(6).append(logo).at(30);
                let field = |label: &str, value: &str| {
                    left.clone()
                        .text(label, MUTED)
                        .at(45)
                        .text(clip(value, end - 45), STRONG)
                };
                rows.push(match i {
                    0 => left
                        .text("B A R E   /   S E R V E", STRONG)
                        .right(state.clone(), end),
                    2 => left.text("─".repeat(end - 30), RULE),
                    4 => field("Model", &self.model),
                    6 => field("Endpoint", &format!("http://{}", self.bind)),
                    8 => field(
                        "Settings",
                        &format!("{} · {} ctx", self.quant, self.context()),
                    ),
                    _ => left,
                });
            }
        } else {
            let side = w >= 88;
            let col = if side { 54.max(end - 31) } else { 4 };
            let info = |label: &str, value: Row| Row::new().text(label, MUTED).at(9).append(value);
            let mut fields = [
                info(
                    "model",
                    Row::new().text(clip(&self.model, end - col - 9), STRONG),
                ),
                info(
                    "listen",
                    Row::new().text(clip(&self.bind, end - col - 9), STRONG),
                ),
                info("status", state.clone()),
            ]
            .into_iter();
            for (i, line) in theme::WORDMARK.iter().enumerate() {
                let mut row = Row::new().at(4).text(*line, FG);
                if i == 4 {
                    row = row.text("   / SERVE", ACCENT_BOLD);
                }
                if side && i % 2 == 0 {
                    row = row.at(col).append(fields.next().unwrap());
                }
                rows.push(row);
            }
            if !side {
                rows.push(Row::new());
                if w >= 72 && h < 30 {
                    let address = clip(&self.bind, 23);
                    let room = end.saturating_sub(13 + width(&address) + state.width());
                    rows.push(
                        Row::new()
                            .at(4)
                            .text(clip(&self.model, room), STRONG)
                            .text("   ·   ", MUTED)
                            .text(address, FG)
                            .right(state, end),
                    );
                } else {
                    rows.extend(fields.map(|field| Row::new().at(col).append(field)));
                }
            }
        }
        if h >= 30 {
            rows.push(Row::new());
        }
        rows.push(rule());
        let settings = format!("v{VERSION} · {settings}");
        let row = Row::new().at(4);
        rows.push(if width(&settings) + 18 <= end {
            row.text(settings, MUTED)
                .right(Row::new().text("Run it bare.", ACCENT), end)
        } else {
            row.text(clip(&settings, end - 4), MUTED)
        });
        rows
    }

    fn loading(&self, end: usize, now: Duration, spin: &str) -> Vec<Row> {
        let mut rows = vec![theme::strip("LOADING", "", LEFT, end)];
        for &step in &self.steps {
            let done = self.times.iter().find(|(s, _)| *s == step).map(|(_, t)| *t);
            let active = step == self.current;
            let (glyph, tone, time) = if active {
                (
                    spin,
                    ACCENT,
                    Some(done.unwrap_or_default() + now.saturating_sub(self.since)),
                )
            } else if done.is_some() {
                ("✓", ACCENT, done)
            } else {
                ("·", RULE, None)
            };
            let mut row = Row::new()
                .at(4)
                .text(glyph, tone)
                .gap(2)
                .text(clip(name(step), end.saturating_sub(15)), FG);
            if step == Step::Weights && end >= 53 {
                if let Some((i, n)) = self.progress {
                    row = row
                        .at(32)
                        .append(theme::meter(i as f64 / n as f64, end - 43));
                }
            }
            if let Some(t) = time {
                row = row.right(
                    Row::new().text(format!("{:.1}s", t.as_secs_f64()), MUTED),
                    end,
                );
            }
            rows.push(row);
        }
        rows
    }

    fn details(&self, end: usize, loaded: Duration) -> Vec<Row> {
        let strip = |title: &str| theme::strip(title, "", LEFT, end);
        let mut rows = vec![Row::new()
            .at(4)
            .text("✓ ", ACCENT)
            .text(format!("loaded in {:.1}s", loaded.as_secs_f64()), MUTED)];
        let field = |k: &str, v: String| Row::new().text(k, MUTED).gap(2).text(v, STRONG);
        let mut fields = vec![
            field("QUANT", self.quant.clone()),
            field("DRAFTER", self.spec().into()),
            field("CONTEXT", self.context()),
        ];
        if let Some(n) = self.prefill {
            fields.push(field("PREFILL", format!("{} rows", group(n))));
        }
        fields.push(field(
            "SHORTLIST",
            self.shortlist.map(group).unwrap_or_else(|| "off".into()),
        ));
        fields.push(field("AUTH", if self.auth { "on" } else { "off" }.into()));
        rows.push(strip("ENGINE"));
        let mut line = Row::new().at(4);
        for (index, f) in fields.into_iter().enumerate() {
            if line.width() > 4 && (line.width() + 5 + f.width() > end || (index == 3 && end >= 74))
            {
                rows.push(line);
                line = Row::new().at(4);
            }
            if line.width() > 4 {
                line = if end >= 96 {
                    line.at(4 + (index % 3) * 32)
                } else {
                    line.gap(5)
                };
            }
            line = line.append(f);
        }
        rows.push(line);
        if self.lanes > 1 {
            let mut line = Row::new()
                .at(4)
                .append(field("LANES", self.lanes.to_string()));
            if let Some(n) = self.cache {
                line = line
                    .at(if end >= 96 { 36 } else { 17 })
                    .append(field("RAM PREFIX CACHE", theme::bytes(n)));
            }
            rows.push(line);
        }
        if !self.adapters.is_empty() {
            rows.push(strip("ADAPTERS"));
            for (adapter, default) in &self.adapters {
                let mut line = Row::new()
                    .at(4)
                    .text(clip(adapter, end.saturating_sub(16)), STRONG);
                if *default {
                    line = line.gap(2).text("● default", ACCENT);
                }
                rows.push(line);
            }
        }
        rows.push(strip("MEMORY"));
        if let Some((used, total)) = self.live.memory {
            let label = format!("{} / {}", theme::bytes(used), theme::bytes(total));
            rows.push(
                Row::new()
                    .at(4)
                    .append(theme::meter(
                        used as f64 / total as f64,
                        end.saturating_sub(7 + width(&label)),
                    ))
                    .right(Row::new().text(label, STRONG), end),
            );
        } else {
            rows.push(Row::new().at(4).text("Unavailable", MUTED));
        }
        rows.push(strip("ENDPOINTS"));
        for (group, paths) in [
            (
                "OpenAI",
                &["/v1/chat/completions", "/v1/completions", "/v1/models"][..],
            ),
            (
                "Anthropic",
                &["/v1/messages", "/v1/messages/count_tokens"][..],
            ),
            ("Telemetry", &["/health", "/metrics", "/telemetry/v1"][..]),
        ] {
            let mut line = Row::new().at(4).text(group, MUTED).at(17);
            for path in paths {
                if line.width() > 17 && line.width() + 3 + width(path) > end {
                    rows.push(line);
                    line = Row::new().at(17);
                }
                if line.width() > 17 {
                    line = line.gap(3);
                }
                line = line.text(*path, FG);
            }
            rows.push(line);
        }
        // Leave a little space between the route catalogue and commands.
        rows.push(Row::new());
        let gap = if end < 74 { 2 } else { 4 };
        let mut hints = Row::new().at(4);
        for (cmd, label) in [
            ("bare chat", "talk"),
            ("bare monitor", "watch"),
            ("bare bench", "measure"),
            ("ctrl+c", "stop"),
        ] {
            let mut item = Row::new().text(cmd, ACCENT);
            if end >= 74 || cmd == "ctrl+c" {
                item = item.gap(1).text(label, MUTED);
            }
            if hints.width() > 4 && hints.width() + gap + item.width() > end {
                rows.push(hints);
                hints = Row::new().at(4);
            }
            if hints.width() > 4 {
                hints = hints.gap(gap);
            }
            hints = hints.append(item);
        }
        rows.push(hints);
        let l = &self.live;
        let mut line = Row::new().at(4).text("● listening", ACCENT_BOLD);
        let separator = if end < 62 { "  " } else { " · " };
        for (value, label) in [
            (l.active.to_string(), "active"),
            (l.queued.to_string(), "queued"),
            (l.served.to_string(), "served"),
        ] {
            line = line
                .text(separator, MUTED)
                .text(value, ACCENT)
                .text(format!(" {label}"), FG);
        }
        rows.push(line.text(
            if end < 62 {
                format!("  {}:{:02}", l.seconds / 60, l.seconds % 60)
            } else {
                format!(" · up {}m {}s", l.seconds / 60, l.seconds % 60)
            },
            MUTED,
        ));
        rows
    }
}

enum Message {
    Plan(Vec<Step>, usize),
    Load(Event, Duration),
    Preview,
    Stop,
}

fn stamp(at: SystemTime, text: &str) -> String {
    let t = at.duration_since(UNIX_EPOCH).unwrap_or_default();
    let s = t.as_secs();
    format!(
        "[{:02}:{:02}:{:02}.{:03} UTC] bare serve: {}",
        s / 3600 % 24,
        s / 60 % 60,
        s % 60,
        t.subsec_millis(),
        clean(text)
    )
}

pub(super) struct Display {
    tx: Option<mpsc::Sender<Message>>,
    worker: Option<thread::JoinHandle<()>>,
    _subscription: startup::Subscription,
}

impl Display {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn start(
        model: &Path,
        bind: &str,
        opts: &EngineOptions,
        lanes: usize,
        config: &mut ServeConfig,
        no_color: bool,
        verbose: bool,
        warning: Option<String>,
        preview: bool,
    ) -> Result<Self, String> {
        let start = Instant::now();
        let tty = io::stdout().is_terminal() && !no_color && std::env::var_os("NO_COLOR").is_none();
        let (tx, worker) = if tty {
            let (tx, rx) = mpsc::channel();
            let (ready, metrics) = mpsc::channel();
            config.on_listening = Some(ready);
            let mut screen =
                Screen::new(model, bind, opts, lanes, config.api_key.is_some(), warning);
            if preview {
                screen.quant = "NVFP4 + FP8".into();
                if screen.adapters.is_empty() {
                    screen.adapters.push(("Hermes".into(), true));
                }
            }
            let ink = Ink::new(theme::active(), true);
            let worker = thread::Builder::new()
                .name("bare-serve-ui".into())
                .spawn(move || paint(screen, ink, rx, metrics, start))
                .map_err(|e| e.to_string())?;
            (Some(tx), Some(worker))
        } else {
            if let Some(w) = warning {
                eprintln!("{w}");
            }
            if preview {
                println!("{}", stamp(SystemTime::now(), "preview only, no listener"));
            }
            println!("{}", stamp(SystemTime::now(), name(Step::Plan)));
            (None, None)
        };
        let sender = tx.clone();
        let subscription = startup::observe(verbose, theme::bytes, move |event| {
            if let Some(tx) = &sender {
                let _ = tx.send(Message::Load(event, start.elapsed()));
            } else {
                let log = |text: &str| println!("{}", stamp(SystemTime::now(), text));
                match event {
                    Event::Step(s) => log(name(s)),
                    Event::Diagnostic(s) => log(&s),
                    _ => {}
                }
            }
        });
        Ok(Self {
            tx,
            worker,
            _subscription: subscription,
        })
    }

    fn plan(&self, steps: Vec<Step>, lanes: usize) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(Message::Plan(steps, lanes));
        }
    }

    pub(super) fn qwen4(&self, dir: &Path, opts: &qwen4_cli::Qwen4CliOptions) {
        let tokenizer = [
            "tokenizer.json",
            "tiktoken.model",
            "tokenizer-compat/tokenizer.json",
        ]
        .iter()
        .any(|p| dir.join(p).is_file());
        let lanes = if tokenizer { opts.lanes } else { 1 };
        let mut steps = vec![Step::Plan];
        if tokenizer && !opts.no_shortlist && (opts.use_spec || lanes > 1) {
            steps.push(Step::Shortlist);
        }
        steps.push(Step::Weights);
        if !opts.lora_flags.specs.is_empty() {
            steps.push(Step::Adapters);
        }
        if opts.use_spec {
            steps.push(Step::Dflash);
        }
        steps.extend([Step::Graphs, Step::Cache]);
        self.plan(steps, lanes);
    }

    pub(super) fn qwen3(&self) {
        self.plan(vec![Step::Plan, Step::Weights, Step::Cache], 1);
    }

    pub(super) fn inkling(&self, opts: &EngineOptions, lanes: usize) {
        let mut steps = vec![Step::Plan, Step::Weights];
        if !opts.lora_flags.specs.is_empty() {
            steps.push(Step::Adapters);
        }
        if opts.use_spec {
            match opts.drafter_choice {
                DrafterChoice::Dspark => steps.push(Step::Dspark),
                DrafterChoice::Dflash2(_) => steps.push(Step::Dflash),
            }
            steps.push(Step::Graphs);
        }
        steps.push(Step::Cache);
        self.plan(steps, lanes);
    }

    /// Opt-in developer feed. Returns before resolving a model or binding a socket.
    pub(super) fn preview(&self) -> Result<(), String> {
        let steps = vec![
            Step::Plan,
            Step::Shortlist,
            Step::Weights,
            Step::Adapters,
            Step::Dflash,
            Step::Graphs,
            Step::Cache,
        ];
        self.plan(steps.clone(), 2);
        let pause = |ms| {
            if self.tx.is_some() {
                thread::sleep(Duration::from_millis(ms))
            }
        };
        startup::report(Event::Context(262144));
        pause(300);
        for step in steps.into_iter().skip(1) {
            startup::step(step);
            match step {
                Step::Weights => {
                    for i in 1..=12 {
                        pause(200);
                        startup::report(Event::Shards(i, 12));
                    }
                }
                Step::Shortlist => startup::report(Event::Shortlist(65536)),
                Step::Graphs => startup::report(Event::Prefill(1024)),
                Step::Cache => startup::report(Event::CacheBytes(22 << 30)),
                Step::Dflash => startup::diagnostic(String::new, |size| {
                    format!("DFlash2 drafter arena {}", size(819 << 20))
                }),
                _ => {}
            }
            pause(320);
        }
        if let Some(tx) = &self.tx {
            let _ = tx.send(Message::Preview);
            pause(10000);
        } else {
            println!("{}", stamp(SystemTime::now(), "preview ready"));
        }
        Ok(())
    }
}

impl Drop for Display {
    fn drop(&mut self) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(Message::Stop);
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

struct Terminal(Ink);
impl Drop for Terminal {
    fn drop(&mut self) {
        let mut out = io::stdout().lock();
        let _ = write!(out, "{}\x1b[?25h\r\n", self.0.reset());
        let _ = out.flush();
    }
}

fn paint(
    mut screen: Screen,
    ink: Ink,
    rx: mpsc::Receiver<Message>,
    metrics: mpsc::Receiver<LiveMonitor>,
    start: Instant,
) {
    use signal_hook::consts::SIGINT;
    let interrupted = Arc::new(AtomicBool::new(false));
    let Ok(id) = signal_hook::flag::register(SIGINT, interrupted.clone()) else {
        return;
    };
    let terminal = Terminal(ink);
    let mut source = None;
    let mut previous = Vec::<String>::new();
    let mut size = (0, 0);
    let mut reveal = Instant::now();
    let mut next_sample = Instant::now();
    let mut settled = false;
    let mut delay = Duration::ZERO;
    loop {
        if interrupted.load(Ordering::Relaxed) {
            break;
        }
        let received = rx.recv_timeout(delay);
        let timed_out = matches!(received, Err(mpsc::RecvTimeoutError::Timeout));
        match received {
            Ok(Message::Load(event, at)) => screen.update(event, at),
            Ok(Message::Plan(steps, lanes)) => {
                screen.steps = steps;
                screen.lanes = lanes;
                if !screen.steps.contains(&Step::Adapters) {
                    screen.adapters.clear();
                }
            }
            Ok(Message::Preview) => {
                screen.live = Live {
                    served: 12,
                    seconds: 192,
                    memory: Some((61300000000, 130600000000)),
                    ..Default::default()
                };
                screen.ready = Some(start.elapsed());
                reveal = Instant::now();
                next_sample = reveal + Duration::from_secs(1);
            }
            Ok(Message::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
        // Drain all load events before switching to the independent ready channel.
        if screen.ready.is_none() && timed_out {
            if let Ok(s) = metrics.try_recv() {
                source = Some(s);
                screen.ready = Some(start.elapsed());
                reveal = Instant::now();
            }
        }
        // Keep SIGINT responsive without rebuilding a settled screen every tick.
        if screen.ready.is_some() && settled && Instant::now() < next_sample {
            continue;
        }
        if screen.ready.is_some() && Instant::now() >= next_sample {
            if let Some(s) = &source {
                let (snap, served) = s.sample(&screen.model);
                screen.live = Live {
                    active: snap.active_requests,
                    queued: snap.queued_requests,
                    served,
                    seconds: snap.sample_ms / 1000,
                    memory: snap
                        .memory
                        .map(|m| (m.total_bytes - m.available_bytes, m.total_bytes)),
                };
            } else {
                screen.live.seconds += 1;
            }
            next_sample = Instant::now() + Duration::from_secs(1);
        }
        let (w, h) = crossterm::terminal::size().unwrap_or((80, 24));
        let (w, h) = (usize::from(w).max(1), usize::from(h).max(1));
        let end = w.saturating_sub(LEFT);
        let now = start.elapsed();
        let spin = theme::SPINNER[(now.as_millis() / 80) as usize % theme::SPINNER.len()];
        let mut rows = screen.hero(ink.palette.name, w, h, now, spin);
        if let Some(warning) = &screen.warning {
            rows.push(
                Row::new()
                    .at(LEFT)
                    .text(clip(&clean(warning), end.saturating_sub(LEFT)), WARN),
            );
        }
        if h >= 29 {
            rows.push(Row::new());
        }
        let mut body = if let Some(t) = screen.ready {
            screen.details(end, t)
        } else {
            screen.loading(end, now, spin)
        };
        for note in &screen.diagnostics {
            body.insert(
                body.len()
                    .saturating_sub(usize::from(screen.ready.is_some())),
                Row::new()
                    .at(4)
                    .text(clip(note, end.saturating_sub(4)), MUTED),
            );
        }
        while rows.len() + body.len() > h {
            if let Some(i) = rows.iter().position(|row| row.width() == 0) {
                rows.remove(i);
            } else if let Some(i) = body.iter().position(|row| row.width() == 0) {
                body.remove(i);
            } else {
                break;
            }
        }
        if screen.ready.is_some() && rows.len() + body.len() + 2 <= h {
            body.insert(1, Row::new());
            body.insert(
                body.len() - 1,
                Row::new()
                    .at(LEFT)
                    .text("─".repeat(end.saturating_sub(LEFT)), RULE),
            );
        }
        if rows.len() + body.len() > h && rows.len() > 3 {
            rows = screen.hero(ink.palette.name, w, 0, now, spin);
            if let Some(warning) = &screen.warning {
                rows.push(Row::new().at(LEFT).text(clean(warning), WARN));
            }
        }
        delay = Duration::from_millis(80);
        if screen.ready.is_some() {
            let count = 1 + reveal.elapsed().as_millis() as usize / 30;
            if count < body.len() {
                body.truncate(count);
                delay = Duration::from_millis(30);
            } else {
                settled = true;
                delay = Duration::from_millis(100);
            }
        }
        rows.extend(body);
        if rows.len() > h {
            let keep = if h >= 4 {
                2 + usize::from(screen.warning.is_some())
            } else {
                1
            };
            let tail = rows.split_off(rows.len().saturating_sub(h.saturating_sub(keep)));
            rows.truncate(keep);
            rows.extend(tail);
        }
        let mut frame = String::new();
        if size != (w, h) {
            frame = format!("{}\x1b[?25l\x1b[H\x1b[2J", ink.base());
            size = (w, h);
            previous.clear();
        }
        let lines: Vec<_> = rows
            .iter()
            .map(|row| {
                if row.width() >= w {
                    Row::new().text(clip(&row.plain(), w - 1), FG).line(&ink)
                } else {
                    row.line(&ink)
                }
            })
            .collect();
        for (i, line) in lines.iter().enumerate() {
            if previous.get(i) != Some(line) {
                frame.push_str(&format!("\x1b[{};1H{line}", i + 1));
            }
        }
        if previous.len() > lines.len() {
            frame.push_str(&format!("\x1b[{};1H\x1b[J", lines.len() + 1));
        }
        let last_lines = lines.len();
        previous = lines;
        if !frame.is_empty() {
            let mut out = io::stdout().lock();
            if write!(out, "{frame}\x1b[{last_lines};1H")
                .and_then(|_| out.flush())
                .is_err()
            {
                break;
            }
        }
    }
    drop(terminal);
    signal_hook::low_level::unregister(id);
    if interrupted.load(Ordering::Relaxed) {
        let _ = signal_hook::low_level::emulate_default_handler(SIGINT);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Screen {
        let mut screen = Screen::new(
            Path::new("org/Qwen4-35B-A3B"),
            "127.0.0.1:19473",
            &EngineOptions::default(),
            2,
            false,
            None,
        );
        screen.steps = vec![Step::Plan, Step::Weights, Step::Graphs, Step::Cache];
        screen
    }

    #[test]
    fn dark_and_light_heroes_use_the_shared_marks() {
        let mut s = fixture();
        let t = Duration::from_millis(12400);
        let dark = s.hero(ThemeName::Dark, 112, 34, t, "⠏");
        assert!(dark[3]
            .plain()
            .starts_with(&format!("    {}", theme::WORDMARK[0])));
        assert!(dark[3].plain().ends_with("model    Qwen4-35B-A3B"));
        assert!(dark[5].plain().ends_with("listen   127.0.0.1:19473"));
        assert!(dark[7].plain().contains("/ SERVE"));
        assert!(dark[7].plain().ends_with("⠏ loading · 12.4s"));
        s.ready = Some(t);
        let light = s.hero(ThemeName::Light, 112, 34, t, "⠏");
        assert!(light[3].plain().contains("B A R E   /   S E R V E"));
        assert!(light[3].plain().ends_with("● ready · 12.4s"));
        assert!(light[9].plain().ends_with("http://127.0.0.1:19473"));
        assert_eq!(light[3].width(), 109);
        for (i, mark) in theme::logo_rows().iter().enumerate() {
            let ink = Ink::test(ThemeName::Light);
            assert!(light[3 + i].line(&ink).contains(&mark.render(&ink)));
        }
    }

    #[test]
    fn compact_and_stacked_heroes_fit() {
        let mut s = fixture();
        s.model = "模型".repeat(64);
        for (w, h) in [(56, 30), (80, 20), (80, 30), (84, 34), (88, 34)] {
            for theme in [ThemeName::Dark, ThemeName::Light] {
                let rows = s.hero(theme, w, h, Duration::ZERO, "⠋");
                assert_eq!(rows.len() == 2, w < 60 || h < 22);
                assert!(rows.iter().all(|r| r.width() <= w - LEFT));
            }
        }
    }

    #[test]
    fn running_done_pending_and_shard_progress() {
        let mut s = fixture();
        s.update(Event::Step(Step::Weights), Duration::from_secs(1));
        s.update(Event::Shards(3, 8), Duration::from_secs(2));
        let rows = s.loading(109, Duration::from_secs(3), "⠸");
        assert!(rows[1].plain().contains("✓  Config and memory plan"));
        assert!(rows[1].plain().ends_with("1.0s"));
        assert!(rows[2].plain().contains("⠸  Target weights"));
        assert!(rows[2].plain().contains("━━"));
        assert!(rows[2].plain().ends_with("2.0s"));
        assert!(rows[3].plain().contains("·  CUDA graphs"));
        assert!(rows[4].plain().contains("·  Prefix cache"));
    }

    #[test]
    fn ready_has_all_routes_and_live_figures() {
        let mut s = fixture();
        s.adapters.push(("Hermes".into(), true));
        s.cache = Some(22 << 30);
        s.live = Live {
            active: 2,
            queued: 3,
            served: 91,
            seconds: 192,
            memory: Some((57 << 30, 121 << 30)),
        };
        let rows = s.details(109, Duration::from_millis(17400));
        let text = rows.iter().map(Row::plain).collect::<Vec<_>>().join("\n");
        for expected in [
            "✓ loaded in 17.4s",
            "Hermes  ● default",
            "RAM PREFIX CACHE  22.0 GiB",
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/models",
            "/v1/messages",
            "/v1/messages/count_tokens",
            "/health",
            "/metrics",
            "/telemetry/v1",
            "bare chat",
            "bare monitor",
            "bare bench",
            "ctrl+c",
            "2 active · 3 queued · 91 served · up 3m 12s",
        ] {
            assert!(text.contains(expected), "{expected}");
        }
        assert!(!text.contains("LOADING"));
    }

    #[test]
    fn plain_steps_have_utc_timestamps_and_no_escapes() {
        let line = stamp(
            UNIX_EPOCH + Duration::from_millis(3723004),
            "Target weights\x1b\r",
        );
        assert_eq!(line, "[01:02:03.004 UTC] bare serve: Target weights");
        assert!(!line.contains('\x1b'));
    }

    #[test]
    fn listening_templates_stay_byte_exact_including_qwen3_fallback() {
        let actual: Vec<_> = [include_str!("main.rs"), include_str!("qwen_cli.rs")]
            .into_iter()
            .flat_map(str::lines)
            .map(str::trim)
            .filter_map(|line| line.strip_prefix('"')?.strip_suffix("\","))
            .filter(|line| line.starts_with("bare serve listening on http://"))
            .collect();
        assert_eq!(actual, [
            "bare serve listening on http://{bind} (qwen3_moe, loaded in {:.1} ms, max_seq_len={}, prefix_slots={total}, auth={})",
            "bare serve listening on http://{bind_addr} (qwen4_moe multi-lane, batch_lanes={batch_lanes}, spec={}, shortlist={}, auth={})",
            "bare serve listening on http://{bind_addr} (qwen4_moe, max_seq_len={max_seq_len}, spec={}, shortlist={}, auth={})",
            "bare serve listening on http://{bind_addr} (loaded in {load_ms:.1} ms, batch_lanes={batch_lanes}, paged_kv_pool={} tok ({:.2} GiB), spec={use_spec}, K={}, max_seq_len={eff_max_seq_len}, prefix_slots={prefix_slots}, auth={})",
            "bare serve listening on http://{bind_addr} (loaded in {load_ms:.1} ms, spec={use_spec}, K={}, max_seq_len={eff_max_seq_len}, prefix_slots={prefix_slots}, auth={})",
            "bare serve listening on http://{bind_addr} (qwen3_moe, loaded in {:.1} ms, max_seq_len={}, prefix_slots={total}, auth={})",
        ]);
    }
}
