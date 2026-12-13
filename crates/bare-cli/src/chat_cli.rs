//! Interactive HTTP and direct-engine chat, styled in the BARE terminal housestyle.

use std::borrow::Cow;
use std::env;
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::net::{Ipv6Addr, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use bare_model::{parse_reasoning_effort_str, ModelKind};
use bare_server::{GenerateParams, GenerateStats, InferenceBackend, StreamEvent};
use serde_json::{json, Value};

use crate::{
    load_inkling_backend, parse_str_flag, qwen_cli, resolve_model_dir, warn_no_spec, EngineOptions,
};

pub(crate) const DEFAULT_URL: &str = "http://127.0.0.1:8080";
const BLUE: &str = "38;2;100;207;235";
const MUTED: &str = "90";
const BOLD: &str = "1";
const SPINNER_FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const SPINNER_TICK: Duration = Duration::from_millis(75);
const DEFAULT_WIDTH: usize = 76;

const HELP: &str = "\
USAGE
    bare chat [--url <http://host:port[/v1]>] [--api-key <key>] [--model <id>] [chat options]
    bare chat <model_dir_or_hf_repo> [engine options] [chat options]

Chat options
    --system <text>  --reasoning-effort <level>  --temperature <float>
    --top-p <float>  --max-tokens <N>  --show-thinking  --no-stats  --no-color

Standalone engine options
    --spec  --drafter <dflash2|dspark|path>  --draft-steps <auto|1..=7>
    --fp8-dense  --shortlist-len <N> (default: 65536 Qwen4, 131072 Inkling)  --no-shortlist
    --max-seq-len <N>  --exact-prefill  --max-mem-gb <N>
    --ssd-cache-dir <path>  --ssd-cache-gb <float>

HTTP mode defaults to BARE_CHAT_URL or http://127.0.0.1:8080, and uses BARE_API_KEY.
Enter /help in chat for interactive commands. End a line with \\ to continue it.";

struct Settings {
    system: Option<String>,
    effort: f32,
    temperature: f32,
    top_p: f32,
    max_tokens: usize,
    stats: bool,
    show_thinking: bool,
    /// Model / LoRA adapter selected with `/model` (also sent as `requested_model`).
    model: Option<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            system: None,
            effort: 0.0,
            temperature: 0.0,
            top_p: 1.0,
            max_tokens: 2048,
            stats: true,
            show_thinking: false,
            model: None,
        }
    }
}

#[derive(Default)]
struct Options {
    settings: Settings,
    engine: EngineOptions,
    model_path: Option<String>,
    url: Option<String>,
    api_key: Option<String>,
    model_id: Option<String>,
    engine_flag: bool,
    no_color: bool,
    help: bool,
}

impl Options {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut options = Self::default();
        let mut i = 0;
        while i < args.len() {
            let flag = args[i].as_str();
            match flag {
                "--url" => options.url = Some(parse_str_flag(args, &mut i, flag)?),
                "--api-key" => options.api_key = Some(parse_str_flag(args, &mut i, flag)?),
                "--model" => options.model_id = Some(parse_str_flag(args, &mut i, flag)?),
                "--system" => options.settings.system = Some(parse_str_flag(args, &mut i, flag)?),
                "--reasoning-effort" => {
                    options.settings.effort =
                        parse_reasoning_effort_str(&parse_str_flag(args, &mut i, flag)?)?
                }
                "--temperature" => {
                    options.settings.temperature =
                        temperature(&parse_str_flag(args, &mut i, flag)?)?
                }
                "--top-p" => options.settings.top_p = top_p(&parse_str_flag(args, &mut i, flag)?)?,
                "--max-tokens" => {
                    options.settings.max_tokens = max_tokens(&parse_str_flag(args, &mut i, flag)?)?
                }
                "--show-thinking" => options.settings.show_thinking = true,
                "--no-stats" => options.settings.stats = false,
                "--no-color" => options.no_color = true,
                "-h" | "--help" => {
                    options.help = true;
                    return Ok(options);
                }
                _ if options.engine.parse_flag(args, &mut i)? => options.engine_flag = true,
                arg if !arg.starts_with('-') && options.model_path.is_none() => {
                    options.model_path = Some(arg.into())
                }
                arg => return Err(format!("unexpected argument for bare chat: {arg}")),
            }
            i += 1;
        }
        if options.http_mode() && options.engine_flag {
            return Err(
                "engine flags require standalone mode: bare chat <model_dir_or_hf_repo>".into(),
            );
        }
        if !options.http_mode() && (options.api_key.is_some() || options.model_id.is_some()) {
            return Err("--api-key and --model apply to HTTP mode only".into());
        }
        Ok(options)
    }

    fn http_mode(&self) -> bool {
        self.url.is_some() || self.model_path.is_none()
    }
}

fn temperature(text: &str) -> Result<f32, String> {
    text.parse::<f32>()
        .ok()
        .filter(|n| n.is_finite() && *n >= 0.0)
        .ok_or_else(|| "temperature must be a finite number at least 0".into())
}

fn top_p(text: &str) -> Result<f32, String> {
    text.parse::<f32>()
        .ok()
        .filter(|n| (0.0..=1.0).contains(n))
        .ok_or_else(|| "top-p must be between 0 and 1".into())
}

fn max_tokens(text: &str) -> Result<usize, String> {
    text.parse::<usize>()
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| "max-tokens must be a positive integer".into())
}

pub(crate) fn run(args: &[String]) -> Result<(), String> {
    let options = Options::parse(args)?;
    if options.help {
        println!("{HELP}");
        return Ok(());
    }
    let mode = if options.http_mode() {
        let url = options
            .url
            .clone()
            .or_else(|| env::var("BARE_CHAT_URL").ok().filter(|s| !s.is_empty()));
        let api_key = options
            .api_key
            .clone()
            .or_else(|| env::var("BARE_API_KEY").ok().filter(|s| !s.is_empty()));
        let http = HttpClient::connect(
            url.as_deref().unwrap_or(DEFAULT_URL),
            api_key,
            options.model_id.clone(),
        )?;
        Transport::Http(http)
    } else {
        let model = options
            .model_path
            .as_deref()
            .expect("standalone has a model path");
        let engine = &options.engine;
        let ssd = engine.ssd_config()?;
        let dir = resolve_model_dir(model, engine.use_spec)?;
        let (backend, max_seq_len): (Box<dyn InferenceBackend>, _) = match ModelKind::detect(&dir)?
        {
            ModelKind::Inkling => {
                let (backend, _) = load_inkling_backend(dir, engine, Some(1), 1, ssd)?;
                let max_seq_len = backend.engine.max_seq_len;
                (Box::new(backend), max_seq_len)
            }
            ModelKind::Qwen3Moe => {
                warn_no_spec(engine.use_spec, engine.draft_steps);
                let (q, prefix, _) =
                    qwen_cli::load_for_serve(&dir, engine.qwen_options(), Some(1), ssd)?;
                let max_seq_len = q.engine.max_seq_len;
                (
                    Box::new(qwen_cli::QwenBackend::new(q, prefix, model.to_owned())?),
                    max_seq_len,
                )
            }
            ModelKind::Qwen4Moe => {
                let mut q4_opts = crate::qwen4_cli_opts(
                    engine.fp8_dense,
                    engine.use_spec,
                    &engine.drafter_choice,
                    engine.max_seq_len,
                    1,
                    &engine.mem_cfg,
                    None,
                );
                q4_opts.draft_steps = engine.draft_steps;
                q4_opts.shortlist_len = engine.shortlist_for_qwen4();
                q4_opts.no_shortlist = engine.no_shortlist;
                q4_opts.ssd_cache = ssd.clone();
                q4_opts.lora_flags = engine.lora_flags.clone();
                let (backend, max_len) =
                    crate::qwen4_cli::load_serve_backend(&dir, model.to_owned(), &q4_opts)?;
                (Box::new(backend), max_len)
            }
        };
        Transport::Direct {
            backend,
            max_seq_len,
        }
    };
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let interactive = stdin.is_terminal() && stdout.is_terminal();
    let color = stdout.is_terminal() && !options.no_color && env::var_os("NO_COLOR").is_none();
    let display = Display {
        prompt: interactive,
        color,
        animate: interactive && color,
        width: chat_width(stdout.is_terminal()),
    };
    repl(
        mode,
        options.settings,
        &mut stdin.lock(),
        &mut stdout,
        display,
    )
    .map_err(|e| e.to_string())
}

fn chat_width(is_tty: bool) -> usize {
    if is_tty {
        crossterm::terminal::size()
            .map(|(w, _)| usize::from(w))
            .unwrap_or(DEFAULT_WIDTH)
            .clamp(48, 88)
    } else {
        DEFAULT_WIDTH
    }
}

enum Transport {
    Http(HttpClient),
    Direct {
        backend: Box<dyn InferenceBackend>,
        max_seq_len: usize,
    },
}

impl Transport {
    fn base_model_id(&self) -> &str {
        match self {
            Self::Http(http) => &http.base_model,
            Self::Direct { backend, .. } => backend.model_id(),
        }
    }

    fn active_model_label(&self, selected: Option<&str>) -> String {
        let base = short_model_name(self.base_model_id());
        match selected {
            Some(sel) if !sel.is_empty() && sel != "base" && short_model_name(sel) != base => {
                format!("{base} · {}", short_model_name(sel))
            }
            _ => base,
        }
    }

    fn status_badge(&self) -> &'static str {
        match self {
            Self::Http(_) => "● CONNECTED",
            Self::Direct { .. } => "● STANDALONE",
        }
    }

    fn origin_label(&self) -> String {
        match self {
            Self::Http(http) => http.connection.endpoint.url(),
            Self::Direct { .. } => "standalone".to_owned(),
        }
    }

    fn available_models(&self) -> &[String] {
        match self {
            Self::Http(http) => &http.available_models,
            Self::Direct { .. } => &[],
        }
    }

    fn set_model(&mut self, model: Option<&str>) {
        if let Some(id) = model {
            if let Self::Http(http) = self {
                if id == "base" {
                    http.model = http.base_model.clone();
                } else {
                    http.model = id.to_owned();
                }
            }
        }
    }

    fn finish_turn(&mut self) {
        if let Self::Direct { backend, .. } = self {
            let _ = backend.after_turn();
        }
    }

    fn turn(
        &mut self,
        history: &[Value],
        settings: &Settings,
        event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        match self {
            Self::Http(http) => http.turn(history, settings, event),
            Self::Direct {
                backend,
                max_seq_len,
            } => backend.generate_stream(
                &GenerateParams {
                    requested_model: settings.model.clone(),
                    prompt: history
                        .last()
                        .and_then(|m| m["content"].as_str())
                        .unwrap_or_default()
                        .into(),
                    messages: history.to_vec(),
                    tools: None,
                    tool_choice: None,
                    is_chat: true,
                    max_tokens: settings.max_tokens.min(*max_seq_len),
                    temperature: settings.temperature,
                    top_p: settings.top_p,
                    seed: None,
                    stop: Vec::new(),
                    reasoning_effort: settings.effort,
                    image_urls: Vec::new(),
                    response_format: Default::default(),
                    refusal_guard: true,
                    choice_index: 0,
                    choice_count: 1,
                    retain_prompt: false,
                },
                event,
            ),
        }
    }
}

#[derive(Clone, Copy)]
struct Display {
    prompt: bool,
    color: bool,
    animate: bool,
    width: usize,
}

impl Default for Display {
    fn default() -> Self {
        Self {
            prompt: false,
            color: false,
            animate: false,
            width: DEFAULT_WIDTH,
        }
    }
}

#[derive(Clone)]
struct LastThought {
    text: String,
    secs: f64,
    tokens: ThoughtTokens,
}

/// A thinking-block token count: exact from the backend's tokenizer, or a
/// character-based estimate for servers that do not report one. Estimates
/// render with a leading `~` so they are never mistaken for exact counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ThoughtTokens {
    count: usize,
    exact: bool,
}

impl std::fmt::Display for ThoughtTokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let approx = if self.exact { "" } else { "~" };
        write!(f, "{approx}{} tok", self.count)
    }
}

fn short_model_name(raw: &str) -> String {
    let cleaned = display_text(raw);
    let trimmed = cleaned.trim_end_matches('/');
    Path::new(trimmed)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| trimmed.to_owned())
}

fn effort_label(effort: f32) -> Cow<'static, str> {
    if effort <= 0.0 {
        Cow::Borrowed("off")
    } else if (effort - 0.1).abs() < 1e-3 {
        Cow::Borrowed("minimal")
    } else if (effort - 0.2).abs() < 1e-3 {
        Cow::Borrowed("low")
    } else if (effort - 0.7).abs() < 1e-3 {
        Cow::Borrowed("medium")
    } else if (effort - 0.9).abs() < 1e-3 {
        Cow::Borrowed("high")
    } else if (effort - 0.99).abs() < 1e-3 {
        Cow::Borrowed("max")
    } else {
        Cow::Owned(format!("{effort:.2}"))
    }
}

// Model output can include terminal control characters. Keep the original
// text in chat history while removing controls from the display.
fn display_text(text: &str) -> Cow<'_, str> {
    let unsafe_control = |c: char| c.is_control() && !matches!(c, '\n' | '\t');
    if text.chars().any(unsafe_control) {
        return Cow::Owned(text.chars().filter(|&c| !unsafe_control(c)).collect());
    }
    Cow::Borrowed(text)
}

fn paint(text: &str, code: &str, color: bool) -> String {
    if !color || code.is_empty() || text.is_empty() {
        text.to_owned()
    } else {
        format!("\x1b[{code}m{text}\x1b[0m")
    }
}

fn dim(out: &mut impl Write, color: bool, text: &str) -> io::Result<()> {
    if color {
        write!(out, "\x1b[{MUTED}m{text}\x1b[0m")
    } else {
        write!(out, "{text}")
    }
}

fn split_line(
    width: usize,
    left: &str,
    right: &str,
    left_code: &str,
    right_code: &str,
    color: bool,
) -> String {
    let left_len = left.chars().count();
    let max_right = width.saturating_sub(left_len + 2);
    let right_clipped = clip_str(right, max_right);
    let right_len = right_clipped.chars().count();
    let gap = width.saturating_sub(left_len + right_len).max(1);
    format!(
        "{}{}{}\n",
        paint(left, left_code, color),
        " ".repeat(gap),
        paint(&right_clipped, right_code, color),
    )
}

fn clip_str(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_owned();
    }
    if max_chars == 1 {
        return "…".to_owned();
    }
    let mut out: String = text.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

fn pad_str(text: &str, width: usize) -> String {
    let clipped = clip_str(text, width);
    let pad = width.saturating_sub(clipped.chars().count());
    format!("{clipped}{}", " ".repeat(pad))
}

fn box_lines(title: &str, rows: &[String], width: usize, row_count: usize, color: bool) -> Vec<String> {
    let inner = width.saturating_sub(2).max(12);
    let head = format!("─ {title} ");
    let fill = inner.saturating_sub(head.chars().count());
    let mut lines = Vec::with_capacity(row_count + 2);
    lines.push(format!(
        "{}{}{}{}",
        paint("┌", MUTED, color),
        paint(&head, BOLD, color),
        paint(&"─".repeat(fill), MUTED, color),
        paint("┐", MUTED, color),
    ));
    for idx in 0..row_count {
        let row = rows.get(idx).map(String::as_str).unwrap_or("");
        let padded = pad_str(row, inner.saturating_sub(2));
        lines.push(format!(
            "{} {padded} {}",
            paint("│", MUTED, color),
            paint("│", MUTED, color),
        ));
    }
    lines.push(paint(&format!("└{}┘", "─".repeat(inner)), MUTED, color));
    lines
}

fn render_box(title: &str, rows: &[String], width: usize, color: bool) -> String {
    let box_w = width.saturating_sub(1).max(20);
    let mut out = String::new();
    for line in box_lines(title, rows, box_w, rows.len(), color) {
        out.push(' ');
        out.push_str(&line);
        out.push('\n');
    }
    out
}

fn render_dual_boxes(
    left_title: &str,
    left_rows: &[String],
    right_title: &str,
    right_rows: &[String],
    width: usize,
    color: bool,
) -> String {
    let usable = width.saturating_sub(1);
    if usable < 70 {
        let mut out = render_box(left_title, left_rows, width, color);
        out.push_str(&render_box(right_title, right_rows, width, color));
        return out;
    }
    let left_w = (usable - 1) / 2;
    let right_w = usable - 1 - left_w;
    let count = left_rows.len().max(right_rows.len());
    let left = box_lines(left_title, left_rows, left_w, count, color);
    let right = box_lines(right_title, right_rows, right_w, count, color);
    let mut out = String::new();
    for (l, r) in left.iter().zip(right.iter()) {
        out.push_str(&format!(" {l} {r}\n"));
    }
    out
}

fn render_banner(transport: &Transport, settings: &Settings, display: Display) -> String {
    let width = display.width.max(48);
    let model = transport.active_model_label(settings.model.as_deref());
    let summary = format!(
        "{} · effort {} · temp {} · max {}",
        transport.origin_label(),
        effort_label(settings.effort),
        settings.temperature,
        settings.max_tokens,
    );
    let mut out = String::new();
    out.push_str(&split_line(
        width,
        " BARE / CHAT",
        &model,
        &format!("1;{BLUE}"),
        BOLD,
        display.color,
    ));
    out.push_str(&split_line(
        width,
        &format!(" {}", transport.status_badge()),
        &summary,
        BLUE,
        MUTED,
        display.color,
    ));
    out.push_str(&format!(
        " {}\n",
        paint(&"─".repeat(width.saturating_sub(1)), MUTED, display.color)
    ));
    out.push_str(&format!(
        " {}\n",
        paint(
            "Type a message · \\ for multiline · /help for commands · /model switches LoRA",
            MUTED,
            display.color,
        )
    ));
    out
}

fn render_thought_block(
    out: &mut impl Write,
    thought: &LastThought,
    color: bool,
) -> io::Result<()> {
    let cleaned = display_text(&thought.text);
    let head = format!(
        "┌─ thinking · {:.1}s · {}",
        thought.secs, thought.tokens
    );
    writeln!(out, " {}", paint(&head, MUTED, color))?;
    for line in cleaned.trim_end_matches('\n').split('\n') {
        writeln!(
            out,
            " {} {}",
            paint("│", MUTED, color),
            paint(line, MUTED, color)
        )?;
    }
    writeln!(out, " {}", paint("└─", MUTED, color))
}

fn render_collapsed_thought(
    out: &mut impl Write,
    secs: f64,
    tokens: ThoughtTokens,
    color: bool,
) -> io::Result<()> {
    let arrow = paint("▸", BLUE, color);
    let body = paint(
        &format!("thought for {secs:.1}s · {tokens}  (/think to expand)"),
        MUTED,
        color,
    );
    writeln!(out, " {arrow} {body}")
}

fn reset_history(history: &mut Vec<Value>, settings: &Settings) {
    history.clear();
    if let Some(system) = &settings.system {
        history.push(json!({"role":"system","content":system}));
    }
}

fn status_notice(out: &mut impl Write, color: bool, text: &str) -> io::Result<()> {
    writeln!(
        out,
        " {} {}",
        paint("●", BLUE, color),
        paint(text, MUTED, color)
    )
}

#[allow(clippy::too_many_arguments)]
fn command(
    text: &str,
    settings: &mut Settings,
    history: &mut Vec<Value>,
    last_thought: Option<&LastThought>,
    base_model: &str,
    available_models: &[String],
    display: Display,
    out: &mut impl Write,
) -> io::Result<bool> {
    let (name, arg) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
    let arg = arg.trim();
    match name {
        "/exit" | "/quit" => return Ok(false),
        "/help" => {
            let commands = vec![
                "/model [id]    switch model/LoRA".to_owned(),
                "/think [mode]  expand or toggle".to_owned(),
                "/effort [lvl]  off|low|med|high".to_owned(),
                "/temp <n>      sampling temp".to_owned(),
                "/max-tokens    max output tokens".to_owned(),
                "/system <txt>  set/clear system".to_owned(),
                "/clear /stats  reset or toggle".to_owned(),
                "/exit (/quit)  leave bare chat".to_owned(),
            ];
            let active_model = match settings.model.as_deref() {
                Some(sel) if !sel.is_empty() && sel != "base" => {
                    format!("{} ({})", short_model_name(base_model), short_model_name(sel))
                }
                _ => format!("{} (base)", short_model_name(base_model)),
            };
            let thinking_mode = if settings.show_thinking {
                "expanded"
            } else {
                "collapsed"
            };
            let session = vec![
                format!("Model       {active_model}"),
                format!(
                    "Effort      {} ({})",
                    effort_label(settings.effort),
                    settings.effort
                ),
                format!(
                    "Temp / TopP {} / {}",
                    settings.temperature, settings.top_p
                ),
                format!("Max tokens  {}", settings.max_tokens),
                format!("Thinking    {thinking_mode}"),
                format!(
                    "Telemetry   {}",
                    if settings.stats { "on" } else { "off" }
                ),
                format!(
                    "System      {}",
                    settings.system.as_deref().unwrap_or("(unset)")
                ),
            ];
            let w = display.width.max(48);
            write!(
                out,
                "{}",
                render_dual_boxes("Commands", &commands, "Session", &session, w, display.color)
            )?;
        }
        "/think" => match arg {
            "" => {
                if let Some(thought) = last_thought {
                    render_thought_block(out, thought, display.color)?;
                } else {
                    status_notice(
                        out,
                        display.color,
                        "No reasoning in the last turn (set /effort low|medium|high, or /think always).",
                    )?;
                }
            }
            "always" | "on" | "show" | "open" | "expand" => {
                settings.show_thinking = true;
                status_notice(out, display.color, "Thinking display expanded")?;
            }
            "collapse" | "collapsed" | "off" | "hide" => {
                settings.show_thinking = false;
                status_notice(out, display.color, "Thinking display collapsed")?;
            }
            _ => writeln!(out, "Usage /think [always|collapse]")?,
        },
        "/effort" => match if arg.is_empty() {
            Ok(settings.effort)
        } else {
            parse_reasoning_effort_str(arg)
        } {
            Ok(effort) => {
                settings.effort = effort;
                status_notice(
                    out,
                    display.color,
                    &format!("Reasoning effort {} ({effort})", effort_label(effort)),
                )?;
            }
            Err(e) => writeln!(out, "{e}")?,
        },
        "/temp" => match temperature(arg) {
            Ok(n) => {
                settings.temperature = n;
                status_notice(out, display.color, &format!("Temperature {n}"))?;
            }
            Err(e) => writeln!(out, "{e}")?,
        },
        "/max-tokens" => match max_tokens(arg) {
            Ok(n) => {
                settings.max_tokens = n;
                status_notice(out, display.color, &format!("Max tokens {n}"))?;
            }
            Err(e) => writeln!(out, "{e}")?,
        },
        "/system" if !arg.is_empty() => {
            settings.system = (arg != "clear").then(|| arg.to_owned());
            reset_history(history, settings);
            status_notice(
                out,
                display.color,
                &format!(
                    "System prompt {}. Conversation cleared.",
                    if settings.system.is_some() {
                        "set"
                    } else {
                        "cleared"
                    }
                ),
            )?;
        }
        "/system" => writeln!(out, "Usage /system <text|clear>")?,
        "/clear" | "/reset" => {
            reset_history(history, settings);
            status_notice(out, display.color, "Conversation cleared.")?;
        }
        "/stats" => {
            settings.stats = !settings.stats;
            status_notice(
                out,
                display.color,
                &format!("Stats {}", if settings.stats { "on" } else { "off" }),
            )?;
        }
        "/model" => {
            if arg.is_empty() {
                let active_raw = settings.model.as_deref().unwrap_or("(base)");
                if available_models.is_empty() {
                    status_notice(out, display.color, &format!("Active model {active_raw}"))?;
                } else {
                    let active_effective = match settings.model.as_deref() {
                        Some(m) if m != "base" => m,
                        _ => base_model,
                    };
                    let rows: Vec<String> = available_models
                        .iter()
                        .map(|id| {
                            let is_active = id == active_effective;
                            let mark = if is_active { "●" } else { "○" };
                            let role = if id == base_model { "base" } else { "LoRA" };
                            format!("{mark} {:<32} {role}", short_model_name(id))
                        })
                        .collect();
                    write!(
                        out,
                        "{}",
                        render_box(
                            &format!("Models & LoRA adapters (Active model {active_raw})"),
                            &rows,
                            display.width.max(48),
                            display.color,
                        )
                    )?;
                }
            } else {
                settings.model = Some(arg.to_owned());
                status_notice(out, display.color, &format!("Switched to model {arg}"))?;
            }
        }
        _ => writeln!(out, "Unknown command {name}. Enter /help for commands.")?,
    }
    out.flush()?;
    Ok(true)
}

fn read_prompt(
    input: &mut impl BufRead,
    out: &mut impl Write,
    display: Display,
    on_prompt_visible: &mut dyn FnMut(),
) -> io::Result<Option<String>> {
    let mut text = String::new();
    let mut line = String::new();
    loop {
        if display.prompt {
            if text.is_empty() {
                write!(out, "\n {} ", paint("❯", &format!("1;{BLUE}"), display.color))?;
            } else {
                write!(out, " {} ", paint("·", MUTED, display.color))?;
            }
            out.flush()?;
        }
        if text.is_empty() {
            on_prompt_visible();
        }
        line.clear();
        if input.read_line(&mut line)? == 0 {
            return Ok((!text.is_empty()).then_some(text));
        }
        let line = line.trim_end_matches(['\n', '\r']);
        if let Some(part) = line.strip_suffix('\\') {
            text.push_str(part);
            text.push('\n');
        } else {
            text.push_str(line);
            return Ok(Some(text));
        }
    }
}

#[derive(Clone, Copy)]
enum SpinPhase {
    Prefilling,
    Thinking { started: Instant, tokens: ThoughtTokens },
    Stopped,
}

struct SpinShared {
    phase: SpinPhase,
    turn_start: Instant,
}

struct TurnSpinner {
    shared: Arc<(Mutex<SpinShared>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl TurnSpinner {
    fn start(animate: bool, turn_start: Instant) -> Self {
        let shared = Arc::new((
            Mutex::new(SpinShared {
                phase: if animate {
                    SpinPhase::Prefilling
                } else {
                    SpinPhase::Stopped
                },
                turn_start,
            }),
            Condvar::new(),
        ));
        if !animate {
            return Self {
                shared,
                worker: None,
            };
        }
        let thread_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("bare-chat-spin".into())
            .spawn(move || {
                let (lock, cvar) = &*thread_shared;
                let mut frame_idx = 0_usize;
                let mut guard = lock.lock().unwrap();
                loop {
                    match guard.phase {
                        SpinPhase::Stopped => break,
                        SpinPhase::Prefilling => {
                            let secs = guard.turn_start.elapsed().as_secs_f64();
                            let glyph = SPINNER_FRAMES[frame_idx % SPINNER_FRAMES.len()];
                            let mut stdout = io::stdout();
                            let _ = write!(
                                stdout,
                                "\r\x1b[2K \x1b[{BLUE}m{glyph}\x1b[0m \x1b[{MUTED}mprefilling · {secs:.1}s\x1b[0m"
                            );
                            let _ = stdout.flush();
                        }
                        SpinPhase::Thinking { started, tokens } => {
                            let secs = started.elapsed().as_secs_f64();
                            let glyph = SPINNER_FRAMES[frame_idx % SPINNER_FRAMES.len()];
                            let mut stdout = io::stdout();
                            let _ = write!(
                                stdout,
                                "\r\x1b[2K \x1b[{BLUE}m{glyph}\x1b[0m \x1b[{MUTED}mthinking · {secs:.1}s · {tokens}\x1b[0m"
                            );
                            let _ = stdout.flush();
                        }
                    }
                    frame_idx = frame_idx.wrapping_add(1);
                    let (next, _) = cvar.wait_timeout(guard, SPINNER_TICK).unwrap();
                    guard = next;
                }
            })
            .ok();
        Self { shared, worker }
    }

    fn set_thinking(&self, started: Instant, tokens: ThoughtTokens) {
        let (lock, cvar) = &*self.shared;
        let mut guard = lock.lock().unwrap();
        if !matches!(guard.phase, SpinPhase::Stopped) {
            let was_prefill = matches!(guard.phase, SpinPhase::Prefilling);
            guard.phase = SpinPhase::Thinking { started, tokens };
            if was_prefill {
                cvar.notify_one();
            }
        }
    }

    fn stop_and_clear(&mut self, out: &mut impl Write) -> io::Result<()> {
        let had_worker = self.worker.is_some();
        {
            let (lock, cvar) = &*self.shared;
            let mut guard = lock.lock().unwrap();
            guard.phase = SpinPhase::Stopped;
            cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        if had_worker {
            write!(out, "\r\x1b[2K")?;
            out.flush()?;
        }
        Ok(())
    }
}

impl Drop for TurnSpinner {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.shared;
        if let Ok(mut guard) = lock.lock() {
            guard.phase = SpinPhase::Stopped;
            cvar.notify_all();
        }
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

#[derive(Default)]
struct FenceStream {
    at_line_start: bool,
    in_code_block: bool,
    pending: String,
}

impl FenceStream {
    fn new() -> Self {
        Self {
            at_line_start: true,
            in_code_block: false,
            pending: String::new(),
        }
    }

    fn push(&mut self, text: &str, width: usize, color: bool, out: &mut impl Write) -> io::Result<()> {
        if !color {
            return write!(out, "{text}");
        }
        for ch in text.chars() {
            if !self.pending.is_empty() {
                if ch == '\n' {
                    if let Some(lang) = parse_fence_line(&self.pending) {
                        if !self.in_code_block {
                            self.in_code_block = true;
                            write_fence_rule(out, lang, width)?;
                        } else {
                            self.in_code_block = false;
                            write_fence_rule(out, "", width)?;
                        }
                    } else {
                        writeln!(out, "{}", self.pending)?;
                    }
                    self.pending.clear();
                    self.at_line_start = true;
                } else {
                    self.pending.push(ch);
                    if !could_be_fence_prefix(&self.pending) {
                        write!(out, "{}", self.pending)?;
                        self.pending.clear();
                        self.at_line_start = false;
                    }
                }
            } else if self.at_line_start {
                if ch == '\n' {
                    writeln!(out)?;
                } else if ch == ' ' || ch == '`' {
                    self.pending.push(ch);
                } else {
                    write!(out, "{ch}")?;
                    self.at_line_start = false;
                }
            } else {
                write!(out, "{ch}")?;
                if ch == '\n' {
                    self.at_line_start = true;
                }
            }
        }
        Ok(())
    }

    fn finish(&mut self, width: usize, color: bool, out: &mut impl Write) -> io::Result<()> {
        if !color {
            return Ok(());
        }
        if !self.pending.is_empty() {
            if self.in_code_block && parse_fence_line(&self.pending).is_some() {
                self.in_code_block = false;
                write_fence_rule(out, "", width)?;
                self.at_line_start = true;
            } else {
                write!(out, "{}", self.pending)?;
                self.at_line_start = false;
            }
            self.pending.clear();
        }
        if self.in_code_block {
            if !self.at_line_start {
                writeln!(out)?;
            }
            self.in_code_block = false;
            write_fence_rule(out, "", width)?;
            self.at_line_start = true;
        }
        Ok(())
    }
}

fn could_be_fence_prefix(s: &str) -> bool {
    let leading_spaces = s.bytes().take_while(|&b| b == b' ').count();
    if leading_spaces > 3 {
        return false;
    }
    let rest = &s[leading_spaces..];
    if rest.is_empty() {
        return true;
    }
    let ticks = rest.bytes().take_while(|&b| b == b'`').count();
    if ticks == 0 {
        return false;
    }
    let after = &rest[ticks..];
    if ticks < 3 {
        return after.is_empty();
    }
    after.len() <= 32 && !after.contains('`')
}

fn parse_fence_line(s: &str) -> Option<&str> {
    let leading_spaces = s.bytes().take_while(|&b| b == b' ').count();
    if leading_spaces > 3 {
        return None;
    }
    let rest = &s[leading_spaces..];
    let ticks = rest.bytes().take_while(|&b| b == b'`').count();
    if ticks < 3 {
        return None;
    }
    let after = rest[ticks..].trim();
    (!after.contains('`')).then_some(after)
}

fn write_fence_rule(out: &mut impl Write, lang: &str, width: usize) -> io::Result<()> {
    let total = width.saturating_sub(2).max(20);
    if lang.is_empty() {
        writeln!(out, "\x1b[{MUTED}m{}\x1b[0m", "─".repeat(total))
    } else {
        let head = format!("── {lang} ");
        let tail = total.saturating_sub(head.chars().count());
        writeln!(out, "\x1b[{MUTED}m{head}{}\x1b[0m", "─".repeat(tail))
    }
}

fn repl(
    mut transport: Transport,
    mut settings: Settings,
    input: &mut impl BufRead,
    out: &mut impl Write,
    display: Display,
) -> io::Result<()> {
    write!(out, "{}", render_banner(&transport, &settings, display))?;
    out.flush()?;
    let mut history = Vec::new();
    let mut last_thought: Option<LastThought> = None;
    reset_history(&mut history, &settings);
    while let Some(prompt) = read_prompt(input, out, display, &mut || {
        transport.finish_turn();
    })? {
        if prompt.trim().is_empty() {
            continue;
        }
        if prompt.starts_with('/') && !prompt.contains('\n') {
            let base = transport.base_model_id().to_owned();
            let models = transport.available_models().to_vec();
            if !command(
                &prompt,
                &mut settings,
                &mut history,
                last_thought.as_ref(),
                &base,
                &models,
                display,
                out,
            )? {
                break;
            }
            transport.set_model(settings.model.as_deref());
            continue;
        }

        if display.prompt {
            writeln!(out)?;
        }
        history.push(json!({"role":"user","content":prompt}));
        let start = Instant::now();
        let model_badge = transport.active_model_label(settings.model.as_deref());
        let mut spinner = TurnSpinner::start(display.animate, start);
        let mut turn = TurnOutput::new(&model_badge, settings.show_thinking, display);
        let result = transport.turn(&history, &settings, &mut |event| {
            match turn.event(event, &mut spinner, out, start) {
                Ok(()) => true,
                Err(e) => {
                    turn.error = Some(e);
                    false
                }
            }
        });
        spinner.stop_and_clear(out)?;
        if let Some(error) = turn.error.take() {
            return Err(error);
        }
        // The final usage count is authoritative over any live count.
        if let Some(exact) = result.as_ref().ok().and_then(|stats| stats.reasoning_tokens) {
            turn.exact_reasoning_tokens = Some(exact);
        }
        turn.finish(out, start)?;
        match result {
            Ok(stats) => {
                last_thought = (!turn.reasoning.is_empty()).then(|| LastThought {
                    text: turn.reasoning.clone(),
                    secs: turn.reasoning_secs(start),
                    tokens: turn.reasoning_tokens(),
                });
                let mut assistant = json!({"role":"assistant","content":turn.content});
                if !turn.reasoning.is_empty() {
                    assistant["reasoning_content"] = json!(turn.reasoning);
                }
                history.push(assistant);
                if settings.stats {
                    render_turn_stats(out, &turn, &stats, start.elapsed(), display.color)?;
                }
            }
            Err(e) => {
                history.pop();
                writeln!(
                    out,
                    " {} Turn failed: {}",
                    paint("!", "31", display.color),
                    display_text(&e)
                )?;
            }
        }
        out.flush()?;
    }
    transport.finish_turn();
    Ok(())
}

fn render_turn_stats(
    out: &mut impl Write,
    turn: &TurnOutput,
    stats: &GenerateStats,
    elapsed: Duration,
    color: bool,
) -> io::Result<()> {
    let elapsed_secs = elapsed.as_secs_f64();
    // Prefer the client's true wall-clock stopwatch to first visible token so
    // server queue wait or SSD restore latency is never hidden from TTFT.
    let client_ttft_ms = turn.first_token_ms.or(stats.ttft_ms);
    let queue_ms = match (turn.first_token_ms, stats.ttft_ms) {
        (Some(client_ms), Some(server_ms)) if client_ms - server_ms >= 50.0 => {
            Some(client_ms - server_ms)
        }
        _ => None,
    };
    // The engine's decode rate is authoritative: the client stopwatch only
    // brackets visible chunks, so it misses stripped `<think>`/`</think>` tags
    // and the final EOS step that `completion_tokens` still counts, which
    // inflates tok/s on short replies. Use the stopwatch only for servers
    // that do not report `usage.decode_tok_s`.
    let decode_speed = stats
        .decode_tok_s
        .filter(|v| v.is_finite() && *v > 0.0)
        .or_else(|| match (turn.first_token_ms, turn.last_token_ms) {
            (Some(first_ms), Some(last_ms))
                if stats.completion_tokens > 1 && last_ms > first_ms + 2.0 =>
            {
                Some((stats.completion_tokens - 1) as f64 / ((last_ms - first_ms) * 1e-3))
            }
            _ => None,
        });
    let e2e_speed = stats.completion_tokens as f64 / elapsed_secs.max(f64::EPSILON);
    let primary_speed = match decode_speed {
        Some(dec) if stats.completion_tokens > 1 => format!("{dec:.1} tok/s"),
        _ => format!("{e2e_speed:.1} tok/s"),
    };
    let ttft = match (client_ttft_ms, queue_ms) {
        (Some(ms), Some(q)) => format!("{ms:.0}ms (queued {q:.0}ms)"),
        (Some(ms), None) => format!("{ms:.0}ms"),
        (None, _) => "—".into(),
    };
    let mut rest = format!(
        " · {} tok · TTFT {ttft} · {} reused",
        stats.completion_tokens, stats.cached_tokens
    );
    if let Some(accept) = stats.accept_rate_pct.filter(|v| v.is_finite() && *v > 0.0) {
        rest.push_str(&format!(" · {accept:.1}% accept"));
    }
    rest.push_str(&format!(" · {elapsed_secs:.2}s"));

    writeln!(
        out,
        " {}{}{}",
        paint("── ", MUTED, color),
        paint(&primary_speed, BLUE, color),
        paint(&rest, MUTED, color),
    )
}

struct TurnOutput {
    model_badge: String,
    show_thinking: bool,
    display: Display,
    content: String,
    reasoning: String,
    reasoning_chunks: usize,
    /// Exact thinking-block tokens from the backend (live or final usage).
    exact_reasoning_tokens: Option<usize>,
    reasoning_started: Option<Instant>,
    reasoning_ended_ms: Option<f64>,
    thought_header_printed: bool,
    thought_closed: bool,
    thought_at_line_start: bool,
    assistant_header_printed: bool,
    fences: FenceStream,
    first_token_ms: Option<f64>,
    last_token_ms: Option<f64>,
    error: Option<io::Error>,
}

impl TurnOutput {
    fn new(model_badge: &str, show_thinking: bool, display: Display) -> Self {
        Self {
            model_badge: model_badge.to_owned(),
            show_thinking,
            display,
            content: String::new(),
            reasoning: String::new(),
            reasoning_chunks: 0,
            exact_reasoning_tokens: None,
            reasoning_started: None,
            reasoning_ended_ms: None,
            thought_header_printed: false,
            thought_closed: false,
            thought_at_line_start: true,
            assistant_header_printed: false,
            fences: FenceStream::new(),
            first_token_ms: None,
            last_token_ms: None,
            error: None,
        }
    }

    fn approx_reasoning_tokens(&self) -> usize {
        let by_chars = self.reasoning.chars().count().div_ceil(4);
        self.reasoning_chunks.max(by_chars)
    }

    /// Exact when the backend reported a count, otherwise a marked estimate.
    fn reasoning_tokens(&self) -> ThoughtTokens {
        match self.exact_reasoning_tokens {
            Some(count) => ThoughtTokens { count, exact: true },
            None => ThoughtTokens { count: self.approx_reasoning_tokens(), exact: false },
        }
    }

    fn reasoning_secs(&self, turn_start: Instant) -> f64 {
        match (self.reasoning_started, self.reasoning_ended_ms) {
            (Some(started), Some(end_ms)) => {
                let start_ms = started.saturating_duration_since(turn_start).as_secs_f64() * 1e3;
                ((end_ms - start_ms) * 1e-3).max(0.0)
            }
            (Some(started), None) => started.elapsed().as_secs_f64(),
            _ => 0.0,
        }
    }

    fn close_reasoning(&mut self, spinner: &mut TurnSpinner, out: &mut impl Write, start: Instant) -> io::Result<()> {
        if self.reasoning.is_empty() || self.thought_closed {
            return Ok(());
        }
        self.thought_closed = true;
        spinner.stop_and_clear(out)?;
        if self.show_thinking {
            if !self.thought_at_line_start {
                writeln!(out)?;
            }
            writeln!(out, " {}", paint("└─", MUTED, self.display.color))?;
        } else {
            render_collapsed_thought(
                out,
                self.reasoning_secs(start),
                self.reasoning_tokens(),
                self.display.color,
            )?;
        }
        writeln!(out)
    }

    fn event(
        &mut self,
        event: StreamEvent,
        spinner: &mut TurnSpinner,
        out: &mut impl Write,
        start: Instant,
    ) -> io::Result<()> {
        match event {
            StreamEvent::ReasoningTokens(count) => {
                self.exact_reasoning_tokens = Some(count);
                // The closing `</think>` count can land after the last text.
                if let Some(started) = self.reasoning_started {
                    if !self.show_thinking && !self.thought_closed {
                        spinner.set_thinking(started, self.reasoning_tokens());
                    }
                }
                return Ok(());
            }
            StreamEvent::Reasoning(chunk) if !chunk.is_empty() => {
                let now_ms = start.elapsed().as_secs_f64() * 1e3;
                self.first_token_ms.get_or_insert(now_ms);
                self.last_token_ms = Some(now_ms);
                self.reasoning_ended_ms = Some(now_ms);
                let started = *self.reasoning_started.get_or_insert_with(Instant::now);
                self.reasoning_chunks += 1;
                self.reasoning.push_str(&chunk);
                if self.show_thinking {
                    spinner.stop_and_clear(out)?;
                    if !self.thought_header_printed {
                        self.thought_header_printed = true;
                        writeln!(out, " {}", paint("┌─ thinking", MUTED, self.display.color))?;
                        self.thought_at_line_start = true;
                    }
                    for ch in display_text(&chunk).chars() {
                        if self.thought_at_line_start {
                            write!(out, " {} ", paint("│", MUTED, self.display.color))?;
                            self.thought_at_line_start = false;
                        }
                        if ch == '\n' {
                            writeln!(out)?;
                            self.thought_at_line_start = true;
                        } else {
                            dim(out, self.display.color, &ch.to_string())?;
                        }
                    }
                    out.flush()?;
                } else {
                    spinner.set_thinking(started, self.reasoning_tokens());
                    return Ok(());
                }
            }
            StreamEvent::Content(chunk) if !chunk.is_empty() => {
                let now_ms = start.elapsed().as_secs_f64() * 1e3;
                self.first_token_ms.get_or_insert(now_ms);
                self.last_token_ms = Some(now_ms);
                spinner.stop_and_clear(out)?;
                if !self.reasoning.is_empty() && !self.thought_closed {
                    self.close_reasoning(spinner, out, start)?;
                }
                if !self.assistant_header_printed {
                    self.assistant_header_printed = true;
                    writeln!(
                        out,
                        " {} {}",
                        paint("◆", BLUE, self.display.color),
                        paint(&self.model_badge, BOLD, self.display.color)
                    )?;
                }
                self.content.push_str(&chunk);
                let cleaned = display_text(&chunk);
                self.fences
                    .push(&cleaned, self.display.width, self.display.color, out)?;
                out.flush()?;
            }
            _ => return Ok(()),
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut impl Write, start: Instant) -> io::Result<()> {
        if !self.reasoning.is_empty() && !self.thought_closed {
            self.thought_closed = true;
            if self.show_thinking {
                if !self.thought_at_line_start {
                    writeln!(out)?;
                }
                writeln!(out, " {}", paint("└─", MUTED, self.display.color))?;
            } else {
                // If no answer content arrived (e.g. max_tokens reached mid-thought or an
                // adapter omitted `</think>`), show the reasoning block directly so the user
                // is never left with an empty turn.
                let thought = LastThought {
                    text: self.reasoning.clone(),
                    secs: self.reasoning_secs(start),
                    tokens: self.reasoning_tokens(),
                };
                render_thought_block(out, &thought, self.display.color)?;
            }
        }
        self.fences
            .finish(self.display.width, self.display.color, out)?;
        if !self.content.is_empty() && !self.content.ends_with('\n') {
            writeln!(out)?;
        }
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Endpoint {
    host: String,
    port: u16,
    authority: String,
}

impl Endpoint {
    fn parse(url: &str) -> Result<Self, String> {
        let invalid = || {
            "expected an HTTP URL such as http://127.0.0.1:8080 or http://[::1]:8080/v1".to_owned()
        };
        let rest = url.strip_prefix("http://").ok_or_else(invalid)?;
        let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
        if !matches!(path, "" | "v1" | "v1/") {
            return Err(invalid());
        }
        let (host, port) = if let Some(v6) = authority.strip_prefix('[') {
            let (host, port) = v6.split_once(']').ok_or_else(invalid)?;
            host.parse::<Ipv6Addr>().map_err(|_| invalid())?;
            let port = if port.is_empty() {
                None
            } else {
                Some(port.strip_prefix(':').ok_or_else(invalid)?)
            };
            (host, port)
        } else {
            let (host, port) = authority
                .split_once(':')
                .map_or((authority, None), |(host, port)| (host, Some(port)));
            if host.is_empty()
                || !host
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'-' | b'_'))
            {
                return Err(invalid());
            }
            (host, port)
        };
        let port = match port {
            Some(port) => port
                .parse::<u16>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(invalid)?,
            None => 80,
        };
        Ok(Self {
            host: host.to_owned(),
            port,
            authority: authority.to_owned(),
        })
    }

    fn url(&self) -> String {
        format!("http://{}", self.authority)
    }

    fn socket(&self, read_timeout: Duration, write_timeout: Duration) -> io::Result<TcpStream> {
        let addresses = (self.host.as_str(), self.port).to_socket_addrs()?;
        let mut error = io::Error::new(io::ErrorKind::AddrNotAvailable, "host has no addresses");
        for addr in addresses {
            match TcpStream::connect_timeout(&addr, read_timeout.min(Duration::from_secs(3))) {
                Ok(socket) => {
                    socket.set_read_timeout(Some(read_timeout))?;
                    socket.set_write_timeout(Some(write_timeout))?;
                    return Ok(socket);
                }
                Err(e) => error = e,
            }
        }
        Err(error)
    }
}

pub(crate) struct HttpConnection {
    endpoint: Endpoint,
    api_key: Option<String>,
    read_timeout: Duration,
    write_timeout: Duration,
}

impl HttpConnection {
    pub(crate) fn new(
        url: &str,
        api_key: Option<String>,
        read_timeout: Duration,
        write_timeout: Duration,
    ) -> Result<Self, String> {
        if api_key
            .as_ref()
            .is_some_and(|key| key.bytes().any(|c| c.is_ascii_control()))
        {
            return Err("API key contains an invalid HTTP header character".into());
        }
        Ok(Self {
            endpoint: Endpoint::parse(url)?,
            api_key: api_key.filter(|key| !key.is_empty()),
            read_timeout,
            write_timeout,
        })
    }

    pub(crate) fn get_json(&self, path: &str) -> Result<Value, String> {
        self.request("GET", path, None)?.json()
    }

    fn request(&self, method: &str, path: &str, json: Option<&Value>) -> Result<Body, String> {
        let mut socket = self
            .endpoint
            .socket(self.read_timeout, self.write_timeout)
            .map_err(|e| e.to_string())?;
        let body = json.map(Value::to_string);
        let write = (|| -> io::Result<()> {
            write!(
                socket,
                "{method} {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n",
                self.endpoint.authority
            )?;
            if let Some(key) = &self.api_key {
                write!(socket, "Authorization: Bearer {key}\r\n")?;
            }
            if let Some(body) = &body {
                write!(socket, "Content-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\n\r\n{body}", body.len())?;
            } else {
                write!(socket, "Accept: application/json\r\n\r\n")?;
            }
            socket.flush()
        })();
        write.map_err(|e| e.to_string())?;

        let mut reader = BufReader::new(socket);
        let mut line = String::new();
        bounded_line(&mut reader, &mut line).map_err(|e| e.to_string())?;
        let mut status_line = line.split_whitespace();
        let version = status_line.next();
        let status: u16 = status_line
            .next()
            .and_then(|code| code.parse().ok())
            .filter(|_| matches!(version, Some("HTTP/1.0" | "HTTP/1.1")))
            .ok_or("invalid HTTP status line")?;
        let mut length = None;
        let mut chunked = false;
        let mut total_header_bytes = line.len();
        loop {
            let n = bounded_line(&mut reader, &mut line).map_err(|e| e.to_string())?;
            total_header_bytes += n;
            if n == 0 || total_header_bytes > 64 * 1024 {
                return Err("truncated or oversized HTTP response headers".into());
            }
            let header = line.trim_end_matches(['\r', '\n']);
            if header.is_empty() {
                break;
            }
            let (name, value) = header
                .split_once(':')
                .ok_or("invalid HTTP response header")?;
            if name.eq_ignore_ascii_case("content-length") {
                let n = value
                    .trim()
                    .parse()
                    .map_err(|_| "invalid HTTP content length")?;
                if length.replace(n).is_some_and(|previous| previous != n) {
                    return Err("conflicting HTTP content lengths".into());
                }
            } else if name.eq_ignore_ascii_case("transfer-encoding") {
                if !value.trim().eq_ignore_ascii_case("chunked") || chunked {
                    return Err("unsupported HTTP transfer encoding".into());
                }
                chunked = true;
            }
        }
        let framing = if chunked {
            Framing::Chunked {
                remaining: 0,
                need_crlf: false,
                done: false,
            }
        } else if let Some(n) = length {
            Framing::Length(n)
        } else {
            Framing::Close
        };
        let mut body = Body { reader, framing };
        if !(200..300).contains(&status) {
            let details = body.json().ok();
            let details = details.as_ref().and_then(|v| error_message(&v["error"]));
            return Err(details.map_or_else(
                || format!("HTTP {status}"),
                |message| format!("HTTP {status}: {message}"),
            ));
        }
        Ok(body)
    }

    pub(crate) fn endpoint_url(&self) -> String {
        self.endpoint.url()
    }

    pub(crate) fn post(&self, path: &str, json: &Value) -> Result<Body, String> {
        self.request("POST", path, Some(json))
    }
}

struct HttpClient {
    connection: HttpConnection,
    base_model: String,
    model: String,
    available_models: Vec<String>,
}

impl HttpClient {
    fn connect(url: &str, api_key: Option<String>, model: Option<String>) -> Result<Self, String> {
        let connection = HttpConnection::new(
            url,
            api_key,
            Duration::from_secs(120),
            Duration::from_secs(15),
        )?;
        let mut response = connection.request("GET", "/v1/models", None).map_err(|e| {
            format!("Could not connect to {} ({e}). Start bare serve <model> or run bare chat <model_dir_or_hf_repo> directly.", connection.endpoint.url())
        })?;
        let response = response.json()?;
        let available_models: Vec<String> = response["data"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| {
                        item["id"]
                            .as_str()
                            .filter(|id| !id.is_empty())
                            .map(str::to_owned)
                    })
                    .collect()
            })
            .unwrap_or_default();
        let discovered = available_models.first().cloned();
        let active = model
            .or_else(|| discovered.clone())
            .filter(|id| !id.is_empty())
            .ok_or("no model ID found at /v1/models; specify --model <id>")?;
        let base_model = discovered.unwrap_or_else(|| active.clone());
        Ok(Self {
            connection,
            base_model,
            model: active,
            available_models,
        })
    }

    fn turn(
        &self,
        history: &[Value],
        settings: &Settings,
        event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        let request = json!({
            "model":self.model, "messages":history, "stream":true,
            "stream_options":{"include_usage":true},
            "temperature":settings.temperature, "top_p":settings.top_p,
            "reasoning_effort":settings.effort, "max_tokens":settings.max_tokens,
        });
        let body = self
            .connection
            .request("POST", "/v1/chat/completions", Some(&request))?;
        parse_sse(&mut BufReader::new(body), event)
    }
}

fn error_message(error: &Value) -> Option<&str> {
    error.as_str().or_else(|| error["message"].as_str())
}

fn bounded_line(reader: &mut impl BufRead, line: &mut String) -> io::Result<usize> {
    const LIMIT: usize = 1024 * 1024;
    line.clear();
    let n = reader.take((LIMIT + 1) as u64).read_line(line)?;
    if n > LIMIT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "oversized HTTP line",
        ));
    }
    Ok(n)
}

pub(crate) struct Body {
    reader: BufReader<TcpStream>,
    framing: Framing,
}

enum Framing {
    Close,
    Length(u64),
    Chunked {
        remaining: u64,
        need_crlf: bool,
        done: bool,
    },
}

impl Body {
    fn json(&mut self) -> Result<Value, String> {
        const LIMIT: u64 = 1024 * 1024;
        let mut bytes = Vec::new();
        self.take(LIMIT + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.len() as u64 > LIMIT {
            return Err("oversized HTTP JSON response".into());
        }
        serde_json::from_slice(&bytes).map_err(|e| format!("invalid HTTP JSON response: {e}"))
    }
}

impl Read for Body {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        if bytes.is_empty() {
            return Ok(0);
        }
        let remaining = match &mut self.framing {
            Framing::Close => return self.reader.read(bytes),
            Framing::Length(remaining) => remaining,
            Framing::Chunked {
                remaining,
                need_crlf,
                done,
            } => {
                if *done {
                    return Ok(0);
                }
                if *remaining == 0 {
                    if *need_crlf {
                        let mut delimiter = [0; 2];
                        self.reader.read_exact(&mut delimiter)?;
                        if delimiter != *b"\r\n" {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "invalid HTTP chunk delimiter",
                            ));
                        }
                    }
                    let mut line = String::new();
                    bounded_line(&mut self.reader, &mut line)?;
                    let size = line.split(';').next().unwrap_or("").trim();
                    *remaining = u64::from_str_radix(size, 16).map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidData, "invalid HTTP chunk length")
                    })?;
                    if *remaining == 0 {
                        *done = true;
                        return Ok(0);
                    }
                    *need_crlf = true;
                }
                remaining
            }
        };
        if *remaining == 0 {
            return Ok(0);
        }
        let limit = bytes
            .len()
            .min(usize::try_from(*remaining).unwrap_or(usize::MAX));
        let n = self.reader.read(&mut bytes[..limit])?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated HTTP response body",
            ));
        }
        *remaining -= n as u64;
        Ok(n)
    }
}

pub(crate) fn next_sse_payload(
    reader: &mut impl BufRead,
    line: &mut String,
    data: &mut String,
) -> Result<Option<Value>, String> {
    loop {
        if bounded_line(reader, line).map_err(|e| e.to_string())? == 0 {
            return Err("stream closed before [DONE]".into());
        }
        let trimmed = line.trim_end_matches(['\r', '\n']).to_owned();
        if let Some(value) = trimmed.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(value.strip_prefix(' ').unwrap_or(value));
            if data.len() > 1024 * 1024 {
                return Err("oversized SSE frame".into());
            }
            continue;
        }
        if !trimmed.is_empty() || data.is_empty() {
            continue;
        }
        let frame = std::mem::take(data);
        if frame.trim() == "[DONE]" {
            return Ok(None);
        }
        let payload: Value =
            serde_json::from_str(&frame).map_err(|e| format!("invalid SSE data: {e}"))?;
        if !payload["error"].is_null() {
            return Err(error_message(&payload["error"])
                .unwrap_or("server returned an SSE error")
                .to_owned());
        }
        return Ok(Some(payload));
    }
}

fn parse_sse(
    reader: &mut impl BufRead,
    event: &mut dyn FnMut(StreamEvent) -> bool,
) -> Result<GenerateStats, String> {
    let mut stats = GenerateStats::default();
    let mut line = String::new();
    let mut data = String::new();
    loop {
        match next_sse_payload(reader, &mut line, &mut data)? {
            None => return Ok(stats),
            Some(payload) => {
                if !apply_sse_payload(&payload, &mut stats, event) {
                    return Ok(stats);
                }
            }
        }
    }
}

fn apply_sse_payload(
    payload: &Value,
    stats: &mut GenerateStats,
    event: &mut dyn FnMut(StreamEvent) -> bool,
) -> bool {
    let choice = &payload["choices"][0];
    let delta = &choice["delta"];
    // bare serve's running thinking-token count precedes the text it covers.
    if let Some(count) = delta["reasoning_tokens"].as_u64() {
        if !event(StreamEvent::ReasoningTokens(count as usize)) {
            return false;
        }
    }
    if let Some(reasoning) = delta["reasoning_content"].as_str() {
        if !event(StreamEvent::Reasoning(reasoning.to_owned())) {
            return false;
        }
    }
    if let Some(content) = delta["content"].as_str() {
        if !event(StreamEvent::Content(content.to_owned())) {
            return false;
        }
    }
    if let Some(reason) = choice["finish_reason"].as_str() {
        stats.finish_reason = reason.to_owned();
    }
    let usage = &payload["usage"];
    if let Some(count) = usage["prompt_tokens"].as_u64() {
        stats.prompt_tokens = count as usize;
    }
    if let Some(count) = usage["completion_tokens"].as_u64() {
        stats.completion_tokens = count as usize;
    }
    if let Some(count) = usage["prompt_tokens_details"]["cached_tokens"].as_u64() {
        stats.cached_tokens = count as usize;
    }
    if let Some(dps) = usage["decode_tok_s"].as_f64() {
        stats.decode_tok_s = Some(dps);
    }
    if let Some(ttft) = usage["ttft_ms"].as_f64() {
        stats.ttft_ms = Some(ttft);
    }
    if let Some(accept) = usage["accept_rate_pct"].as_f64() {
        stats.accept_rate_pct = Some(accept);
    }
    if let Some(mean_k) = usage["mean_k"].as_f64() {
        stats.mean_k = Some(mean_k);
    }
    if let Some(count) = usage["completion_tokens_details"]["reasoning_tokens"].as_u64() {
        stats.reasoning_tokens = Some(count as usize);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::mpsc;

    struct Mock(mpsc::Sender<GenerateParams>);

    impl InferenceBackend for Mock {
        fn model_id(&self) -> &str {
            "fixture-model"
        }

        fn generate_stream(
            &mut self,
            params: &GenerateParams,
            event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            self.0.send(params.clone()).unwrap();
            if params.prompt == "fail this turn" {
                event(StreamEvent::Content("partial".into()));
                return Err("fixture stream error".into());
            }
            event(StreamEvent::Start {
                prompt_tokens: 100,
                cached_tokens: 18,
            });
            event(StreamEvent::Reasoning("Think".into()));
            event(StreamEvent::Reasoning(" it through.".into()));
            event(StreamEvent::Content("Answer".into()));
            event(StreamEvent::Content(" ✓".into()));
            Ok(GenerateStats {
                prompt_tokens: 100,
                completion_tokens: 5,
                cached_tokens: 18,
                accept_rate_pct: Some(88.5),
                finish_reason: "stop".into(),
                ..Default::default()
            })
        }
    }

    #[test]
    fn authenticated_http_repl_keeps_history_and_recovers_after_failure() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let (tx, requests) = mpsc::channel();
        let server = thread::spawn(move || {
            bare_server::serve_connections(
                listener.incoming().take(7),
                Mock(tx),
                bare_server::ServeConfig {
                    api_key: Some("fixture-secret".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        });

        let client =
            HttpClient::connect(&format!("{url}/v1/"), Some("fixture-secret".into()), None)
                .unwrap();
        let mut input = &b"/effort high\n/temp 0.5\n/temp NaN\n/max-tokens 23\nfirst line \\\n  second line\n/think\nfollow up\nfail this turn\nrecover\n/clear\n/stats\nfresh\n/system clear\nsystem gone\n/exit\nignored\n"[..];
        let mut output = Vec::new();
        repl(
            Transport::Http(client),
            Settings {
                system: Some("Be concise.".into()),
                ..Default::default()
            },
            &mut input,
            &mut output,
            Display::default(),
        )
        .unwrap();
        server.join().unwrap();
        let turns: Vec<_> = requests.into_iter().collect();
        assert_eq!(turns.len(), 6);
        assert_eq!(turns[0].prompt, "first line \n  second line");
        assert_eq!(turns[0].reasoning_effort, 0.9);
        assert_eq!(turns[0].max_tokens, 23);
        assert_eq!(turns[0].temperature, 0.5);
        assert_eq!(
            turns[0].messages[0],
            json!({"role":"system","content":"Be concise."})
        );
        assert_eq!(turns[1].messages.len(), 4);
        assert_eq!(
            turns[1].messages[2],
            json!({
                "role":"assistant","content":"Answer ✓","reasoning_content":"Think it through."
            })
        );
        assert_eq!(turns[3].messages.len(), 6);
        assert!(turns[3]
            .messages
            .iter()
            .all(|m| m["content"] != "fail this turn" && m["content"] != "partial"));
        assert_eq!(
            turns[4].messages,
            [
                json!({"role":"system","content":"Be concise."}),
                json!({"role":"user","content":"fresh"})
            ]
        );
        assert_eq!(
            turns[5].messages,
            [json!({"role":"user","content":"system gone"})]
        );

        let output = String::from_utf8(output).unwrap();
        assert!(output.contains("BARE / CHAT"));
        assert!(output.contains("● CONNECTED"));
        assert!(output.contains(&url));
        assert!(output.contains("fixture-model"));
        // Thinking is collapsed by default across all 5 succeeding turns.
        assert_eq!(output.matches("(/think to expand)").count(), 5);
        // `/think` expanded the first turn's reasoning block on demand.
        assert_eq!(output.matches("┌─ thinking").count(), 1);
        assert!(output.contains("│ Think it through."));
        assert!(output.contains("partial\n ! Turn failed: fixture stream error"));
        assert!(output.contains("temperature must be a finite number"));
        assert!(output.contains("Conversation cleared.") && output.contains("Stats off"));
        assert_eq!(output.matches("18 reused").count(), 3);
        assert!(output.contains("5 tok · TTFT "));
        assert!(!output.contains('\x1b'));
    }

    #[test]
    fn direct_runner_preserves_history_and_prints_ansi_and_expanded_thinking() {
        let (tx, requests) = mpsc::channel();
        let mut output = Vec::new();
        repl(
            Transport::Direct {
                backend: Box::new(Mock(tx)),
                max_seq_len: 64,
            },
            Settings {
                show_thinking: true,
                ..Settings::default()
            },
            &mut &b"/help\n/effort\nhello\nnext\n"[..],
            &mut output,
            Display {
                color: true,
                prompt: false,
                animate: false,
                width: 76,
            },
        )
        .unwrap();
        let turns: Vec<_> = requests.into_iter().collect();
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].reasoning_effort, 0.0);
        assert_eq!(turns[0].max_tokens, 64);
        assert_eq!(turns[1].messages[1]["content"], "Answer ✓");
        let output = String::from_utf8(output).unwrap();
        assert!(output.contains("BARE / CHAT"));
        assert!(output.contains("● STANDALONE"));
        assert!(output.contains("\x1b[90m┌─ thinking\x1b[0m"));
        assert!(output.contains("Reasoning effort off (0)"));
        assert!(output.contains("88.5% accept"));
    }

    #[test]
    fn code_fences_render_clean_rules_while_keeping_code_lines_clipboard_safe() {
        let mut fence = FenceStream::new();
        let mut out = Vec::new();
        fence
            .push(
                "Here is `inline` code:\n\n```rust\npub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n```\n",
                60,
                true,
                &mut out,
            )
            .unwrap();
        fence.finish(60, true, &mut out).unwrap();
        let rendered = String::from_utf8(out).unwrap();
        assert!(rendered.contains("Here is `inline` code:\n"));
        assert!(rendered.contains("── rust ──"));
        assert!(!rendered.contains("```"));
        // Every code line remains flush with exact indentation (zero leading border chars).
        assert!(rendered.contains("\npub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n"));
    }

    #[test]
    fn spinner_starts_switches_to_thinking_and_clears_cleanly() {
        let mut spinner = TurnSpinner::start(false, Instant::now());
        spinner.set_thinking(Instant::now(), ThoughtTokens { count: 12, exact: true });
        let mut buf = Vec::new();
        spinner.stop_and_clear(&mut buf).unwrap();
        assert!(buf.is_empty());

        // Reasoning-only turns (empty content) auto-expand so the user never sees a blank answer.
        let start = Instant::now();
        let mut spin = TurnSpinner::start(false, start);
        let mut turn = TurnOutput::new("Qwen4", false, Display::default());
        let mut rendered = Vec::new();
        turn.event(
            StreamEvent::Reasoning("truncated mid-thought".into()),
            &mut spin,
            &mut rendered,
            start,
        )
        .unwrap();
        turn.finish(&mut rendered, start).unwrap();
        let text = String::from_utf8(rendered).unwrap();
        assert!(text.contains("┌─ thinking"));
        assert!(text.contains("│ truncated mid-thought"));
    }

    #[test]
    fn parses_endpoint_and_mode_without_loading_models() {
        for url in [
            "http://localhost:80/",
            "http://127.0.0.1:8080/v1",
            "http://[::1]:99/v1/",
            "http://[::1]",
        ] {
            let endpoint = Endpoint::parse(url).unwrap();
            assert!(!endpoint.url().ends_with('/'));
        }
        let endpoint = Endpoint::parse("http://[::1]:233/v1/").unwrap();
        assert_eq!(
            (
                endpoint.host.as_str(),
                endpoint.port,
                endpoint.authority.as_str()
            ),
            ("::1", 233, "[::1]:233")
        );
        for url in [
            "https://example.com",
            "http://",
            "http://::1:1",
            "http://localhost:0",
            "http://x:2\nHost:x",
            "http://root@example.com",
            "http://localhost/path",
        ] {
            assert!(Endpoint::parse(url).is_err(), "{url}");
        }
        let args = |s: &str| s.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
        assert!(Options::parse(&[]).unwrap().http_mode());
        assert!(Options::parse(&args("--show-thinking"))
            .unwrap()
            .settings
            .show_thinking);
        assert!(Options::parse(&args("unused --url http://localhost"))
            .unwrap()
            .http_mode());
        let direct = Options::parse(&args("org/model --drafter dflash2 --spec --fp8-dense --draft-steps 5 --max-seq-len 2048 --exact-prefill --max-mem-gb 32 --ssd-cache-dir /tmp/cache --ssd-cache-gb 0.5")).unwrap();
        assert!(!direct.http_mode());
        assert!(direct.engine.use_spec && direct.engine.fp8_dense && direct.engine.exact_prefill);
        assert_eq!(direct.engine.draft_steps, 5);
        assert_eq!(direct.engine.max_seq_len, Some(2048));
        assert!(Options::parse(&args("--fp8-dense")).is_err());
        assert!(Options::parse(&args("--max-tokens 0")).is_err());
        assert!(Options::parse(&args("--top-p 1.2")).is_err());
        assert!(HttpClient::connect(DEFAULT_URL, Some("bad\r\nkey".into()), None).is_err());
    }

    #[test]
    fn http_parses_chunk_boundaries_and_explicit_model_override() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            for (index, socket) in listener.incoming().take(2).enumerate() {
                let mut socket = BufReader::new(socket.unwrap());
                let mut first = String::new();
                socket.read_line(&mut first).unwrap();
                let mut headers = String::new();
                while !headers.ends_with("\r\n\r\n") {
                    assert!(socket.read_line(&mut headers).unwrap() > 0);
                }
                if index == 0 {
                    assert!(first.starts_with("GET /v1/models "));
                    socket
                        .get_mut()
                        .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\n{\"data\":[]}")
                        .unwrap();
                } else {
                    assert!(first.starts_with("POST /v1/chat/completions "));
                    let length: usize = headers
                        .lines()
                        .find_map(|line| line.strip_prefix("Content-Length: "))
                        .unwrap()
                        .parse()
                        .unwrap();
                    let mut request = vec![0; length];
                    socket.read_exact(&mut request).unwrap();
                    let request: Value = serde_json::from_slice(&request).unwrap();
                    assert_eq!(request["model"], "explicit");
                    assert_eq!(request["stream"], true);
                    assert_eq!(request["stream_options"]["include_usage"], true);
                    let stream = socket.get_mut();
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
                    )
                    .unwrap();
                    let body = b": comment\r\ndata: {\"choices\":\r\ndata: [{\"delta\":{\"content\":\"text\"}}]}\r\n\r\ndata: {\"usage\":{\"completion_tokens\":3,\"prompt_tokens\":9,\"prompt_tokens_details\":{\"cached_tokens\":8},\"accept_rate_pct\":91.2}}\n\ndata: [DONE]\n\n";
                    for chunk in body.chunks(11) {
                        write!(stream, "{:x};ext=yes\r\n", chunk.len()).unwrap();
                        stream.write_all(chunk).unwrap();
                        stream.write_all(b"\r\n").unwrap();
                    }
                    // The client may close immediately on [DONE].
                    let _ = stream.write_all(b"0\r\n\r\n");
                }
            }
        });
        let client = HttpClient::connect(&url, None, Some("explicit".into())).unwrap();
        let mut events = Vec::new();
        let stats = client
            .turn(
                &[json!({"role":"user","content":"hi"})],
                &Settings::default(),
                &mut |e| {
                    events.push(e);
                    true
                },
            )
            .unwrap();
        assert!(matches!(&events[..], [StreamEvent::Content(text)] if text == "text"));
        assert_eq!(
            (
                stats.prompt_tokens,
                stats.completion_tokens,
                stats.cached_tokens,
                stats.accept_rate_pct,
            ),
            (9, 3, 8, Some(91.2))
        );
        server.join().unwrap();
    }

    #[test]
    fn rejects_truncated_streams_and_reports_unreachable_server() {
        let mut truncated = &b"data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n"[..];
        assert_eq!(
            parse_sse(&mut truncated, &mut |_e| true).unwrap_err(),
            "stream closed before [DONE]"
        );
        let socket = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let url = format!("http://{}", socket.local_addr().unwrap());
        drop(socket);
        let Err(error) = HttpClient::connect(&url, None, None) else {
            panic!("unexpected connection");
        };
        assert!(
            error.contains("Start bare serve <model>")
                && error.contains("bare chat <model_dir_or_hf_repo>")
        );
    }

    #[test]
    fn slash_model_switches_and_reports_the_active_adapter() {
        let mut settings = Settings::default();
        let mut history = Vec::new();
        let mut out = Vec::new();
        let models = vec![
            "/home/user/Qwen4-35B-A3B".to_owned(),
            "concise".to_owned(),
        ];
        assert!(command(
            "/model a",
            &mut settings,
            &mut history,
            None,
            "/home/user/Qwen4-35B-A3B",
            &models,
            Display::default(),
            &mut out,
        )
        .unwrap());
        assert_eq!(settings.model.as_deref(), Some("a"));
        assert!(String::from_utf8(out.clone())
            .unwrap()
            .contains("Switched to model a"));

        out.clear();
        assert!(command(
            "/model",
            &mut settings,
            &mut history,
            None,
            "/home/user/Qwen4-35B-A3B",
            &models,
            Display::default(),
            &mut out,
        )
        .unwrap());
        let shown = String::from_utf8(out).unwrap();
        assert!(shown.contains("Active model a"), "{shown}");
        assert!(shown.contains("Qwen4-35B-A3B"), "{shown}");
        assert!(shown.contains("concise"), "{shown}");

        out = Vec::new();
        assert!(command(
            "/model base",
            &mut settings,
            &mut history,
            None,
            "/home/user/Qwen4-35B-A3B",
            &[],
            Display::default(),
            &mut out,
        )
        .unwrap());
        assert_eq!(settings.model.as_deref(), Some("base"));
    }

    fn stats_line(turn: &TurnOutput, stats: &GenerateStats) -> String {
        let mut out = Vec::new();
        render_turn_stats(&mut out, turn, stats, Duration::from_millis(900), false).unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn turn_stats_prefer_engine_decode_rate_over_visible_chunk_stopwatch() {
        // A 12-token reply: `</think>`, 10 visible tokens and EOS. Visible
        // chunks span only 9 decode steps (100ms..280ms at 20ms/step), but
        // `completion_tokens` counts all 12, so the stopwatch reads
        // 11 / 0.18s = 61.1 tok/s against the engine's true 50.0 tok/s.
        let mut turn = TurnOutput::new("Qwen4", false, Display::default());
        turn.first_token_ms = Some(100.0);
        turn.last_token_ms = Some(280.0);
        let mut stats = GenerateStats {
            completion_tokens: 12,
            decode_tok_s: Some(50.0),
            ..Default::default()
        };
        let line = stats_line(&turn, &stats);
        assert!(line.contains("── 50.0 tok/s · 12 tok"), "{line}");
        assert!(!line.contains("61.1"), "{line}");

        // No (or a meaningless) server rate: fall back to the client stopwatch.
        for missing in [None, Some(0.0), Some(f64::NAN)] {
            stats.decode_tok_s = missing;
            let line = stats_line(&turn, &stats);
            assert!(line.contains("── 61.1 tok/s · 12 tok"), "{line}");
        }
    }

    /// Feeds OpenAI SSE payloads through the same path `bare chat` uses.
    fn render_sse_turn(payloads: &[Value]) -> (String, TurnOutput, GenerateStats) {
        let start = Instant::now();
        let mut spinner = TurnSpinner::start(false, start);
        let mut turn = TurnOutput::new("Qwen4", false, Display::default());
        let mut out = Vec::new();
        let mut stats = GenerateStats::default();
        for payload in payloads {
            assert!(apply_sse_payload(payload, &mut stats, &mut |event| {
                turn.event(event, &mut spinner, &mut out, start).is_ok()
            }));
        }
        if let Some(exact) = stats.reasoning_tokens {
            turn.exact_reasoning_tokens = Some(exact);
        }
        turn.finish(&mut out, start).unwrap();
        (String::from_utf8(out).unwrap(), turn, stats)
    }

    #[test]
    fn collapsed_thought_is_exact_from_bare_serve_and_marked_estimate_otherwise() {
        // bare serve: the running count arrives with the first content delta, so
        // the header printed on the reasoning→content transition is already exact.
        let reasoning = "Weigh both options carefully before answering the user.";
        let (out, turn, stats) = render_sse_turn(&[
            json!({"choices":[{"delta":{"reasoning_content":reasoning,"reasoning_tokens":86}}]}),
            json!({"choices":[{"delta":{"content":"Yes.","reasoning_tokens":87}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{
                "completion_tokens":90,"completion_tokens_details":{"reasoning_tokens":87}}}),
        ]);
        assert!(out.contains("· 87 tok  (/think to expand)"), "{out}");
        assert!(!out.contains('~'), "{out}");
        assert_eq!(stats.reasoning_tokens, Some(87));
        assert_eq!(turn.reasoning_tokens(), ThoughtTokens { count: 87, exact: true });

        // A generic OpenAI-compatible server: no counts, so estimate with `~`.
        let (out, turn, stats) = render_sse_turn(&[
            json!({"choices":[{"delta":{"reasoning_content":reasoning}}]}),
            json!({"choices":[{"delta":{"content":"Yes."}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"completion_tokens":90}}),
        ]);
        let estimate = reasoning.chars().count().div_ceil(4);
        assert!(out.contains(&format!("· ~{estimate} tok  (/think to expand)")), "{out}");
        assert_eq!(stats.reasoning_tokens, None);
        assert_eq!(turn.reasoning_tokens(), ThoughtTokens { count: estimate, exact: false });

        // Usage-only exact counts (no live deltas) still reach `/think`.
        let (_, turn, _) = render_sse_turn(&[
            json!({"choices":[{"delta":{"reasoning_content":reasoning}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"length"}],"usage":{
                "completion_tokens":40,"completion_tokens_details":{"reasoning_tokens":40}}}),
        ]);
        assert_eq!(turn.reasoning_tokens(), ThoughtTokens { count: 40, exact: true });

        // effort=off: zero reasoning tokens and no thought line at all.
        let (out, _, stats) = render_sse_turn(&[
            json!({"choices":[{"delta":{"content":"Hi."}}]}),
            json!({"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{
                "completion_tokens":3,"completion_tokens_details":{"reasoning_tokens":0}}}),
        ]);
        assert_eq!(stats.reasoning_tokens, Some(0));
        assert!(!out.contains("thought for") && !out.contains("tok"), "{out}");
    }

    /// Qwen4-like backend with a prefilled `<think>`: counts precede their text
    /// and the closing `</think>` count arrives after the last reasoning text.
    struct ExactThinker;

    impl InferenceBackend for ExactThinker {
        fn model_id(&self) -> &str {
            "exact-thinker"
        }

        fn generate_stream(
            &mut self,
            _params: &GenerateParams,
            event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            for count in 1..=86 {
                event(StreamEvent::ReasoningTokens(count));
                event(StreamEvent::Reasoning(if count == 1 { "Hmm" } else { "." }.into()));
            }
            event(StreamEvent::ReasoningTokens(87));
            event(StreamEvent::Content("Done.".into()));
            Ok(GenerateStats {
                prompt_tokens: 9,
                completion_tokens: 90,
                finish_reason: "stop".into(),
                decode_tok_s: Some(42.0),
                reasoning_tokens: Some(87),
                ..Default::default()
            })
        }
    }

    fn assert_exact_thinker_output(output: &str) {
        assert!(output.contains("thought for ") && output.contains("· 87 tok  (/think to expand)"), "{output}");
        assert!(output.contains("┌─ thinking · ") && output.contains("s · 87 tok\n"), "{output}");
        assert!(output.contains("── 42.0 tok/s · 90 tok"), "{output}");
        assert!(!output.contains("~"), "{output}");
    }

    #[test]
    fn exact_reasoning_tokens_and_decode_rate_reach_chat_over_http_and_direct() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = thread::spawn(move || {
            bare_server::serve_connections(
                listener.incoming().take(2),
                ExactThinker,
                bare_server::ServeConfig::default(),
            )
            .unwrap();
        });
        let client = HttpClient::connect(&url, None, None).unwrap();
        let mut output = Vec::new();
        repl(
            Transport::Http(client),
            Settings::default(),
            &mut &b"why?\n/think\n/exit\n"[..],
            &mut output,
            Display::default(),
        )
        .unwrap();
        server.join().unwrap();
        assert_exact_thinker_output(&String::from_utf8(output).unwrap());

        let mut output = Vec::new();
        repl(
            Transport::Direct {
                backend: Box::new(ExactThinker),
                max_seq_len: 64,
            },
            Settings::default(),
            &mut &b"why?\n/think\n/exit\n"[..],
            &mut output,
            Display::default(),
        )
        .unwrap();
        assert_exact_thinker_output(&String::from_utf8(output).unwrap());
    }
}
