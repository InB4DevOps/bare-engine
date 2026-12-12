//! Interactive HTTP and direct-engine chat.

use std::env;
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::net::{Ipv6Addr, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

use bare_model::{parse_reasoning_effort_str, ModelKind};
use bare_server::{GenerateParams, GenerateStats, InferenceBackend, StreamEvent};
use serde_json::{json, Value};

use crate::{
    load_inkling_backend, parse_str_flag, qwen_cli, resolve_model_dir, warn_no_spec, EngineOptions,
};

pub(crate) const DEFAULT_URL: &str = "http://127.0.0.1:8080";
const HELP: &str = "\
USAGE
    bare chat [--url <http://host:port[/v1]>] [--api-key <key>] [--model <id>] [chat options]
    bare chat <model_dir_or_hf_repo> [engine options] [chat options]

Chat options
    --system <text>  --reasoning-effort <level>  --temperature <float>
    --top-p <float>  --max-tokens <N>  --no-stats  --no-color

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
    let stdout = io::stdout();
    let display = Display {
        prompt: stdin.is_terminal() && stdout.is_terminal(),
        color: stdout.is_terminal() && !options.no_color && env::var_os("NO_COLOR").is_none(),
    };
    repl(
        mode,
        options.settings,
        &mut stdin.lock(),
        &mut stdout.lock(),
        display,
    )
    .map_err(|e| e.to_string())
}

enum Transport {
    Http(HttpClient),
    Direct {
        backend: Box<dyn InferenceBackend>,
        max_seq_len: usize,
    },
}

impl Transport {
    fn banner(&self) -> String {
        match self {
            Self::Http(http) => format!(
                "Connected to {} · model: {}",
                http.connection.endpoint.url(),
                http.model
            ),
            Self::Direct { backend, .. } => format!("Loaded {} · standalone", backend.model_id()),
        }
    }

    fn set_model(&mut self, model: Option<&str>) {
        if let Some(id) = model {
            match self {
                Self::Http(http) => http.model = id.to_owned(),
                Self::Direct { .. } => {}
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

#[derive(Clone, Copy, Default)]
struct Display {
    prompt: bool,
    color: bool,
}

// Model output can include terminal control characters. Keep the original
// text in chat history while removing controls from the display.
fn display_text(text: &str) -> std::borrow::Cow<'_, str> {
    let unsafe_control = |c: char| c.is_control() && !matches!(c, '\n' | '\t');
    if text.chars().any(unsafe_control) {
        return std::borrow::Cow::Owned(text.chars().filter(|&c| !unsafe_control(c)).collect());
    }
    std::borrow::Cow::Borrowed(text)
}

fn dim(out: &mut impl Write, color: bool, text: &str) -> io::Result<()> {
    if color {
        write!(out, "\x1b[90m{text}\x1b[0m")
    } else {
        write!(out, "{text}")
    }
}

fn reset_history(history: &mut Vec<Value>, settings: &Settings) {
    history.clear();
    if let Some(system) = &settings.system {
        history.push(json!({"role":"system","content":system}));
    }
}

fn command(
    text: &str,
    settings: &mut Settings,
    history: &mut Vec<Value>,
    out: &mut impl Write,
) -> io::Result<bool> {
    let (name, arg) = text.split_once(char::is_whitespace).unwrap_or((text, ""));
    let arg = arg.trim();
    match name {
        "/exit" | "/quit" => return Ok(false),
        "/help" => writeln!(
            out,
            "\
/help  /effort [level]  /temp <float>  /max-tokens <N>
/system <text|clear>  /clear (/reset)  /stats  /exit (/quit)
/model [id]  (switch active model or LoRA adapter)
Effort {} · temperature {} · top-p {} · max tokens {} · stats {} · system {} · model {}",
            settings.effort,
            settings.temperature,
            settings.top_p,
            settings.max_tokens,
            if settings.stats { "on" } else { "off" },
            settings.system.as_deref().unwrap_or("(unset)"),
            settings.model.as_deref().unwrap_or("(base)"),
        )?,
        "/effort" => match if arg.is_empty() {
            Ok(settings.effort)
        } else {
            parse_reasoning_effort_str(arg)
        } {
            Ok(effort) => {
                settings.effort = effort;
                writeln!(out, "Reasoning effort {effort}")?;
            }
            Err(e) => writeln!(out, "{e}")?,
        },
        "/temp" => match temperature(arg) {
            Ok(n) => {
                settings.temperature = n;
                writeln!(out, "Temperature {n}")?;
            }
            Err(e) => writeln!(out, "{e}")?,
        },
        "/max-tokens" => match max_tokens(arg) {
            Ok(n) => {
                settings.max_tokens = n;
                writeln!(out, "Max tokens {n}")?;
            }
            Err(e) => writeln!(out, "{e}")?,
        },
        "/system" if !arg.is_empty() => {
            settings.system = (arg != "clear").then(|| arg.to_owned());
            reset_history(history, settings);
            writeln!(
                out,
                "System prompt {}. Conversation cleared.",
                if settings.system.is_some() {
                    "set"
                } else {
                    "cleared"
                }
            )?;
        }
        "/system" => writeln!(out, "Usage /system <text|clear>")?,
        "/clear" | "/reset" => {
            reset_history(history, settings);
            writeln!(out, "Conversation cleared.")?;
        }
        "/stats" => {
            settings.stats = !settings.stats;
            writeln!(out, "Stats {}", if settings.stats { "on" } else { "off" })?;
        }
        "/model" => {
            if arg.is_empty() {
                writeln!(out, "Active model {}", settings.model.as_deref().unwrap_or("(base)"))?;
            } else {
                settings.model = Some(arg.to_owned());
                writeln!(out, "Switched to model {arg}")?;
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
    prompt: bool,
    on_prompt_visible: &mut dyn FnMut(),
) -> io::Result<Option<String>> {
    let mut text = String::new();
    let mut line = String::new();
    loop {
        if prompt {
            write!(out, "{}", if text.is_empty() { "You> " } else { "...> " })?;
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

fn repl(
    mut transport: Transport,
    mut settings: Settings,
    input: &mut impl BufRead,
    out: &mut impl Write,
    display: Display,
) -> io::Result<()> {
    writeln!(out, "{}", display_text(&transport.banner()))?;
    out.flush()?;
    let mut history = Vec::new();
    reset_history(&mut history, &settings);
    while let Some(prompt) = read_prompt(input, out, display.prompt, &mut || {
        transport.finish_turn();
    })? {
        if prompt.trim().is_empty() {
            continue;
        }
        if prompt.starts_with('/') && !prompt.contains('\n') {
            if !command(&prompt, &mut settings, &mut history, out)? {
                break;
            }
            transport.set_model(settings.model.as_deref());
            continue;
        }

        history.push(json!({"role":"user","content":prompt}));
        let start = Instant::now();
        let mut turn = TurnOutput::default();
        let result = transport.turn(&history, &settings, &mut |event| match turn.event(
            event,
            out,
            display.color,
            start,
        ) {
            Ok(()) => true,
            Err(e) => {
                turn.error = Some(e);
                false
            }
        });
        if let Some(error) = turn.error {
            return Err(error);
        }
        if turn.first_token_ms.is_some() {
            writeln!(out)?;
        }
        match result {
            Ok(stats) => {
                let mut assistant = json!({"role":"assistant","content":turn.content});
                if !turn.reasoning.is_empty() {
                    assistant["reasoning_content"] = json!(turn.reasoning);
                }
                history.push(assistant);
                if settings.stats {
                    let elapsed = start.elapsed();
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
                    let decode_speed = match (turn.first_token_ms, turn.last_token_ms) {
                        (Some(first_ms), Some(last_ms))
                            if stats.completion_tokens > 1 && last_ms > first_ms + 2.0 =>
                        {
                            Some(
                                (stats.completion_tokens - 1) as f64
                                    / ((last_ms - first_ms) * 1e-3),
                            )
                        }
                        _ => stats.decode_tok_s,
                    };
                    let e2e_speed = stats.completion_tokens as f64 / elapsed_secs.max(f64::EPSILON);
                    let speed_label = match decode_speed {
                        Some(dec) if stats.completion_tokens > 1 => {
                            format!("decode {dec:.1} tok/s · e2e {e2e_speed:.1} tok/s")
                        }
                        _ => format!("{e2e_speed:.1} tok/s"),
                    };
                    let ttft = match (client_ttft_ms, queue_ms) {
                        (Some(ms), Some(q)) => format!("{ms:.0}ms (queued {q:.0}ms)"),
                        (Some(ms), None) => format!("{ms:.0}ms"),
                        (None, _) => "—".into(),
                    };
                    dim(
                        out,
                        display.color,
                        &format!(
                            "[{} tok · {elapsed_secs:.2}s · {speed_label} · ttft {ttft} · cached {} tok]",
                            stats.completion_tokens,
                            stats.cached_tokens,
                        ),
                    )?;
                    writeln!(out)?;
                }
            }
            Err(e) => {
                history.pop();
                writeln!(out, "Turn failed: {}", display_text(&e))?;
            }
        }
        out.flush()?;
    }
    transport.finish_turn();
    Ok(())
}

#[derive(Default)]
struct TurnOutput {
    content: String,
    reasoning: String,
    first_token_ms: Option<f64>,
    last_token_ms: Option<f64>,
    error: Option<io::Error>,
}

impl TurnOutput {
    fn event(
        &mut self,
        event: StreamEvent,
        out: &mut impl Write,
        color: bool,
        start: Instant,
    ) -> io::Result<()> {
        match event {
            StreamEvent::Reasoning(chunk) if !chunk.is_empty() => {
                let now_ms = start.elapsed().as_secs_f64() * 1e3;
                self.first_token_ms.get_or_insert(now_ms);
                self.last_token_ms = Some(now_ms);
                if self.reasoning.is_empty() {
                    dim(out, color, "[thinking] ")?;
                }
                self.reasoning.push_str(&chunk);
                dim(out, color, &display_text(&chunk))?;
            }
            StreamEvent::Content(chunk) if !chunk.is_empty() => {
                let now_ms = start.elapsed().as_secs_f64() * 1e3;
                self.first_token_ms.get_or_insert(now_ms);
                self.last_token_ms = Some(now_ms);
                if self.content.is_empty() && !self.reasoning.is_empty() {
                    writeln!(out, "\n")?;
                }
                self.content.push_str(&chunk);
                write!(out, "{}", display_text(&chunk))?;
            }
            _ => return Ok(()),
        }
        out.flush()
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
    model: String,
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
        let model = model
            .or_else(|| {
                response["data"].as_array()?.iter().find_map(|model| {
                    model["id"]
                        .as_str()
                        .filter(|id| !id.is_empty())
                        .map(str::to_owned)
                })
            })
            .filter(|id| !id.is_empty())
            .ok_or("no model ID found at /v1/models; specify --model <id>")?;
        Ok(Self { connection, model })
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
        let body = self.connection.request("POST", "/v1/chat/completions", Some(&request))?;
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
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::thread;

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
        let mut input = &b"/effort high\n/temp 0.5\n/temp NaN\n/max-tokens 23\nfirst line \\\n  second line\nfollow up\nfail this turn\nrecover\n/clear\n/stats\nfresh\n/system clear\nsystem gone\n/exit\nignored\n"[..];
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
        assert!(output.starts_with(&format!("Connected to {url} · model: fixture-model\n")));
        assert_eq!(
            output
                .matches("[thinking] Think it through.\n\nAnswer ✓")
                .count(),
            5
        );
        assert!(output.contains("partial\nTurn failed: fixture stream error"));
        assert!(output.contains("temperature must be a finite number"));
        assert!(output.contains("Conversation cleared.") && output.contains("Stats off"));
        assert_eq!(output.matches("cached 18 tok]").count(), 3);
        assert!(output.contains("[5 tok · ") && output.contains(" · ttft "));
        assert!(!output.contains('\x1b'));
    }

    #[test]
    fn direct_runner_preserves_history_and_prints_ansi_when_selected() {
        let (tx, requests) = mpsc::channel();
        let mut output = Vec::new();
        repl(
            Transport::Direct {
                backend: Box::new(Mock(tx)),
                max_seq_len: 64,
            },
            Settings::default(),
            &mut &b"/help\n/effort\nhello\nnext\n"[..],
            &mut output,
            Display {
                color: true,
                prompt: false,
            },
        )
        .unwrap();
        let turns: Vec<_> = requests.into_iter().collect();
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].reasoning_effort, 0.0);
        assert_eq!(turns[0].max_tokens, 64);
        assert_eq!(turns[1].messages[1]["content"], "Answer ✓");
        let output = String::from_utf8(output).unwrap();
        assert!(output.starts_with("Loaded fixture-model · standalone"));
        assert!(output.contains("\x1b[90m[thinking] \x1b[0m"));
        assert!(output.contains("Reasoning effort 0"));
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
                    let body = b": comment\r\ndata: {\"choices\":\r\ndata: [{\"delta\":{\"content\":\"text\"}}]}\r\n\r\ndata: {\"usage\":{\"completion_tokens\":3,\"prompt_tokens\":9,\"prompt_tokens_details\":{\"cached_tokens\":8}}}\n\ndata: [DONE]\n\n";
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
                stats.cached_tokens
            ),
            (9, 3, 8)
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
        assert!(command("/model a", &mut settings, &mut history, &mut out).unwrap());
        assert_eq!(settings.model.as_deref(), Some("a"));
        assert!(String::from_utf8(out.clone()).unwrap().contains("Switched to model a"));

        out.clear();
        assert!(command("/model", &mut settings, &mut history, &mut out).unwrap());
        let shown = String::from_utf8(out).unwrap();
        assert!(shown.contains("Active model a"), "{shown}");

        out = Vec::new();
        assert!(command("/model base", &mut settings, &mut history, &mut out).unwrap());
        assert_eq!(settings.model.as_deref(), Some("base"));
    }
}
