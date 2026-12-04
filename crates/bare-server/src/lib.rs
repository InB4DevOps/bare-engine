use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{mpsc, Arc};

use serde::Deserialize;
use serde_json::{json, Value};

mod anthropic;
pub mod metrics;
mod refusal_guard;
pub mod scheduler;

use scheduler::{QueueSlot, RequestQueue, ResponseEvents, ServerChunk};

pub use metrics::{MetricsBackend, ServerMetrics};
pub use scheduler::{BatchInferenceBackend, BatchRequest};

pub fn server_banner() -> &'static str {
    "bare-server v0.4 (OpenAI + Anthropic HTTP/SSE)"
}

/// Default cap on an HTTP request body: large enough for base64 multimodal requests.
pub const DEFAULT_MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
/// Longest accepted request line (method, target, version).
pub const MAX_REQUEST_LINE_BYTES: usize = 8 * 1024;
/// Most header lines accepted in one request.
pub const MAX_HEADER_COUNT: usize = 64;
/// Most header bytes (all header lines together) accepted in one request.
pub const MAX_HEADER_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub api_key: Option<String>,
    pub max_queue: usize,
    /// Requests whose `Content-Length` exceeds this are answered `413` unread.
    pub max_body_bytes: usize,
    /// `Access-Control-Allow-Origin` value; `None` sends no CORS headers and answers
    /// `OPTIONS` with `405`.
    pub cors_origin: Option<String>,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            max_queue: 32,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            cors_origin: None,
        }
    }
}

/// Whether `host` (a `--host` value) only accepts connections from this machine.
pub fn is_loopback_host(host: &str) -> bool {
    let host = host.trim_start_matches('[').trim_end_matches(']');
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// `host:port` for `TcpListener::bind`, bracketing bare IPv6 literals.
pub fn bind_address(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// The startup warning for a network-reachable server without an API key, if one applies.
pub fn network_auth_warning(host: &str, port: u16, config: &ServeConfig) -> Option<String> {
    (!is_loopback_host(host) && config.api_key.is_none()).then(|| {
        format!(
            "WARNING: bare serve is listening on {} without --api-key or BARE_API_KEY; endpoint is unauthenticated on the network.",
            bind_address(host, port)
        )
    })
}

#[derive(Debug, Clone, Default, PartialEq)]
pub enum ResponseFormat {
    #[default]
    Text,
    JsonObject,
    JsonSchema(Value),
}

impl ResponseFormat {
    pub fn is_structured(&self) -> bool {
        !matches!(self, Self::Text)
    }

    fn parse(value: Value) -> Result<Self, String> {
        let object = value
            .as_object()
            .ok_or("response_format must be an object")?;
        let ty = value["type"]
            .as_str()
            .ok_or("response_format.type must be a string")?;
        let extra = object
            .keys()
            .any(|key| key != "type" && !(ty == "json_schema" && key == "json_schema"));
        if extra {
            return Err("unexpected response_format field".into());
        }
        match ty {
            "text" => Ok(Self::Text),
            "json_object" => Ok(Self::JsonObject),
            "json_schema" => {
                let spec = value["json_schema"]
                    .as_object()
                    .ok_or("response_format.json_schema must be an object")?;
                if spec
                    .keys()
                    .any(|k| !matches!(k.as_str(), "name" | "description" | "schema" | "strict"))
                {
                    return Err("unexpected response_format.json_schema field".into());
                }
                let name = spec
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or("json_schema.name must be a string")?;
                if name.is_empty()
                    || name.len() > 64
                    || !name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
                {
                    return Err("json_schema.name must be 1–64 ASCII letters, digits, underscores or hyphens".into());
                }
                if spec.get("strict").is_some_and(|v| !v.is_boolean())
                    || spec.get("description").is_some_and(|v| !v.is_string())
                {
                    return Err(
                        "json_schema.strict must be boolean and description must be a string"
                            .into(),
                    );
                }
                let schema = spec
                    .get("schema")
                    .filter(|v| v.is_object())
                    .ok_or("json_schema.schema must be an object")?;
                Ok(Self::JsonSchema(schema.clone()))
            }
            _ => Err(format!("unsupported response_format.type {ty:?}")),
        }
    }
}

impl<'de> Deserialize<'de> for ResponseFormat {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::parse(Value::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone)]
pub struct GenerateParams {
    pub prompt: String,
    /// An exact, already-tokenized prompt; never round-trip token-ID input through text.
    pub prompt_ids: Option<Vec<u32>>,
    /// Unknown wire options, so a backend can reject unsupported inference modes.
    pub unsupported_options: Vec<String>,
    pub messages: Vec<Value>,
    pub tools: Option<Vec<Value>>,
    pub tool_choice: Option<Value>,
    pub is_chat: bool,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub reasoning_effort: f32,
    pub image_urls: Vec<String>,
    pub response_format: ResponseFormat,
    pub refusal_guard: bool,
    pub choice_index: usize,
    pub choice_count: usize,
    pub retain_prompt: bool,
}

pub type RequestValidator = Arc<dyn Fn(&mut GenerateParams) -> Result<(), String> + Send + Sync>;

fn text_prompt_validator() -> RequestValidator {
    Arc::new(|params| {
        if params.prompt_ids.is_some() {
            Err("token-ID completion prompts are unavailable on this backend".into())
        } else {
            Ok(())
        }
    })
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    /// Prompt accounting, sent before generated content when known.
    Start { prompt_tokens: usize, cached_tokens: usize },
    Reasoning(String),
    Content(String),
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
}

#[derive(Debug, Clone, Default)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub ssd_spilled: bool,
    pub ssd_restored: bool,
    pub completion_tokens: usize,
    pub finish_reason: String,
    /// Matched user delimiter, if reported by the backend. OpenAI still sees "stop".
    pub stop_sequence: Option<String>,
    /// Request start to first streamed token (ms), when the backend measures it.
    pub ttft_ms: Option<f64>,
    pub decode_tok_s: Option<f64>,
    /// DSpark draft acceptance (%), speculative backends only.
    pub accept_rate_pct: Option<f64>,
    /// Mean speculative draft length K, speculative backends only.
    pub mean_k: Option<f64>,
    /// Whether a cached KV prefix was reused, when the backend has a prefix cache.
    pub prefix_cache_hit: Option<bool>,
}

pub trait InferenceBackend {
    fn model_id(&self) -> &str;

    /// Opt in to strict text request options, template thinking control, and
    /// completion SSE finish/usage frames. Existing backends retain their wire format.
    fn strict_text_api() -> bool where Self: Sized { false }

    fn request_validator(&self) -> RequestValidator {
        text_prompt_validator()
    }

    /// Override when counting should skip generation-only limits.
    /// By default counts share the generation request validator.
    fn count_tokens_validator(&self) -> Option<RequestValidator> {
        None
    }

    fn count_tokens(&mut self, _params: &GenerateParams) -> Result<usize, String> {
        Err("token counting is unavailable on this backend".into())
    }

    fn validate_response_format(format: &ResponseFormat) -> Result<(), String>
    where
        Self: Sized,
    {
        if format.is_structured() {
            Err("structured output is unavailable on this backend".into())
        } else {
            Ok(())
        }
    }
    fn generate_stream(
        &mut self,
        params: &GenerateParams,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String>;

    /// Also poll during long prefills and tokens that produce no visible text.
    fn generate_cancellable(
        &mut self,
        params: &GenerateParams,
        _cancelled: &dyn Fn() -> bool,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        self.generate_stream(params, on_event)
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged, expecting = "a prompt string or a flat array of unsigned token IDs")]
enum CompletionPrompt {
    Text(String),
    TokenIds(Vec<u32>),
}

#[derive(Debug, Deserialize)]
struct CompletionReq {
    prompt: CompletionPrompt,
    #[serde(flatten)]
    extra: ExtraOptions,
    #[serde(default, deserialize_with = "present_budget")]
    max_tokens: Option<usize>,
    #[serde(default = "one_choice")]
    n: usize,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionReq {
    messages: Vec<Value>,
    #[serde(flatten)]
    extra: ExtraOptions,
    #[serde(default, deserialize_with = "present_budget")]
    max_tokens: Option<usize>,
    #[serde(default = "one_choice")]
    n: usize,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    reasoning_effort: Option<Value>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    response_format: ResponseFormat,
    #[serde(default = "enabled_by_default")]
    refusal_guard: bool,
}

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct TemplateKwargs {
    enable_thinking: Option<bool>,
}

type ExtraOptions = std::collections::BTreeMap<String, Value>;

#[derive(Clone, Copy)]
struct Streaming {
    enabled: bool,
    include_usage: Option<bool>,
}

impl Streaming {
    fn openai(enabled: bool, extra: &mut ExtraOptions) -> Self {
        let include_usage = extra.get("stream_options")
            .and_then(Value::as_object)
            .filter(|options| options.len() == 1)
            .and_then(|options| options.get("include_usage"))
            .and_then(Value::as_bool);
        if include_usage.is_some() {
            extra.remove("stream_options");
        }
        Self { enabled, include_usage }
    }
}

fn unsupported_options(mut extra: ExtraOptions) -> Vec<String> {
    // The listener has a single served model.
    extra.remove("model");
    extra.into_keys().collect()
}

fn enabled_by_default() -> bool {
    true
}

fn one_choice() -> usize { 1 }

fn validate_choices(n: usize, stream: bool, temperature: f32) -> Result<(), String> {
    if !(1..=8).contains(&n) {
        return Err("n must be between 1 and 8".into());
    }
    if n > 1 && (stream || !temperature.is_finite() || temperature <= 0.0) {
        return Err("n greater than 1 requires non-streaming requests with positive temperature".into());
    }
    Ok(())
}

fn parse_chat_request<B: BatchInferenceBackend>(body: &[u8]) -> Result<(GenerateParams, Streaming), String> {
    let mut parsed: ChatCompletionReq = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    validate_choices(parsed.n, parsed.stream, parsed.temperature.unwrap_or(0.0))?;
    let mut reasoning_effort = parse_effort(parsed.reasoning_effort.as_ref())?;
    let kwargs = parsed.extra.remove("chat_template_kwargs");
    let thinking = if B::strict_text_api() {
        kwargs.map(serde_json::from_value::<TemplateKwargs>).transpose()
            .map_err(|e| format!("invalid chat_template_kwargs: {e}"))?.and_then(|k| k.enable_thinking)
    } else {
        None
    };
    if let Some(enabled) = thinking {
        if parsed.reasoning_effort.is_some() && enabled != (reasoning_effort > 0.0) {
            return Err("conflicting enable_thinking and reasoning_effort".into());
        }
        if !enabled {
            reasoning_effort = 0.0;
        }
    }
    let stop = parse_stop_sequences(parsed.stop, B::strict_text_api())?;
    let max_tokens = completion_budget(parsed.max_tokens, &mut parsed.extra, B::strict_text_api())?;
    if parsed.response_format.is_structured() {
        if !stop.is_empty() {
            return Err(
                "stop sequences cannot be combined with a structured response_format".into(),
            );
        }
        if parsed.tools.as_ref().is_some_and(|tools| !tools.is_empty())
            && parsed.tool_choice.as_ref().and_then(Value::as_str) != Some("none")
        {
            return Err(
                "structured response_format requires tool_choice: none when tools are present"
                    .into(),
            );
        }
        B::validate_response_format(&parsed.response_format)
            .map_err(|e| format!("invalid response_format: {e}"))?;
    }
    let (_, prompt, image_urls) = extract_chat_multimodal(&parsed.messages).unwrap_or_default();
    let streaming = Streaming::openai(parsed.stream, &mut parsed.extra);
    Ok((
        GenerateParams {
            prompt,
            prompt_ids: None,
            unsupported_options: unsupported_options(parsed.extra),
            messages: parsed.messages,
            tools: parsed.tools,
            tool_choice: parsed.tool_choice,
            is_chat: true,
            max_tokens,
            temperature: parsed.temperature.unwrap_or(0.0),
            top_p: parsed.top_p.unwrap_or(1.0),
            seed: parsed.seed,
            stop,
            reasoning_effort,
            image_urls,
            response_format: parsed.response_format,
            refusal_guard: parsed.refusal_guard,
            choice_index: 0,
            choice_count: parsed.n,
            retain_prompt: true,
        },
        streaming,
    ))
}

// Distinguish omission from an explicit value (including null, which is invalid).
fn present_budget<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<usize>, D::Error> {
    usize::deserialize(d).map(Some)
}

fn completion_budget(primary: Option<usize>, extra: &mut ExtraOptions, strict: bool) -> Result<usize, String> {
    const DEFAULT: usize = 512;
    if !strict {
        return Ok(primary.unwrap_or(DEFAULT));
    }
    let alias = extra.remove("max_completion_tokens")
        .map(serde_json::from_value::<usize>).transpose()
        .map_err(|_| "max_completion_tokens must be a positive integer")?;
    if primary.zip(alias).is_some_and(|(a, b)| a != b) {
        return Err("conflicting max_tokens and max_completion_tokens".into());
    }
    let budget = primary.or(alias).unwrap_or(DEFAULT);
    if budget == 0 {
        return Err("completion token budget must be a positive integer".into());
    }
    Ok(budget)
}

fn parse_stop_sequences(val: Option<Value>, strict: bool) -> Result<Vec<String>, String> {
    let error = "expected a stop string or an array of stop strings";
    Ok(match val {
        Some(Value::String(s)) => if s.is_empty() { Vec::new() } else { vec![s] },
        Some(Value::Array(entries)) => {
            if strict && entries.iter().any(|v| !v.is_string()) { return Err(error.into()); }
            entries.into_iter().filter_map(|v| match v {
                Value::String(s) if !s.is_empty() => Some(s),
                _ => None,
            }).collect()
        }
        Some(_) if strict => return Err(error.into()),
        _ => Vec::new(),
    })
}

// Keep in sync with `parse_reasoning_effort_str` in crates/bare-model/src/tokenizer.rs (CLI
// `--reasoning-effort`; bare-server cannot depend on bare-model) and README.md: same names,
// values and 0.0..=0.99 range. HTTP chat requests default to 0.9.
fn parse_effort(val: Option<&Value>) -> Result<f32, String> {
    let Some(v) = val else {
        return Ok(0.9);
    };
    if v.is_null() {
        return Ok(0.9);
    }
    if let Some(s) = v.as_str() {
        return match s.trim() {
            "none" => Ok(0.0),
            "minimal" => Ok(0.1),
            "low" => Ok(0.2),
            "medium" => Ok(0.7),
            "high" => Ok(0.9),
            "xhigh" | "max" => Ok(0.99),
            other => Err(format!("unknown reasoning_effort: {other}")),
        };
    }
    if let Some(num) = v.as_f64() {
        let f = num as f32;
        if !(0.0..=0.99).contains(&f) {
            return Err(format!("reasoning_effort must be in [0.0, 0.99], got {f}"));
        }
        return Ok(f);
    }
    Err(format!("invalid reasoning_effort: {v}"))
}

fn extract_content_parts(val: &Value, images: &mut Vec<String>) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut text_parts = Vec::new();
            for item in arr {
                let kind = item.get("type").and_then(|t| t.as_str()).unwrap_or("text");
                if kind == "text" || kind == "input_text" {
                    if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                        text_parts.push(t.to_string());
                    }
                } else if kind == "image_url" || kind == "input_image" || kind == "image" {
                    if let Some(url) = item
                        .get("image_url")
                        .and_then(|u| u.get("url").or_else(|| u.as_str().map(|_| u)))
                        .and_then(|u| u.as_str())
                        .or_else(|| item.get("url").and_then(|u| u.as_str()))
                    {
                        images.push(url.to_string());
                    }
                }
            }
            text_parts.join("")
        }
        _ => val.to_string(),
    }
}

pub fn extract_chat_multimodal(
    messages: &[Value],
) -> Result<(Option<String>, String, Vec<String>), String> {
    let mut sys: Option<String> = None;
    let mut user: Option<String> = None;
    let mut tool: Option<String> = None;
    let mut images: Vec<String> = Vec::new();
    for m in messages {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
        let mut msg_images = Vec::new();
        let content = m
            .get("content")
            .map(|c| extract_content_parts(c, &mut msg_images))
            .unwrap_or_default();
        match role {
            "system" => sys = Some(content),
            "user" => {
                user = Some(content);
                images.extend(msg_images);
            }
            "tool" => {
                tool = Some(content);
                images.extend(msg_images);
            }
            "assistant" => images.extend(msg_images),
            _ => {}
        }
    }
    let u = user.or(tool).ok_or_else(|| String::from("no user message in chat request"))?;
    Ok((sys, u, images))
}

pub fn extract_chat_prompt(messages: &[Value]) -> Result<(Option<String>, String), String> {
    let (sys, u, _) = extract_chat_multimodal(messages)?;
    Ok((sys, u))
}

struct HttpRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

/// A request rejected while reading it, with the status to answer.
#[derive(Debug, PartialEq, Eq)]
struct HttpError {
    status: &'static str,
    message: String,
}

impl HttpError {
    fn new(status: &'static str, message: impl Into<String>) -> Self {
        Self { status, message: message.into() }
    }
}

const BAD_REQUEST: &str = "400 Bad Request";
const HEADERS_TOO_LARGE: &str = "431 Request Header Fields Too Large";

enum Line {
    Complete(Vec<u8>),
    /// The line did not end within `limit` bytes.
    TooLong,
    /// The peer closed the connection before the line ended.
    Eof,
}

/// Reads one `\n`-terminated line of at most `limit` bytes (terminator included) without
/// ever buffering more than `limit + 1` bytes, so a line with no newline cannot grow
/// memory without bound.
fn read_bounded_line<R: BufRead>(reader: &mut R, limit: usize) -> Result<Line, HttpError> {
    let mut buf = Vec::new();
    reader
        .by_ref()
        .take(limit as u64 + 1)
        .read_until(b'\n', &mut buf)
        .map_err(|e| HttpError::new(BAD_REQUEST, format!("failed to read request: {e}")))?;
    Ok(if buf.last() == Some(&b'\n') && buf.len() <= limit {
        Line::Complete(buf)
    } else if buf.len() > limit {
        Line::TooLong
    } else {
        Line::Eof
    })
}

fn trim_line_end(line: &[u8]) -> &[u8] {
    let line = line.strip_suffix(b"\n").unwrap_or(line);
    line.strip_suffix(b"\r").unwrap_or(line)
}

fn read_http_request<R: BufRead>(reader: &mut R, max_body_bytes: usize) -> Result<HttpRequest, HttpError> {
    let req_line = match read_bounded_line(reader, MAX_REQUEST_LINE_BYTES)? {
        Line::Complete(line) => line,
        Line::TooLong => {
            return Err(HttpError::new(
                BAD_REQUEST,
                format!("request line exceeds {MAX_REQUEST_LINE_BYTES} bytes"),
            ))
        }
        Line::Eof => return Err(HttpError::new(BAD_REQUEST, "empty or truncated request line")),
    };
    let req_line = std::str::from_utf8(trim_line_end(&req_line))
        .map_err(|_| HttpError::new(BAD_REQUEST, "request line is not valid UTF-8"))?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    if method.is_empty() {
        return Err(HttpError::new(BAD_REQUEST, "missing request method"));
    }
    let path = parts
        .next()
        .unwrap_or("/")
        .split('?')
        .next()
        .unwrap_or("/")
        .to_string();

    let mut headers = HashMap::new();
    let mut content_len: Option<usize> = None;
    let (mut header_bytes, mut header_count) = (0usize, 0usize);
    loop {
        let remaining = MAX_HEADER_BYTES - header_bytes;
        let line = match read_bounded_line(reader, remaining)? {
            Line::Complete(line) => line,
            Line::TooLong => {
                return Err(HttpError::new(
                    HEADERS_TOO_LARGE,
                    format!("request headers exceed {MAX_HEADER_BYTES} bytes"),
                ))
            }
            Line::Eof => return Err(HttpError::new(BAD_REQUEST, "request headers ended unexpectedly")),
        };
        header_bytes += line.len();
        let line = trim_line_end(&line);
        if line.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > MAX_HEADER_COUNT {
            return Err(HttpError::new(
                HEADERS_TOO_LARGE,
                format!("more than {MAX_HEADER_COUNT} request headers"),
            ));
        }
        let line = std::str::from_utf8(line)
            .map_err(|_| HttpError::new(BAD_REQUEST, "request header is not valid UTF-8"))?;
        let Some((k, v)) = line.split_once(':') else {
            return Err(HttpError::new(BAD_REQUEST, "malformed request header"));
        };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim().to_string();
        match key.as_str() {
            "transfer-encoding" => {
                return Err(HttpError::new(
                    "501 Not Implemented",
                    "Transfer-Encoding is not supported; send Content-Length",
                ))
            }
            "content-length" => {
                let len = (!val.is_empty() && val.bytes().all(|b| b.is_ascii_digit()))
                    .then(|| val.parse::<usize>().ok())
                    .flatten()
                    .ok_or_else(|| HttpError::new(BAD_REQUEST, "invalid Content-Length"))?;
                if content_len.is_some_and(|prev| prev != len) {
                    return Err(HttpError::new(BAD_REQUEST, "conflicting Content-Length headers"));
                }
                content_len = Some(len);
            }
            _ => {}
        }
        headers.insert(key, val);
    }

    let content_len = content_len.unwrap_or(0);
    if content_len > max_body_bytes {
        return Err(HttpError::new(
            "413 Payload Too Large",
            format!("request body of {content_len} bytes exceeds the {max_body_bytes}-byte limit"),
        ));
    }
    let mut body = vec![0u8; content_len];
    reader
        .read_exact(&mut body)
        .map_err(|e| HttpError::new(BAD_REQUEST, format!("failed to read body: {e}")))?;
    Ok(HttpRequest {
        method,
        path,
        headers,
        body,
    })
}

thread_local! {
    /// CORS header block for responses written on this thread. Every connection is
    /// handled on its own thread, which sets this from `ServeConfig::cors_origin`
    /// before writing anything; it is empty (no CORS headers) otherwise.
    static CORS_HEADERS: RefCell<String> = const { RefCell::new(String::new()) };
}

fn cors_header_block(origin: Option<&str>) -> String {
    let Some(origin) = origin else {
        return String::new();
    };
    let vary = if origin == "*" { "" } else { "Vary: Origin\r\n" };
    format!(
        "Access-Control-Allow-Origin: {origin}\r\n{vary}Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n"
    )
}

/// The CORS headers configured for the current connection (possibly empty).
pub(crate) fn cors_headers() -> String {
    CORS_HEADERS.with(|h| h.borrow().clone())
}

fn validate_cors_origin(origin: &str) -> Result<(), String> {
    if origin.is_empty() || origin.bytes().any(|b| b.is_ascii_control() || b == b' ') {
        return Err(format!("invalid CORS origin {origin:?}: expected '*' or an origin such as http://localhost:3000"));
    }
    Ok(())
}

fn write_json_response(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\n{}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        cors_headers(),
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_text_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\n{}Content-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        cors_headers(),
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_cors_preflight(stream: &mut TcpStream) {
    let resp = format!(
        "HTTP/1.1 204 No Content\r\n{}Content-Length: 0\r\nConnection: close\r\n\r\n",
        cors_headers()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

pub fn format_sse_data(payload: &str) -> String {
    format!("data: {payload}\n\n")
}

/// Compares two byte strings in time that depends only on their lengths, never on
/// where they first differ: every byte is XOR-accumulated with no early exit.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let len = a.len().max(b.len());
    let mut diff = std::hint::black_box((a.len() ^ b.len()) as u64);
    for i in 0..len {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff = std::hint::black_box(diff | u64::from(x ^ y));
    }
    std::hint::black_box(diff) == 0
}

/// Accepts `x-api-key: <key>` or `Authorization: Bearer <key>`; always true without a key.
pub fn is_authorized(headers: &HashMap<String, String>, api_key: Option<&str>) -> bool {
    let Some(expected) = api_key else {
        return true;
    };
    let expected = expected.as_bytes();
    let by_header = headers
        .get("x-api-key")
        .is_some_and(|value| constant_time_eq(value.as_bytes(), expected));
    let by_bearer = headers.get("authorization").is_some_and(|auth| {
        auth.split_once(' ').is_some_and(|(scheme, token)| {
            scheme.eq_ignore_ascii_case("bearer") & constant_time_eq(token.trim().as_bytes(), expected)
        })
    });
    by_header | by_bearer
}

fn client_disconnected(stream: &TcpStream) -> bool {
    let _ = stream.set_nonblocking(true);
    let mut buf = [0u8; 1];
    let disc = match stream.peek(&mut buf) {
        Ok(0) => true,
        Ok(_) => false,
        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => false,
        Err(_) => true,
    };
    let _ = stream.set_nonblocking(false);
    disc
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Protocol {
    OpenAi,
    Anthropic,
    CountTokens,
}

pub fn serve_http(
    bind_addr: &str,
    backend: impl BatchInferenceBackend + Send + 'static,
) -> Result<(), String> {
    serve_http_with_config(bind_addr, backend, ServeConfig::default())
}

pub fn serve_http_with_config<B: BatchInferenceBackend + Send + 'static>(
    bind_addr: &str,
    backend: B,
    config: ServeConfig,
) -> Result<(), String> {
    let listener =
        TcpListener::bind(bind_addr).map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
    serve_connections(listener.incoming(), backend, config)
}

/// Serves an externally supplied stream of accepted TCP connections.
pub fn serve_connections<B: BatchInferenceBackend + Send + 'static>(
    connections: impl IntoIterator<Item = std::io::Result<TcpStream>>,
    backend: B,
    config: ServeConfig,
) -> Result<(), String> {
    if let Some(origin) = config.cors_origin.as_deref() {
        validate_cors_origin(origin)?;
    }
    let model_id: Arc<str> = Arc::from(backend.model_id());
    let validate = backend.request_validator();
    let validate_count = backend.count_tokens_validator().unwrap_or_else(|| validate.clone());
    let (queue, rx) = RequestQueue::new(config.max_queue.max(1));
    let metrics = Arc::new(ServerMetrics::new());
    let worker_metrics = metrics.clone();
    std::thread::spawn(move || scheduler::run(backend, rx, &worker_metrics));

    let config = Arc::new(config);
    for stream in connections.into_iter().flatten() {
        let (model_id, config, queue, metrics) =
            (model_id.clone(), config.clone(), queue.clone(), metrics.clone());
        let validate = validate.clone();
        let validate_count = validate_count.clone();
        std::thread::spawn(move || handle_connection::<B>(stream, &queue, &metrics, &config, &model_id, &validate, &validate_count));
    }
    Ok(())
}

fn handle_connection<B: BatchInferenceBackend>(
    mut stream: TcpStream,
    queue: &Arc<RequestQueue>,
    metrics: &Arc<ServerMetrics>,
    config: &ServeConfig,
    model_id: &str,
    validate: &RequestValidator,
    validate_count: &RequestValidator,
) {
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(10)));
    CORS_HEADERS.with(|h| *h.borrow_mut() = cors_header_block(config.cors_origin.as_deref()));
    let req = match read_http_request(&mut BufReader::new(&mut stream), config.max_body_bytes) {
        Ok(r) => r,
        Err(e) => {
            write_openai_error(&mut stream, e.status, "invalid_request_error", &e.message);
            linger_close(&mut stream);
            return;
        }
    };

    if req.method == "OPTIONS" {
        if config.cors_origin.is_some() {
            write_cors_preflight(&mut stream);
        } else {
            write_openai_error(&mut stream, "405 Method Not Allowed", "invalid_request_error", "CORS is not enabled on this server");
        }
        return;
    }

    let needs_auth = req.path.starts_with("/v1/") || req.path == "/metrics";
    if needs_auth && !is_authorized(&req.headers, config.api_key.as_deref()) {
        let message = "invalid or missing API key";
        let body = if matches!(req.path.as_str(), "/v1/messages" | "/v1/messages/count_tokens") {
            anthropic::error("authentication_error", message)
        } else {
            json!({"error":{"message":message,"type":"authentication_error"}})
        };
        write_json_response(&mut stream, "401 Unauthorized", &body.to_string());
        return;
    }

    let protocol = match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            write_json_response(&mut stream, "200 OK", r#"{"status":"ok"}"#);
            return;
        }
        ("GET", "/metrics") => {
            write_text_response(&mut stream, "200 OK", metrics::METRICS_CONTENT_TYPE, &metrics.render());
            return;
        }
        ("GET", "/v1/models") => {
            let body = json!({
                "object": "list",
                "data": [{
                    "id": model_id,
                    "object": "model",
                    "owned_by": "bare"
                }]
            })
            .to_string();
            write_json_response(&mut stream, "200 OK", &body);
            return;
        }
        ("POST", "/v1/completions" | "/v1/chat/completions") => Protocol::OpenAi,
        ("POST", "/v1/messages") => Protocol::Anthropic,
        ("POST", "/v1/messages/count_tokens") => Protocol::CountTokens,
        _ => {
            write_json_response(&mut stream, "404 Not Found", r#"{"error":"not found"}"#);
            return;
        }
    };
    let Some(slot) = queue.try_reserve() else {
        if protocol == Protocol::OpenAi {
            write_openai_error(&mut stream, "429 Too Many Requests", "rate_limit_error", "request queue full");
        } else {
            write_json_response(&mut stream, "429 Too Many Requests", &anthropic::error("rate_limit_error", "request queue full").to_string());
        }
        return;
    };
    let (mut params, streaming) = match protocol {
        Protocol::OpenAi if req.path == "/v1/completions" => {
            let mut parsed: CompletionReq = match serde_json::from_slice(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"error": e.to_string()}).to_string(),
                    );
                    return;
                }
            };
            if let Err(e) = validate_choices(parsed.n, parsed.stream, parsed.temperature.unwrap_or(0.0)) {
                write_openai_error(&mut stream, "400 Bad Request", "invalid_request_error", &e);
                return;
            }
            let (prompt, prompt_ids) = match parsed.prompt {
                CompletionPrompt::Text(text) => (text, None),
                CompletionPrompt::TokenIds(ids) => (String::new(), Some(ids)),
            };
            let stop = match parse_stop_sequences(parsed.stop, B::strict_text_api()) {
                Ok(stop) => stop,
                Err(e) => {
                    write_openai_error(&mut stream, "400 Bad Request", "invalid_request_error", &e);
                    return;
                }
            };
            let max_tokens = match completion_budget(parsed.max_tokens, &mut parsed.extra, B::strict_text_api()) {
                Ok(n) => n,
                Err(e) => {
                    write_openai_error(&mut stream, "400 Bad Request", "invalid_request_error", &e);
                    return;
                }
            };
            let streaming = Streaming::openai(parsed.stream, &mut parsed.extra);
            let params = GenerateParams {
                prompt,
                prompt_ids,
                unsupported_options: unsupported_options(parsed.extra),
                messages: Vec::new(),
                tools: None,
                tool_choice: None,
                is_chat: false,
                max_tokens,
                temperature: parsed.temperature.unwrap_or(0.0),
                top_p: parsed.top_p.unwrap_or(1.0),
                seed: parsed.seed,
                stop,
                reasoning_effort: 0.0,
                image_urls: Vec::new(),
                response_format: ResponseFormat::Text,
                refusal_guard: true,
                choice_index: 0,
                choice_count: parsed.n,
                retain_prompt: true,
            };
            (params, streaming)
        }
        Protocol::OpenAi => {
            match parse_chat_request::<B>(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"error": {"message": e, "type": "invalid_request_error"}}).to_string(),
                    );
                    return;
                }
            }
        }
        Protocol::Anthropic | Protocol::CountTokens => {
            let count_only = protocol == Protocol::CountTokens;
            let parsed = match anthropic::parse(&req.body, count_only, B::strict_text_api()) {
                Ok(parsed) => parsed,
                Err(error) => {
                    write_json_response(
                        &mut stream, "400 Bad Request",
                        &anthropic::error("invalid_request_error", &error).to_string(),
                    );
                    return;
                }
            };
            (parsed.params, Streaming { enabled: parsed.stream, include_usage: None })
        }
    };
    let validator = if protocol == Protocol::CountTokens { validate_count } else { validate };
    if let Err(message) = validator(&mut params) {
        if protocol == Protocol::OpenAi {
            write_openai_error(&mut stream, "400 Bad Request", "invalid_request_error", &message);
        } else {
            write_json_response(&mut stream, "400 Bad Request", &anthropic::error("invalid_request_error", &message).to_string());
        }
        return;
    }
    deliver::<B>(&mut stream, slot, metrics, model_id, params, protocol, streaming);
}

/// After rejecting a request whose bytes were not all read, half-close and discard a
/// bounded amount of what the client is still sending, so the kernel does not reset
/// the connection and destroy the error response before the client reads it.
fn linger_close(stream: &mut TcpStream) {
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(250)));
    let _ = std::io::copy(&mut Read::by_ref(stream).take(1 << 20), &mut std::io::sink());
}

fn write_openai_error(stream: &mut TcpStream, status: &str, kind: &str, message: &str) {
    write_json_response(stream, status, &json!({"error":{"type":kind,"message":message}}).to_string());
}

fn deliver<B: BatchInferenceBackend>(
    stream: &mut TcpStream,
    slot: QueueSlot,
    metrics: &Arc<ServerMetrics>,
    model_id: &str,
    mut params: GenerateParams,
    protocol: Protocol,
    streaming: Streaming,
) {
    let count_only = protocol == Protocol::CountTokens;
    let mut guard_reply = None;
    if !count_only && params.refusal_guard {
        match refusal_guard::evaluate(&params.messages) {
            refusal_guard::Action::Continue => {}
            refusal_guard::Action::Nudge(reminder) => {
                metrics.record_refusal_guard(false);
                params.messages.push(json!({"role":"system","content":reminder}));
            }
            refusal_guard::Action::Stop(text) => {
                metrics.record_refusal_guard(true);
                guard_reply = Some(text);
            }
        }
    }
    let choices = params.choice_count;
    let (job, connection) = BatchRequest::channel(params, choices, count_only, metrics.clone());
    let is_chat = job.params.is_chat;
    let thinking = job.params.reasoning_effort > 0.0;
    if let Some(text) = guard_reply {
        drop(slot);
        for index in 0..choices {
            job.event(index, StreamEvent::Start { prompt_tokens: 0, cached_tokens: 0 });
            job.event(index, StreamEvent::Content(text.clone()));
            job.finish(index, Ok(GenerateStats { finish_reason: "stop".into(), ..Default::default() }));
        }
    } else if !slot.enqueue(job) {
        let status = "503 Service Unavailable";
        let message = "inference worker unavailable";
        if protocol == Protocol::OpenAi {
            write_openai_error(stream, status, "server_error", message);
        } else {
            write_json_response(stream, status, &anthropic::error("api_error", message).to_string());
        }
        return;
    }
    let rx = &connection.receiver;
    match protocol {
        Protocol::Anthropic => anthropic::generate(stream, model_id, thinking, streaming.enabled, ResponseEvents { rx }),
        Protocol::OpenAi => handle_generation(stream, model_id, is_chat, streaming, choices, rx, B::strict_text_api()),
        Protocol::CountTokens => {
            let Some(ServerChunk::Count(res)) = scheduler::receive(stream, rx) else { return };
            let (status, body) = match res {
                Ok(input_tokens) => ("200 OK", json!({"input_tokens":input_tokens})),
                Err(e) => ("400 Bad Request", anthropic::error("invalid_request_error", &e)),
            };
            write_json_response(stream, status, &body.to_string());
        }
    }
}

fn handle_generation(
    stream: &mut TcpStream,
    model_id: &str,
    is_chat: bool,
    streaming: Streaming,
    choices: usize,
    rx: &mpsc::Receiver<ServerChunk>,
    completion_summary: bool,
) {
    static NEXT_REQUEST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let ordinal = NEXT_REQUEST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let id = format!("{}-{ordinal}", if is_chat { "bare-chat" } else { "bare-cmpl" });
    if streaming.enabled {
        let hdr = format!(
            "HTTP/1.1 200 OK\r\n{}Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
            cors_headers()
        );
        if stream.write_all(hdr.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }
        let mut aborted = false;
        let res = (ResponseEvents { rx }).choice(stream, |stream, ev| {
            let mut payload = if is_chat {
                let delta = match ev {
                    StreamEvent::Start { .. } => return true,
                    StreamEvent::Reasoning(r) => json!({"reasoning_content": r}),
                    StreamEvent::Content(c) => json!({"content": c}),
                    StreamEvent::ToolCall {
                        index,
                        id,
                        name,
                        arguments,
                    } => json!({
                        "tool_calls": [{
                            "index": index,
                            "id": id,
                            "type": "function",
                            "function": {"name": name, "arguments": arguments}
                        }]
                    }),
                };
                json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "model": model_id,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
                })
            } else {
                let txt = match ev {
                    StreamEvent::Content(c) | StreamEvent::Reasoning(c) => c,
                    StreamEvent::ToolCall { .. } | StreamEvent::Start { .. } => String::new(),
                };
                if txt.is_empty() {
                    return true;
                }
                json!({
                    "id": id,
                    "object": "text_completion",
                    "model": model_id,
                    "choices": [{"index": 0, "text": txt, "finish_reason": null}]
                })
            };
            if streaming.include_usage == Some(true) {
                payload["usage"] = Value::Null;
            }
            let sse = format_sse_data(&payload.to_string());
            if stream.write_all(sse.as_bytes()).is_err() || stream.flush().is_err() {
                aborted = true;
                return false;
            }
            true
        });

        if !aborted {
            let (finish, prompt_toks, comp_toks, cached_tokens, decode_tok_s, ttft_ms) = match res {
                Ok(s) => (
                    if s.finish_reason.is_empty() {
                        String::from("stop")
                    } else {
                        s.finish_reason
                    },
                    s.prompt_tokens,
                    s.completion_tokens,
                    s.cached_tokens,
                    s.decode_tok_s,
                    s.ttft_ms,
                ),
                Err(e) => {
                    let payload = json!({"error": {"message": e, "type": "server_error"}}).to_string();
                    let _ = stream.write_all(format_sse_data(&payload).as_bytes());
                    let _ = stream.write_all(format_sse_data("[DONE]").as_bytes());
                    let _ = stream.flush();
                    return;
                }
            };
            if is_chat || completion_summary || streaming.include_usage.is_some() {
                let mut usage = json!({
                    "prompt_tokens": prompt_toks,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_toks + comp_toks
                });
                if let Some(dps) = decode_tok_s {
                    usage["decode_tok_s"] = json!(dps);
                }
                if let Some(ttft) = ttft_ms {
                    usage["ttft_ms"] = json!(ttft);
                }
                let (object, choice) = if is_chat {
                    ("chat.completion.chunk", json!({"index":0,"delta":{},"finish_reason":finish}))
                } else {
                    ("text_completion", json!({"index":0,"text":"","finish_reason":finish}))
                };
                let mut end_payload = json!({"id":id,"object":object,"model":model_id,"choices":[choice]});
                if streaming.include_usage == Some(true) {
                    end_payload["usage"] = Value::Null;
                    let _ = stream.write_all(format_sse_data(&end_payload.to_string()).as_bytes());
                    end_payload["choices"] = json!([]);
                }
                if streaming.include_usage != Some(false) {
                    end_payload["usage"] = usage;
                }
                let _ = stream.write_all(format_sse_data(&end_payload.to_string()).as_bytes());
            }
            let done = format_sse_data("[DONE]");
            let _ = stream.write_all(done.as_bytes());
            let _ = stream.flush();
        }
    } else {
        #[derive(Default)]
        struct Choice {
            text: String,
            reasoning: String,
            calls: Vec<Value>,
            finish: String,
        }
        let mut output: Vec<Choice> = (0..choices).map(|_| Choice::default()).collect();
        let (mut prompt, mut completion, mut cached, mut finished) = (0, 0, 0, 0);
        while finished < choices {
            match scheduler::receive(stream, rx) {
                Some(ServerChunk::Event(index, event)) if index < choices => {
                    let choice = &mut output[index];
                    match event {
                        StreamEvent::Start { .. } => {}
                        StreamEvent::Reasoning(r) => choice.reasoning.push_str(&r),
                        StreamEvent::Content(c) => choice.text.push_str(&c),
                        StreamEvent::ToolCall { id, name, arguments, .. } => {
                            choice.calls.push(json!({"id":id,"type":"function",
                                "function":{"name":name,"arguments":arguments}}));
                        }
                    }
                }
                Some(ServerChunk::Finished(index, Ok(stats))) if index < choices && output[index].finish.is_empty() => {
                    let choice = &mut output[index];
                    choice.finish = if !stats.finish_reason.is_empty() {
                        stats.finish_reason
                    } else if !choice.calls.is_empty() {
                        "tool_calls".into()
                    } else {
                        "stop".into()
                    };
                    prompt += stats.prompt_tokens;
                    cached += stats.cached_tokens;
                    completion += stats.completion_tokens;
                    finished += 1;
                }
                Some(ServerChunk::Finished(_, Err(e))) => {
                    write_openai_error(stream, "500 Internal Server Error", "server_error", &e);
                    return;
                }
                _ => {
                    if !client_disconnected(stream) {
                        write_openai_error(stream, "500 Internal Server Error", "server_error", "incomplete inference response");
                    }
                    return;
                }
            }
        }
        let output: Vec<_> = output.into_iter().enumerate().map(|(index, c)| {
            if !is_chat {
                return json!({"index":index,"text":c.text,"finish_reason":c.finish});
            }
            let content = if c.text.is_empty() && !c.calls.is_empty() { Value::Null } else { Value::String(c.text) };
            let mut msg = json!({"role":"assistant","content":content});
            if !c.reasoning.is_empty() {
                msg["reasoning_content"] = json!(c.reasoning);
            }
            if !c.calls.is_empty() {
                msg["tool_calls"] = json!(c.calls);
            }
            json!({"index":index,"message":msg,"finish_reason":c.finish})
        }).collect();
        let body = json!({"id":id,"object":if is_chat { "chat.completion" } else { "text_completion" },
            "model":model_id,"choices":output,"usage":{"prompt_tokens":prompt,
            "prompt_tokens_details":{"cached_tokens":cached},
            "completion_tokens":completion,"total_tokens":prompt+completion}});
        write_json_response(stream, "200 OK", &body.to_string());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_chat_prompt_and_formats_sse() {
        let msgs = vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "Hi"}),
        ];
        let (sys, usr) = extract_chat_prompt(&msgs).unwrap();
        assert_eq!(sys.as_deref(), Some("Be brief."));
        assert_eq!(usr, "Hi");
        assert_eq!(format_sse_data("[DONE]"), "data: [DONE]\n\n");
    }

    #[test]
    fn auth_and_effort_parsing_work() {
        let mut hdrs = HashMap::new();
        assert!(is_authorized(&hdrs, None));
        assert!(!is_authorized(&hdrs, Some("secret")));
        hdrs.insert(String::from("authorization"), String::from("Bearer secret"));
        assert!(is_authorized(&hdrs, Some("secret")));
        assert!(!is_authorized(&hdrs, Some("other")));

        assert_eq!(parse_effort(None).unwrap(), 0.9);
        assert_eq!(parse_effort(Some(&json!("low"))).unwrap(), 0.2);
        assert_eq!(parse_effort(Some(&json!(0.5))).unwrap(), 0.5);
        assert!(parse_effort(Some(&json!(1.5))).is_err());
    }

    struct StructuredFixture {
        fail: bool,
    }

    impl InferenceBackend for StructuredFixture {
        fn model_id(&self) -> &str {
            "fixture"
        }

        fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
            if let ResponseFormat::JsonSchema(schema) = format {
                if schema["type"] != "object" {
                    return Err("fixture expects an object schema".into());
                }
            }
            Ok(())
        }

        fn generate_stream(
            &mut self,
            params: &GenerateParams,
            on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            assert!(params.response_format.is_structured());
            on_event(StreamEvent::Reasoning("private calculation".into()));
            if self.fail {
                return Err("grammar exhausted".into());
            }
            on_event(StreamEvent::Content("{\"ok\":".into()));
            on_event(StreamEvent::Content("true}".into()));
            Ok(GenerateStats {
                prompt_tokens: 9,
                cached_tokens: 5,
                completion_tokens: 4,
                finish_reason: "stop".into(),
                ..Default::default()
            })
        }
    }

    fn chat_body(format: Value, stream: bool) -> Value {
        json!({
            "messages": [{"role":"user","content":"Return JSON."}],
            "response_format":format,
            "stream":stream
        })
    }

    #[test]
    fn parses_response_format_and_rejects_bad_envelopes_and_schemas() {
        for stream in [false, true] {
            let spec = json!({
                "type":"json_schema",
                "json_schema":{"name":"result_1","description":"example","strict":true,"schema":{"type":"object"}}
            });
            let body = chat_body(spec, stream).to_string();
            let (params, parsed_stream) =
                parse_chat_request::<StructuredFixture>(body.as_bytes()).unwrap();
            assert_eq!(parsed_stream.enabled, stream);
            assert_eq!(params.prompt, "Return JSON.");
            assert_eq!(
                params.response_format,
                ResponseFormat::JsonSchema(json!({"type":"object"}))
            );
        }

        for format in [
            Value::Null,
            json!("json_object"),
            json!({}),
            json!({"type":"csv"}),
            json!({"type":"json_object","json_schema":{}}),
            json!({"type":"json_schema"}),
            json!({"type":"json_schema","json_schema":{"schema":{}}}),
            json!({"type":"json_schema","json_schema":{"name":"with space","schema":{}}}),
            json!({"type":"json_schema","json_schema":{"name":"x","schema":[]}}),
            json!({"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object"},"strict":"true"}}),
            json!({"type":"json_schema","json_schema":{"name":"x","schema":{"type":"typo"}}}),
        ] {
            for stream in [false, true] {
                assert!(
                    parse_chat_request::<StructuredFixture>(
                        chat_body(format.clone(), stream).to_string().as_bytes()
                    )
                    .is_err(),
                    "{format}"
                );
            }
        }

        let mut body = chat_body(json!({"type":"json_object"}), false);
        assert_eq!(
            parse_chat_request::<StructuredFixture>(body.to_string().as_bytes())
                .unwrap()
                .0
                .response_format,
            ResponseFormat::JsonObject
        );
        body["stop"] = json!("}");
        assert!(parse_chat_request::<StructuredFixture>(body.to_string().as_bytes()).is_err());
        body["response_format"] = json!({"type":"text"});
        assert_eq!(
            parse_chat_request::<StructuredFixture>(body.to_string().as_bytes())
                .unwrap()
                .0
                .response_format,
            ResponseFormat::Text
        );
        body.as_object_mut().unwrap().remove("response_format");
        assert_eq!(
            parse_chat_request::<StructuredFixture>(body.to_string().as_bytes())
                .unwrap()
                .0
                .response_format,
            ResponseFormat::Text
        );
    }

    #[test]
    fn non_streaming_openai_requests_retain_prompt() {
        for (path, body) in [
            ("/v1/completions", json!({"prompt": "Hi", "stream": false})),
            (
                "/v1/chat/completions",
                json!({"messages": [{"role": "user", "content": "Hi"}], "stream": false}),
            ),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (socket, _) = listener.accept().unwrap();
            let body = body.to_string();
            write!(
                client,
                "POST {path} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();

            let (queue, rx) = RequestQueue::new(1);
            let handler = std::thread::spawn(move || {
                handle_connection::<StructuredFixture>(
                    socket,
                    &queue,
                    &Arc::new(ServerMetrics::new()),
                    &ServeConfig::default(),
                    "fixture",
                    &text_prompt_validator(),
                    &text_prompt_validator(),
                );
            });
            let (_, job) = rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
            let retain_prompt = job.params.retain_prompt;
            drop(job);
            handler.join().unwrap();
            assert!(retain_prompt, "{path} should retain the prompt");
        }
    }

    fn fixture_http_response(body: Value, fail: bool) -> String {
        wire_response("/v1/chat/completions", body, StructuredFixture { fail })
    }

    fn wire_response(path: &str, body: Value, backend: impl InferenceBackend + Send + 'static) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let (socket, _) = listener.accept().unwrap();
        let body = body.to_string();
        write!(client, "POST {path} HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        serve_connections([Ok(socket)], backend, ServeConfig::default()).unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        response
    }

    // Echo the parameters delivered to the worker, exercising the real HTTP parser
    // and both wire encoders without requiring a checkpoint or GPU.
    struct Echo;

    impl InferenceBackend for Echo {
        fn model_id(&self) -> &str { "echo" }

        fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
            Ok(params.messages.len())
        }

        fn generate_stream(&mut self, params: &GenerateParams, event: &mut dyn FnMut(StreamEvent) -> bool) -> Result<GenerateStats, String> {
            event(StreamEvent::Content(format!("effort={} stop={:?} budget={}", params.reasoning_effort, params.stop, params.max_tokens)));
            Ok(GenerateStats { completion_tokens: 1, finish_reason: "stop".into(), ..Default::default() })
        }
    }

    struct StrictEcho;

    impl InferenceBackend for StrictEcho {
        fn strict_text_api() -> bool { true }
        fn model_id(&self) -> &str { "strict-echo" }

        fn request_validator(&self) -> RequestValidator {
            let validate_text = text_prompt_validator();
            Arc::new(move |params| {
                if !params.unsupported_options.is_empty() {
                    return Err(format!("unsupported options: {:?}", params.unsupported_options));
                }
                validate_text(params)
            })
        }

        fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
            Echo.count_tokens(params)
        }

        fn generate_stream(&mut self, params: &GenerateParams, event: &mut dyn FnMut(StreamEvent) -> bool) -> Result<GenerateStats, String> {
            Echo.generate_stream(params, event)
        }
    }

    #[test]
    fn template_kwargs_and_stop_compatibility_on_the_wire() {
        let chat = "/v1/chat/completions";
        let mut body = json!({"messages":[{"role":"user","content":"hello"}],
            "chat_template_kwargs":{"enable_thinking":false}});
        let reply = |s: String| -> String {
            assert!(s.starts_with("HTTP/1.1 200"), "{s}");
            let v: Value = serde_json::from_str(s.split_once("\r\n\r\n").unwrap().1).unwrap();
            v["choices"][0]["message"]["content"].as_str().unwrap().to_owned()
        };
        assert_eq!(reply(wire_response(chat, body.clone(), Echo)), "effort=0.9 stop=[] budget=512");
        assert_eq!(reply(wire_response(chat, body.clone(), StrictEcho)), "effort=0 stop=[] budget=512");
        body["chat_template_kwargs"] = json!({"other":true});
        assert_eq!(reply(wire_response(chat, body.clone(), Echo)), "effort=0.9 stop=[] budget=512");
        assert!(wire_response(chat, body.clone(), StrictEcho).starts_with("HTTP/1.1 400"));
        body.as_object_mut().unwrap().remove("chat_template_kwargs");
        body["stop"] = json!(["end",false,""]);
        assert_eq!(reply(wire_response(chat, body.clone(), Echo)), "effort=0.9 stop=[\"end\"] budget=512");
        assert!(wire_response(chat, body, StrictEcho).starts_with("HTTP/1.1 400"));
        let completion = json!({"prompt":"hello","stop":["end",false]});
        let legacy = wire_response("/v1/completions", completion.clone(), Echo);
        assert!(legacy.starts_with("HTTP/1.1 200") && legacy.contains(r#"stop=[\"end\"]"#), "{legacy}");
        assert!(wire_response("/v1/completions", completion, StrictEcho).starts_with("HTTP/1.1 400"));
    }

    #[test]
    fn completion_final_events_on_the_wire() {
        let body = json!({"prompt":"hello","stream":true});
        let legacy = wire_response("/v1/completions", body.clone(), Echo);
        let strict = wire_response("/v1/completions", body, StrictEcho);
        for (sse, expected_chunks) in [(legacy, 1), (strict, 2)] {
            let mut frames: Vec<_> = sse.lines().filter_map(|s| s.strip_prefix("data: ")).collect();
            assert_eq!(frames.pop(), Some("[DONE]"));
            assert_eq!(frames.len(), expected_chunks, "{sse}");
            let first: Value = serde_json::from_str(frames[0]).unwrap();
            assert_eq!(first["choices"][0]["text"], "effort=0 stop=[] budget=512");
            if expected_chunks == 2 {
                let last: Value = serde_json::from_str(frames[1]).unwrap();
                assert_eq!(last["choices"][0]["finish_reason"], "stop");
                assert_eq!(last["usage"]["completion_tokens"], 1);
            }
        }
    }

    #[test]
    fn explicit_stream_usage_on_both_openai_routes() {
        for (path, mut body) in [
            ("/v1/chat/completions", json!({"messages":[{"role":"user","content":"Hi"}],"stream":true})),
            ("/v1/completions", json!({"prompt":"Hi","stream":true})),
        ] {
            for enabled in [true, false] {
                body["stream_options"] = json!({"include_usage":enabled});
                for response in [
                    wire_response(path, body.clone(), Echo),
                    wire_response(path, body.clone(), StrictEcho),
                ] {
                    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
                    let mut lines: Vec<_> = response.lines().filter_map(|s| s.strip_prefix("data: ")).collect();
                    assert_eq!(lines.pop(), Some("[DONE]"));
                    let mut chunks: Vec<Value> = lines.into_iter().map(|line| serde_json::from_str(line).unwrap()).collect();
                    if enabled {
                        let usage = chunks.pop().unwrap();
                        assert_eq!(usage["choices"], json!([]));
                        assert_eq!(usage["usage"]["completion_tokens"], 1);
                        for chunk in &chunks {
                            assert_eq!(chunk["id"], usage["id"]);
                            assert_eq!(chunk["object"], usage["object"]);
                            assert_eq!(chunk.get("usage"), Some(&Value::Null));
                        }
                    } else {
                        assert!(chunks.iter().all(|chunk| chunk.get("usage").is_none()));
                    }
                    assert_eq!(chunks.len(), 2);
                    assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "stop");
                }
            }
        }
    }

    #[test]
    fn messages_json_and_sse_distinguish_matched_delimiters_from_eos() {
        struct Terminated(Option<&'static str>);
        impl InferenceBackend for Terminated {
            fn model_id(&self) -> &str { "fixture" }
            fn generate_stream(&mut self, _: &GenerateParams, _: &mut dyn FnMut(StreamEvent) -> bool) -> Result<GenerateStats, String> {
                Ok(GenerateStats {
                    finish_reason: "stop".into(),
                    stop_sequence: self.0.map(str::to_owned),
                    ..Default::default()
                })
            }
        }
        for (matched, reason) in [(Some("ars"), "stop_sequence"), (None, "end_turn")] {
            for stream in [false, true] {
                let body = json!({"model":"fixture","max_tokens":8,"stream":stream,
                    "messages":[{"role":"user","content":"planet?"}],"stop_sequences":["unused","ars"]});
                let reply = wire_response("/v1/messages", body, Terminated(matched));
                assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
                let body = reply.split_once("\r\n\r\n").unwrap().1;
                let end: Value = if stream {
                    body.lines().filter_map(|s| s.strip_prefix("data: "))
                        .map(|s| serde_json::from_str::<Value>(s).unwrap())
                        .find(|e| e["type"] == "message_delta").unwrap()["delta"].clone()
                } else {
                    serde_json::from_str(body).unwrap()
                };
                assert_eq!(end["stop_reason"], reason);
                assert_eq!(end.get("stop_sequence"), Some(&json!(matched)));
            }
        }
    }

    #[test]
    fn completion_budget_on_both_openai_routes() {
        for (path, mut body) in [
            ("/v1/chat/completions", json!({"messages":[{"role":"user","content":"Hi"}]})),
            ("/v1/completions", json!({"prompt":"Hi"})),
        ] {
            body["max_completion_tokens"] = json!(1);
            assert!(wire_response(path, body.clone(), Echo).contains("budget=512\""));
            assert!(wire_response(path, body.clone(), StrictEcho).contains("budget=1\""));
            body["max_tokens"] = json!(1);
            assert!(wire_response(path, body.clone(), StrictEcho).contains("budget=1\""));
            body["max_tokens"] = json!(2);
            assert!(wire_response(path, body.clone(), Echo).contains("budget=2\""));
            assert!(wire_response(path, body.clone(), StrictEcho).starts_with("HTTP/1.1 400"));
            body.as_object_mut().unwrap().remove("max_tokens");
            for bad in [json!(-1), json!(0), json!(1.5), json!("1"), Value::Null] {
                body["max_completion_tokens"] = bad;
                assert!(wire_response(path, body.clone(), Echo).contains("budget=512\""));
                assert!(wire_response(path, body.clone(), StrictEcho).starts_with("HTTP/1.1 400"));
            }
            body.as_object_mut().unwrap().remove("max_completion_tokens");
            body["max_tokens"] = json!(0);
            assert!(wire_response(path, body.clone(), Echo).contains("budget=0\""));
            assert!(wire_response(path, body.clone(), StrictEcho).starts_with("HTTP/1.1 400"));
            body["max_tokens"] = Value::Null;
            assert!(wire_response(path, body.clone(), Echo).starts_with("HTTP/1.1 400"));
        }
    }

    #[test]
    fn redacted_assistant_blocks_on_both_messages_routes() {
        let body = json!({"model":"echo","max_tokens":2,"messages":[
            {"role":"user","content":"hello"}, {"role":"assistant","content":[
            {"type":"text","text":"visible"},{"type":"redacted_thinking","data":"opaque"}]}]});
        let legacy = anthropic::parse(body.to_string().as_bytes(), false, false).unwrap();
        assert_eq!(legacy.params.messages[1], json!({"role":"assistant","content":[{"type":"text","text":"visible"}]}));
        for path in ["/v1/messages", "/v1/messages/count_tokens"] {
            assert!(wire_response(path, body.clone(), Echo).starts_with("HTTP/1.1 200"));
            let error = wire_response(path, body.clone(), StrictEcho);
            assert!(error.starts_with("HTTP/1.1 400") && error.contains("redacted_thinking"), "{error}");
        }
    }

    #[test]
    fn structured_completion_in_sse_and_non_streaming_envelopes() {
        let sse = fixture_http_response(chat_body(json!({"type":"json_object"}), true), false);
        assert!(
            sse.starts_with("HTTP/1.1 200 OK") && sse.contains("Content-Type: text/event-stream")
        );
        let mut collected = String::new();
        let mut saw_reasoning = false;
        let mut saw_finish = false;
        for line in sse.lines().filter_map(|line| line.strip_prefix("data: ")) {
            if line == "[DONE]" {
                break;
            }
            let chunk: Value = serde_json::from_str(line).unwrap();
            let choice = &chunk["choices"][0];
            if let Some(delta) = choice["delta"]["content"].as_str() {
                collected.push_str(delta);
            }
            saw_reasoning |= choice["delta"]["reasoning_content"] == "private calculation";
            saw_finish |= choice["finish_reason"] == "stop" && chunk["usage"]["total_tokens"] == 13
                && chunk["usage"]["prompt_tokens_details"]["cached_tokens"] == 5;
        }
        assert!(saw_reasoning && saw_finish && sse.ends_with("data: [DONE]\n\n"));
        assert_eq!(
            serde_json::from_str::<Value>(&collected).unwrap(),
            json!({"ok":true})
        );

        let full = fixture_http_response(chat_body(json!({"type":"json_object"}), false), false);
        let full: Value = serde_json::from_str(full.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(full["choices"][0]["message"]["content"], "{\"ok\":true}");
        assert_eq!(
            full["choices"][0]["message"]["reasoning_content"],
            "private calculation"
        );
        assert_eq!(full["choices"][0]["finish_reason"], "stop");
        assert_eq!(full["usage"]["prompt_tokens_details"]["cached_tokens"], 5);

        let error = fixture_http_response(chat_body(json!({"type":"json_object"}), true), true);
        assert!(error.contains("grammar exhausted") && error.ends_with("data: [DONE]\n\n"));
        assert!(!error.contains("\"finish_reason\":\"stop\""));
    }

    fn parse_raw(raw: &[u8], max_body: usize) -> Result<HttpRequest, HttpError> {
        read_http_request(&mut std::io::Cursor::new(raw), max_body)
    }

    fn status_of(raw: &[u8], max_body: usize) -> &'static str {
        match parse_raw(raw, max_body) {
            Ok(_) => "ok",
            Err(e) => e.status,
        }
    }

    #[test]
    fn oversized_content_length_is_rejected_before_allocation() {
        // usize::MAX would abort the test process if it were ever allocated.
        let raw = format!("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n", usize::MAX);
        let err = parse_raw(raw.as_bytes(), DEFAULT_MAX_BODY_BYTES).err().unwrap();
        assert_eq!(err.status, "413 Payload Too Large");
        assert_eq!(status_of(b"POST / HTTP/1.1\r\nContent-Length: 1025\r\n\r\n", 1024), "413 Payload Too Large");
        let ok = parse_raw(b"POST /v1/x?q=1 HTTP/1.1\r\nContent-Length: 4\r\n\r\nbody", 4).ok().unwrap();
        assert_eq!((ok.method.as_str(), ok.path.as_str(), ok.body.as_slice()), ("POST", "/v1/x", &b"body"[..]));
    }

    #[test]
    fn oversized_or_unterminated_headers_are_rejected() {
        let long_line = vec![b'G'; MAX_REQUEST_LINE_BYTES + 100];
        assert_eq!(status_of(&long_line, 1024), "400 Bad Request");
        assert_eq!(status_of(b"GET /health HTTP/1.1", 1024), "400 Bad Request");
        assert_eq!(status_of(b"", 1024), "400 Bad Request");

        let mut huge_header = b"GET /health HTTP/1.1\r\nX-Big: ".to_vec();
        huge_header.extend(std::iter::repeat_n(b'a', MAX_HEADER_BYTES + 10));
        assert_eq!(status_of(&huge_header, 1024), HEADERS_TOO_LARGE);

        let mut many = String::from("GET /health HTTP/1.1\r\n");
        for i in 0..=MAX_HEADER_COUNT {
            many.push_str(&format!("X-H{i}: v\r\n"));
        }
        many.push_str("\r\n");
        assert_eq!(status_of(many.as_bytes(), 1024), HEADERS_TOO_LARGE);

        assert_eq!(status_of(b"GET /health HTTP/1.1\r\nX-Unfinished: 1", 1024), "400 Bad Request");
        assert_eq!(
            status_of(b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n", 1024),
            "501 Not Implemented"
        );
        assert_eq!(
            status_of(b"POST / HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\nabc", 1024),
            "400 Bad Request"
        );
        assert_eq!(status_of(b"POST / HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\nab", 1024), "ok");
        for bad in ["-1", "1e3", "", "12 3", "+5"] {
            let raw = format!("POST / HTTP/1.1\r\nContent-Length: {bad}\r\n\r\n");
            assert_eq!(status_of(raw.as_bytes(), 1024), "400 Bad Request", "{bad:?}");
        }
        assert_eq!(status_of(b"GET / HTTP/1.1\r\nno-colon-here\r\n\r\n", 1024), "400 Bad Request");
    }

    #[test]
    fn constant_time_authorization() {
        assert!(constant_time_eq(b"secret", b"secret"));
        assert!(constant_time_eq(b"", b""));
        assert!(!constant_time_eq(b"secret", b"secreT"));
        assert!(!constant_time_eq(b"secret", b"secret2"));
        assert!(!constant_time_eq(b"", b"secret"));

        let auth = |pairs: &[(&str, &str)], key: Option<&str>| {
            let hdrs: HashMap<String, String> =
                pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            is_authorized(&hdrs, key)
        };
        assert!(auth(&[], None));
        assert!(auth(&[("authorization", "Bearer anything")], None));
        assert!(!auth(&[], Some("secret")));
        assert!(auth(&[("authorization", "Bearer secret")], Some("secret")));
        assert!(auth(&[("authorization", "bearer secret")], Some("secret")));
        assert!(auth(&[("x-api-key", "secret")], Some("secret")));
        assert!(!auth(&[("x-api-key", "secre")], Some("secret")));
        assert!(!auth(&[("x-api-key", "secret-longer")], Some("secret")));
        assert!(!auth(&[("authorization", "Basic secret")], Some("secret")));
        assert!(!auth(&[("authorization", "secret")], Some("secret")));
        assert!(!auth(&[("authorization", "Bearer ")], Some("secret")));
        assert!(!auth(&[("x-api-key", "")], Some("secret")));
        assert!(auth(&[("x-api-key", "wrong"), ("authorization", "Bearer secret")], Some("secret")));
    }

    #[test]
    fn loopback_detection_and_network_warning() {
        for host in ["127.0.0.1", "::1", "[::1]", "localhost", "LOCALHOST", "127.0.0.2"] {
            assert!(is_loopback_host(host), "{host}");
        }
        for host in ["0.0.0.0", "::", "192.168.1.10", "example.com"] {
            assert!(!is_loopback_host(host), "{host}");
        }
        assert_eq!(bind_address("::1", 8080), "[::1]:8080");
        assert_eq!(bind_address("127.0.0.1", 8080), "127.0.0.1:8080");
        let open = ServeConfig::default();
        let warning = network_auth_warning("0.0.0.0", 8080, &open).unwrap();
        assert!(warning.starts_with("WARNING: bare serve is listening on 0.0.0.0:8080 without --api-key or BARE_API_KEY"));
        assert!(network_auth_warning("127.0.0.1", 8080, &open).is_none());
        let keyed = ServeConfig { api_key: Some("k".into()), ..Default::default() };
        assert!(network_auth_warning("0.0.0.0", 8080, &keyed).is_none());
        assert!(validate_cors_origin("*").is_ok());
        assert!(validate_cors_origin("http://localhost:3000").is_ok());
        assert!(validate_cors_origin("http://a\r\nX-Injected: 1").is_err());
        assert!(validate_cors_origin("").is_err());
    }

    /// Echo backend whose first `panics` generations panic.
    struct PanicFixture {
        panics: usize,
    }

    impl InferenceBackend for PanicFixture {
        fn model_id(&self) -> &str {
            "panic-fixture"
        }

        fn generate_stream(
            &mut self,
            _params: &GenerateParams,
            on_event: &mut dyn FnMut(StreamEvent) -> bool,
        ) -> Result<GenerateStats, String> {
            if self.panics > 0 {
                self.panics -= 1;
                panic!("fixture backend panic");
            }
            on_event(StreamEvent::Content("pong".into()));
            Ok(GenerateStats { prompt_tokens: 1, completion_tokens: 1, finish_reason: "stop".into(), ..Default::default() })
        }
    }

    /// Serves `requests` sequentially on one server and returns each raw response.
    fn serve_raw(config: ServeConfig, backend: PanicFixture, requests: &[String]) -> Vec<String> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let n = requests.len();
        let server = std::thread::spawn(move || {
            serve_connections(listener.incoming().take(n), backend, config).unwrap();
        });
        let responses = requests
            .iter()
            .map(|request| {
                let mut client = TcpStream::connect(addr).unwrap();
                client.set_read_timeout(Some(std::time::Duration::from_secs(10))).unwrap();
                client.write_all(request.as_bytes()).unwrap();
                let mut response = String::new();
                client.read_to_string(&mut response).unwrap();
                response
            })
            .collect();
        server.join().unwrap();
        responses
    }

    fn get(path: &str, extra: &str) -> String {
        format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n{extra}\r\n")
    }

    fn chat_request() -> String {
        let body = json!({"messages":[{"role":"user","content":"ping"}]}).to_string();
        format!("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len())
    }

    #[test]
    fn metrics_requires_auth_only_when_a_key_is_set() {
        let keyed = ServeConfig { api_key: Some("secret".into()), ..Default::default() };
        let r = serve_raw(
            keyed,
            PanicFixture { panics: 0 },
            &[
                get("/metrics", ""),
                get("/metrics", "x-api-key: wrong\r\n"),
                get("/metrics", "Authorization: Bearer secret\r\n"),
                get("/health", ""),
            ],
        );
        assert!(r[0].starts_with("HTTP/1.1 401 Unauthorized"), "{}", r[0]);
        assert!(r[1].starts_with("HTTP/1.1 401 Unauthorized"), "{}", r[1]);
        assert!(r[2].starts_with("HTTP/1.1 200 OK"), "{}", r[2]);
        assert!(r[3].starts_with("HTTP/1.1 200 OK") && r[3].contains(r#"{"status":"ok"}"#), "{}", r[3]);

        let r = serve_raw(ServeConfig::default(), PanicFixture { panics: 0 }, &[get("/metrics", ""), get("/health", "")]);
        assert!(r[0].starts_with("HTTP/1.1 200 OK"), "{}", r[0]);
        assert!(r[1].starts_with("HTTP/1.1 200 OK"), "{}", r[1]);
    }

    #[test]
    fn oversized_body_gets_413_over_http_even_without_auth() {
        let keyed = ServeConfig { api_key: Some("secret".into()), max_body_bytes: 1024, ..Default::default() };
        let r = serve_raw(
            keyed,
            PanicFixture { panics: 0 },
            &[
                format!("POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n", 1u64 << 40),
                format!("GET /health HTTP/1.1\r\nX-Big: {}\r\n\r\n", "a".repeat(MAX_HEADER_BYTES)),
                String::from("POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"),
            ],
        );
        assert!(r[0].starts_with("HTTP/1.1 413 Payload Too Large"), "{}", r[0]);
        assert!(r[1].starts_with("HTTP/1.1 431 Request Header Fields Too Large"), "{}", r[1]);
        assert!(r[2].starts_with("HTTP/1.1 501 Not Implemented"), "{}", r[2]);
    }

    #[test]
    fn cors_headers_are_opt_in() {
        let preflight = String::from("OPTIONS /v1/chat/completions HTTP/1.1\r\nOrigin: http://localhost:3000\r\n\r\n");
        let r = serve_raw(ServeConfig::default(), PanicFixture { panics: 0 }, &[get("/health", ""), preflight.clone(), chat_request()]);
        assert!(r[0].starts_with("HTTP/1.1 200 OK"));
        assert!(r[1].starts_with("HTTP/1.1 405 Method Not Allowed"), "{}", r[1]);
        for response in &r {
            assert!(!response.contains("Access-Control-Allow-"), "{response}");
        }

        let cors = ServeConfig { cors_origin: Some("http://localhost:3000".into()), ..Default::default() };
        let r = serve_raw(cors, PanicFixture { panics: 0 }, &[get("/health", ""), preflight, chat_request()]);
        assert!(r[1].starts_with("HTTP/1.1 204 No Content"), "{}", r[1]);
        for response in &r {
            assert!(response.contains("Access-Control-Allow-Origin: http://localhost:3000\r\n"), "{response}");
            assert!(response.contains("Vary: Origin\r\n"), "{response}");
        }
        let any = ServeConfig { cors_origin: Some("*".into()), ..Default::default() };
        let r = serve_raw(any, PanicFixture { panics: 0 }, &[get("/health", "")]);
        assert!(r[0].contains("Access-Control-Allow-Origin: *\r\n") && !r[0].contains("Vary:"));
    }

    #[test]
    fn backend_panic_fails_one_request_and_the_server_keeps_serving() {
        let r = serve_raw(ServeConfig::default(), PanicFixture { panics: 1 }, &[chat_request(), chat_request()]);
        assert!(r[0].starts_with("HTTP/1.1 500 Internal Server Error"), "{}", r[0]);
        assert!(r[1].starts_with("HTTP/1.1 200 OK"), "{}", r[1]);
        let body: Value = serde_json::from_str(r[1].split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "pong");
    }
}
