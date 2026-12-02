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

use scheduler::{ResponseEvents, ServerChunk};

pub use metrics::{MetricsBackend, ServerMetrics};
pub use scheduler::{BatchInferenceBackend, BatchRequest};

pub fn server_banner() -> &'static str {
    "bare-server v0.4 (OpenAI + Anthropic HTTP/SSE)"
}

#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub api_key: Option<String>,
    pub max_queue: usize,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            max_queue: 32,
        }
    }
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
}

#[derive(Debug, Deserialize)]
struct CompletionReq {
    prompt: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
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
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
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

fn parse_chat_request<B: BatchInferenceBackend>(body: &[u8]) -> Result<(GenerateParams, bool), String> {
    let parsed: ChatCompletionReq = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    validate_choices(parsed.n, parsed.stream, parsed.temperature.unwrap_or(0.0))?;
    let reasoning_effort = parse_effort(parsed.reasoning_effort.as_ref())?;
    let stop = parse_stop_sequences(parsed.stop.as_ref());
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
    Ok((
        GenerateParams {
            prompt,
            messages: parsed.messages,
            tools: parsed.tools,
            tool_choice: parsed.tool_choice,
            is_chat: true,
            max_tokens: parsed.max_tokens,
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
            retain_prompt: parsed.stream,
        },
        parsed.stream,
    ))
}

fn default_max_tokens() -> usize {
    512
}

fn parse_stop_sequences(val: Option<&Value>) -> Vec<String> {
    match val {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .filter(|s| !s.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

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

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, String> {
    let mut reader = BufReader::new(stream);
    let mut req_line = String::new();
    let n = reader
        .read_line(&mut req_line)
        .map_err(|e| format!("failed to read request line: {e}"))?;
    if n == 0 {
        return Err(String::from("empty request"));
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts
        .next()
        .unwrap_or("/")
        .split('?')
        .next()
        .unwrap_or("/")
        .to_string();

    let mut headers = HashMap::new();
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .map_err(|e| format!("failed to read header: {e}"))?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if key == "content-length" {
                content_len = val.parse::<usize>().unwrap_or(0);
            }
            headers.insert(key, val);
        }
    }

    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("failed to read body: {e}"))?;
    }
    Ok(HttpRequest {
        method,
        path,
        headers,
        body,
    })
}

const CORS_HEADERS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n";

fn write_json_response(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\n{CORS_HEADERS}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_text_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\n{CORS_HEADERS}Content-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_cors_preflight(stream: &mut TcpStream) {
    let resp = format!("HTTP/1.1 204 No Content\r\n{CORS_HEADERS}Content-Length: 0\r\nConnection: close\r\n\r\n");
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

pub fn format_sse_data(payload: &str) -> String {
    format!("data: {payload}\n\n")
}

pub fn is_authorized(headers: &HashMap<String, String>, api_key: Option<&str>) -> bool {
    let Some(expected) = api_key else {
        return true;
    };
    headers.get("x-api-key").is_some_and(|value| value == expected)
        || headers.get("authorization").is_some_and(|auth| {
            auth.split_once(' ').is_some_and(|(scheme, token)| {
                scheme.eq_ignore_ascii_case("bearer") && token == expected
            })
        })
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

fn serve_connections<B: BatchInferenceBackend + Send + 'static>(
    connections: impl IntoIterator<Item = std::io::Result<TcpStream>>,
    backend: B,
    config: ServeConfig,
) -> Result<(), String> {
    let model_id: Arc<str> = Arc::from(backend.model_id());
    let (tx, rx) = mpsc::sync_channel(config.max_queue.max(1));
    let metrics = Arc::new(ServerMetrics::new());
    let worker_metrics = metrics.clone();
    std::thread::spawn(move || scheduler::run(backend, rx, &worker_metrics));

    let config = Arc::new(config);
    for stream in connections.into_iter().flatten() {
        let (model_id, config, tx, metrics) =
            (model_id.clone(), config.clone(), tx.clone(), metrics.clone());
        std::thread::spawn(move || handle_connection::<B>(stream, &tx, &metrics, &config, &model_id));
    }
    Ok(())
}

fn handle_connection<B: BatchInferenceBackend>(
    mut stream: TcpStream,
    tx: &mpsc::SyncSender<BatchRequest>,
    metrics: &Arc<ServerMetrics>,
    config: &ServeConfig,
    model_id: &str,
) {
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_secs(10)));
    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err(e) => {
            write_json_response(
                &mut stream,
                "400 Bad Request",
                &json!({"error": e}).to_string(),
            );
            return;
        }
    };

    if req.method == "OPTIONS" {
        write_cors_preflight(&mut stream);
        return;
    }

    if req.path.starts_with("/v1/") && !is_authorized(&req.headers, config.api_key.as_deref()) {
        let message = "invalid or missing API key";
        let body = if matches!(req.path.as_str(), "/v1/messages" | "/v1/messages/count_tokens") {
            anthropic::error("authentication_error", message)
        } else {
            json!({"error":{"message":message,"type":"authentication_error"}})
        };
        write_json_response(&mut stream, "401 Unauthorized", &body.to_string());
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            write_json_response(&mut stream, "200 OK", r#"{"status":"ok"}"#);
        }
        ("GET", "/metrics") => {
            write_text_response(&mut stream, "200 OK", metrics::METRICS_CONTENT_TYPE, &metrics.render());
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
        }
        ("POST", "/v1/completions") => {
            let parsed: CompletionReq = match serde_json::from_slice(&req.body) {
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
            let params = GenerateParams {
                prompt: parsed.prompt,
                messages: Vec::new(),
                tools: None,
                tool_choice: None,
                is_chat: false,
                max_tokens: parsed.max_tokens,
                temperature: parsed.temperature.unwrap_or(0.0),
                top_p: parsed.top_p.unwrap_or(1.0),
                seed: parsed.seed,
                stop: parse_stop_sequences(parsed.stop.as_ref()),
                reasoning_effort: 0.0,
                image_urls: Vec::new(),
                response_format: ResponseFormat::Text,
                refusal_guard: true,
                choice_index: 0,
                choice_count: parsed.n,
                retain_prompt: parsed.stream,
            };
            deliver(&mut stream, tx, metrics, model_id, params, Protocol::OpenAi, parsed.stream);
        }
        ("POST", "/v1/chat/completions") => {
            let (params, streaming) = match parse_chat_request::<B>(&req.body) {
                Ok(v) => v,
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        "400 Bad Request",
                        &json!({"error": {"message": e, "type": "invalid_request_error"}}).to_string(),
                    );
                    return;
                }
            };
            deliver(&mut stream, tx, metrics, model_id, params, Protocol::OpenAi, streaming);
        }
        ("POST", "/v1/messages" | "/v1/messages/count_tokens") => {
            let count_only = req.path.ends_with("/count_tokens");
            let parsed = match anthropic::parse(&req.body, count_only) {
                Ok(parsed) => parsed,
                Err(error) => {
                    write_json_response(
                        &mut stream, "400 Bad Request",
                        &anthropic::error("invalid_request_error", &error).to_string(),
                    );
                    return;
                }
            };
            let protocol = if count_only { Protocol::CountTokens } else { Protocol::Anthropic };
            deliver(&mut stream, tx, metrics, model_id, parsed.params, protocol, parsed.stream);
        }
        _ => {
            write_json_response(
                &mut stream,
                "404 Not Found",
                r#"{"error":"not found"}"#,
            );
        }
    }
}

fn write_openai_error(stream: &mut TcpStream, status: &str, kind: &str, message: &str) {
    write_json_response(stream, status, &json!({"error":{"type":kind,"message":message}}).to_string());
}

fn deliver(
    stream: &mut TcpStream,
    tx: &mpsc::SyncSender<BatchRequest>,
    metrics: &Arc<ServerMetrics>,
    model_id: &str,
    mut params: GenerateParams,
    protocol: Protocol,
    streaming: bool,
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
        for index in 0..choices {
            job.event(index, StreamEvent::Start { prompt_tokens: 0, cached_tokens: 0 });
            job.event(index, StreamEvent::Content(text.clone()));
            job.finish(index, Ok(GenerateStats { finish_reason: "stop".into(), ..Default::default() }));
        }
    } else if let Err(e) = tx.try_send(job) {
        let (status, openai_kind, anthropic_kind, message) = match e {
            mpsc::TrySendError::Full(_) => ("429 Too Many Requests", "rate_limit_error", "rate_limit_error", "request queue full"),
            mpsc::TrySendError::Disconnected(_) => ("503 Service Unavailable", "server_error", "api_error", "inference worker unavailable"),
        };
        if protocol == Protocol::OpenAi {
            write_openai_error(stream, status, openai_kind, message);
        } else {
            write_json_response(stream, status, &anthropic::error(anthropic_kind, message).to_string());
        }
        return;
    }
    let rx = &connection.receiver;
    match protocol {
        Protocol::Anthropic => anthropic::generate(stream, model_id, thinking, streaming, ResponseEvents { rx }),
        Protocol::OpenAi => handle_generation(stream, model_id, is_chat, streaming, choices, rx),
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
    streaming: bool,
    choices: usize,
    rx: &mpsc::Receiver<ServerChunk>,
) {
    static NEXT_REQUEST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let ordinal = NEXT_REQUEST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let id = format!("{}-{ordinal}", if is_chat { "bare-chat" } else { "bare-cmpl" });
    if streaming {
        let hdr = format!(
            "HTTP/1.1 200 OK\r\n{CORS_HEADERS}Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
        );
        if stream.write_all(hdr.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }
        let mut aborted = false;
        let res = (ResponseEvents { rx }).choice(stream, |stream, ev| {
            let payload = if is_chat {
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
                .to_string()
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
                .to_string()
            };
            let sse = format_sse_data(&payload);
            if stream.write_all(sse.as_bytes()).is_err() || stream.flush().is_err() {
                aborted = true;
                return false;
            }
            true
        });

        if !aborted {
            let (finish, prompt_toks, comp_toks, cached_tokens) = match res {
                Ok(s) => (
                    if s.finish_reason.is_empty() {
                        String::from("stop")
                    } else {
                        s.finish_reason
                    },
                    s.prompt_tokens,
                    s.completion_tokens,
                    s.cached_tokens,
                ),
                Err(e) => {
                    let payload = json!({"error": {"message": e, "type": "server_error"}}).to_string();
                    let _ = stream.write_all(format_sse_data(&payload).as_bytes());
                    let _ = stream.write_all(format_sse_data("[DONE]").as_bytes());
                    let _ = stream.flush();
                    return;
                }
            };
            if is_chat {
                let end_payload = json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                        "completion_tokens": comp_toks,
                        "total_tokens": prompt_toks + comp_toks
                    }
                })
                .to_string();
                let _ = stream.write_all(format_sse_data(&end_payload).as_bytes());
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
            assert_eq!(parsed_stream, stream);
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

    fn fixture_http_response(body: Value, fail: bool) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let (socket, _) = listener.accept().unwrap();
        let body = body.to_string();
        write!(client, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        serve_connections([Ok(socket)], StructuredFixture { fail }, ServeConfig::default()).unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        response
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
}
