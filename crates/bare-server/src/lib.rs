use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{mpsc, Arc};

use serde::Deserialize;
use serde_json::{json, Value};

pub mod metrics;

pub use metrics::{MetricsBackend, ServerMetrics};

pub fn server_banner() -> &'static str {
    "bare-server v0.1 (OpenAI HTTP/SSE)"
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
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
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
            _ => {}
        }
    }
    let u = user.ok_or_else(|| String::from("no user message in chat request"))?;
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

const CORS_HEADERS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n";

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
    let Some(auth) = headers.get("authorization") else {
        return false;
    };
    let token = auth
        .strip_prefix("Bearer ")
        .or_else(|| auth.strip_prefix("bearer "))
        .unwrap_or("")
        .trim();
    token == expected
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

struct QueuedJob {
    stream: TcpStream,
    params: GenerateParams,
    is_chat: bool,
    streaming: bool,
}

pub fn serve_http(
    bind_addr: &str,
    backend: impl InferenceBackend + Send + 'static,
) -> Result<(), String> {
    serve_http_with_config(bind_addr, backend, ServeConfig::default())
}

pub fn serve_http_with_config(
    bind_addr: &str,
    mut backend: impl InferenceBackend + Send + 'static,
    config: ServeConfig,
) -> Result<(), String> {
    let listener =
        TcpListener::bind(bind_addr).map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
    let model_id = backend.model_id().to_string();
    let (tx, rx) = mpsc::sync_channel::<QueuedJob>(config.max_queue.max(1));
    let metrics = Arc::new(ServerMetrics::new());

    let worker_metrics = Arc::clone(&metrics);
    std::thread::spawn(move || {
        while let Ok(mut job) = rx.recv() {
            let mut recording = MetricsBackend { inner: &mut backend, metrics: &worker_metrics };
            handle_generation(
                &mut job.stream,
                &mut recording,
                &job.params,
                job.is_chat,
                job.streaming,
            );
        }
    });

    for conn in listener.incoming() {
        let mut stream = match conn {
            Ok(s) => s,
            Err(_) => continue,
        };
        let req = match read_http_request(&mut stream) {
            Ok(r) => r,
            Err(e) => {
                write_json_response(
                    &mut stream,
                    "400 Bad Request",
                    &json!({"error": e}).to_string(),
                );
                continue;
            }
        };

        if req.method == "OPTIONS" {
            write_cors_preflight(&mut stream);
            continue;
        }

        if req.path.starts_with("/v1/") && !is_authorized(&req.headers, config.api_key.as_deref()) {
            write_json_response(
                &mut stream,
                "401 Unauthorized",
                r#"{"error":{"message":"invalid or missing bearer token","type":"authentication_error"}}"#,
            );
            continue;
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
                        continue;
                    }
                };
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
                };
                if let Err(e) = tx.try_send(QueuedJob {
                    stream,
                    params,
                    is_chat: false,
                    streaming: parsed.stream,
                }) {
                    reject_queued_job(e);
                }
            }
            ("POST", "/v1/chat/completions") => {
                let parsed: ChatCompletionReq = match serde_json::from_slice(&req.body) {
                    Ok(v) => v,
                    Err(e) => {
                        write_json_response(
                            &mut stream,
                            "400 Bad Request",
                            &json!({"error": e.to_string()}).to_string(),
                        );
                        continue;
                    }
                };
                let effort = match parse_effort(parsed.reasoning_effort.as_ref()) {
                    Ok(e) => e,
                    Err(e) => {
                        write_json_response(
                            &mut stream,
                            "400 Bad Request",
                            &json!({"error": e}).to_string(),
                        );
                        continue;
                    }
                };
                let (_, user, image_urls) = match extract_chat_multimodal(&parsed.messages) {
                    Ok(v) => v,
                    Err(_) => (None, String::new(), Vec::new()),
                };
                let params = GenerateParams {
                    prompt: user,
                    messages: parsed.messages,
                    tools: parsed.tools,
                    tool_choice: parsed.tool_choice,
                    is_chat: true,
                    max_tokens: parsed.max_tokens,
                    temperature: parsed.temperature.unwrap_or(0.0),
                    top_p: parsed.top_p.unwrap_or(1.0),
                    seed: parsed.seed,
                    stop: parse_stop_sequences(parsed.stop.as_ref()),
                    reasoning_effort: effort,
                    image_urls,
                };
                if let Err(e) = tx.try_send(QueuedJob {
                    stream,
                    params,
                    is_chat: true,
                    streaming: parsed.stream,
                }) {
                    reject_queued_job(e);
                }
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
    Ok(())
}

/// Answers a request the generation queue could not take with 503 instead of dropping it.
fn reject_queued_job(e: mpsc::TrySendError<QueuedJob>) {
    let mut job = match e {
        mpsc::TrySendError::Full(job) | mpsc::TrySendError::Disconnected(job) => job,
    };
    write_json_response(&mut job.stream, "503 Service Unavailable", r#"{"error":"request queue full"}"#);
}

fn handle_generation(
    stream: &mut TcpStream,
    backend: &mut dyn InferenceBackend,
    params: &GenerateParams,
    is_chat: bool,
    streaming: bool,
) {
    let model_id = backend.model_id().to_string();
    if streaming {
        let hdr = format!(
            "HTTP/1.1 200 OK\r\n{CORS_HEADERS}Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
        );
        if stream.write_all(hdr.as_bytes()).is_err() || stream.flush().is_err() {
            return;
        }
        let mut aborted = false;
        let res = backend.generate_stream(params, &mut |ev| {
            if client_disconnected(stream) {
                aborted = true;
                return false;
            }
            let payload = if is_chat {
                let delta = match ev {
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
                    "id": "bare-chat-1",
                    "object": "chat.completion.chunk",
                    "model": model_id,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
                })
                .to_string()
            } else {
                let txt = match ev {
                    StreamEvent::Content(c) | StreamEvent::Reasoning(c) => c,
                    StreamEvent::ToolCall { .. } => String::new(),
                };
                if txt.is_empty() {
                    return true;
                }
                json!({
                    "id": "bare-cmpl-1",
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
            let (finish, prompt_toks, comp_toks) = match res {
                Ok(s) => (
                    if s.finish_reason.is_empty() {
                        String::from("stop")
                    } else {
                        s.finish_reason
                    },
                    s.prompt_tokens,
                    s.completion_tokens,
                ),
                Err(_) => (String::from("stop"), 0, 0),
            };
            if is_chat {
                let end_payload = json!({
                    "id": "bare-chat-1",
                    "object": "chat.completion.chunk",
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": prompt_toks,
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
        let mut full_text = String::new();
        let mut full_reasoning = String::new();
        let mut tool_calls: Vec<Value> = Vec::new();
        match backend.generate_stream(params, &mut |ev| {
            if client_disconnected(stream) {
                return false;
            }
            match ev {
                StreamEvent::Reasoning(r) => full_reasoning.push_str(&r),
                StreamEvent::Content(c) => full_text.push_str(&c),
                StreamEvent::ToolCall {
                    id,
                    name,
                    arguments,
                    ..
                } => tool_calls.push(json!({
                    "id": id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments}
                })),
            }
            true
        }) {
            Ok(stats) => {
                let finish = if !stats.finish_reason.is_empty() {
                    stats.finish_reason
                } else if !tool_calls.is_empty() {
                    String::from("tool_calls")
                } else {
                    String::from("stop")
                };
                let body = if is_chat {
                    let mut msg = json!({
                        "role": "assistant",
                        "content": if full_text.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::String(full_text) }
                    });
                    if !full_reasoning.is_empty() {
                        msg["reasoning_content"] = Value::String(full_reasoning);
                    }
                    if !tool_calls.is_empty() {
                        msg["tool_calls"] = Value::Array(tool_calls);
                    }
                    json!({
                        "id": "bare-chat-1",
                        "object": "chat.completion",
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "message": msg,
                            "finish_reason": finish
                        }],
                        "usage": {
                            "prompt_tokens": stats.prompt_tokens,
                            "completion_tokens": stats.completion_tokens,
                            "total_tokens": stats.prompt_tokens + stats.completion_tokens
                        }
                    })
                    .to_string()
                } else {
                    json!({
                        "id": "bare-cmpl-1",
                        "object": "text_completion",
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "text": full_text,
                            "finish_reason": finish
                        }],
                        "usage": {
                            "prompt_tokens": stats.prompt_tokens,
                            "completion_tokens": stats.completion_tokens,
                            "total_tokens": stats.prompt_tokens + stats.completion_tokens
                        }
                    })
                    .to_string()
                };
                write_json_response(stream, "200 OK", &body);
            }
            Err(e) => {
                write_json_response(
                    stream,
                    "500 Internal Server Error",
                    &json!({"error": e}).to_string(),
                );
            }
        }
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
}
