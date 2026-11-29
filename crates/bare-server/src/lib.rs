use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};

use serde::Deserialize;
use serde_json::json;

pub fn server_banner() -> &'static str {
    "bare-server v0.1 (OpenAI HTTP/SSE)"
}

#[derive(Debug, Clone)]
pub struct GenerateParams {
    pub prompt: String,
    pub is_chat: bool,
    pub max_tokens: usize,
    pub reasoning_effort: f32,
    pub image_urls: Vec<String>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

pub trait InferenceBackend {
    fn model_id(&self) -> &str;
    fn generate_stream(
        &mut self,
        params: &GenerateParams,
        on_chunk: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenerateStats, String>;
}

#[derive(Debug, Deserialize)]
struct CompletionReq {
    prompt: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    stream: bool,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    role: String,
    content: serde_json::Value,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionReq {
    messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    reasoning_effort: Option<f32>,
}

fn default_max_tokens() -> usize {
    128
}

fn extract_content_parts(val: &serde_json::Value, images: &mut Vec<String>) -> String {
    match val {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(arr) => {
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
    messages: &[serde_json::Value],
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

pub fn extract_chat_prompt(messages: &[serde_json::Value]) -> Result<(Option<String>, String), String> {
    let (sys, u, _) = extract_chat_multimodal(messages)?;
    Ok((sys, u))
}

struct HttpRequest {
    method: String,
    path: String,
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
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse::<usize>().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("failed to read body: {e}"))?;
    }
    Ok(HttpRequest { method, path, body })
}

fn write_json_response(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

pub fn format_sse_data(payload: &str) -> String {
    format!("data: {payload}\n\n")
}

pub fn serve_http(bind_addr: &str, backend: &mut dyn InferenceBackend) -> Result<(), String> {
    let listener =
        TcpListener::bind(bind_addr).map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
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

        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") => {
                write_json_response(&mut stream, "200 OK", r#"{"status":"ok"}"#);
            }
            ("GET", "/v1/models") => {
                let body = json!({
                    "object": "list",
                    "data": [{
                        "id": backend.model_id(),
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
                    is_chat: false,
                    max_tokens: parsed.max_tokens,
                    reasoning_effort: 0.0,
                    image_urls: Vec::new(),
                };
                handle_generation(&mut stream, backend, &params, false, parsed.stream);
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
                let msgs_val: Vec<serde_json::Value> = parsed
                    .messages
                    .into_iter()
                    .map(|m| json!({"role": m.role, "content": m.content}))
                    .collect();
                let (sys, user, image_urls) = match extract_chat_multimodal(&msgs_val) {
                    Ok(v) => v,
                    Err(e) => {
                        write_json_response(
                            &mut stream,
                            "400 Bad Request",
                            &json!({"error": e}).to_string(),
                        );
                        continue;
                    }
                };
                let combined = match sys {
                    Some(s) if !s.is_empty() => format!("{s}\n\n{user}"),
                    _ => user,
                };
                let params = GenerateParams {
                    prompt: combined,
                    is_chat: true,
                    max_tokens: parsed.max_tokens,
                    reasoning_effort: parsed.reasoning_effort.unwrap_or(0.0),
                    image_urls,
                };
                handle_generation(&mut stream, backend, &params, true, parsed.stream);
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

fn handle_generation(
    stream: &mut TcpStream,
    backend: &mut dyn InferenceBackend,
    params: &GenerateParams,
    is_chat: bool,
    streaming: bool,
) {
    let model_id = backend.model_id().to_string();
    if streaming {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
        let _ = stream.flush();
        let _ = backend.generate_stream(params, &mut |chunk| {
            let payload = if is_chat {
                json!({
                    "id": "bare-chat-1",
                    "object": "chat.completion.chunk",
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": null}]
                })
                .to_string()
            } else {
                json!({
                    "id": "bare-cmpl-1",
                    "object": "text_completion",
                    "model": model_id,
                    "choices": [{"index": 0, "text": chunk, "finish_reason": null}]
                })
                .to_string()
            };
            let sse = format_sse_data(&payload);
            stream.write_all(sse.as_bytes()).is_ok() && stream.flush().is_ok()
        });
        let done = format_sse_data("[DONE]");
        let _ = stream.write_all(done.as_bytes());
        let _ = stream.flush();
    } else {
        let mut full_text = String::new();
        match backend.generate_stream(params, &mut |chunk| {
            full_text.push_str(chunk);
            true
        }) {
            Ok(stats) => {
                let body = if is_chat {
                    json!({
                        "id": "bare-chat-1",
                        "object": "chat.completion",
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": full_text},
                            "finish_reason": "stop"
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
                            "finish_reason": "stop"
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
}
