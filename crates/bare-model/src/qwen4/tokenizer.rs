use std::collections::HashMap;
use std::path::Path;

use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::Value;
use tiktoken_rs::CoreBPE;

const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const BASE: usize = 248044;
pub const IM_START: u32 = 248045;
pub const IM_END: u32 = 248046;
pub const THINK: u32 = 248068;
pub const END_THINK: u32 = 248069;

pub struct Qwen4Tokenizer(CoreBPE);

impl Qwen4Tokenizer {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let data = std::fs::read_to_string(dir.join("tiktoken.model")).map_err(|e| e.to_string())?;
        let mut seen = vec![false; BASE];
        let mut ranks = HashMap::with_capacity(BASE);
        for line in data.lines() {
            let (encoded, rank) = line.trim_end().split_once(' ').ok_or("invalid tiktoken.model line")?;
            let rank: usize = rank.parse().map_err(|_| "invalid BPE rank")?;
            let bytes = STANDARD.decode(encoded).map_err(|e| e.to_string())?;
            if rank >= BASE || seen[rank] || bytes.is_empty() || ranks.insert(bytes, rank as u32).is_some() {
                return Err("invalid or duplicate Qwen4 BPE entry".into());
            }
            seen[rank] = true;
        }
        if ranks.len() != BASE || !(0..=255u8).all(|b| ranks.contains_key(&[b][..])) {
            return Err("incomplete Qwen4 BPE vocabulary".into());
        }
        let cfg = super::read_json(dir, "tokenizer_config.json")?;
        let known = &cfg["added_tokens_decoder"];
        let mut specials = HashMap::new();
        for id in BASE as u32..248320 {
            let text = known[id.to_string()]["content"].as_str().map(str::to_owned)
                .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            if specials.insert(text, id).is_some() { return Err("duplicate Qwen4 control token".into()); }
        }
        for (text, id) in [("<|im_start|>", IM_START), ("<|im_end|>", IM_END), ("<think>", THINK), ("</think>", END_THINK)] {
            if specials.get(text) != Some(&id) { return Err(format!("invalid Qwen4 control ID: {text}")); }
        }
        CoreBPE::new(ranks.into_iter().collect(), specials.into_iter().collect(), PATTERN)
            .map(Self).map_err(|e| e.to_string())
    }

    pub fn encode_raw(&self, text: &str) -> Vec<u32> { self.0.encode_ordinary(text) }

    pub fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, String> {
        self.0.decode_bytes(tokens).map_err(|e| e.to_string())
    }

    fn role(&self, ids: &mut Vec<u32>, role: &str) {
        ids.push(IM_START);
        ids.extend(self.encode_raw(&format!("{role}\n")));
    }

    pub fn encode_chat(&self, messages: &[Value], effort: f32) -> Result<Vec<u32>, String> {
        let level = if effort == 0.0 { "off" } else if effort >= 0.99 { "xhigh" }
                    else if effort >= 0.7 { "high" } else { "low" };
        let mut ids = Vec::new();
        self.role(&mut ids, "system");
        ids.extend(self.encode_raw(&format!("Reasoning effort is set to {level}.")));
        ids.extend([IM_END,198]);
        for msg in messages {
            let role = match msg["role"].as_str() {
                Some("developer") => "system",
                Some(r @ ("system" | "user" | "assistant")) => r,
                _ => return Err("Qwen4 supports system, user and assistant text messages".into()),
            };
            if msg["tool_calls"].as_array().is_some_and(|a| !a.is_empty()) {
                return Err("Qwen4 tool calls are unsupported".into());
            }
            self.role(&mut ids, role);
            let mut parts = Vec::new();
            match &msg["content"] {
                Value::String(s) => parts.push(s.as_str()),
                Value::Null => (),
                Value::Array(a) => for part in a {
                    if let Some(s) = part.as_str() { parts.push(s); }
                    else if part["type"] == "text" {
                        parts.push(part["text"].as_str().ok_or("invalid Qwen4 text part")?);
                    } else { return Err("Qwen4 only supports text content".into()); }
                },
                _ => return Err("invalid Qwen4 message content".into()),
            }
            if role == "assistant" {
                ids.push(THINK);
                let reasoning = msg.get("reasoning_content").or_else(|| msg.get("reasoning"));
                if let Some(v) = reasoning.filter(|v| !v.is_null()) {
                    ids.extend(self.encode_raw(v.as_str().ok_or("expected text reasoning")?.trim()));
                }
                ids.push(END_THINK);
                for part in &mut parts {
                    *part = part.trim_start();
                    if !part.is_empty() { break; }
                }
                for part in parts.iter_mut().rev() {
                    *part = part.trim_end();
                    if !part.is_empty() { break; }
                }
            }
            for part in parts { ids.extend(self.encode_raw(part)); }
            ids.extend([IM_END,198]);
        }
        self.role(&mut ids, "assistant");
        ids.push(THINK);
        if level == "off" { ids.push(END_THINK); }
        Ok(ids)
    }
}
