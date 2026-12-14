use std::path::Path;

use minijinja::{context, Environment, Error, ErrorKind};
use serde_json::Value;

/// The checkpoint supplies the reasoning instructions and assistant prefixes.
pub struct Qwen35ChatTemplate(Environment<'static>);

impl Qwen35ChatTemplate {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let path = dir.join("chat_template.jinja");
        let source =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |reason: String| -> Result<(), Error> {
            Err(Error::new(ErrorKind::InvalidOperation, reason))
        });
        env.add_template_owned("chat", source)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Self(env))
    }

    pub fn validate(messages: &[Value], effort: f32) -> Result<&'static str, String> {
        if messages.is_empty() {
            return Err("qwen3_5 chat requires messages".into());
        }
        let mut started = false;
        for msg in messages {
            match msg["role"].as_str() {
                Some("system" | "developer") if !started => {}
                Some("user" | "assistant") => started = true,
                Some("system" | "developer") => {
                    return Err("system/developer messages must precede the conversation".into())
                }
                role => return Err(format!("unsupported qwen3_5 text chat role {role:?}")),
            }
            if !msg["tool_calls"].is_null()
                && msg["tool_calls"].as_array().is_none_or(|a| !a.is_empty())
                || !msg["function_call"].is_null()
            {
                return Err("qwen3_5 tool calls are unsupported".into());
            }
            if !msg["reasoning_content"].is_null()
                && (msg["role"] != "assistant" || !msg["reasoning_content"].is_string())
            {
                return Err("reasoning_content must be text on an assistant message".into());
            }
            if let Some(key) = msg.as_object().and_then(|fields| {
                fields.keys().find(|k| {
                    !matches!(
                        k.as_str(),
                        "role" | "content" | "reasoning_content" | "tool_calls" | "function_call"
                    )
                })
            }) {
                return Err(format!("unsupported qwen3_5 text message field {key:?}"));
            }
            match &msg["content"] {
                Value::String(_) | Value::Null => {}
                Value::Array(parts) => {
                    for part in parts {
                        if !part["text"].is_string()
                            || part
                                .get("type")
                                .is_some_and(|t| t != "text" && t != "input_text")
                            || part.as_object().is_some_and(|fields| {
                                fields.keys().any(|key| key != "type" && key != "text")
                            })
                        {
                            return Err("qwen3_5 is text-only; image, video and other nontext parts are unsupported".into());
                        }
                    }
                }
                _ => return Err("qwen3_5 message content must be text or text parts".into()),
            }
        }
        Self::validate_effort(effort)
    }

    pub fn validate_effort(effort: f32) -> Result<&'static str, String> {
        match effort {
            0.0 | 0.9 | 0.99 => Ok("xhigh"),
            0.7 => Ok("medium"),
            0.2 => Ok("low"),
            _ => Err("qwen3_5 supports reasoning_effort none, low, medium, high or xhigh".into()),
        }
    }

    pub fn render(&self, messages: &[Value], effort: f32) -> Result<String, String> {
        let level = Self::validate(messages, effort)?;
        self.0
            .get_template("chat")
            .and_then(|template| {
                template.render(context!(
                    messages => messages, enable_thinking => effort != 0.0,
                    reasoning_effort => level,
                    add_generation_prompt => true,
                ))
            })
            .map_err(|e| format!("qwen3_5 chat template: {e}"))
    }
}
