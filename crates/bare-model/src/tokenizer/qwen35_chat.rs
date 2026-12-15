use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    path::Path,
};

use minijinja::{context, Environment, Error, ErrorKind};
use serde_json::Value;

/// The checkpoint supplies the reasoning instructions and assistant prefixes.
pub struct Qwen35ChatTemplate(Environment<'static>);

fn function_name(tool: &Value) -> Result<&str, String> {
    let name = tool["function"]["name"].as_str().unwrap_or_default();
    if tool["type"] != "function"
        || name.is_empty()
        || name.contains(['<', '>'])
        || name.contains(char::is_whitespace)
    {
        return Err("expected a function tool with a valid name".into());
    }
    Ok(name)
}

fn call_arguments(call: &Value) -> Result<Value, String> {
    function_name(call)?;
    let args = &call["function"]["arguments"];
    let args = match args.as_str() {
        Some(raw) => {
            serde_json::from_str(raw).map_err(|e| format!("invalid tool arguments: {e}"))?
        }
        None => args.clone(),
    };
    let object = args
        .as_object()
        .ok_or("tool arguments must be a JSON object")?;
    if object
        .keys()
        .any(|key| key.is_empty() || key.contains(['<', '>', '\r', '\n']))
    {
        return Err("invalid tool parameter name".into());
    }
    Ok(args)
}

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
        Self::normalize(messages)?;
        Self::validate_effort(effort)
    }

    // The template consumes argument mappings and positional responses, not
    // OpenAI's JSON strings and IDs. Keep ordinary text history borrowed.
    fn normalize(messages: &[Value]) -> Result<Cow<'_, [Value]>, String> {
        if messages.is_empty() {
            return Err("qwen3_5 chat requires messages".into());
        }
        let mut started = false;
        let mut normalized = Cow::Borrowed(messages);
        let mut pending = HashMap::new();
        for (i, msg) in messages.iter().enumerate() {
            let result = msg["role"] == "tool";
            if !result && !pending.is_empty() {
                return Err("missing tool results before next message".into());
            }
            match msg["role"].as_str() {
                Some("system" | "developer") if !started => {}
                Some("user" | "assistant" | "tool") => started = true,
                Some("system" | "developer") => {
                    return Err("system/developer messages must precede the conversation".into())
                }
                role => return Err(format!("unsupported qwen3_5 text chat role {role:?}")),
            }
            if !msg["function_call"].is_null() {
                return Err("use tool_calls instead of function_call".into());
            }
            if !msg["tool_calls"].is_null() {
                let calls = msg["tool_calls"]
                    .as_array()
                    .ok_or("tool_calls must be an array")?;
                for (j, call) in calls.iter().enumerate() {
                    if msg["role"] != "assistant" {
                        return Err("only assistants can issue tool calls".into());
                    }
                    let id = call["id"].as_str().ok_or("missing tool call id")?;
                    if id.is_empty() || pending.insert(id, i + 1 + j).is_some() {
                        return Err("empty or duplicate tool call id".into());
                    }
                    normalized.to_mut()[i]["tool_calls"][j]["function"]["arguments"] =
                        call_arguments(call)?;
                }
            }
            if !msg["reasoning_content"].is_null()
                && (msg["role"] != "assistant" || !msg["reasoning_content"].is_string())
            {
                return Err("reasoning_content must be text on an assistant message".into());
            }
            if let Some(key) = msg.as_object().and_then(|fields| {
                fields.keys().find(|k| {
                    !(result && matches!(k.as_str(), "tool_call_id" | "is_error"))
                        && !matches!(
                            k.as_str(),
                            "role"
                                | "content"
                                | "reasoning_content"
                                | "tool_calls"
                                | "function_call"
                        )
                })
            }) {
                return Err(format!("unsupported qwen3_5 text message field {key:?}"));
            }
            match &msg["content"] {
                Value::String(_) => {}
                Value::Null if !result => {}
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
            if result {
                let id = msg["tool_call_id"].as_str().ok_or("missing tool_call_id")?;
                let slot = pending.remove(id).ok_or("unmatched tool_call_id")?;
                let out = normalized
                    .to_mut()
                    .get_mut(slot)
                    .ok_or("missing tool results")?;
                out.clone_from(msg);
                if let Some(error) = msg.get("is_error") {
                    if error.as_bool().ok_or("is_error must be boolean")? {
                        match &mut out["content"] {
                            Value::String(s) => s.insert_str(0, "Error: "),
                            Value::Array(parts) => {
                                parts.insert(0, serde_json::json!({"text":"Error: "}))
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
        }
        if !pending.is_empty() {
            return Err("missing tool results".into());
        }
        Ok(normalized)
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
        self.render_with_tools(messages, effort, &[])
    }

    pub fn validate_tools(tools: &[Value]) -> Result<(), String> {
        let mut names = HashSet::new();
        for tool in tools {
            let name = function_name(tool)?;
            if !names.insert(name) {
                return Err(format!("duplicate tool {name}"));
            }
            let function = &tool["function"];
            if function.get("description").is_some_and(|d| !d.is_string())
                || function.get("parameters").is_some_and(|p| {
                    !p.is_object()
                        || p.get("type").is_some_and(|t| t != "object")
                        || p.get("properties").is_some_and(|v| !v.is_object())
                })
            {
                return Err(format!("invalid definition for tool {name}"));
            }
            if let Some(required) = function["parameters"].get("required") {
                let mut keys = HashSet::new();
                if !required.as_array().is_some_and(|items| {
                    items
                        .iter()
                        .all(|item| item.as_str().is_some_and(|key| keys.insert(key)))
                }) {
                    return Err(format!(
                        "tool {name}: required must be an array of unique strings"
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn render_with_tools(
        &self,
        messages: &[Value],
        effort: f32,
        tools: &[Value],
    ) -> Result<String, String> {
        let level = Self::validate_effort(effort)?;
        let messages = Self::normalize(messages)?;
        Self::validate_tools(tools)?;
        self.0
            .get_template("chat")
            .and_then(|template| {
                template.render(context!(
                    messages => messages, tools => tools, enable_thinking => effort != 0.0,
                    reasoning_effort => level,
                    add_generation_prompt => true,
                ))
            })
            .map_err(|e| format!("qwen3_5 chat template: {e}"))
    }
}
