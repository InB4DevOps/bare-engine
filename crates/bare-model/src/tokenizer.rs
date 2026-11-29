use std::path::Path;

use tokenizers::Tokenizer;

pub struct BareTokenizer {
    inner: Tokenizer,
}

impl BareTokenizer {
    pub fn from_dir(model_dir: impl AsRef<Path>) -> Result<Self, String> {
        let path = model_dir.as_ref().join("tokenizer.json");
        let inner = Tokenizer::from_file(&path)
            .map_err(|e| format!("failed to load {}: {e}", path.display()))?;
        Ok(Self { inner })
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, String> {
        let enc = self
            .inner
            .encode(text, add_special_tokens)
            .map_err(|e| format!("tokenizer encode error: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, String> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|e| format!("tokenizer decode error: {e}"))
    }

    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }
}

/// Formats a single-turn chat prompt using Inkling-2-Mini's chat_template.jinja structure.
pub fn format_chat_prompt(system: Option<&str>, user: &str, reasoning_effort: f32) -> String {
    let eff = reasoning_effort.clamp(0.0, 0.99);
    let mut out = String::new();
    if let Some(sys) = system {
        if !sys.is_empty() {
            out.push_str("<|message_system|><|content_text|>");
            out.push_str(sys);
            out.push_str("<|end_message|>");
        }
    }
    out.push_str("<|message_system|><|content_text|>Thinking effort level: ");
    if eff == 0.0 {
        out.push('0');
    } else {
        out.push_str(&format!("{eff}"));
    }
    out.push_str("<|end_message|>");
    out.push_str("<|message_user|><|content_text|>");
    out.push_str(user);
    out.push_str("<|end_message|><|message_model|>");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_prompt_formatting() {
        let p = format_chat_prompt(Some("Be concise."), "Hello", 0.0);
        assert!(p.starts_with("<|message_system|><|content_text|>Be concise.<|end_message|>"));
        assert!(p.contains("Thinking effort level: 0<|end_message|>"));
        assert!(p.ends_with("<|message_user|><|content_text|>Hello<|end_message|><|message_model|>"));
    }
}
