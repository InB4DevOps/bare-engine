//! Model-agnostic engine interface and generation loop.
//!
//! Inkling, Qwen3 MoE and Qwen3.5 text implement `BareModelEngine`.

use std::path::Path;
use std::time::Instant;

use crate::engine::{argmax_f32, GenOutput, InklingEngine};
use crate::qwen3_moe::Qwen3MoeEngine;
use crate::sampling::{logits_to_probs, sample_from_probs, Rng, SamplingParams};

pub trait BareModelEngine {
    /// `model_type` from config.json.
    fn model_type(&self) -> &'static str;
    fn eos_token_id(&self) -> u32;
    fn is_stop_token(&self, token: u32) -> bool {
        token == self.eos_token_id()
    }
    /// Vocabulary entries that may be sampled (excludes padding rows).
    fn vocab_size(&self) -> usize;
    fn max_seq_len(&self) -> usize;
    /// Number of successfully committed input tokens.
    fn pos(&self) -> usize;
    /// With a consumed-input KV limit, the last resident row still predicts one token.
    fn remaining_output_tokens(&self) -> usize {
        self.max_seq_len().saturating_sub(self.pos()).saturating_add(1)
    }
    fn reset_caches(&mut self) -> Result<(), String>;
    /// Prompt tokens already resident that a request may skip (0 = reset required).
    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize;
    /// Runs `tokens` after the current position; returns the greedy next token.
    /// `logits()` then holds the next-token distribution.
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String>;
    /// Feeds one token; returns the greedy next token and updates `logits()`.
    fn decode_step(&mut self, token: u32) -> Result<u32, String>;
    /// Configure an optional greedy accelerator before the first prompt chunk.
    fn prepare_generation(&mut self, _greedy: bool) {}
    /// Return one verified prediction, leaving the cursor at the consumed input.
    fn greedy_step(&mut self, token: u32, _remaining: usize) -> Result<u32, String> {
        self.decode_step(token)
    }
    /// Logits of the most recent `prefill` / `decode_step`.
    fn logits(&self) -> &[f32];
}

/// Which backend a model directory needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    Inkling,
    Qwen3Moe,
    Qwen35,
}

impl ModelKind {
    pub fn from_model_type(model_type: &str) -> Result<Self, String> {
        match model_type {
            "inkling2_loop" => Ok(Self::Inkling),
            "qwen3_moe" => Ok(Self::Qwen3Moe),
            "qwen3_5" => Ok(Self::Qwen35),
            other => Err(format!("unsupported model_type {other:?} (supported: inkling2_loop, qwen3_moe, qwen3_5)")),
        }
    }

    /// Reads `model_type` (top level, else `text_config.model_type`) from `config.json`.
    pub fn detect(dir: &Path) -> Result<Self, String> {
        let p = dir.join("config.json");
        let text = std::fs::read_to_string(&p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
        Self::detect_json(&text)
    }

    pub fn detect_json(text: &str) -> Result<Self, String> {
        let v: serde_json::Value = serde_json::from_str(text).map_err(|e| format!("invalid config.json: {e}"))?;
        let mt = v
            .get("model_type")
            .and_then(|m| m.as_str())
            .or_else(|| v.get("text_config").and_then(|t| t.get("model_type")).and_then(|m| m.as_str()))
            .ok_or_else(|| String::from("config.json has no model_type"))?;
        Self::from_model_type(mt)
    }
}

/// Generates up to `max_new_tokens` after `prompt` (which must extend the resident prefix
/// by at least one token when `reuse > 0`). Greedy when `sampling.is_greedy()`, otherwise
/// temperature / top-p sampling. `on_tokens` may return `false` to stop.
pub fn generate_stream(
    engine: &mut dyn BareModelEngine,
    prompt: &[u32],
    max_new_tokens: usize,
    sampling: &SamplingParams,
    on_tokens: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<GenOutput, String> {
    if prompt.is_empty() {
        return Err(String::from("prompt cannot be empty"));
    }
    let mut rng = Rng::from_seed(sampling.seed);
    let vocab = engine.vocab_size();
    let pick = |engine: &dyn BareModelEngine, greedy_tok: u32, rng: &mut Rng| -> u32 {
        if sampling.is_greedy() {
            greedy_tok
        } else {
            let probs = logits_to_probs(engine.logits(), vocab, sampling.temperature, sampling.top_p);
            sample_from_probs(&probs, rng)
        }
    };
    let t_pre = Instant::now();
    engine.prepare_generation(sampling.is_greedy());
    let g = engine.prefill(prompt)?;
    let max_new_tokens = max_new_tokens.min(engine.remaining_output_tokens());
    let mut next = pick(engine, g, &mut rng);
    let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let mut generated = Vec::with_capacity(max_new_tokens.min(engine.max_seq_len()));
    let t_dec = Instant::now();
    while generated.len() < max_new_tokens {
        generated.push(next);
        if !on_tokens(&[next]) || engine.is_stop_token(next) || generated.len() == max_new_tokens {
            break;
        }
        if engine.pos() + 1 > engine.max_seq_len() {
            break;
        }
        let g = if sampling.is_greedy() {
            engine.greedy_step(next, max_new_tokens - generated.len())?
        } else {
            engine.decode_step(next)?
        };
        next = pick(engine, g, &mut rng);
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let decode_tok_s = if generated.len() > 1 && decode_ms > 0.0 {
        (generated.len() - 1) as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    Ok(GenOutput { token_ids: generated, prefill_ms, decode_ms, decode_tok_s })
}

impl BareModelEngine for Qwen3MoeEngine {
    fn model_type(&self) -> &'static str {
        "qwen3_moe"
    }
    fn eos_token_id(&self) -> u32 {
        self.config().eos_token_id
    }
    fn vocab_size(&self) -> usize {
        self.config().vocab_size
    }
    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
    fn pos(&self) -> usize {
        self.pos
    }
    fn reset_caches(&mut self) -> Result<(), String> {
        Qwen3MoeEngine::reset_caches(self)
    }
    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        Qwen3MoeEngine::prefix_reuse_len(self, prompt)
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        Qwen3MoeEngine::prefill(self, tokens)
    }
    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        Qwen3MoeEngine::decode_step(self, token)
    }
    fn logits(&self) -> &[f32] {
        Qwen3MoeEngine::logits(self)
    }
}

impl BareModelEngine for InklingEngine {
    fn model_type(&self) -> &'static str {
        "inkling2_loop"
    }
    fn eos_token_id(&self) -> u32 {
        self.config().eos_token_id
    }
    // Deliberately the unpadded size: padding rows of the LM head must never be sampled.
    #[allow(clippy::misnamed_getters)]
    fn vocab_size(&self) -> usize {
        self.config().text_config.unpadded_vocab_size
    }
    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
    fn pos(&self) -> usize {
        self.pos
    }
    fn reset_caches(&mut self) -> Result<(), String> {
        InklingEngine::reset_caches(self)
    }
    fn prefix_reuse_len(&self, prompt: &[u32]) -> usize {
        InklingEngine::prefix_reuse_len(self, prompt, false)
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        let tok = self.prefill_chunked(tokens, &[], |_, _, _, _| Ok(()))?;
        self.set_trait_logits_row(None);
        Ok(tok)
    }
    fn decode_step(&mut self, token: u32) -> Result<u32, String> {
        self.step_one_token(token)?;
        self.set_trait_logits_row(Some(0));
        Ok(argmax_f32(&self.logits_row_slice(0)[..self.config().text_config.unpadded_vocab_size]) as u32)
    }
    fn logits(&self) -> &[f32] {
        self.trait_logits()
    }
}
