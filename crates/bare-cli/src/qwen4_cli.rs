use std::path::Path;
use std::time::Instant;

use bare_model::engine::GenOutput;
use bare_model::qwen4::{Qwen4Engine, Qwen4Tokenizer};
use bare_model::{generate_stream, BareModelEngine, SamplingParams};
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig};
use bare_server::{GenerateParams, GenerateStats, InferenceBackend, StreamEvent};
use serde_json::{json, Value};

mod draft;
pub(crate) use draft::DraftOptions;

pub struct Backend {
    pub engine: Qwen4Engine,
    draft: Option<draft::Draft>,
    tokenizer: Qwen4Tokenizer,
    id: String,
}

fn pending_text(pending: &mut Vec<u8>, stops: &[String], flush: bool) -> (String, bool) {
    let stop = stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| pending.windows(s.len()).position(|w| w == s.as_bytes()))
        .min();
    let end = if let Some(i) = stop {
        i
    } else if flush {
        pending.len()
    } else {
        let held = stops
            .iter()
            .filter_map(|s| {
                (1..=s.len().min(pending.len()))
                    .rev()
                    .find(|&n| pending.ends_with(&s.as_bytes()[..n]))
            })
            .max()
            .unwrap_or(0);
        pending.len() - held
    };
    let mut valid = end;
    if !flush && stop.is_none() {
        // An invalid *complete* sequence is rendered lossily; a trailing partial
        // codepoint stays buffered, even if an earlier byte was invalid.
        let mut start = 0;
        while let Err(e) = std::str::from_utf8(&pending[start..end]) {
            start += e.valid_up_to();
            if let Some(n) = e.error_len() {
                start += n;
            } else {
                valid = start;
                break;
            }
        }
    }
    let text = String::from_utf8_lossy(&pending[..valid]).into_owned();
    pending.drain(..valid);
    if stop.is_some() {
        pending.clear();
    }
    (text, stop.is_some())
}

impl Backend {
    pub fn load(
        dir: &Path,
        id: String,
        mem: MemoryGuardConfig,
        context: Option<usize>,
        draft: Option<DraftOptions>,
    ) -> Result<Self, String> {
        let tokenizer = Qwen4Tokenizer::from_dir(dir)?;
        let guard = MemoryGuard::new(mem);
        let engine = Qwen4Engine::load(dir, &guard, context)?;
        let draft = draft.map(|options| options.load(&engine, &guard)).transpose()?;
        Ok(Self {
            engine,
            draft,
            tokenizer,
            id,
        })
    }

    fn prompt_ids(
        &self,
        prompt: &str,
        chat: bool,
        messages: &[Value],
        effort: f32,
    ) -> Result<Vec<u32>, String> {
        if !chat {
            return Ok(self.tokenizer.encode_raw(prompt));
        }
        if messages.is_empty() {
            self.tokenizer
                .encode_chat(&[json!({"role":"user","content":prompt})], effort)
        } else {
            self.tokenizer.encode_chat(messages, effort)
        }
    }

    fn generate(
        &mut self,
        ids: &[u32],
        chat: bool,
        effort: f32,
        max: usize,
        sampling: &SamplingParams,
        emit: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<(GenOutput, bool), String> {
        self.engine.reset_caches()?;
        if let Some(draft) = &mut self.draft {
            draft.stats = Default::default();
        }
        let max = max.min(
            self.engine
                .max_seq_len()
                .saturating_sub(ids.len())
                .saturating_add(1),
        );
        let mut pending = Vec::new();
        let mut thinking = chat && effort > 0.;
        let mut stopped = false;
        let mut connected = true;
        let mut decode_error = None;
        let mut send = |text: String, reasoning: bool| {
            text.is_empty()
                || emit(if reasoning {
                    StreamEvent::Reasoning(text)
                } else {
                    StreamEvent::Content(text)
                })
        };
        let mut on_tokens = |tokens: &[u32]| {
            for &id in tokens {
                let eos = matches!(id, 248044 | 248046);
                let control = chat && matches!(id, 248068 | 248069);
                if !eos && !control {
                    match self.tokenizer.decode_bytes(&[id]) {
                        Ok(bytes) => pending.extend(bytes),
                        Err(e) => {
                            decode_error = Some(e);
                            return false;
                        }
                    }
                }
                let stops = if thinking { &[][..] } else { &sampling.stop };
                let (s, stop) = pending_text(&mut pending, stops, eos || control);
                connected = send(s, thinking);
                stopped = stop || eos;
                if !connected || stopped {
                    return false;
                }
                if control {
                    thinking = id == 248068;
                }
            }
            true
        };
        let output = match self.draft.as_mut() {
            Some(draft) if sampling.is_greedy() && max > 1 => {
                draft.generate(&mut self.engine, ids, max, &mut on_tokens)?
            }
            _ => generate_stream(&mut self.engine, ids, max, sampling, &mut on_tokens)?,
        };
        if let Some(e) = decode_error {
            return Err(e);
        }
        if connected && !stopped {
            let (s, _) = pending_text(&mut pending, &[], true);
            send(s, thinking);
        }
        Ok((output, stopped))
    }

    fn tokens(&self, p: &GenerateParams) -> Result<Vec<u32>, String> {
        if !p.image_urls.is_empty()
            || p.tools.as_ref().is_some_and(|t| !t.is_empty())
            || p.response_format.is_structured()
        {
            return Err(
                "Qwen4 currently supports plain text requests without tools or structured output"
                    .into(),
            );
        }
        self.prompt_ids(&p.prompt, p.is_chat, &p.messages, p.reasoning_effort)
    }
}

impl InferenceBackend for Backend {
    fn model_id(&self) -> &str {
        &self.id
    }
    fn count_tokens(&mut self, p: &GenerateParams) -> Result<usize, String> {
        Ok(self.tokens(p)?.len())
    }
    fn generate_stream(
        &mut self,
        p: &GenerateParams,
        emit: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        let ids = self.tokens(p)?;
        if ids.is_empty() || ids.len() > self.engine.max_seq_len() {
            return Err("Qwen4 prompt is empty or over context".into());
        }
        let time = Instant::now();
        let mut stats = GenerateStats {
            prompt_tokens: ids.len(),
            ..Default::default()
        };
        if !emit(StreamEvent::Start {
            prompt_tokens: ids.len(),
            cached_tokens: 0,
        }) {
            return Ok(stats);
        }
        let sampling = SamplingParams {
            temperature: p.temperature,
            top_p: p.top_p,
            seed: p.seed,
            stop: p.stop.clone(),
        };
        let (output, stopped) = self.generate(
            &ids,
            p.is_chat,
            p.reasoning_effort,
            p.max_tokens,
            &sampling,
            &mut |ev| {
                stats
                    .ttft_ms
                    .get_or_insert_with(|| time.elapsed().as_secs_f64() * 1000.);
                emit(ev)
            },
        )?;
        stats.completion_tokens = output.token_ids.len();
        stats.finish_reason = if stopped { "stop" } else { "length" }.into();
        stats.decode_tok_s = Some(output.decode_tok_s);
        stats.prefill_ms = Some(output.prefill_ms);
        if let Some(draft) = &self.draft {
            draft.stats.record(&mut stats);
        }
        Ok(stats)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    dir: &Path,
    mem: MemoryGuardConfig,
    context: Option<usize>,
    prompt: &str,
    chat: bool,
    effort: f32,
    max: usize,
    sampling: &SamplingParams,
    bench: bool,
    draft: Option<DraftOptions>,
) -> Result<(), String> {
    let time = Instant::now();
    let mut backend = Backend::load(dir, dir.display().to_string(), mem, context, draft)?;
    let load_ms = time.elapsed().as_secs_f64() * 1000.;
    let ids = backend.prompt_ids(prompt, chat, &[], effort)?;
    println!("Cold Load: {load_ms:.1} ms\nPrompt Toks: {}", ids.len());
    let mut text = String::new();
    let (output, _) = backend.generate(&ids, chat, effort, max, sampling, &mut |ev| {
        if let StreamEvent::Content(s) | StreamEvent::Reasoning(s) = ev {
            text.push_str(&s);
        }
        true
    })?;
    println!("Prefill: {:.1} ms\nDecode: {} tokens ({:.2} tok/s)",
             output.prefill_ms,output.token_ids.len(),output.decode_tok_s);
    if bench {
        if let Some(draft) = &backend.draft {
            let stats = &draft.stats;
            println!(
                "DFlash2: {} blocks, {} accepted / {} proposed",
                stats.blocks, stats.accepted, stats.proposed
            );
        }
        println!(
            "Output Hash: {:016x}",
            super::fnv1a_tokens(&output.token_ids)
        );
    } else {
        println!("Token IDs: {:?}\nOutput: {text}", output.token_ids);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires GB10 and the pinned target and Qwen4 DFlash2 checkpoints"]
    fn speculative_stream_reuses_backend_across_stops_and_output_limits() {
        let target = std::env::var("BARE_QWEN4_DIR").unwrap();
        let draft_dir = std::env::var_os("BARE_QWEN4_DFLASH2_DIR").unwrap();
        let options = DraftOptions::resolve(
            true, &crate::DrafterChoice::Dflash2(Some(draft_dir.into())), 4,
        ).unwrap();
        let mut backend = Backend::load(Path::new(&target), target.clone(), Default::default(), Some(96), options).unwrap();
        let ids = backend.prompt_ids(" The capital of France is", false, &[], 0.).unwrap();
        let sampling = SamplingParams::default();
        let draft = backend.draft.take();
        let native = backend.generate(&ids, false, 0., 12, &sampling, &mut |_| true).unwrap().0;
        backend.draft = draft;
        for limit in [2, 4, 12] {
            let result = backend.generate(&ids, false, 0., limit, &sampling, &mut |_| true).unwrap().0;
            assert_eq!(result.token_ids, native.token_ids[..limit.min(native.token_ids.len())]);
        }
        let mut emitted = 0;
        backend.generate(&ids, false, 0., 12, &sampling, &mut |_| {
            emitted += 1;
            false
        }).unwrap();
        assert_eq!(emitted, 1);
        let result = backend.generate(&ids, false, 0., 12, &sampling, &mut |_| true).unwrap().0;
        assert_eq!(result.token_ids, native.token_ids);
    }

    #[test]
    fn holds_partial_utf8_and_cross_token_stop() {
        let stops = vec!["END".into()];
        let mut p = vec![b'X', 0xf0, 0x9f];
        assert_eq!(pending_text(&mut p, &stops, false), ("X".into(), false));
        p.extend([0x8c, 0x8a, b'E']);
        assert_eq!(pending_text(&mut p, &stops, false), ("🌊".into(), false));
        p.extend(b"ND hidden");
        assert_eq!(pending_text(&mut p, &stops, false), (String::new(), true));
    }
}
