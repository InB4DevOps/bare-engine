//! Text-only routes for the official Muse Glimmer 1.5 ModelOpt checkpoint.
use std::{path::Path, sync::Arc, time::Instant};

use super::qwen35_cli::{bench_engine, BenchOptions, StopText};
use bare_cuda::{CudaContext, CudaDevice};
use bare_model::{
    model_engine::generate_prefilled_stream,
    render_muse_glimmer_chat,
    startup::{self, Event, Step},
    BareModelEngine, BareTokenizer, GenOutput, MuseGlimmerBinding, MuseGlimmerChatOptions,
    MuseGlimmerConfig, MuseGlimmerEngine, SamplingParams,
};
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig, GIB};
use bare_server::{GenerateParams, GenerateStats, InferenceBackend, RequestValidator, StreamEvent};
use serde_json::json;

const DEFAULT_CONTEXT: usize = 32768;
pub(super) const DEFAULT_EFFORT: f32 = 0.99;

pub(super) fn assistant(choice: &super::DrafterChoice, steps: usize) -> Option<(&Path, usize)> {
    match choice {
        super::DrafterChoice::Dflash2(Some(path)) => Some((path, steps)),
        _ => None,
    }
}

pub(super) fn effort_name(value: f32) -> Result<&'static str, String> {
    match value {
        0.2 => Ok("low"),
        0.7 => Ok("medium"),
        0.9 => Ok("high"),
        0.99 => Ok("xhigh"),
        _ => Err("Muse Glimmer requires reasoning effort low, medium, high or xhigh".into()),
    }
}

fn tokenizer(dir: &Path) -> Result<BareTokenizer, String> {
    let tok = BareTokenizer::from_dir(dir)?;
    tok.byte_level_decoder()?;
    if tok.contiguous_vocab_size(202048)? != 202048 {
        return Err("Muse Glimmer requires all 202048 tokenizer IDs".into());
    }
    for (marker, id) in [
        ("<|begin_of_text|>", 200000),
        ("<|end_of_text|>", 200001),
        ("<|eom|>", 200007),
        ("<|eot|>", 200008),
        ("<|start|>", 200022),
        ("<|message|>", 200023),
    ] {
        if tok.encode(marker, false)? != [id] {
            return Err(format!(
                "invalid Muse Glimmer tokenizer: expected {marker} at {id}"
            ));
        }
    }
    Ok(tok)
}

pub(super) fn inspect(
    dir: &Path,
    context: Option<usize>,
    mem: MemoryGuardConfig,
) -> Result<(), String> {
    let cfg = MuseGlimmerConfig::from_dir(dir)?;
    let context = context.unwrap_or(DEFAULT_CONTEXT);
    let bytes = cfg.arena_bytes(context)? as u64;
    let st = cfg.open_weights(dir)?;
    let binding = MuseGlimmerBinding::bind(&cfg, &st)?;
    tokenizer(dir)?;
    let budget = MemoryGuard::new(mem)
        .compute_budget(bytes)
        .map_err(|e| e.to_string())?;
    println!("Muse Glimmer 1.5 30B (muse_glimmer, text)\nLayers: {} · Text shards: {}\nAttention: W4A16_NVFP4 · MLP: NVFP4 · KV: BF16\nContext: {context} (model limit {})\nArena: {:.3} GiB · Memory ceiling: {:.3} GiB",
        binding.layers.len(),MuseGlimmerConfig::text_shards(dir)?.len(),cfg.max_position_embeddings,bytes as f64/GIB as f64,budget.hard_ceiling_bytes as f64/GIB as f64);
    Ok(())
}

pub(super) fn prompt(
    text: String,
    chat: bool,
    system: Option<String>,
    effort: Option<f32>,
    max_tokens: usize,
) -> GenerateParams {
    let mut messages = vec![];
    if let Some(system) = system {
        messages.push(json!({"role":"system","content":system}));
    }
    if chat {
        messages.push(json!({"role":"user","content":text}));
    }
    GenerateParams {
        prompt: text,
        messages,
        is_chat: chat,
        reasoning_effort: effort.unwrap_or(DEFAULT_EFFORT),
        max_tokens,
        ..Default::default()
    }
}

fn request_ids(
    tok: &BareTokenizer,
    p: &GenerateParams,
    capacity: usize,
) -> Result<Vec<u32>, String> {
    if !p.image_urls.is_empty()
        || p.tools.as_ref().is_some_and(|t| !t.is_empty())
        || p.tool_choice.is_some()
        || p.response_format.is_structured()
    {
        return Err("Muse Glimmer supports only text without tools or structured output".into());
    }
    if !p.unsupported_options.is_empty() {
        return Err(format!(
            "unsupported Muse Glimmer options: {}",
            p.unsupported_options.join(", ")
        ));
    }
    let ids = if p.is_chat {
        let effort = effort_name(p.reasoning_effort)?;
        let rendered = render_muse_glimmer_chat(
            &p.messages,
            &MuseGlimmerChatOptions {
                reasoning_effort: Some(effort),
                current_date: Some(&super::bench_cli::utc_date()),
            },
        )?;
        tok.encode(&rendered, false)?
    } else if let Some(ids) = &p.prompt_ids {
        ids.clone()
    } else {
        tok.encode(&p.prompt, false)?
    };
    if ids.is_empty() || ids.len() > capacity {
        return Err(format!(
            "prompt length {} outside 1..={capacity}",
            ids.len()
        ));
    }
    if let Some(id) = ids.iter().find(|&&id| id >= 202048) {
        return Err(format!("invalid Muse Glimmer token {id}"));
    }
    Ok(ids)
}

// Only a complete, explicitly user-directed header opens a visible field.
// Header bytes and other recipients must never reach the client, even on EOF.
#[derive(Default)]
struct Recipient {
    header: String,
    body: bool,
    user: bool,
}
impl Recipient {
    fn visible(&mut self, id: u32, delta: &str) -> bool {
        match id {
            200022 | 200007 | 200008 | 200001 => *self = Self::default(),
            200023 => {
                self.user =
                    !self.body && matches!(self.header.as_str(), " to=user" | "assistant to=user");
                self.body = true;
            }
            _ if self.body => return self.user && id < 200000,
            _ => {
                self.header.push_str(delta);
                // Reject the entire field on a malformed header, never truncate
                // it to a valid-looking prefix.
                if ![" to=user", "assistant to=user"]
                    .iter()
                    .any(|h| h.starts_with(&self.header))
                {
                    self.body = true;
                }
            }
        }
        false
    }
}

pub(super) struct Backend {
    engine: MuseGlimmerEngine,
    tok: Arc<BareTokenizer>,
    model_id: String,
}
impl Backend {
    fn load(
        dir: &Path,
        model_id: String,
        context: Option<usize>,
        mem: MemoryGuardConfig,
        draft: Option<(&Path, usize)>,
    ) -> Result<Self, String> {
        startup::step(Step::Plan);
        let tok = Arc::new(tokenizer(dir)?);
        let cap = context.unwrap_or(DEFAULT_CONTEXT);
        startup::report(Event::Context(cap));
        startup::report(Event::Dense("nvfp4"));
        let dev = CudaDevice::get(0).map_err(|e| e.to_string())?;
        let ctx = CudaContext::primary(&dev).map_err(|e| e.to_string())?;
        startup::step(Step::Weights);
        let guard = MemoryGuard::new(mem);
        let engine = match draft {
            Some((path, steps)) => {
                MuseGlimmerEngine::load_with_dflash2(dir, ctx, &guard, cap, path, steps)?
            }
            None => MuseGlimmerEngine::load(dir, ctx, &guard, cap)?,
        };
        startup::step(Step::Cache);
        Ok(Self {
            engine,
            tok,
            model_id,
        })
    }
    pub(super) fn capacity(&self) -> usize {
        self.engine.max_seq_len()
    }
    pub(super) fn for_chat(
        dir: &Path,
        id: String,
        opts: &super::EngineOptions,
    ) -> Result<Self, String> {
        let draft = assistant(&opts.drafter_choice, opts.draft_steps);
        Self::load(dir, id, opts.max_seq_len, opts.mem_cfg.clone(), draft)
    }

    fn generate(
        &mut self,
        p: &GenerateParams,
        sampling: &SamplingParams,
        cancelled: &dyn Fn() -> bool,
        event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<(GenOutput, GenerateStats), String> {
        let ids = request_ids(&self.tok, p, self.capacity())?;
        let started = Instant::now();
        let cached_tokens = self.engine.prefix_reuse_len(&ids);
        if cancelled()
            || !event(StreamEvent::Start {
                prompt_tokens: ids.len(),
                cached_tokens,
            })
        {
            return Err("request cancelled".into());
        }
        if cached_tokens == 0 {
            self.engine.reset_caches()?;
        }
        let mut first = None;
        // Bound time on the single serving lane between cancellation checks.
        for chunk in ids[cached_tokens..].chunks(32) {
            if cancelled() {
                return Err("request cancelled".into());
            }
            first = Some(self.engine.prefill(chunk)?);
            if !event(StreamEvent::PrefillTokens(chunk.len())) {
                return Err("request cancelled".into());
            }
        }
        if cancelled() {
            return Err("request cancelled".into());
        }
        let mut decoder = self.tok.byte_level_decoder()?;
        let mut recipient = Recipient::default();
        let mut stops = StopText::default();
        let mut matched = None;
        let mut error = None;
        let mut connected = true;
        let (proposed_before, accepted_before) = self.engine.dflash2_counts();
        let rounds_before = self.engine.dflash2_rounds();
        let gen = generate_prefilled_stream(
            &mut self.engine,
            sampling.history(&ids),
            first.ok_or("empty Muse Glimmer prefill")?,
            p.max_tokens,
            sampling,
            &mut |tokens| {
                for &id in tokens {
                    connected = connected && !cancelled() && event(StreamEvent::OutputTokens(1));
                    if !connected {
                        return false;
                    }
                    if matches!(id, 200001 | 200008) {
                        return false;
                    }
                    let delta = match decoder.step(id) {
                        Ok(d) => d,
                        Err(e) => {
                            error = Some(e);
                            return false;
                        }
                    };
                    if p.is_chat && !recipient.visible(id, &delta) {
                        continue;
                    }
                    let (text, stop) = stops.push(delta, &sampling.stop);
                    matched = stop;
                    connected = text.is_empty() || event(StreamEvent::Content(text));
                    if matched.is_some() || !connected {
                        return false;
                    }
                }
                true
            },
            started,
        )?;
        if let Some(e) = error {
            return Err(e);
        }
        if connected && !cancelled() && matched.is_none() {
            let mut tail = std::mem::take(&mut stops.0);
            if !p.is_chat || recipient.user {
                tail.push_str(&decoder.finish());
            }
            if !tail.is_empty() {
                event(StreamEvent::Content(tail));
            }
        }
        let eos = gen
            .token_ids
            .last()
            .is_some_and(|&id| self.engine.is_stop_token(id));
        let (proposed, accepted) = self.engine.dflash2_counts();
        let proposed = proposed - proposed_before;
        let accepted = accepted - accepted_before;
        let rounds = self.engine.dflash2_rounds() - rounds_before;
        let stats = GenerateStats {
            prompt_tokens: ids.len(),
            cached_tokens,
            prefix_cache_hit: Some(cached_tokens > 0),
            completion_tokens: gen.token_ids.len(),
            ttft_ms: Some(gen.prefill_ms),
            decode_tok_s: Some(gen.decode_tok_s),
            accept_rate_pct: (proposed > 0).then(|| 100. * accepted as f64 / proposed as f64),
            mean_k: (rounds > 0).then(|| proposed as f64 / rounds as f64),
            finish_reason: if eos || matched.is_some() {
                "stop"
            } else {
                "length"
            }
            .into(),
            stop_sequence: matched.map(str::to_owned),
            ..Default::default()
        };
        Ok((gen, stats))
    }
}
impl InferenceBackend for Backend {
    fn model_id(&self) -> &str {
        &self.model_id
    }
    fn max_seq_len(&self) -> Option<usize> {
        Some(self.capacity())
    }
    fn strict_text_api() -> bool {
        true
    }
    fn default_reasoning_effort() -> Option<f32> {
        Some(DEFAULT_EFFORT)
    }
    fn request_validator(&self) -> RequestValidator {
        let tok = self.tok.clone();
        let cap = self.capacity();
        Arc::new(move |p| request_ids(&tok, p, cap).map(|_| ()))
    }
    fn count_tokens(&mut self, p: &GenerateParams) -> Result<usize, String> {
        request_ids(&self.tok, p, self.capacity()).map(|v| v.len())
    }
    fn generate_stream(
        &mut self,
        p: &GenerateParams,
        event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        self.generate_cancellable(p, &|| false, event)
    }
    fn generate_cancellable(
        &mut self,
        p: &GenerateParams,
        cancelled: &dyn Fn() -> bool,
        event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        self.generate(p, &super::sampling_params(p), cancelled, event)
            .map(|(_, stats)| stats)
    }
}

pub(super) fn run(
    dir: &Path,
    context: Option<usize>,
    mem: MemoryGuardConfig,
    draft: Option<(&Path, usize)>,
    p: GenerateParams,
    sampling: &SamplingParams,
) -> Result<(), String> {
    let start = Instant::now();
    let mut backend = Backend::load(dir, String::new(), context, mem, draft)?;
    let load = start.elapsed().as_secs_f64() * 1000.;
    let mut output = String::new();
    let (gen, stats) = backend.generate(&p, sampling, &|| false, &mut |ev| {
        if let StreamEvent::Content(text) = ev {
            output.push_str(&text);
        }
        true
    })?;
    println!("=== BARE Inference (muse_glimmer) ===\nCold Load  : {load:.1} ms\nPrompt Toks: {}\nPrefill    : {:.1} ms\nDecode     : {} tokens in {:.1} ms ({:.2} tok/s)",stats.prompt_tokens,gen.prefill_ms,gen.token_ids.len(),gen.decode_ms,gen.decode_tok_s);
    if !p.is_chat {
        println!("Token IDs  : {:?}", gen.token_ids);
    }
    println!("Output     : {output}");
    Ok(())
}

pub(super) fn bench(
    dir: &Path,
    context: Option<usize>,
    mem: MemoryGuardConfig,
    draft: Option<(&Path, usize)>,
    p: GenerateParams,
    opts: BenchOptions<'_>,
) -> Result<String, String> {
    let start = Instant::now();
    let mut backend = Backend::load(dir, String::new(), context, mem, draft)?;
    let load = start.elapsed().as_secs_f64() * 1000.;
    let ids = request_ids(&backend.tok, &p, backend.capacity())?;
    let label = draft.map(|(_, steps)| {
        if steps == 0 {
            "DFlash2 tree"
        } else {
            "DFlash2"
        }
    });
    bench_engine(
        dir,
        &mut backend.engine,
        &ids,
        load,
        opts,
        label,
        |engine, _| {
            let (proposed, accepted) = engine.dflash2_counts();
            (proposed, accepted, None)
        },
    )
}

#[test]
#[ignore = "requires MUSE_GLIMMER_DIR tokenizer"]
fn muse_glimmer_default_chat_request() {
    let dir = std::env::var_os("MUSE_GLIMMER_DIR").unwrap();
    let tok = tokenizer(Path::new(&dir)).unwrap();
    let mut p = prompt("Hello".into(), true, None, None, 128);
    // Both interactive chat and HTTP enable this server-side option by default.
    p.refusal_guard = true;
    let ids = request_ids(&tok, &p, DEFAULT_CONTEXT).unwrap();
    assert_eq!(ids.first(), Some(&200000));
    assert!(tok.decode(&ids, false).unwrap().contains("Current date: "));
    assert!(request_ids(&tok, &p, ids.len() - 1).is_err());
    p.reasoning_effort = 0.;
    assert!(request_ids(&tok, &p, DEFAULT_CONTEXT).is_err());
    p.reasoning_effort = 0.2;
    p.tools = Some(vec![json!({"type":"function"})]);
    assert!(request_ids(&tok, &p, DEFAULT_CONTEXT).is_err());
}

#[test]
fn muse_glimmer_recipient_boundaries() {
    let mut recipient = Recipient::default();
    let mut visible = String::new();
    for (id, delta) in [
        (1, " to=user"),
        (2, "                        "),
        (3, "self"),
        (200023, "<|message|>"),
        (4, "malformed"),
        (200007, "<|eom|>"),
        (1, " to="),
        (2, "self"),
        (200023, "<|message|>"),
        (3, "hidden"),
        (200007, "<|eom|>"),
        (200022, "<|start|>"),
        (4, "assistant"),
        (5, " to=user"),
        (200023, "<|message|>"),
        (6, "answer"),
        (200008, "<|eot|>"),
    ] {
        if recipient.visible(id, delta) {
            visible.push_str(delta);
        }
    }
    assert_eq!(visible, "answer");
}

#[test]
#[ignore = "requires GB10, MUSE_GLIMMER_DIR and MUSE_GLIMMER_ASSISTANT"]
fn muse_glimmer_serving_reports_drafts_per_request() {
    let dir = std::env::var_os("MUSE_GLIMMER_DIR").unwrap();
    let draft = std::env::var_os("MUSE_GLIMMER_ASSISTANT").unwrap();
    let steps = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let observed = steps.clone();
    let _subscription = startup::observe(
        false,
        |n| n.to_string(),
        move |event| {
            if let Event::Step(step) = event {
                observed.borrow_mut().push(step);
            }
        },
    );
    let mut backend = Backend::load(
        Path::new(&dir),
        String::new(),
        Some(64),
        Default::default(),
        Some((Path::new(&draft), 4)),
    )
    .unwrap();
    let mut prompt = vec![954, 7963, 323, 11698, 373];
    let mut p = GenerateParams {
        prompt_ids: Some(prompt.clone()),
        max_tokens: 16,
        ..Default::default()
    };
    let (gen, stats) = backend
        .generate(&p, &SamplingParams::default(), &|| false, &mut |_| true)
        .unwrap();
    let (proposed, accepted) = backend.engine.dflash2_counts();
    assert!(accepted > 0);
    assert_eq!(
        stats.accept_rate_pct,
        Some(100. * accepted as f64 / proposed as f64)
    );
    assert!(matches!(stats.mean_k, Some(k) if k > 0. && k <= 4.));
    assert_eq!(
        *steps.borrow(),
        [Step::Plan, Step::Weights, Step::Dflash, Step::Cache]
    );
    prompt.extend_from_slice(&gen.token_ids);
    p.prompt_ids = Some(prompt);
    p.max_tokens = 2;
    let (_, next) = backend
        .generate(&p, &SamplingParams::default(), &|| false, &mut |_| true)
        .unwrap();
    assert!(next.cached_tokens > 0);
    assert_eq!((next.accept_rate_pct, next.mean_k), (None, None));
}

#[test]
#[ignore = "requires GB10 and MUSE_GLIMMER_DIR"]
fn muse_glimmer_cancel_prefill() {
    let dir = std::env::var_os("MUSE_GLIMMER_DIR").unwrap();
    let mut backend = Backend::load(
        Path::new(&dir),
        String::new(),
        Some(128),
        Default::default(),
        None,
    )
    .unwrap();
    let p = GenerateParams {
        prompt_ids: Some(vec![42; 128]),
        max_tokens: 1,
        ..Default::default()
    };
    let mut progress = 0;
    let result = backend.generate_stream(&p, &mut |ev| {
        if let StreamEvent::PrefillTokens(n) = ev {
            progress += n;
            return false;
        }
        true
    });
    assert!(matches!(result, Err(e) if e.contains("cancelled")));
    assert!((1..128).contains(&progress));
    assert_eq!(backend.engine.pos(), progress);
}
