//! Text-only routes for the official Muse Glimmer 1.5 ModelOpt checkpoint.
use std::{path::{Path, PathBuf}, sync::Arc, time::Instant};

use super::qwen35_cli::{bench_engine, BenchOptions, StopText};
use bare_cuda::{CudaContext, CudaDevice};
use bare_model::{
    model_engine::generate_prefilled_stream,
    prefix_cache::ssd_cache::SsdCacheConfig,
    render_muse_glimmer_chat,
    startup::{self, Event, Step},
    BareModelEngine, BareTokenizer, ExecMode, GenOutput, MuseGlimmerBinding,
    MuseGlimmerChatOptions, MuseGlimmerConfig, MuseGlimmerEngine, SamplingParams,
};
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig, GIB};
use bare_server::{GenerateParams, GenerateStats, InferenceBackend, RequestValidator, StreamEvent};
use serde_json::json;

const DEFAULT_CONTEXT: usize = 32768;
pub(super) const DEFAULT_EFFORT: f32 = 0.99;
const DEFAULT_PREFILL_CHUNK: usize = 1024;
const MIN_PREFILL_CHUNK: usize = 32;
const MAX_PREFILL_CHUNK: usize = 4096;

/// Tokens per cancellable prefill forward pass. The old `chunks(32)` loop forced
/// one full 202,048-row `lm_head` pass and an 808 KB synchronous D2H copy every
/// 32 tokens (64 of each on a 2,048-token prompt). 1024 keeps cancellation and
/// progress reporting, but cuts that to two passes. Overridable for A/B and
/// tuning; any value is clamped into `32..=4096`.
pub(super) fn clamp_prefill_chunk(n: usize) -> usize {
    n.clamp(MIN_PREFILL_CHUNK, MAX_PREFILL_CHUNK)
}

pub(super) fn prefill_chunk_size() -> usize {
    let from_env = std::env::var("BARE_MUSE_PREFILL_CHUNK")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok());
    from_env.map(clamp_prefill_chunk).unwrap_or(DEFAULT_PREFILL_CHUNK)
}

/// Resolve `--drafter dflash2` to a concrete assistant checkpoint. The
/// resolution order is: explicit path, `BARE_MUSE_GLIMMER_ASSISTANT` /
/// `MUSE_GLIMMER_ASSISTANT`, sibling of the target (`<parent>/-assistant` or
/// `<target>-assistant`), then the local HF cache. No network access happens
/// here; a cached snapshot is used only when it is already complete.
pub(super) fn assistant(
    choice: &super::DrafterChoice,
    steps: usize,
    target: &Path,
) -> Option<(PathBuf, usize)> {
    let path = match choice {
        super::DrafterChoice::Dflash2(Some(path)) => Some(path.clone()),
        super::DrafterChoice::Dflash2(None) => super::model_cache::muse_assistant_dir(target),
        _ => None,
    }?;
    if path != target {
        startup::diagnostic(
            || format!("Muse Glimmer DFlash-2 assistant: {}", path.display()),
            |_| format!("assistant={}", path.display()),
        );
    }
    Some((path, steps))
}

/// CLI flags that Muse Glimmer accepts and stores for Wave-2 integration.
///
/// `bare-model`'s Muse engine currently loads NVFP4 weights with BF16 KV, one
/// resident prefix and no shortlist/SSD tier. This struct is the single handoff
/// point: Workstreams 1A (SSD + prefix slots), 1B (shortlist) and 1C
/// (`--mode fast` / NVFP4 KV) each need only one line in `Backend::load` (see
/// the WAVE-2 comments there). No flag silently lowers precision today.
#[derive(Clone, Debug)]
pub(super) struct MuseOptions {
    pub(super) context: Option<usize>,
    pub(super) mem_cfg: MemoryGuardConfig,
    pub(super) exec_mode: ExecMode,
    pub(super) prefix_slots: Option<usize>,
    pub(super) ssd_cache: Option<SsdCacheConfig>,
    pub(super) shortlist_len: Option<usize>,
    pub(super) no_shortlist: bool,
    pub(super) nvfp4_kv: bool,
    pub(super) show_thinking: bool,
    pub(super) prefill_chunk: usize,
}

impl Default for MuseOptions {
    fn default() -> Self {
        Self {
            context: None,
            mem_cfg: MemoryGuardConfig::default(),
            exec_mode: ExecMode::Exact,
            prefix_slots: None,
            ssd_cache: None,
            shortlist_len: None,
            no_shortlist: false,
            nvfp4_kv: false,
            show_thinking: false,
            prefill_chunk: prefill_chunk_size(),
        }
    }
}

impl MuseOptions {
    /// Flags routed only through `EngineOptions` (chat/serve); `run`/`bench`
    /// parse the same flags in `main.rs` and build this struct explicitly.
    pub(super) fn parse_flag(&mut self, args: &[String], i: &mut usize) -> Result<bool, String> {
        match args[*i].as_str() {
            "--nvfp4-kv" => self.nvfp4_kv = true,
            "--show-thinking" => self.show_thinking = true,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Reject unsupported combinations before any CUDA allocation. Accepted
    /// flags that are not yet wired are stored, never applied silently.
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.prefix_slots.is_some_and(|n| n != 1) {
            return Err("Muse Glimmer supports one resident prefix (--prefix-slots auto|1)".into());
        }
        if !(MIN_PREFILL_CHUNK..=MAX_PREFILL_CHUNK).contains(&self.prefill_chunk) {
            return Err(format!(
                "Muse Glimmer prefill chunk must be {MIN_PREFILL_CHUNK}..={MAX_PREFILL_CHUNK}"
            ));
        }
        Ok(())
    }

    /// Value of the `X-Bare-Execution` HTTP header / bench `execution` object.
    /// Muse has no reordered kernels yet, so FAST reports `none` rather than
    /// inheriting Qwen4's `FAST_OPS`.
    pub(super) fn execution_label(&self) -> String {
        format!(
            "mode={}; dense=nvfp4; reordered-ops=none",
            self.exec_mode.as_str()
        )
    }
}

/// Validate Muse-only flag compatibility. Flags routed in `MuseOptions`
/// (`--mode`, SSD/prefix slots, shortlist, NVFP4 KV, prefill chunk, thinking)
/// are accepted; genuinely unsupported multimodal/LoRA flags are rejected
/// before any CUDA allocation.
pub(super) fn check_flags(args: &[String], use_spec: bool) -> Result<(), String> {
    // Keep the shared `--system` / `--draft-steps` contract in one place.
    let mut shared = super::qwen35_cli::TargetOnlyFlags::default();
    for flag in args {
        if flag == "--system" || flag == "--draft-steps" {
            shared.observe(flag);
        }
    }
    const UNSUPPORTED: &[&str] = &[
        "--image",
        "--fp8-dense",
        "--exact-prefill",
        "--lora",
        "--default-lora",
        "--lora-scale",
        "--lora-merge",
        "--json-schema",
        "--verify-baseline",
    ];
    if let Some(flag) = args.iter().find(|a| UNSUPPORTED.contains(&a.as_str())) {
        return Err(format!("Muse Glimmer text inference does not support {flag}"));
    }
    if args.iter().any(|a| a == "--draft-steps") && !use_spec {
        return Err("Muse Glimmer --draft-steps requires --drafter dflash2".into());
    }
    shared.check_muse(use_spec)?;
    Ok(())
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

/// Size an assistant checkpoint from its safetensors index (or its single
/// shard), without mmap-ing the 1.8 GiB payload.
fn assistant_bytes(dir: &Path) -> Result<u64, String> {
    let index = dir.join("model.safetensors.index.json");
    let shards: Vec<String> = if index.is_file() {
        let v: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&index).map_err(|e| format!("{}: {e}", index.display()))?,
        )
        .map_err(|e| format!("{}: {e}", index.display()))?;
        let mut names: Vec<String> = v
            .get("weight_map")
            .and_then(|m| m.as_object())
            .ok_or("assistant index has no weight_map")?
            .values()
            .filter_map(|f| f.as_str())
            .map(str::to_owned)
            .collect();
        names.sort();
        names.dedup();
        names
    } else {
        vec!["model.safetensors".into()]
    };
    let mut total = 0u64;
    for name in shards {
        let path = dir.join(&name);
        total = total
            .checked_add(
                std::fs::metadata(&path)
                    .map_err(|e| format!("{}: {e}", path.display()))?
                    .len(),
            )
            .ok_or("assistant size overflow")?;
    }
    Ok(total)
}

pub(super) fn inspect(
    dir: &Path,
    context: Option<usize>,
    mem: MemoryGuardConfig,
    choice: &super::DrafterChoice,
    steps: usize,
    mode: ExecMode,
) -> Result<(), String> {
    let cfg = MuseGlimmerConfig::from_dir(dir)?;
    let context = context.unwrap_or(DEFAULT_CONTEXT);
    let bytes = cfg.arena_bytes(context)? as u64;
    let st = cfg.open_weights(dir)?;
    let binding = MuseGlimmerBinding::bind(&cfg, &st)?;
    tokenizer(dir)?;
    let draft = assistant(choice, steps, dir);
    let weights = draft
        .as_ref()
        .map(|(path, _)| assistant_bytes(path))
        .transpose()?
        .unwrap_or(0);
    let budget = MemoryGuard::new(mem)
        .compute_budget(bytes + weights)
        .map_err(|e| e.to_string())?;
    println!("Muse Glimmer 1.5 30B (muse_glimmer, text)\nLayers: {} · Text shards: {}\nAttention: W4A16_NVFP4 · MLP: NVFP4 · KV: BF16\nContext: {context} (model limit {})\nArena: {:.3} GiB · Memory ceiling: {:.3} GiB · Mode: {}",
        binding.layers.len(),MuseGlimmerConfig::text_shards(dir)?.len(),cfg.max_position_embeddings,bytes as f64/GIB as f64,budget.hard_ceiling_bytes as f64/GIB as f64,mode.as_str());
    if let Some((path, steps)) = &draft {
        println!("DFlash-2 assistant : {} ({:.3} GiB, K={})", path.display(), weights as f64 / GIB as f64, if *steps == 0 { "adaptive" } else { "linear" });
        println!("Total weights      : {:.3} GiB (target arena + assistant)", (bytes + weights) as f64 / GIB as f64);
    } else if matches!(choice, super::DrafterChoice::Dflash2(_)) {
        println!("DFlash-2 assistant : not found (set BARE_MUSE_GLIMMER_ASSISTANT or place <target>-assistant beside the target)");
    }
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

/// Where a Muse Glimmer `to=` field is routed. `self` is private reasoning,
/// `commentary` and `user` are both user-visible content; `user` ends the turn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Visibility {
    #[default]
    Hidden,
    Content,
    Reasoning,
}

/// Only a complete, explicitly directed header opens a field. Header bytes and
/// unknown recipients must never reach the client, even on EOF: a malformed
/// header closes the whole field rather than truncating to a valid prefix.
#[derive(Default)]
struct Recipient {
    header: String,
    body: bool,
    target: Visibility,
}
impl Recipient {
    fn observe(&mut self, id: u32, delta: &str) -> Visibility {
        match id {
            200022 | 200007 | 200008 | 200001 => *self = Self::default(),
            200023 => {
                self.target = match self.header.as_str() {
                    " to=user" | "assistant to=user" => Visibility::Content,
                    " to=commentary" | "assistant to=commentary" => Visibility::Content,
                    " to=self" | "assistant to=self" => Visibility::Reasoning,
                    _ => Visibility::Hidden,
                };
                self.body = true;
            }
            _ if self.body => {
                return if id < 200000 { self.target } else { Visibility::Hidden }
            }
            _ => {
                self.header.push_str(delta);
                if ![
                    " to=user",
                    "assistant to=user",
                    " to=commentary",
                    "assistant to=commentary",
                    " to=self",
                    "assistant to=self",
                ]
                .iter()
                .any(|h| h.starts_with(&self.header))
                {
                    self.body = true;
                }
            }
        }
        Visibility::Hidden
    }
}

pub(super) struct Backend {
    engine: MuseGlimmerEngine,
    tok: Arc<BareTokenizer>,
    model_id: String,
    /// Parsed CLI flags, stored for Wave-2 handoff (see `load`). Kept on the
    /// backend so serve/chat can report them without a second parser.
    options: MuseOptions,
}
impl Backend {
    fn load(
        dir: &Path,
        model_id: String,
        options: MuseOptions,
        draft: Option<(PathBuf, usize)>,
    ) -> Result<Self, String> {
        options.validate()?;
        startup::step(Step::Plan);
        let tok = Arc::new(tokenizer(dir)?);
        let cap = options.context.unwrap_or(DEFAULT_CONTEXT);
        startup::report(Event::Context(cap));
        startup::report(Event::Dense("nvfp4"));
        let dev = CudaDevice::get(0).map_err(|e| e.to_string())?;
        let ctx = CudaContext::primary(&dev).map_err(|e| e.to_string())?;
        startup::step(Step::Weights);
        let guard = MemoryGuard::new(options.mem_cfg.clone());
        // WAVE-2 WIRING (one line each, once the engine hooks land):
        //  1A: `engine.configure_prefix_cache(options.prefix_slots, options.ssd_cache.as_ref())?`
        //  1B: `engine.attach_shortlist(options.shortlist_len, !options.no_shortlist)?`
        //  1C: `engine.set_exec_mode(options.exec_mode)?; engine.set_nvfp4_kv(options.nvfp4_kv)?`
        // Today `MuseGlimmerEngine::load[_with_dflash2]` is unchanged: EXACT
        // stays bit-identical and no precision is lowered silently.
        let engine = match &draft {
            Some((path, steps)) => {
                MuseGlimmerEngine::load_with_dflash2(dir, ctx, &guard, cap, path, *steps)?
            }
            None => MuseGlimmerEngine::load(dir, ctx, &guard, cap)?,
        };
        startup::step(Step::Cache);
        Ok(Self {
            engine,
            tok,
            model_id,
            options,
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
        let draft = assistant(&opts.drafter_choice, opts.draft_steps, dir);
        let mut options = opts.muse.clone();
        options.context = opts.max_seq_len;
        options.mem_cfg = opts.mem_cfg.clone();
        options.exec_mode = opts.exec_mode;
        options.ssd_cache = opts.ssd_config()?;
        options.shortlist_len = opts.shortlist_len;
        options.no_shortlist = opts.no_shortlist;
        Self::load(dir, id, options, draft)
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
        // Large chunks avoid a full lm_head pass (and an 808 KB D2H copy) per
        // 32 prompt tokens; see `prefill_chunk_size` for the env override.
        let chunk = self.options.prefill_chunk;
        for chunk in ids[cached_tokens..].chunks(chunk) {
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
        let mut reasoning_tokens = 0usize;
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
                    let target = if p.is_chat {
                        recipient.observe(id, &delta)
                    } else {
                        Visibility::Content
                    };
                    if target == Visibility::Hidden {
                        continue;
                    }
                    if target == Visibility::Reasoning {
                        reasoning_tokens += 1;
                        connected = delta.is_empty() || event(StreamEvent::Reasoning(delta));
                        if !connected {
                            return false;
                        }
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
            if !p.is_chat || recipient.target == Visibility::Content {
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
            reasoning_tokens: (reasoning_tokens > 0).then_some(reasoning_tokens),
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
    options: MuseOptions,
    draft: Option<(PathBuf, usize)>,
    p: GenerateParams,
    sampling: &SamplingParams,
) -> Result<(), String> {
    let start = Instant::now();
    let mut backend = Backend::load(dir, String::new(), options, draft)?;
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
    options: MuseOptions,
    draft: Option<(PathBuf, usize)>,
    p: GenerateParams,
    opts: BenchOptions<'_>,
) -> Result<String, String> {
    let start = Instant::now();
    let execution = options.execution_label();
    let label = draft.as_ref().map(|(_, steps)| {
        if *steps == 0 {
            "DFlash2 tree"
        } else {
            "DFlash2"
        }
    });
    let mut backend = Backend::load(dir, String::new(), options, draft)?;
    let load = start.elapsed().as_secs_f64() * 1000.;
    let ids = request_ids(&backend.tok, &p, backend.capacity())?;
    let json_out = opts.json_out.map(str::to_owned);
    let report = bench_engine(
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
    )?;
    // `bench_engine` is shared with Qwen3.5, so add the Muse-specific
    // execution provenance here instead of changing the shared reporter.
    let mode = backend.options.exec_mode;
    let report = with_execution(report, &execution, mode);
    if let Some(path) = json_out {
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("{}: {e}", path.clone()))?;
        let mut value: serde_json::Value =
            serde_json::from_str(text.trim()).map_err(|e| format!("{path}: {e}"))?;
        set_execution(&mut value, &execution, mode);
        std::fs::write(&path, serde_json::to_string_pretty(&value).unwrap_or_default() + "\n")
            .map_err(|e| format!("{}: {e}", path))?;
    }
    Ok(report)
}

fn set_execution(value: &mut serde_json::Value, label: &str, mode: ExecMode) {
    value["execution_mode"] = json!(mode.as_str());
    value["execution"] = json!({
        "mode": mode.as_str(),
        "dense": "nvfp4",
        "reordered_ops": [],
        "label": label,
    });
}

fn with_execution(report: String, label: &str, mode: ExecMode) -> String {
    const PREFIX: &str = "BARE_BENCH_JSON ";
    let mut out = String::new();
    for line in report.lines() {
        if let Some(raw) = line.strip_prefix(PREFIX) {
            if let Ok(mut value) = serde_json::from_str::<serde_json::Value>(raw) {
                set_execution(&mut value, label, mode);
                out.push_str(PREFIX);
                out.push_str(&value.to_string());
                out.push('\n');
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    out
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
    let (mut content, mut reasoning) = (String::new(), String::new());
    for (id, delta) in [
        (1, " to=user"),
        (2, "                        "),
        (3, "self"),
        (200023, "<|message|>"),
        (4, "malformed"),
        (200007, "<|eom|>"),
        (1, " to="),
        (2, "garbage"),
        (200023, "<|message|>"),
        (3, "hidden"),
        (200007, "<|eom|>"),
        (200022, "<|start|>"),
        (4, "assistant"),
        (5, " to=user"),
        (200023, "<|message|>"),
        (6, "answer"),
        (200008, "<|eot|>"),
        (200022, "<|start|>"),
        (4, "assistant"),
        (5, " to=self"),
        (200023, "<|message|>"),
        (6, "thinking"),
        (200007, "<|eom|>"),
        (200022, "<|start|>"),
        (4, "assistant"),
        (5, " to=commentary"),
        (200023, "<|message|>"),
        (6, "working"),
        (200007, "<|eom|>"),
    ] {
        match recipient.observe(id, delta) {
            Visibility::Content => content.push_str(delta),
            Visibility::Reasoning => reasoning.push_str(delta),
            Visibility::Hidden => {}
        }
    }
    assert_eq!(content, "answerworking");
    assert_eq!(reasoning, "thinking");
}

#[test]
fn muse_glimmer_prefill_chunk_env_is_clamped() {
    assert_eq!(clamp_prefill_chunk(1), 32);
    assert_eq!(clamp_prefill_chunk(31), 32);
    assert_eq!(clamp_prefill_chunk(1024), 1024);
    assert_eq!(clamp_prefill_chunk(4096), 4096);
    assert_eq!(clamp_prefill_chunk(999_999), 4096);
    let options = MuseOptions {
        prefill_chunk: clamp_prefill_chunk(2),
        ..Default::default()
    };
    assert_eq!(options.prefill_chunk, 32);
    assert!(options.validate().is_ok());
    assert!(MuseOptions {
        prefix_slots: Some(4),
        ..Default::default()
    }
    .validate()
    .is_err());
    assert!(MuseOptions {
        prefix_slots: Some(1),
        ..Default::default()
    }
    .validate()
    .is_ok());
    let fast = MuseOptions {
        exec_mode: ExecMode::Fast,
        ..Default::default()
    };
    assert_eq!(fast.execution_label(), "mode=fast; dense=nvfp4; reordered-ops=none");
}

#[test]
fn muse_glimmer_bench_json_reports_execution_mode() {
    let report = "Output Hash: abc\nBARE_BENCH_JSON {\"output_hash\":\"abc\"}\n";
    let patched = with_execution(report.to_owned(), "mode=exact; dense=nvfp4; reordered-ops=none", ExecMode::Exact);
    let line = patched.lines().find(|l| l.starts_with("BARE_BENCH_JSON ")).unwrap();
    let v: serde_json::Value = serde_json::from_str(line["BARE_BENCH_JSON ".len()..].trim()).unwrap();
    assert_eq!(v["execution_mode"], "exact");
    assert_eq!(v["execution"]["mode"], "exact");
    assert_eq!(v["execution"]["dense"], "nvfp4");
    assert_eq!(v["execution"]["reordered_ops"].as_array().unwrap().len(), 0);
    assert_eq!(v["output_hash"], "abc");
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
    let options = MuseOptions {
        context: Some(64),
        ..Default::default()
    };
    let mut backend = Backend::load(
        Path::new(&dir),
        String::new(),
        options,
        Some((PathBuf::from(&draft), 4)),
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
    let chunk = prefill_chunk_size();
    let prompt_len = chunk * 2;
    let options = MuseOptions {
        context: Some(prompt_len),
        prefill_chunk: chunk,
        ..Default::default()
    };
    let mut backend = Backend::load(Path::new(&dir), String::new(), options, None).unwrap();
    let p = GenerateParams {
        prompt_ids: Some(vec![42; prompt_len]),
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
    assert_eq!(progress, chunk, "cancellation stops after the first chunk");
    assert!(progress < prompt_len);
    assert_eq!(backend.engine.pos(), progress);
}
