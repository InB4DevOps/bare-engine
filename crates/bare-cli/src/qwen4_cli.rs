//! End-to-end Qwen4 CLI: engine loading, DFlash2 speculative decoding, 64K draft
//! shortlist, SuffixLookup, structured output, prefix-cache-assisted serving and
//! benchmark instrumentation.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use bare_model::prefix_cache::ssd_cache::{SsdCacheConfig, SsdPrefixTier};
use bare_model::qwen4_config::{drafter_dir_for, MULTIMODAL_REJECT_MESSAGE};
use bare_model::qwen4_engine::{ExpertMode, Qwen4Engine, Qwen4TapMode};
use bare_model::qwen4_protocol::{ChatOptions, ChatValue};
use bare_model::qwen4_spec::{
    generate_dflash2_sampled_stream, generate_dflash2_stream,
    generate_dflash2_structured_stream, DflashOutput, SpecOptions,
};
use bare_model::structured::{Schema, StructuredEvent, StructuredSampler, TokenVocabulary};
use bare_model::{
    checkpoint_fingerprint, generate_stream, BareModelEngine, DFlash2Config, DFlash2Engine,
    DraftShortlist, GenOutput, Qwen4CacheMetadata, Qwen4CacheUse, Qwen4ChatEncoder,
    Qwen4Config, Qwen4PrefixCache, Qwen4Snapshot, Qwen4StreamEvent, Qwen4StreamParser,
    Qwen4Tokenizer, SamplingParams, SpecTargetEngine, SuffixLookup,
};
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig, GIB};
use bare_server::{
    GenerateParams, GenerateStats, InferenceBackend, ResponseFormat, StreamEvent, WireChat,
};
use serde_json::Value;

/// Default advertised context for a Qwen4 lane.
pub const DEFAULT_QWEN4_CONTEXT: usize = 262_144;
/// Hard architectural cap (`max_position_embeddings`).
pub const MAX_QWEN4_CONTEXT: usize = 1_048_576;
/// Default draft-shortlist size (64K rows).
pub const DEFAULT_SHORTLIST_LEN: usize = 65_536;
/// Default DFlash2 draft steps.
pub const DEFAULT_DRAFT_STEPS: usize = 4;

/// Parsed Qwen4-specific options shared by the four inference commands.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4CliOptions {
    pub fp8_dense: bool,
    pub use_spec: bool,
    pub drafter: Option<PathBuf>,
    pub max_seq_len: Option<usize>,
    pub lanes: usize,
    pub max_mem_gb: Option<u64>,
    pub reasoning_effort: Option<String>,
    pub shortlist_len: usize,
    pub no_shortlist: bool,
    pub json_schema: Option<String>,
    pub system: Option<String>,
    pub warmup: usize,
    pub iters: usize,
    pub draft_steps: usize,
    pub ssd_cache: Option<SsdCacheConfig>,
}

impl Default for Qwen4CliOptions {
    fn default() -> Self {
        Self {
            fp8_dense: false,
            use_spec: false,
            drafter: None,
            max_seq_len: None,
            lanes: 1,
            max_mem_gb: None,
            reasoning_effort: None,
            shortlist_len: DEFAULT_SHORTLIST_LEN,
            no_shortlist: false,
            json_schema: None,
            system: None,
            warmup: 0,
            iters: 1,
            draft_steps: DEFAULT_DRAFT_STEPS,
            ssd_cache: None,
        }
    }
}

impl Qwen4CliOptions {
    pub fn new() -> Self {
        Self::default()
    }
}

/// `--spec` without `--drafter <path>` uses `<model_dir>/Dflash2` when present.
pub fn resolve_drafter_dir(model_dir: &Path, opts: &Qwen4CliOptions) -> Result<Option<PathBuf>, String> {
    if let Some(path) = &opts.drafter {
        if !path.join("config.json").is_file() || !path.join("model.safetensors").is_file() {
            return Err(format!(
                "DFlash2 directory {} missing config.json or model.safetensors",
                path.display()
            ));
        }
        return Ok(Some(path.clone()));
    }
    if !opts.use_spec {
        return Ok(None);
    }
    let default = drafter_dir_for(model_dir);
    if default.join("config.json").is_file() && default.join("model.safetensors").is_file() {
        Ok(Some(default))
    } else {
        Err(format!(
            "Qwen4 --spec needs --drafter <path>; {} has no bundled DFlash2 checkpoint",
            model_dir.display()
        ))
    }
}

/// Dynamic context sizing checked against the Qwen4 memory budget.
pub fn plan_max_seq_len(
    cfg: &Qwen4Config,
    opts: &Qwen4CliOptions,
    guard: &MemoryGuard,
) -> Result<usize, String> {
    let weights = MemoryGuard::qwen4_active_text_weights_bytes(opts.fp8_dense);
    let drafter = if opts.use_spec {
        MemoryGuard::qwen4_drafter_bytes(opts.fp8_dense)
    } else {
        0
    };
    let budget = guard.compute_budget(weights).map_err(|e| e.to_string())?;
    plan_max_seq_len_from_budget(
        budget.effective_total_bytes,
        budget.os_reserve_bytes,
        weights,
        drafter,
        opts.lanes.max(1),
        opts.max_seq_len.unwrap_or(DEFAULT_QWEN4_CONTEXT),
        cfg.max_position_embeddings,
    )
}

/// Pure form of [`plan_max_seq_len`], used for unit tests and the recipe memory table.
#[allow(clippy::too_many_arguments)]
pub fn plan_max_seq_len_from_budget(
    total_bytes: u64,
    os_reserve_bytes: u64,
    weights_bytes: u64,
    drafter_bytes: u64,
    lanes: usize,
    requested: usize,
    architecturally_supported: usize,
) -> Result<usize, String> {
    if requested == 0 {
        return Err(String::from("--max-seq-len must be > 0"));
    }
    let cap = requested.min(MAX_QWEN4_CONTEXT).min(architecturally_supported.max(1));
    let budget = MemoryGuard::qwen4_budget(
        total_bytes,
        os_reserve_bytes,
        weights_bytes,
        drafter_bytes,
        lanes,
    );
    if cap > budget.max_context_tokens {
        return Err(format!(
            "--max-seq-len {cap} exceeds the Qwen4 memory budget of {} tokens ({} lanes, {:.2} GiB weights); choose a smaller context or --max-mem-gb",
            budget.max_context_tokens,
            lanes,
            weights_bytes as f64 / GIB as f64
        ));
    }
    Ok(cap)
}

/// Accepts both the discrete Qwen4 names and the server's numeric reasoning values.
pub fn normalize_reasoning_effort(value: &str) -> Result<&'static str, String> {
    match value.trim().to_ascii_lowercase().as_str() {
        "off" => Ok("off"),
        "low" => Ok("low"),
        "high" => Ok("high"),
        "xhigh" => Ok("xhigh"),
        other => match other.parse::<f32>() {
            Ok(v) if v <= 0.0 => Ok("off"),
            Ok(v) if v <= 0.2 => Ok("low"),
            Ok(v) if v == 0.8 || v >= 0.95 => Ok("xhigh"),
            Ok(_) => Ok("high"),
            Err(_) => Err(format!(
                "--reasoning-effort must be off|low|high|xhigh or a number, got {value:?}"
            )),
        },
    }
}

// ---------------------------------------------------------------------------------------
// Tokenisation (with a byte-level fallback for synthetic checkpoints)
// ---------------------------------------------------------------------------------------

enum Qwen4Text {
    Real(Box<Qwen4Tokenizer>),
    Byte { vocab: usize },
}

impl Qwen4Text {
    fn from_dir(dir: &Path, vocab: usize) -> Self {
        match Qwen4Tokenizer::from_dir(dir) {
            Ok(t) => Self::Real(Box::new(t)),
            Err(_) => Self::Byte { vocab },
        }
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        match self {
            Self::Real(t) => t.tokenize_segment(text, true),
            Self::Byte { vocab } => Ok(text
                .as_bytes()
                .iter()
                .map(|&b| (b as u32).min(vocab.saturating_sub(1) as u32))
                .collect()),
        }
    }

    fn decode(&self, ids: &[u32]) -> Result<String, String> {
        match self {
            Self::Real(t) => t.decode(ids),
            Self::Byte { .. } => {
                let mut s = String::with_capacity(ids.len() * 6);
                for &id in ids {
                    s.push_str(&format!("t{id} "));
                }
                Ok(s)
            }
        }
    }
}

/// One loaded target (+ optional drafter) with all CLI state.
///
/// Field order matters: `drafter` and `shortlist` own CUDA executable graphs and device
/// buffers allocated on `engine`'s primary `CudaContext`, so they must drop *before* `engine`.
pub struct Qwen4Runtime {
    pub drafter: Option<DFlash2Engine>,
    /// Draft head and memory guard stay live with the engine for the CUDA backend swap.
    #[allow(dead_code)]
    pub shortlist: Option<DraftShortlist>,
    pub engine: Qwen4Engine,
    #[allow(dead_code)]
    pub guard: MemoryGuard,
    pub cfg: Qwen4Config,
    pub max_seq_len: usize,
    pub model_dir: PathBuf,
    pub opts: Qwen4CliOptions,
    pub load_ms: f64,
}

/// Central loader constructing the handwritten `sm_121a` CUDA Qwen4 engine (+ optional
/// DFlash2 drafter and lossless 64K draft-head shortlist).
pub fn load_qwen4_engine(model_dir: &Path, opts: &Qwen4CliOptions) -> Result<Qwen4Runtime, String> {
    let t0 = Instant::now();
    let cfg = Qwen4Config::from_dir(model_dir)?;
    let guard = MemoryGuard::new(MemoryGuardConfig {
        max_mem_bytes: opts.max_mem_gb.map(|gb| gb * GIB),
        ..MemoryGuardConfig::default()
    });
    let max_seq_len = plan_max_seq_len(&cfg, opts, &guard)?;
    let drafter_dir = resolve_drafter_dir(model_dir, opts)?;
    let tap_mode = match std::env::var("BARE_QWEN4_TAP_MODE").ok().as_deref() {
        Some("attn_hc_mix_input") => Qwen4TapMode::AttnHcMixInput,
        Some("attn_hc_mix_next") | None => Qwen4TapMode::AttnHcMixNext,
        Some("stream_mean") => Qwen4TapMode::StreamMean,
        Some("stream0") => Qwen4TapMode::Stream0,
        Some(other) => {
            return Err(format!(
                "invalid BARE_QWEN4_TAP_MODE {other:?} (expected attn_hc_mix_next, attn_hc_mix_input, stream_mean, or stream0)"
            ));
        }
    };
    let tap_layers = match &drafter_dir {
        Some(dir) => DFlash2Config::from_dir(dir)?.target_layer_ids,
        None => Vec::new(),
    };
    let mut engine = Qwen4Engine::load_cuda_on_device(
        model_dir,
        0,
        max_seq_len,
        opts.fp8_dense,
        ExpertMode::W4A4,
        tap_layers,
        tap_mode,
        &guard,
    )?;
    engine.set_cuda_graphs(true);
    let mut drafter = None;
    let mut shortlist = None;
    if let Some(dir) = &drafter_dir {
        let mut d = DFlash2Engine::load(dir, &engine, &guard, max_seq_len)?;
        let has_tokenizer = model_dir.join("tiktoken.model").is_file()
            || model_dir.join("tokenizer.json").is_file()
            || model_dir.join("tokenizer-compat/tokenizer.json").is_file();
        if has_tokenizer && !opts.no_shortlist {
            let cap = opts.shortlist_len.min(cfg.vocab_size);
            let sl = DraftShortlist::for_qwen4(model_dir, cap)?;
            d.attach_shortlist(&engine, &sl)?;
            shortlist = Some(sl);
        }
        let max_k = d.cfg.block_size.saturating_sub(1).max(1);
        let accept_ms: Vec<(usize, bool)> = (1..=max_k + 1).map(|m| (m, false)).collect();
        engine.prewarm_accept_graphs(&accept_ms)?;
        d.prewarm_draft_graphs(&engine, 1..=max_k)?;
        drafter = Some(d);
    } else {
        engine.prewarm_verify_graphs(&[1])?;
    }
    Ok(Qwen4Runtime {
        drafter,
        shortlist,
        engine,
        guard,
        cfg,
        max_seq_len,
        model_dir: model_dir.to_path_buf(),
        opts: opts.clone(),
        load_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

// ---------------------------------------------------------------------------------------
// Prompt rendering
// ---------------------------------------------------------------------------------------

fn chat_messages(system: Option<&str>, prompt: &str) -> Result<Vec<ChatValue>, String> {
    let mut values = Vec::new();
    if let Some(system) = system {
        values.push(
            serde_json::from_value(serde_json::json!({
                "role": "system", "content": system
            }))
            .map_err(|e| e.to_string())?,
        );
    }
    values.push(
        serde_json::from_value(serde_json::json!({
            "role": "user", "content": prompt
        }))
        .map_err(|e| e.to_string())?,
    );
    Ok(values)
}

fn render_prompt(
    text: &Qwen4Text,
    prompt: &str,
    raw: bool,
    opts: &Qwen4CliOptions,
) -> Result<Vec<u32>, String> {
    if raw {
        return text.encode(prompt);
    }
    let effort = opts
        .reasoning_effort
        .as_deref()
        .map(normalize_reasoning_effort)
        .transpose()?;
    if let Qwen4Text::Real(tokenizer) = text {
        let messages = chat_messages(opts.system.as_deref(), prompt)?;
        Qwen4ChatEncoder::new(tokenizer).render_tokens(
            &messages,
            None,
            ChatOptions {
                add_generation_prompt: true,
                reasoning_effort: effort,
                ..ChatOptions::default()
            },
        )
    } else {
        let mut plain = String::new();
        if let Some(system) = &opts.system {
            plain.push_str("System: ");
            plain.push_str(system);
            plain.push('\n');
        }
        plain.push_str("User: ");
        plain.push_str(prompt);
        plain.push_str("\nAssistant:");
        text.encode(&plain)
    }
}

// ---------------------------------------------------------------------------------------
// Instrumentation helpers
// ---------------------------------------------------------------------------------------

fn peak_rss_mib() -> u64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else { return 0 };
    for line in status.lines() {
        if let Some(value) = line.strip_prefix("VmHWM:") {
            return value.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0) / 1024;
        }
    }
    0
}

/// GPU MiB is reported by the harness (`bench_qwen4.py`) via nvidia-smi. The CLI
/// itself runs under `flock /tmp/bare-gpu.lock`, so spawning a nested `flock` here
/// would deadlock; leave the field at zero when called from inside the lock.
fn gpu_memory_mib() -> u64 {
    0
}

fn hash_tokens(ids: &[u32]) -> String {
    ids.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &id| {
        (h ^ id as u64).wrapping_mul(0x100_0000_01b3)
    })
    .to_string()
}

fn print_text_event(event: Qwen4StreamEvent, first: &mut Option<Instant>) {
    match event {
        Qwen4StreamEvent::Reasoning(text) if !text.is_empty() => {
            first.get_or_insert_with(Instant::now);
            eprint!("\x1b[2m<think>{text}\x1b[0m");
        }
        Qwen4StreamEvent::Content(text) if !text.is_empty() => {
            first.get_or_insert_with(Instant::now);
            print!("{text}");
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
        Qwen4StreamEvent::ToolCall { index, id, name, arguments } => {
            first.get_or_insert_with(Instant::now);
            println!("\n[tool {index} {id} {name}] {arguments}");
        }
        _ => {}
    }
}

fn spec_stats(out: &DflashOutput) -> (Option<f64>, Option<f64>) {
    let accept = if out.examined > 0 {
        Some(out.accepted as f64 / out.examined as f64 * 100.0)
    } else {
        None
    };
    let steps = out.steps.max(1) as f64;
    let mean_k = Some(out.generation.token_ids.len() as f64 / steps);
    (accept, mean_k)
}

struct GenerationResult {
    gen: GenOutput,
    accept: Option<f64>,
    mean_k: Option<f64>,
    ttft_ms: Option<f64>,
}

// ---------------------------------------------------------------------------------------
// `bare run`
// ---------------------------------------------------------------------------------------

pub struct RunRequest {
    pub prompt: String,
    pub raw: bool,
    pub max_tokens: usize,
}

pub fn run_qwen4(model_dir: &Path, opts: &Qwen4CliOptions, req: &RunRequest) -> Result<(), String> {
    if !req.raw && opts.system.is_none() && opts.reasoning_effort.is_none() {
        // Plain prompt still renders through the chat template in chat mode.
    }
    let text = Qwen4Text::from_dir(model_dir, Qwen4Config::from_dir(model_dir)?.vocab_size);
    let mut rt = load_qwen4_engine(model_dir, opts)?;
    let prompt = render_prompt(&text, &req.prompt, req.raw, opts)?;
    let effort = opts.reasoning_effort.as_deref().map(normalize_reasoning_effort).transpose()?
        .unwrap_or("off");
    let sampling = SamplingParams::default();
    let schema_data = match &opts.json_schema {
        Some(spec) => Some(load_schema(spec)?),
        None => None,
    };
    let vocabulary = if schema_data.is_some() { Some(TokenVocabulary::from_dir(model_dir)?) } else { None };
    let t0 = Instant::now();
    let mut output = Vec::new();
    let mut parser = Qwen4StreamParser::new(&[], "qwen4-run", effort != "off");
    let mut on_event = |event| { print_text_event(event, &mut None); };
    let result = generate_with_text(
        &mut rt, &prompt, req.max_tokens, schema_data.as_ref().zip(vocabulary.as_ref()),
        effort, &sampling, &text, &mut output, &mut on_event, &mut parser,
    )?;
    println!();
    println!(
        "Qwen4: load {:.1} ms | TTFT {:.1} ms | decode {:.1} tok/s | tokens {} | hash {} | rss {} MiB | gpu {} MiB{}",
        rt.load_ms,
        result.ttft_ms.unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1000.0),
        result.gen.decode_tok_s,
        result.gen.token_ids.len(),
        hash_tokens(&output),
        peak_rss_mib(),
        gpu_memory_mib(),
        result.accept.map(|a| format!(" | accept {a:.1}%")).unwrap_or_default(),
    );
    if let Some(k) = result.mean_k {
        println!("Qwen4 spec: mean_k {k:.2}");
    }
    let _ = parser.finish();
    Ok(())
}

fn load_schema(spec: &str) -> Result<Schema, String> {
    let value = if spec.trim_start().starts_with('{') {
        serde_json::from_str(spec).map_err(|e| e.to_string())?
    } else {
        let bytes = std::fs::read(spec).map_err(|e| format!("{}: {e}", spec))?;
        serde_json::from_slice(&bytes).map_err(|e| e.to_string())?
    };
    Schema::compile(&value)
}

fn emit_ids(
    text: &Qwen4Text,
    eos_ids: &[u32],
    parser: &mut Qwen4StreamParser<'_>,
    on_event: &mut dyn FnMut(Qwen4StreamEvent),
    first: &mut Option<Instant>,
    ids: &[u32],
) {
    let visible: Vec<u32> = ids
        .iter()
        .copied()
        .filter(|id| !eos_ids.contains(id))
        .collect();
    if visible.is_empty() {
        return;
    }
    if let Ok(delta) = text.decode(&visible) {
        for event in parser.push(&delta) {
            first.get_or_insert_with(Instant::now);
            on_event(event);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_with_text(
    rt: &mut Qwen4Runtime,
    prompt: &[u32],
    max_new: usize,
    schema: Option<(&Schema, &TokenVocabulary)>,
    effort: &str,
    sampling: &SamplingParams,
    text: &Qwen4Text,
    output: &mut Vec<u32>,
    on_event: &mut dyn FnMut(Qwen4StreamEvent),
    parser: &mut Qwen4StreamParser<'_>,
) -> Result<GenerationResult, String> {
    let Qwen4Runtime { engine, drafter, opts, .. } = rt;
    let t_start = Instant::now();
    let mut first: Option<Instant> = None;
    let mut lookup = SuffixLookup::new(prompt);
    let spec_opts = SpecOptions { max_new_tokens: max_new, draft_steps: opts.draft_steps };

    if let Some(draft) = drafter.as_mut() {
        if let Some((schema, vocab)) = schema {
            let mut sampler = StructuredSampler::for_qwen4(schema, vocab, effort, sampling.seed)?;
            let out = generate_dflash2_structured_stream(
                engine, draft, prompt, spec_opts, sampling, &mut sampler,
                &mut |event| {
                    first.get_or_insert_with(Instant::now);
                    match event {
                        StructuredEvent::Reasoning(t) => on_event(Qwen4StreamEvent::Reasoning(t)),
                        StructuredEvent::Content(t) => on_event(Qwen4StreamEvent::Content(t)),
                        StructuredEvent::End => return false,
                        _ => {}
                    }
                    true
                },
            )?;
            output.extend_from_slice(&out.generation.token_ids);
            let (accept, mean_k) = spec_stats(&out);
            return Ok(GenerationResult {
                gen: out.generation, accept, mean_k,
                ttft_ms: first.map(|t| t.duration_since(t_start).as_secs_f64() * 1000.0),
            });
        }
        let eos_ids = engine.eos_token_ids().to_vec();
        let mut on_toks = |ids: &[u32]| {
            output.extend_from_slice(ids);
            emit_ids(text, &eos_ids, parser, on_event, &mut first, ids);
            true
        };
        let out = if sampling.is_greedy() {
            generate_dflash2_stream(engine, draft, prompt, spec_opts, Some(&mut lookup), &mut on_toks)?
        } else {
            generate_dflash2_sampled_stream(engine, draft, prompt, spec_opts, sampling, &mut on_toks)?
        };
        let (accept, mean_k) = spec_stats(&out);
        return Ok(GenerationResult {
            gen: out.generation, accept, mean_k,
            ttft_ms: first.map(|t| t.duration_since(t_start).as_secs_f64() * 1000.0),
        });
    }

    if let Some((schema, vocab)) = schema {
        let mut sampler = StructuredSampler::for_qwen4(schema, vocab, effort, sampling.seed)?;
        let t_pre = Instant::now();
        let _ = engine.prefill(prompt)?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let t_dec = Instant::now();
        let mut tokens = Vec::new();
        for step in 0..max_new {
            let token = sampler.next(engine.logits(), engine.vocab_size(), sampling)?;
            first.get_or_insert_with(Instant::now);
            match sampler.accept(token)? {
                StructuredEvent::Reasoning(t) => on_event(Qwen4StreamEvent::Reasoning(t)),
                StructuredEvent::Content(t) => on_event(Qwen4StreamEvent::Content(t)),
                StructuredEvent::End => {
                    output.push(token);
                    tokens.push(token);
                    break;
                }
                StructuredEvent::Boundary => {}
            }
            output.push(token);
            tokens.push(token);
            if step + 1 >= max_new || engine.pos() + 1 > engine.max_seq_len() {
                break;
            }
            engine.decode_step(token)?;
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let decode_tok_s = if tokens.len() > 1 && decode_ms > 0.0 {
            (tokens.len() - 1) as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let gen = GenOutput {
            token_ids: tokens, prefill_ms, decode_ms, decode_tok_s,
        };
        return Ok(GenerationResult {
            gen, accept: None, mean_k: None,
            ttft_ms: first.map(|t| t.duration_since(t_start).as_secs_f64() * 1000.0),
        });
    }

    let eos_ids = engine.eos_token_ids().to_vec();
    let gen = generate_stream(
        engine, prompt, max_new, sampling,
        &mut |ids| {
            output.extend_from_slice(ids);
            emit_ids(text, &eos_ids, parser, on_event, &mut first, ids);
            !ids.iter().any(|id| eos_ids.contains(id))
        },
    )?;
    Ok(GenerationResult {
        gen, accept: None, mean_k: None,
        ttft_ms: first.map(|t| t.duration_since(t_start).as_secs_f64() * 1000.0),
    })
}

// ---------------------------------------------------------------------------------------
// `bare bench`
// ---------------------------------------------------------------------------------------

pub fn bench_qwen4(model_dir: &Path, opts: &Qwen4CliOptions, req: &RunRequest) -> Result<(), String> {
    let text = Qwen4Text::from_dir(model_dir, Qwen4Config::from_dir(model_dir)?.vocab_size);
    let mut rt = load_qwen4_engine(model_dir, opts)?;
    let prompt = render_prompt(&text, &req.prompt, req.raw, opts)?;
    let effort = opts.reasoning_effort.as_deref().map(normalize_reasoning_effort).transpose()?
        .unwrap_or("off");
    let sampling = SamplingParams::default();
    let schema_data = match &opts.json_schema {
        Some(spec) => Some(load_schema(spec)?),
        None => None,
    };
    let vocabulary = if schema_data.is_some() { Some(TokenVocabulary::from_dir(model_dir)?) } else { None };
    let mut output = Vec::new();
    let mut no_events = |_event| {};
    let mut parser = Qwen4StreamParser::new(&[], "qwen4-bench", effort != "off");

    for _ in 0..opts.warmup {
        rt.engine.reset_caches()?;
        output.clear();
        let _ = generate_with_text(
            &mut rt, &prompt, req.max_tokens.min(16), schema_data.as_ref().zip(vocabulary.as_ref()),
            effort, &sampling, &text, &mut output, &mut no_events, &mut parser,
        )?;
    }
    let mut ttft = 0.0;
    let mut decode = 0.0;
    let mut prefill = 0.0;
    let mut accept = 0.0;
    let mut mean_k = 0.0;
    let mut tokens = 0usize;
    for _ in 0..opts.iters.max(1) {
        rt.engine.reset_caches()?;
        output.clear();
        let t = Instant::now();
        let result = generate_with_text(
            &mut rt, &prompt, req.max_tokens, schema_data.as_ref().zip(vocabulary.as_ref()),
            effort, &sampling, &text, &mut output, &mut no_events, &mut parser,
        )?;
        let elapsed_ms = t.elapsed().as_secs_f64() * 1000.0;
        ttft += result.ttft_ms.unwrap_or(elapsed_ms);
        decode += result.gen.decode_tok_s;
        prefill += prompt.len() as f64 / (result.gen.prefill_ms / 1000.0).max(f64::EPSILON);
        accept += result.accept.unwrap_or(0.0);
        mean_k += result.mean_k.unwrap_or(0.0);
        tokens += result.gen.token_ids.len();
    }
    let n = opts.iters.max(1) as f64;
    let json = serde_json::json!({
        "model": model_dir.to_string_lossy(),
        "spec": opts.use_spec,
        "fp8_dense": opts.fp8_dense,
        "prompt_tokens": prompt.len(),
        "completion_tokens": tokens / opts.iters.max(1),
        "cold_load_ms": rt.load_ms,
        "ttft_ms": ttft / n,
        "prefill_tok_s": prefill / n,
        "decode_tok_s": decode / n,
        "accept_rate_pct": accept / n,
        "mean_k": mean_k / n,
        "output_hash": hash_tokens(&output),
        "rss_mib": peak_rss_mib(),
        "gpu_mib": gpu_memory_mib(),
    });
    println!("BARE_BENCH_JSON {json}");
    println!(
        "Qwen4 bench: load {:.1} ms | TTFT {:.1} ms | prefill {:.1} tok/s | decode {:.1} tok/s | mean_k {:.2} | hash {} | rss {} MiB",
        rt.load_ms, ttft / n, prefill / n, decode / n, mean_k / n,
        hash_tokens(&output), peak_rss_mib()
    );
    Ok(())
}

// ---------------------------------------------------------------------------------------
// HTTP / chat backend
// ---------------------------------------------------------------------------------------

fn cache_metadata(rt: &Qwen4Runtime) -> Result<Qwen4CacheMetadata, String> {
    Ok(Qwen4CacheMetadata {
        checkpoint_fingerprint: checkpoint_fingerprint(&rt.model_dir)?,
        fp8_dense: rt.opts.fp8_dense,
        w4a4_experts: true,
        tap_layer_ids: rt.engine.tap_layer_ids().to_vec(),
        tap_mode: 0,
    })
}

fn parse_wire_messages_and_tools(
    params: &GenerateParams,
    wire: Option<&WireChat>,
) -> Result<(Vec<ChatValue>, Option<Vec<ChatValue>>), String> {
    let messages: Vec<ChatValue> = if let Some(w) = wire {
        serde_json::from_str(&w.messages_json).map_err(|e| e.to_string())?
    } else {
        serde_json::from_value(Value::Array(params.messages.clone())).map_err(|e| e.to_string())?
    };
    let tools: Option<Vec<ChatValue>> = if let Some(w) = wire {
        w.tools_json
            .as_deref()
            .map(serde_json::from_str)
            .transpose()
            .map_err(|e| e.to_string())?
    } else {
        params
            .tools
            .as_ref()
            .map(|t| serde_json::from_value(Value::Array(t.clone())))
            .transpose()
            .map_err(|e| e.to_string())?
    };
    Ok((messages, tools.filter(|t| !t.is_empty())))
}

/// OpenAI/Anthropic backend used by both `bare serve` and direct `bare chat`.
///
/// `cache` drops before `rt` so any device-backed L1 snapshot buffers release while
/// `rt.engine`'s `CudaContext` is still live.
pub struct Qwen4ServeBackend {
    cache: Mutex<Qwen4PrefixCache>,
    rt: Mutex<Qwen4Runtime>,
    text: Qwen4Text,
    model_id: String,
}

impl Qwen4ServeBackend {
    pub fn load(
        model_dir: &Path,
        model_id: String,
        opts: &Qwen4CliOptions,
    ) -> Result<Self, String> {
        let rt = load_qwen4_engine(model_dir, opts)?;
        let text = Qwen4Text::from_dir(model_dir, rt.cfg.vocab_size);
        let meta = cache_metadata(&rt)?;
        let l2 = match &opts.ssd_cache {
            Some(cfg) => Some(SsdPrefixTier::open(cfg.clone(), meta.fingerprint())?),
            None => SsdCacheConfig::from_env()
                .map(|cfg| SsdPrefixTier::open(cfg, meta.fingerprint()))
                .transpose()?,
        };
        let l1_bytes = 512 * 1024 * 1024;
        let cache = Qwen4PrefixCache::new(l1_bytes, meta, l2)?;
        Ok(Self {
            cache: Mutex::new(cache),
            rt: Mutex::new(rt),
            text,
            model_id,
        })
    }

    pub fn max_seq_len(&self) -> usize {
        self.rt.lock().unwrap().max_seq_len
    }

    fn run_wire_stream(
        &mut self,
        params: &GenerateParams,
        wire: Option<&WireChat>,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        if !params.image_urls.is_empty() {
            return Err(MULTIMODAL_REJECT_MESSAGE.to_string());
        }
        let t_request = Instant::now();
        let effort = params.qwen4_reasoning_effort();
        let mut rt = self.rt.lock().unwrap();
        let prompt = if params.is_chat {
            if let Qwen4Text::Real(tokenizer) = &self.text {
                let (messages, tools) = parse_wire_messages_and_tools(params, wire)?;
                Qwen4ChatEncoder::new(tokenizer).render_tokens(
                    &messages,
                    tools.as_deref(),
                    ChatOptions {
                        add_generation_prompt: true,
                        reasoning_effort: Some(effort),
                        ..ChatOptions::default()
                    },
                )?
            } else {
                self.text.encode(&params.prompt)?
            }
        } else {
            self.text.encode(&params.prompt)?
        };
        if prompt.is_empty() {
            return Err(String::from("empty Qwen4 prompt"));
        }

        // Full 6-component GPU prefix reuse: live resident prefix -> L1 snapshot -> `.bssd` L2.
        let cache_use = Qwen4CacheUse { min_trailing: 1, has_visual: false };
        let live_reuse = rt.engine.prefix_reuse_len(&prompt);
        let mut cached = live_reuse;
        let mut ssd_restored = false;
        {
            let mut cache = self.cache.lock().unwrap();
            let l1 = cache.best(&prompt, cache_use);
            let l1_len = l1.map_or(0, |(_, n)| n);
            let l2_len = cache
                .ssd_tier()
                .map_or(0, |tier| tier.best_reuse(&prompt, false));
            if l2_len > cached && l2_len >= l1_len {
                let Qwen4Runtime { engine, drafter, .. } = &mut *rt;
                if let Ok(mut view) = engine.state_view(drafter.as_ref()) {
                    if let Some((tokens, hit)) = cache.restore_from_l2(&mut view, &prompt, cache_use)? {
                        engine.adopt_restored(tokens)?;
                        cached = hit;
                        ssd_restored = true;
                    }
                }
            } else if let Some((idx, _)) = l1.filter(|&(_, n)| n > cached) {
                let Qwen4Runtime { engine, drafter, .. } = &mut *rt;
                if let Ok(mut view) = engine.state_view(drafter.as_ref()) {
                    let (tokens, hit) = cache.restore(idx, &mut view)?;
                    if let Ok(copy) = Qwen4Snapshot::capture_from_device(&view, &tokens, cache.metadata(), None) {
                        let _ = cache.put(copy);
                    }
                    engine.adopt_restored(tokens)?;
                    cached = hit;
                }
            }
        }
        if cached == 0 {
            rt.engine.reset_caches()?;
        }
        let reuse = rt.engine.prefix_reuse_len(&prompt);
        cached = reuse;

        let mut stats = GenerateStats {
            prompt_tokens: prompt.len(),
            cached_tokens: cached,
            ssd_restored,
            finish_reason: "length".into(),
            ..GenerateStats::default()
        };
        if !on_event(StreamEvent::Start { prompt_tokens: prompt.len(), cached_tokens: cached }) {
            return Ok(stats);
        }

        let sampling = SamplingParams {
            temperature: params.temperature,
            top_p: params.top_p,
            seed: params.seed,
            stop: Vec::new(),
        };
        let tools: Vec<Value> = params.tools.clone().unwrap_or_default();
        let mut parser = Qwen4StreamParser::new(&tools, "qwen4-serve", effort != "off");
        let schema = match &params.response_format {
            ResponseFormat::Text => None,
            ResponseFormat::JsonObject => Some(Schema::object()),
            ResponseFormat::JsonSchema(v) => Some(Schema::compile(v)?),
        };
        let vocabulary = if schema.is_some() { Some(TokenVocabulary::from_dir(&rt.model_dir)?) } else { None };
        let mut out_ids = Vec::new();
        let mut first: Option<Instant> = None;
        let max_new = params
            .max_tokens
            .min(rt.max_seq_len.saturating_sub(prompt.len()));
        if max_new == 0 {
            return Err(format!(
                "prompt of {} tokens leaves no room in max_seq_len {}",
                prompt.len(),
                rt.max_seq_len
            ));
        }
        let spec_opts = SpecOptions {
            max_new_tokens: max_new,
            draft_steps: rt.opts.draft_steps,
        };
        let gen = {
            let Qwen4Runtime { engine, drafter, .. } = &mut *rt;
            let eos_ids = engine.eos_token_ids().to_vec();
            if let Some(draft) = drafter.as_mut() {
                let mut lookup = SuffixLookup::new(&prompt);
                let mut collect = |ids: &[u32]| {
                    out_ids.extend_from_slice(ids);
                    collect_events(
                        ids,
                        &eos_ids,
                        &self.text,
                        &mut parser,
                        on_event,
                        &mut stats,
                        &t_request,
                        &mut first,
                    );
                    true
                };
                if let (Some(schema), Some(vocab)) = (schema.as_ref(), vocabulary.as_ref()) {
                    let mut sampler = StructuredSampler::for_qwen4(schema, vocab, effort, sampling.seed)?;
                    let out = generate_dflash2_structured_stream(
                        engine, draft, &prompt, spec_opts, &sampling, &mut sampler,
                        &mut |event| {
                            if first.is_none() {
                                first = Some(Instant::now());
                            }
                            let text = match event {
                                StructuredEvent::Reasoning(t) => Qwen4StreamEvent::Reasoning(t),
                                StructuredEvent::Content(t) => Qwen4StreamEvent::Content(t),
                                StructuredEvent::End => {
                                    stats.finish_reason = "stop".into();
                                    return false;
                                }
                                StructuredEvent::Boundary => return true,
                            };
                            emit_server_event(text, on_event, &mut stats, &t_request);
                            true
                        },
                    )?;
                    out_ids.extend_from_slice(&out.generation.token_ids);
                    stats.accept_rate_pct = Some(out.accepted as f64 / out.examined.max(1) as f64 * 100.0);
                    stats.mean_k = Some(out.generation.token_ids.len() as f64 / out.steps.max(1) as f64);
                    out.generation
                } else {
                    let out = if sampling.is_greedy() {
                        generate_dflash2_stream(
                            engine, draft, &prompt, spec_opts, Some(&mut lookup), &mut collect,
                        )?
                    } else {
                        generate_dflash2_sampled_stream(
                            engine, draft, &prompt, spec_opts, &sampling, &mut collect,
                        )?
                    };
                    if out.generation.token_ids.last().is_some_and(|t| engine.eos_token_ids().contains(t)) {
                        stats.finish_reason = "stop".into();
                    }
                    stats.accept_rate_pct = Some(out.accepted as f64 / out.examined.max(1) as f64 * 100.0);
                    stats.mean_k = Some(out.generation.token_ids.len() as f64 / out.steps.max(1) as f64);
                    out.generation
                }
            } else if let (Some(schema), Some(vocab)) = (schema.as_ref(), vocabulary.as_ref()) {
                let mut sampler = StructuredSampler::for_qwen4(schema, vocab, effort, sampling.seed)?;
                let t_pre = Instant::now();
                let _ = engine.prefill(&prompt[reuse..])?;
                let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
                let t_dec = Instant::now();
                let mut tokens = Vec::new();
                for step in 0..max_new {
                    let token = sampler.next(engine.logits(), engine.vocab_size(), &sampling)?;
                    tokens.push(token);
                    out_ids.push(token);
                    match sampler.accept(token)? {
                        StructuredEvent::Reasoning(t) => {
                            emit_server_event(Qwen4StreamEvent::Reasoning(t), on_event, &mut stats, &t_request);
                        }
                        StructuredEvent::Content(t) => {
                            emit_server_event(Qwen4StreamEvent::Content(t), on_event, &mut stats, &t_request);
                        }
                        StructuredEvent::End => {
                            stats.finish_reason = "stop".into();
                            break;
                        }
                        StructuredEvent::Boundary => {}
                    }
                    if step + 1 >= max_new || engine.pos() + 1 > engine.max_seq_len() {
                        break;
                    }
                    engine.decode_step(token)?;
                }
                let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                let decode_tok_s = if tokens.len() > 1 && decode_ms > 0.0 {
                    (tokens.len() - 1) as f64 / (decode_ms / 1000.0)
                } else {
                    0.0
                };
                GenOutput { token_ids: tokens, prefill_ms, decode_ms, decode_tok_s }
            } else {
                let g = generate_stream(engine, &prompt[reuse..], max_new, &sampling, &mut |ids| {
                    out_ids.extend_from_slice(ids);
                    collect_events(
                        ids, &eos_ids, &self.text, &mut parser, on_event, &mut stats, &t_request, &mut first,
                    );
                    !ids.iter().any(|id| eos_ids.contains(id))
                })?;
                if g.token_ids.last().is_some_and(|t| eos_ids.contains(t)) {
                    stats.finish_reason = "stop".into();
                }
                g
            }
        };
        for ev in parser.finish() {
            if matches!(ev, Qwen4StreamEvent::ToolCall { .. }) {
                stats.finish_reason = "tool_calls".into();
            }
            emit_server_event(ev, on_event, &mut stats, &t_request);
        }
        if let Some(t_first) = first {
            stats
                .ttft_ms
                .get_or_insert_with(|| t_first.duration_since(t_request).as_secs_f64() * 1000.0);
        }
        stats.completion_tokens = gen.token_ids.len();
        stats.decode_tok_s = (gen.decode_tok_s > 0.0).then_some(gen.decode_tok_s);
        stats.prefix_cache_hit = Some(cached > 0);
        stats.ssd_spilled = false;

        // Capture the full 6-component committed GPU device state into L1 (when within the
        // 512 MiB L1 cap) and `.bssd` L2 (when configured).
        let est_snap_bytes = 66 * 1024 * 1024 + rt.engine.pos() * 21_120;
        let l1_cap_bytes = 512 * 1024 * 1024;
        if est_snap_bytes <= l1_cap_bytes {
            if let Ok(meta) = cache_metadata(&rt) {
                if let Ok(snap) = rt.engine.capture_snapshot(rt.drafter.as_ref(), meta) {
                    let mut cache = self.cache.lock().unwrap();
                    let _ = cache.put(snap);
                }
            }
        }
        {
            let mut cache = self.cache.lock().unwrap();
            if cache.ssd_tier().is_some() {
                if let Ok(view) = rt.engine.state_view(rt.drafter.as_ref()) {
                    let committed = rt.engine.tokens();
                    stats.ssd_spilled = cache
                        .spill_to_l2(&view, committed, committed.len())
                        .unwrap_or(false);
                }
            }
        }
        Ok(stats)
    }
}

impl InferenceBackend for Qwen4ServeBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn worker_start(&mut self) {
        let _ = bare_runtime::affinity::pin_current_thread_to_p_cores();
    }

    fn multimodal_rejection(&self) -> Option<&'static str> {
        Some(MULTIMODAL_REJECT_MESSAGE)
    }

    fn uses_ordered_chat(&self) -> bool {
        true
    }

    fn count_wire_tokens(
        &mut self,
        params: &GenerateParams,
        wire: Option<&WireChat>,
    ) -> Result<usize, String> {
        if params.is_chat {
            if let Qwen4Text::Real(tokenizer) = &self.text {
                let (messages, tools) = parse_wire_messages_and_tools(params, wire)?;
                Ok(Qwen4ChatEncoder::new(tokenizer)
                    .render_tokens(&messages, tools.as_deref(), ChatOptions::default())?
                    .len())
            } else {
                Ok(params.prompt.len())
            }
        } else {
            Ok(self.text.encode(&params.prompt)?.len())
        }
    }

    fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
        self.count_wire_tokens(params, None)
    }

    fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
        match format {
            ResponseFormat::Text | ResponseFormat::JsonObject | ResponseFormat::JsonSchema(_) => Ok(()),
        }
    }

    fn generate_wire_stream(
        &mut self,
        params: &GenerateParams,
        wire: Option<&WireChat>,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        self.run_wire_stream(params, wire, on_event)
    }

    fn generate_stream(
        &mut self,
        params: &GenerateParams,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        self.run_wire_stream(params, None, on_event)
    }
}

fn emit_server_event(
    event: Qwen4StreamEvent,
    on_event: &mut dyn FnMut(StreamEvent) -> bool,
    stats: &mut GenerateStats,
    t_request: &Instant,
) {
    let mapped = match event {
        Qwen4StreamEvent::Reasoning(text) => StreamEvent::Reasoning(text),
        Qwen4StreamEvent::Content(text) => StreamEvent::Content(text),
        Qwen4StreamEvent::ToolCall { index, id, name, arguments } => {
            StreamEvent::ToolCall { index, id, name, arguments }
        }
    };
    stats.ttft_ms.get_or_insert_with(|| t_request.elapsed().as_secs_f64() * 1000.0);
    let _ = on_event(mapped);
}

#[allow(clippy::too_many_arguments)]
fn collect_events(
    ids: &[u32],
    eos_ids: &[u32],
    text: &Qwen4Text,
    parser: &mut Qwen4StreamParser<'_>,
    on_event: &mut dyn FnMut(StreamEvent) -> bool,
    stats: &mut GenerateStats,
    t_request: &Instant,
    first: &mut Option<Instant>,
) {
    if first.is_none() {
        *first = Some(Instant::now());
    }
    let visible: Vec<u32> = ids
        .iter()
        .copied()
        .filter(|id| !eos_ids.contains(id))
        .collect();
    if visible.is_empty() {
        return;
    }
    if let Ok(delta) = text.decode(&visible) {
        for ev in parser.push(&delta) {
            emit_server_event(ev, on_event, stats, t_request);
        }
    }
}

/// Helper used by chat_cli.rs to construct the direct (no HTTP) backend.
pub fn load_serve_backend(
    model_dir: &Path,
    model_id: String,
    opts: &Qwen4CliOptions,
) -> Result<(Qwen4ServeBackend, usize), String> {
    let backend = Qwen4ServeBackend::load(model_dir, model_id, opts)?;
    let max_seq_len = backend.max_seq_len();
    Ok((backend, max_seq_len))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_bundled_drafter_and_explicit_path() {
        let dir = Path::new("/tmp/qwen4-synth");
        if !dir.join("config.json").is_file() {
            return;
        }
        let opts = Qwen4CliOptions { use_spec: true, ..Qwen4CliOptions::new() };
        assert_eq!(resolve_drafter_dir(dir, &opts).unwrap(), Some(dir.join("Dflash2")));
        assert_eq!(resolve_drafter_dir(dir, &Qwen4CliOptions::new()).unwrap(), None);
    }

    #[test]
    fn dynamic_context_matches_memory_budget() {
        let weights = MemoryGuard::qwen4_active_text_weights_bytes(false);
        assert_eq!(
            plan_max_seq_len_from_budget(128 * GIB, 12 * GIB, weights, 0, 1, 262_144, 1_048_576).unwrap(),
            262_144
        );
        assert!(plan_max_seq_len_from_budget(64 * GIB, 8 * GIB, weights, 0, 1, 1_048_576, 1_048_576).is_err());
        assert!(plan_max_seq_len_from_budget(128 * GIB, 12 * GIB, weights, 0, 8, 1_048_576, 1_048_576).is_err());
    }

    #[test]
    fn reasoning_effort_accepts_names_and_numbers() {
        assert_eq!(normalize_reasoning_effort("off").unwrap(), "off");
        assert_eq!(normalize_reasoning_effort("xhigh").unwrap(), "xhigh");
        assert_eq!(normalize_reasoning_effort("0.1").unwrap(), "low");
        assert_eq!(normalize_reasoning_effort("0.8").unwrap(), "xhigh");
        assert_eq!(normalize_reasoning_effort("0.9").unwrap(), "high");
        assert_eq!(normalize_reasoning_effort("0.99").unwrap(), "xhigh");
        assert_eq!(normalize_reasoning_effort("0.5").unwrap(), "high");
        assert!(normalize_reasoning_effort("maybe").is_err());
    }

    #[test]
    fn validate_response_formats() {
        assert!(Qwen4ServeBackend::validate_response_format(&ResponseFormat::Text).is_ok());
        assert!(Qwen4ServeBackend::validate_response_format(&ResponseFormat::JsonObject).is_ok());
        assert!(Qwen4ServeBackend::validate_response_format(&ResponseFormat::JsonSchema(
            serde_json::json!({"type": "object"})
        )).is_ok());
    }

    #[test]
    fn synth_bench_plain_and_spec_greedy_hashes_match() {
        let dir = Path::new("/tmp/qwen4-synth");
        if !dir.join("config.json").is_file()
            || bare_cuda::CudaDevice::count().unwrap_or(0) <= 0
        {
            return;
        }
        let req = RunRequest { prompt: String::from("The capital of France is"), raw: true, max_tokens: 12 };
        let opts = Qwen4CliOptions {
            use_spec: true,
            max_seq_len: Some(512),
            shortlist_len: 256,
            ..Qwen4CliOptions::new()
        };
        let text = Qwen4Text::from_dir(dir, Qwen4Config::from_dir(dir).unwrap().vocab_size);
        let mut rt = load_qwen4_engine(dir, &opts).unwrap();
        let prompt = render_prompt(&text, &req.prompt, true, &opts).unwrap();
        let run = |rt: &mut Qwen4Runtime, output: &mut Vec<u32>| {
            rt.engine.reset_caches().unwrap();
            let mut no_events = |_event| {};
            let mut parser = Qwen4StreamParser::new(&[], "test", false);
            let _ = generate_with_text(
                rt, &prompt, req.max_tokens, None, "off", &SamplingParams::default(),
                &text, output, &mut no_events, &mut parser,
            ).unwrap();
        };
        let mut spec_output = Vec::new();
        run(&mut rt, &mut spec_output);
        rt.drafter = None;
        let mut plain_output = Vec::new();
        run(&mut rt, &mut plain_output);
        assert_eq!(
            hash_tokens(&spec_output), hash_tokens(&plain_output),
            "speculative greedy drifted from plain greedy"
        );
    }

    #[test]
    fn eos_tokens_are_stripped_from_decoded_stream() {
        let dir = Path::new("/home/decapostos/Qwen4-35B-A3B");
        let text = if dir.join("tiktoken.model").is_file() {
            Qwen4Text::from_dir(dir, 248_320)
        } else {
            Qwen4Text::Byte { vocab: 248_320 }
        };
        let eos_ids = [248_046u32, 248_044u32];
        let mut ids = text.encode("What do you need?").unwrap();
        ids.push(248_046);
        let mut parser = Qwen4StreamParser::new(&[], "test", false);
        let mut rendered = String::new();
        let mut first = None;
        emit_ids(
            &text,
            &eos_ids,
            &mut parser,
            &mut |ev| {
                if let Qwen4StreamEvent::Content(s) = ev {
                    rendered.push_str(&s);
                }
            },
            &mut first,
            &ids,
        );
        for ev in parser.finish() {
            if let Qwen4StreamEvent::Content(s) = ev {
                rendered.push_str(&s);
            }
        }
        assert!(!rendered.contains("<|im_end|>"), "leaked EOS: {rendered:?}");
        assert!(!rendered.contains("t248046"), "leaked byte-fallback EOS: {rendered:?}");
    }
}
