//! `run` / `bench` / `serve` for Qwen3-MoE checkpoints (`model_type: "qwen3_moe"`).

use bare_model::startup::{self, Event as LoadEvent, Step};
use std::path::Path;
use std::sync::{atomic::AtomicU64, Arc};
use std::time::Instant;

use bare_cuda::{CudaContext, CudaDevice};
use bare_model::prefix_cache::ssd_cache::SsdCacheConfig;
use bare_model::tokenizer::{history_before_last_input, strict_token_prefix};
use bare_model::{
    find_stop_suffix, generate_stream, render_qwen_chat, BareTokenizer, Qwen3MoeConfig,
    PrefixPick, Qwen3MoeEngine, QwenPrefixCache, SamplingParams, ShardedSafetensors,
};
use bare_runtime::mem_guard::{MemoryBudget, MemoryGuard, MemoryGuardConfig, GIB, MIB};
use bare_server::{serve_http_with_config, GenerateParams, GenerateStats, InferenceBackend, ServeConfig, StreamEvent};

pub struct QwenOpts {
    pub max_seq_len: Option<usize>,
    pub prefill_chunk: Option<usize>,
    pub exact_prefill: bool,
    /// E4M3 LM head (`--fp8-dense`).
    pub fp8_lm_head: bool,
    pub mem_cfg: MemoryGuardConfig,
}

pub struct LoadedQwen {
    pub engine: Qwen3MoeEngine,
    pub tokenizer: BareTokenizer,
    pub load_ms: f64,
}

fn weights_bytes(dir: &Path) -> Result<u64, String> {
    Ok(ShardedSafetensors::open_dir(dir)?.total_file_bytes())
}

/// KV-cache-limited context for Qwen3-MoE (2 x layers x kv_dim BF16 per token).
fn plan_max_seq_len(cfg: &Qwen3MoeConfig, guard: &MemoryGuard, weights: u64, explicit: Option<usize>) -> Result<usize, String> {
    if let Some(n) = explicit {
        return Ok(n);
    }
    let budget = guard.compute_budget(weights).map_err(|e| e.to_string())?;
    let per_tok = (2 * cfg.num_hidden_layers * cfg.kv_dim() * 2) as u64;
    let usable = budget.kv_arena_bytes.saturating_sub(2 * GIB + 512 * MIB);
    let by_mem = (usable / per_tok) as usize;
    let cap = cfg.max_position_embeddings.max(2048);
    let target = by_mem.min(cap).min(32768);
    Ok([32768usize, 16384, 8192, 4096, 2048].into_iter().find(|&t| target >= t).unwrap_or(2048))
}

fn plan_prefix_cache(
    cfg: &Qwen3MoeConfig,
    budget: &MemoryBudget,
    max_seq_len: Option<usize>,
    requested_slots: Option<usize>,
) -> Result<(usize, usize), String> {
    let usable = budget.kv_arena_bytes.saturating_sub(2 * GIB + 512 * MIB);
    let default_slots = MemoryGuard::default_prefix_slots(budget);
    let fits = |context, slots: usize| {
        cfg.kv_cache_bytes(context)
            .and_then(|bytes| bytes.checked_mul(slots.max(1)))
            .is_some_and(|bytes| bytes as u64 <= usable)
    };
    let slots = requested_slots.unwrap_or_else(|| {
        let context = max_seq_len.unwrap_or(2048);
        (1..=default_slots).rev().find(|&slots| fits(context, slots)).unwrap_or(1)
    });
    let context = match max_seq_len {
        Some(n) if n > 0 && n <= i32::MAX as usize && fits(n, slots) => n,
        Some(n) => return Err(format!(
            "Qwen context {n} with {slots} prefix slots does not fit the KV budget ({:.2} GiB usable)",
            usable as f64 / GIB as f64,
        )),
        None => {
            let max = cfg.max_position_embeddings.max(2048);
            [32768, 16384, 8192, 4096, 2048].into_iter()
                .find(|&n| n <= max && fits(n, slots))
                .ok_or_else(|| format!(
                    "Qwen prefix slots {slots} cannot fit a 2048-token context ({:.2} GiB usable)",
                    usable as f64 / GIB as f64,
                ))?
        }
    };
    Ok((context, slots))
}

enum LoadMode {
    Inference,
    Serve { slots: Option<usize> },
}

pub fn load(dir: &Path, opts: QwenOpts) -> Result<LoadedQwen, String> {
    load_inner(dir, opts, LoadMode::Inference).map(|(qwen, _, _)| qwen)
}

pub fn load_for_serve(
    dir: &Path,
    opts: QwenOpts,
    slots: Option<usize>,
    ssd: Option<SsdCacheConfig>,
) -> Result<(LoadedQwen, QwenPrefixCache, usize), String> {
    let (q, guard, total) = load_inner(dir, opts, LoadMode::Serve { slots })?;
    startup::step(Step::Cache);
    let prefix = QwenPrefixCache::new_with_ssd_config(total, &q.engine, &guard, ssd)?;
    Ok((q, prefix, total))
}

fn load_inner(
    dir: &Path,
    opts: QwenOpts,
    mode: LoadMode,
) -> Result<(LoadedQwen, MemoryGuard, usize), String> {
    let t0 = Instant::now();
    let cfg = Qwen3MoeConfig::from_file(dir.join("config.json"))?;
    let tokenizer = BareTokenizer::from_dir(dir)?;
    let guard = MemoryGuard::new(opts.mem_cfg);
    let weights = weights_bytes(dir)?;
    let (max_seq_len, total_slots) = match mode {
        LoadMode::Inference => (plan_max_seq_len(&cfg, &guard, weights, opts.max_seq_len)?, 1),
        LoadMode::Serve { slots } => {
            let budget = guard.compute_budget(weights).map_err(|e| e.to_string())?;
            plan_prefix_cache(&cfg, &budget, opts.max_seq_len, slots)?
        }
    };
    let dev = CudaDevice::get(0).map_err(|e| e.to_string())?;
    let ctx = CudaContext::primary(&dev).map_err(|e| e.to_string())?;
    startup::report(LoadEvent::Context(max_seq_len));
    startup::step(Step::Weights);
    let mut engine = Qwen3MoeEngine::load(dir, ctx, &guard, max_seq_len)?;
    if let Some(n) = opts.prefill_chunk {
        engine.set_prefill_chunk(n);
    }
    engine.set_exact_prefill(opts.exact_prefill);
    if opts.fp8_lm_head {
        engine.enable_fp8_lm_head(&guard)?;
    }
    let q = LoadedQwen { engine, tokenizer, load_ms: t0.elapsed().as_secs_f64() * 1000.0 };
    Ok((q, guard, total_slots))
}

fn fnv1a(ids: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for id in ids {
        for b in id.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

pub fn run_inference(
    dir: &Path,
    opts: QwenOpts,
    prompt: &str,
    raw: bool,
    max_tokens: usize,
    sampling: &SamplingParams,
    reasoning_effort: f32,
) -> Result<(), String> {
    let mut q = load(dir, opts)?;
    let text = if raw {
        prompt.to_string()
    } else {
        render_qwen_chat(&[serde_json::json!({"role": "user", "content": prompt})], reasoning_effort)
    };
    let ids = q.tokenizer.encode(&text, false)?;
    q.engine.reset_caches()?;
    let gen = generate_stream(&mut q.engine, &ids, max_tokens, sampling, &mut |_| true)?;
    println!("=== BARE Inference (qwen3_moe) ===");
    println!("Cold Load  : {:.1} ms", q.load_ms);
    println!("Prompt Toks: {}", ids.len());
    println!("Prefill    : {:.1} ms", gen.prefill_ms);
    println!(
        "Decode     : {} tokens in {:.1} ms ({:.2} tok/s)",
        gen.token_ids.len(),
        gen.decode_ms,
        gen.decode_tok_s
    );
    println!("Token IDs  : {:?}", gen.token_ids);
    println!("Output     : {}", q.tokenizer.decode(&gen.token_ids, false)?);
    Ok(())
}

pub fn run_bench(
    dir: &Path,
    opts: QwenOpts,
    prompt: &str,
    tokens: usize,
    presentation: crate::bench_cli::Presentation,
) -> Result<String, String> {
    let fp8_dense = opts.fp8_lm_head;
    let mut q = load(dir, opts)?;
    let ids = q.tokenizer.encode(prompt, false)?;
    // Warm-up captures the decode graph outside the timed run.
    q.engine.reset_caches()?;
    let _ = generate_stream(&mut q.engine, &ids[..ids.len().min(16)], 2, &SamplingParams::default(), &mut |_| true)?;
    q.engine.reset_caches()?;
    let gen = generate_stream(
        &mut q.engine,
        &ids,
        tokens,
        &SamplingParams::default(),
        &mut |_| true,
    )?;
    let prefill_tok_s = ids.len() as f64 / (gen.prefill_ms / 1000.0).max(f64::EPSILON);
    let output_hash = format!("{:016x}", fnv1a(&gen.token_ids));
    let json = serde_json::json!({
        "model": dir.to_string_lossy(),
        "spec": false,
        "fp8_dense": fp8_dense,
        "prompt_tokens": ids.len(),
        "completion_tokens": gen.token_ids.len(),
        "cold_load_ms": q.load_ms,
        "ttft_ms": gen.prefill_ms,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": gen.decode_tok_s,
        "decode_tok_s_best": gen.decode_tok_s,
        "mean_k": 0.0,
        "accept_rate_pct": 0.0,
        "output_hash": output_hash,
        "warmup": 1,
        "iters": 1,
    });
    let tags: &[&str] = if fp8_dense { &["fp8-dense"] } else { &[] };
    Ok(crate::bench_cli::render_local(
        crate::bench_cli::LocalReport {
            model_id: crate::bench_cli::path_label(dir),
            mode_summary: crate::bench_cli::join_mode("local", tags, 1, 1),
            iterations: vec![crate::bench_cli::IterStat {
                solospec: None,
                prompt_tokens: ids.len(),
                cached_tokens: 0,
                output_tokens: gen.token_ids.len(),
                decode_tok_s: gen.decode_tok_s,
                ttft_ms: gen.prefill_ms,
                took_ms: gen.prefill_ms + gen.decode_ms,
                prefill_tok_s,
                accept_rate_pct: 0.0,
                mean_k: 0.0,
                decode_gpu_joules: None,
                decode_gpu_watts: None,
                gpu_tok_per_j: None,
                gpu_energy_method: None,
            }],
            cold_load_ms: q.load_ms,
            output_hash: Some(output_hash),
            provenance: crate::bench_cli::local_provenance(dir, false),
            json,
            presentation,
        },
    ))
}

/// Incremental detokenizer: emits only text that is complete UTF-8 (no trailing U+FFFD).
struct Detok {
    ids: Vec<u32>,
    prefix: usize,
    read: usize,
}

impl Detok {
    fn new() -> Self {
        Self { ids: Vec::new(), prefix: 0, read: 0 }
    }

    fn push(&mut self, tok: u32, t: &BareTokenizer) -> String {
        self.ids.push(tok);
        let prev = t.decode(&self.ids[self.prefix..self.read], false).unwrap_or_default();
        let now = t.decode(&self.ids[self.prefix..], false).unwrap_or_default();
        if now.ends_with('\u{FFFD}') || now.len() <= prev.len() {
            return String::new();
        }
        let delta = now[prev.len()..].to_string();
        self.prefix = self.read;
        self.read = self.ids.len();
        delta
    }
}

pub struct QwenBackend {
    // Drop snapshots before the engine releases its CUDA context.
    prefix: QwenPrefixCache,
    q: LoadedQwen,
    model_id: String,
    think_start: Option<u32>,
    think_end: Option<u32>,
    stop_ids: Vec<u32>,
}

impl QwenBackend {
    pub fn new(q: LoadedQwen, prefix: QwenPrefixCache, model_id: String) -> Result<Self, String> {
        let single = |s: &str| -> Option<u32> {
            let ids = q.tokenizer.encode(s, false).ok()?;
            (ids.len() == 1).then(|| ids[0])
        };
        let mut stop_ids = vec![q.engine.config().eos_token_id];
        stop_ids.extend(single("<|endoftext|>"));
        Ok(Self { think_start: single("<think>"), think_end: single("</think>"), stop_ids, prefix, q, model_id })
    }
}

pub fn request_tokens(q: &LoadedQwen, params: &GenerateParams) -> Result<Vec<u32>, String> {
    if !params.image_urls.is_empty() {
        return Err(String::from("qwen3_moe is text-only"));
    }
    if params.is_chat {
        let text = if params.messages.is_empty() {
            render_qwen_chat(
                &[serde_json::json!({"role": "user", "content": params.prompt})],
                params.reasoning_effort,
            )
        } else {
            // The renderer only reads the history; do not deep-clone it for
            // every token-count or generation request.
            render_qwen_chat(&params.messages, params.reasoning_effort)
        };
        q.tokenizer.encode(&text, false)
    } else {
        q.tokenizer.encode(&params.prompt, false)
    }
}

impl InferenceBackend for QwenBackend {
    fn set_prefill_counter(&mut self, counter: Arc<AtomicU64>) {
        self.q.engine.set_prefill_counter(counter);
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
        request_tokens(&self.q, params).map(|tokens| tokens.len())
    }

    fn generate_stream(
        &mut self,
        params: &GenerateParams,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        let t_request = Instant::now();
        let ids = request_tokens(&self.q, params)?;
        let prompt_tokens = ids.len();
        let (pick, prefilled) = prepare_prefix(&mut self.prefix, &mut self.q, &ids, params)?;
        let reuse = pick.reuse;
        if !on_event(StreamEvent::Start { prompt_tokens, cached_tokens: reuse }) {
            return Ok(GenerateStats { prompt_tokens, cached_tokens: reuse, ssd_spilled: pick.ssd_spilled, ssd_restored: pick.ssd_restored, ..Default::default() });
        }
        let sampling = crate::sampling_params(params);
        // Chat prompts that disable thinking already contain the closed think block.
        let mut in_think = params.is_chat && params.reasoning_effort > 0.0;
        let mut detok = Detok::new();
        let mut ttft_ms = None;
        let mut content_tail = String::new();
        let mut content_started = false;
        let mut stopped = false;
        let (think_start, think_end) = (self.think_start, self.think_end);
        let stop_ids = self.stop_ids.clone();
        let tokenizer = &self.q.tokenizer;
        let stops = &params.stop;
        let mut on_tokens = |new: &[u32]| -> bool {
            on_event(StreamEvent::OutputTokens(new.len()));
            if ttft_ms.is_none() {
                ttft_ms = Some(t_request.elapsed().as_secs_f64() * 1000.0);
            }
            for &tok in new {
                if stop_ids.contains(&tok) {
                    stopped = true;
                    return false;
                }
                if Some(tok) == think_start {
                    in_think = true;
                    continue;
                }
                if Some(tok) == think_end {
                    in_think = false;
                    continue;
                }
                let mut delta = detok.push(tok, tokenizer);
                if delta.is_empty() {
                    continue;
                }
                if in_think {
                    if !on_event(StreamEvent::Reasoning(delta)) {
                        return false;
                    }
                    continue;
                }
                if !content_started {
                    // Drop the newlines that follow </think>.
                    delta = delta.trim_start_matches('\n').to_string();
                    if delta.is_empty() {
                        continue;
                    }
                    content_started = true;
                }
                if !stops.is_empty() {
                    content_tail.push_str(&delta);
                    if let Some(cut) = find_stop_suffix(&content_tail, stops) {
                        let keep = content_tail.len() - cut;
                        let emit = if delta.len() > keep { delta[..delta.len() - keep].to_string() } else { String::new() };
                        stopped = true;
                        if !emit.is_empty() {
                            on_event(StreamEvent::Content(emit));
                        }
                        return false;
                    }
                }
                if !on_event(StreamEvent::Content(delta)) {
                    return false;
                }
            }
            true
        };
        let gen = bare_model::generate_stream_after(
            &mut self.q.engine,
            &ids[..prefilled],
            &ids[prefilled..],
            params.max_tokens,
            &sampling,
            &mut on_tokens,
        )?;
        let completion_tokens = gen.token_ids.len();
        let finish_reason = if completion_tokens >= params.max_tokens && !stopped { "length" } else { "stop" };
        Ok(GenerateStats {
            prompt_tokens,
            cached_tokens: reuse,
            ssd_spilled: pick.ssd_spilled,
            ssd_restored: pick.ssd_restored,
            completion_tokens,
            finish_reason: finish_reason.to_string(),
            stop_sequence: None,
            ttft_ms,
            decode_tok_s: Some(gen.decode_tok_s),
            accept_rate_pct: None,
            mean_k: None,
            accepted_per_round: None,
            prefix_cache_hit: Some(reuse > 0),
            reasoning_tokens: None,
            solospec: None,
        })
    }
}

pub fn prepare_prefix(
    cache: &mut QwenPrefixCache,
    q: &mut LoadedQwen,
    prompt: &[u32],
    params: &GenerateParams,
) -> Result<(PrefixPick, usize), String> {
    let engine = &mut q.engine;
    if params.choice_index > 0 {
        let reuse = cache.restore_prompt(engine, prompt)?.unwrap_or(0);
        if reuse == 0 { engine.reset_caches()?; }
        return Ok((PrefixPick {
            reuse, restored_slot: None, evicted_slot: None, ssd_spilled: false, ssd_restored: false,
        }, reuse));
    }
    let mut pick = cache.prepare(engine, prompt)?;
    let reuse = pick.reuse;
    if pick.restored_slot.is_some() || reuse > 0 {
        crate::log_prefix_cache(pick, prompt.len());
    }
    let mut prefilled = reuse;
    if cache.ssd_tier().is_some() {
        if let Some(history) = history_before_last_input(&params.messages) {
            let rendered = render_qwen_chat(history, 1.0);
            if let Some(text) = rendered.strip_suffix("<|im_start|>assistant\n") {
                let ids = q.tokenizer.encode(text, false)?;
                if let Some(boundary) = strict_token_prefix(prompt, &ids) {
                    if boundary >= prefilled && cache.needs_checkpoint(&ids) {
                        if prefilled < boundary {
                            engine.prefill(&prompt[prefilled..boundary])?;
                            prefilled = boundary;
                        }
                        pick.ssd_spilled |= cache.checkpoint_prefix(engine);
                    }
                }
            }
        }
    }
    if (params.choice_count > 1 || (params.retain_prompt && cache.retains_prefixes())) && prompt.len() > 1 {
        let checkpoint = prompt.len() - 1;
        if checkpoint > prefilled {
            engine.prefill(&prompt[prefilled..checkpoint])?;
            prefilled = checkpoint;
        }
        if let Err(e) = cache.save_prompt(engine) {
            if params.choice_count > 1 { return Err(e); }
            eprintln!("[prefix-cache] could not save Qwen prompt for retry: {e}");
        }
    }
    Ok((pick, prefilled))
}

pub fn run_serve(
    dir: &Path,
    opts: QwenOpts,
    bind_addr: &str,
    model_id: String,
    config: ServeConfig,
    prefix_slots: Option<usize>,
    ssd: Option<SsdCacheConfig>,
) -> Result<(), String> {
    let (q, prefix, total) = load_for_serve(dir, opts, prefix_slots, ssd)?;
    if config.on_listening.is_none() {
        println!(
            "bare serve listening on http://{bind_addr} (qwen3_moe, loaded in {:.1} ms, max_seq_len={}, prefix_slots={total}, auth={})",
            q.load_ms,
            q.engine.max_seq_len,
            config.api_key.is_some()
        );
    }
    serve_http_with_config(bind_addr, QwenBackend::new(q, prefix, model_id)?, config)
}


#[cfg(test)]
mod tests {
    use super::*;
    use bare_runtime::mem_guard::{HostMemInfo, MemoryProfile};

    fn plan_fixture() -> (Qwen3MoeConfig, MemoryBudget) {
        let cfg = Qwen3MoeConfig::from_json(r#"{
            "model_type": "qwen3_moe", "bos_token_id": 151643, "eos_token_id": 151645,
            "hidden_size": 2048, "moe_intermediate_size": 768, "head_dim": 128,
            "num_attention_heads": 32, "num_key_value_heads": 4, "num_experts": 128,
            "num_experts_per_tok": 8, "num_hidden_layers": 48, "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0, "vocab_size": 151936, "max_position_embeddings": 40960
        }"#).unwrap();
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let info = HostMemInfo::parse(
            "MemTotal: 134217728 kB\nMemAvailable: 37224448 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
        ).unwrap();
        let mut budget = guard.compute_budget_from_info(&info, 18 * GIB).unwrap();
        budget.kv_arena_bytes = 5 * GIB + 512 * MIB; // 3 GiB after scratch and safety.
        (cfg, budget)
    }

    #[test]
    fn qwen_serve_budget_counts_live_and_stored_slots() {
        let (cfg, mut budget) = plan_fixture();
        assert!(matches!(budget.profile, MemoryProfile::Spark128GB));
        assert_eq!(plan_prefix_cache(&cfg, &budget, None, None).unwrap(), (16384, 2));
        assert_eq!(plan_prefix_cache(&cfg, &budget, None, Some(4)).unwrap(), (8192, 4));
        assert_eq!(plan_prefix_cache(&cfg, &budget, None, Some(1)).unwrap(), (32768, 1));
        assert_eq!(plan_prefix_cache(&cfg, &budget, None, Some(0)).unwrap(), (32768, 0));

        budget.profile = MemoryProfile::Spark64GB;
        assert_eq!(plan_prefix_cache(&cfg, &budget, None, None).unwrap(), (32768, 1));
    }

    #[test]
    fn qwen_serve_auto_slots_respect_explicit_context_and_budget() {
        let (cfg, mut budget) = plan_fixture();
        assert_eq!(plan_prefix_cache(&cfg, &budget, Some(32768), None).unwrap(), (32768, 1));
        assert!(plan_prefix_cache(&cfg, &budget, Some(32768), Some(2)).is_err());
        assert!(plan_prefix_cache(&cfg, &budget, None, Some(usize::MAX)).is_err());
        assert!(plan_prefix_cache(&cfg, &budget, Some(0), None).is_err());

        budget.kv_arena_bytes = 2 * GIB + 768 * MIB;
        assert_eq!(plan_prefix_cache(&cfg, &budget, None, None).unwrap(), (2048, 1));
        assert!(plan_prefix_cache(&cfg, &budget, None, Some(2)).is_err());
    }
}
