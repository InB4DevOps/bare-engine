use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::Arc;
use std::time::Instant;

use bare_cuda::{CudaContext, CudaDevice, DeviceBuffer};
use bare_model::prefix_cache::{ssd_cache::SsdCacheConfig, SSD_LIMIT_FILE};
use bare_model::structured::{Schema, StructuredEvent, StructuredSampler, TokenVocabulary};
use bare_model::tokenizer::{
    history_before_last_input, render_chat_history, strict_token_prefix, TOK_CONTENT_TEXT, TOK_CONTENT_THINKING, TOK_END_MESSAGE, TOK_END_SAMPLING, TOK_MSG_MODEL,
};
use bare_model::{
    find_stop_suffix, format_chat_prompt, generate_speculative_sampled_stream,
    generate_speculative_structured_stream, generate_speculative_with_lookup_history,
    image_placeholder_token_id, load_image_source, parse_reasoning_effort_str, render_chat_prompt,
    BareModelEngine, BareTokenizer, DFlash2Engine, DsparkEngine, DsparkWeights, InklingBatchEngine, InklingEngine,
    InklingModelConfig, InklingStreamParser, InklingTextWeights, ModelKind, ParsedDelta, PrefixCache, QuantConfig,
    SafetensorsArchive, SamplingParams, ShardConfig, SpecDrafter, VisionEngine, DEFAULT_POOL_TOKENS, DRAFT_STEPS_AUTO,
    MAX_LANES, MAX_PREFILL_B,
};
use bare_runtime::comm::NoopCommunicator;
use bare_runtime::diag::run_system_diag;
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig, GIB, MIB};
use bare_server::{
    serve_http_with_config, BatchInferenceBackend, BatchRequest, GenerateParams, GenerateStats, InferenceBackend,
    ResponseFormat, ServeConfig, StreamEvent,
};

mod chat_cli;
mod qwen_cli;
mod qwen35_cli;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    println!(
        "bare {VERSION} — Blackwell Accelerated Runtime Engine (GB10)\n\n\
USAGE:\n    bare <COMMAND> [OPTIONS]\n\n\
COMMANDS:\n    diag     Run GB10 CUDA Driver, unified memory, and Anti-Zombie budget diagnostics\n    inspect  Zero-copy mmap and validate model + drafter + tokenizer\n    run      Run single-prompt CLI inference\n    bench    Run prefill and decode throughput benchmark\n    serve    Start OpenAI- and Anthropic-compatible HTTP/SSE server\n    chat     Chat with a running server or use bare chat <model> locally\n    cache    Inspect or clear NVMe SSD prefix cache files\n\nKEY SERVE OPTIONS:\n    --drafter <dflash2|dspark|path>   Speculative drafter\n    --fp8-dense                       FP8 dense projections / LM head\n    --batch-lanes <1..=8>             Multi-lane continuous batching (262K paged KV pool)\n    --ssd-cache-dir <path>            Zero-copy O_DIRECT NVMe prefix cache tier\n    --ssd-cache-gb <float>            SSD cache disk cap (default 32.0 GiB)\n\n\
DIAG OPTIONS:\n    --max-mem-gb <N>      Simulate or cap total unified memory in GiB (e.g. 64)\n    --os-reserve-gb <N>   Override OS safety buffer in GiB (default: 8 for <=72G, 12 otherwise)\n    -h, --help            Print help\n    -V, --version         Print version"
    );
}

fn parse_u64_flag(args: &[String], idx: &mut usize, flag: &str) -> Result<u64, String> {
    let next = args
        .get(*idx + 1)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    *idx += 1;
    next.parse::<u64>()
        .map_err(|_| format!("invalid integer for {flag}: {next}"))
}

/// Parses `--draft-steps <auto|1..=7>`; `auto` maps to `DRAFT_STEPS_AUTO`.
fn parse_draft_steps_flag(args: &[String], idx: &mut usize) -> Result<usize, String> {
    let next = args
        .get(*idx + 1)
        .ok_or_else(|| String::from("missing value for --draft-steps"))?;
    *idx += 1;
    if next.eq_ignore_ascii_case("auto") {
        return Ok(DRAFT_STEPS_AUTO);
    }
    match next.parse::<usize>() {
        Ok(k) if (1..=7).contains(&k) => Ok(k),
        _ => Err(format!("--draft-steps must be auto or 1..=7, got {next}")),
    }
}

/// FNV-1a over little-endian token ids, for quick greedy-parity checks across runs.
fn fnv1a_tokens(ids: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for id in ids {
        for b in id.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Parses `--prefill-chunk <1..=MAX_PREFILL_B>` (tokens per prefill forward pass).
fn parse_prefill_chunk_flag(args: &[String], idx: &mut usize) -> Result<usize, String> {
    let n = parse_u64_flag(args, idx, "--prefill-chunk")? as usize;
    if !(1..=MAX_PREFILL_B).contains(&n) {
        return Err(format!("--prefill-chunk must be 1..={MAX_PREFILL_B}, got {n}"));
    }
    Ok(n)
}

/// Qwen3-MoE has no DSpark draft model: speculative flags are ignored.
#[derive(Clone, Debug)]
enum DrafterChoice {
    Dspark,
    Dflash2(Option<PathBuf>),
}

fn parse_drafter_flag(args: &[String], idx: &mut usize) -> Result<DrafterChoice, String> {
    let v = parse_str_flag(args, idx, "--drafter")?;
    match v.as_str() {
        "dspark" => Ok(DrafterChoice::Dspark),
        "dflash2" => Ok(DrafterChoice::Dflash2(None)),
        other => Ok(DrafterChoice::Dflash2(Some(PathBuf::from(other)))),
    }
}

fn qwen_accelerator(
    choice: &DrafterChoice,
    enabled: bool,
    mtp: usize,
) -> Result<qwen35_cli::Accelerator, String> {
    use qwen35_cli::Accelerator;
    if !enabled {
        return Ok(if mtp == 0 {
            Accelerator::Target
        } else {
            Accelerator::Mtp(mtp)
        });
    }
    if mtp != 0 {
        return Err("--drafter and --mtp cannot be combined".into());
    }
    let DrafterChoice::Dflash2(explicit) = choice else {
        return Err(
            "qwen3_5 speculation requires --drafter dflash2 or a Qwen DFlash2 checkpoint path"
                .into(),
        );
    };
    let path = explicit.clone().unwrap_or_else(|| {
        hf_hub_dir().join(
            "models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4",
        )
    });
    resolve_dflash2_dir(Some(&path)).map(Accelerator::Dflash2)
}

fn resolve_dflash2_dir(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if p.join("config.json").is_file() && p.join("model.safetensors").is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(format!(
            "DFlash2 model directory {} missing config.json or model.safetensors",
            p.display()
        ));
    }
    let home = env::var("HOME").map_err(|_| String::from("HOME not set"))?;
    let snapshots = PathBuf::from(home)
        .join(".cache/huggingface/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots");
    if let Ok(entries) = fs::read_dir(&snapshots) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.join("config.json").is_file() && p.join("model.safetensors").is_file() {
                return Ok(p);
            }
        }
    }
    Err(format!(
        "DFlash2 checkpoint not found in {} (pass --drafter <path>)",
        snapshots.display()
    ))
}

fn load_drafter(
    choice: &DrafterChoice,
    target_dir: &Path,
    cfg: &InklingModelConfig,
    engine: &InklingEngine,
    guard: &MemoryGuard,
    max_seq_len: usize,
) -> Result<SpecDrafter, String> {
    match choice {
        DrafterChoice::Dspark => {
            let mtp_st = SafetensorsArchive::open(target_dir.join("mtp.safetensors"))?;
            let dspark_w =
                DsparkWeights::bind(&mtp_st, &cfg.mtp_config, cfg.text_config.vocab_size)?;
            let ds = DsparkEngine::load(&mtp_st, &dspark_w, engine, guard, max_seq_len)?;
            Ok(SpecDrafter::Dspark(Box::new(ds)))
        }
        DrafterChoice::Dflash2(explicit) => {
            let d2_dir = resolve_dflash2_dir(explicit.as_deref())?;
            let d2 = DFlash2Engine::load(&d2_dir, engine, guard, max_seq_len)?;
            Ok(SpecDrafter::Dflash2(Box::new(d2)))
        }
    }
}

fn warn_no_spec(use_spec: bool, draft_steps: usize) {
    if use_spec || draft_steps != DRAFT_STEPS_AUTO {
        eprintln!("note: --spec / --draft-steps apply to Inkling's DSpark drafter; qwen3_moe decodes without speculation");
    }
}

fn format_draft_steps(k: usize) -> String {
    if k == DRAFT_STEPS_AUTO {
        String::from("auto")
    } else {
        k.to_string()
    }
}

fn parse_str_flag(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    let next = args
        .get(*idx + 1)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    *idx += 1;
    Ok(next.clone())
}

/// Preserve the existing standalone --mtp form (including before MODEL).
fn parse_mtp_flag(args: &[String], idx: &mut usize) -> Result<usize, String> {
    let numeric = args.get(*idx + 1).is_some_and(|s| {
        s.trim_start_matches(['-', '+']).starts_with(|c: char| c.is_ascii_digit())
    });
    if args[*idx] == "--mtp" && !numeric {
        return Ok(1);
    }
    let value = parse_str_flag(args, idx, "-mtp")?;
    bare_model::qwen35::parse_mtp_depth(&value)
}

fn parse_f32_flag(args: &[String], idx: &mut usize, flag: &str) -> Result<f32, String> {
    let next = args
        .get(*idx + 1)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    *idx += 1;
    next.parse::<f32>()
        .map_err(|_| format!("invalid float for {flag}: {next}"))
}

fn home_dir() -> PathBuf {
    env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Shard files listed in `model.safetensors.index.json`.
fn index_shards(dir: &Path, text_only: bool) -> Option<Vec<String>> {
    let text = fs::read_to_string(dir.join("model.safetensors.index.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let mut shards: Vec<String> = v
        .get("weight_map")?
        .as_object()?
        .iter()
        .filter(|(k, _)| !text_only || bare_model::qwen35::is_text_tensor(k))
        .map(|(_, f)| {
            let name = f.as_str()?;
            let relative = Path::new(name).components().all(|c| matches!(c, std::path::Component::Normal(_)));
            (relative && !name.is_empty()).then(|| name.to_owned())
        })
        .collect::<Option<_>>()?;
    shards.sort();
    shards.dedup();
    Some(shards)
}

fn has_required_files(dir: &Path, need_spec: bool) -> bool {
    let Ok(kind) = ModelKind::detect(dir) else { return false };
    if !dir.join("tokenizer.json").is_file()
        || (kind != ModelKind::Qwen35 && !dir.join("hf_quant_config.json").is_file())
    {
        return false;
    }
    match kind {
        ModelKind::Qwen3Moe | ModelKind::Qwen35 => {
            let text_only = kind == ModelKind::Qwen35;
            (!text_only || dir.join("chat_template.jinja").is_file())
                && index_shards(dir, text_only)
                    .is_some_and(|s| !s.is_empty() && s.iter().all(|f| dir.join(f).is_file()))
        }
        ModelKind::Inkling => dir.join("model-00001-of-00001.safetensors").is_file() && (!need_spec || dir.join("mtp.safetensors").is_file()),
    }
}

fn download_hf_file(spec: &str, dir: &Path, fname: &str) -> Result<(), String> {
    let dst = dir.join(fname);
    if dst.is_file() {
        return Ok(());
    }
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let part = dir.join(format!("{fname}.part"));
    let url = format!("https://huggingface.co/{spec}/resolve/main/{fname}");
    eprintln!("Downloading {spec}/{fname} -> {}", dst.display());
    let mut cmd = Command::new("curl");
    cmd.arg("-fL").arg("--progress-bar").arg("-C").arg("-").arg("-o").arg(&part);
    if let Some(tok) = env::var("HF_TOKEN").ok().filter(|s| !s.is_empty()) {
        cmd.arg("-H").arg(format!("Authorization: Bearer {tok}"));
    }
    cmd.arg(&url);
    let status = cmd.status().map_err(|e| format!("failed to invoke curl for {url}: {e}"))?;
    if !status.success() {
        return Err(format!("curl download failed for {url} (exit {status})"));
    }
    fs::rename(&part, &dst).map_err(|e| format!("failed to finalize {}: {e}", dst.display()))
}

fn hf_hub_dir() -> PathBuf {
    env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            env::var_os("HF_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| home_dir().join(".cache/huggingface"))
                .join("hub")
        })
}

fn resolve_model_dir(spec: &str, need_spec: bool, mtp: bool) -> Result<PathBuf, String> {
    let p = Path::new(spec);
    if p.is_dir() {
        return Ok(p.to_path_buf());
    }
    let looks_like_hf_repo =
        !spec.starts_with('/') && !spec.starts_with('.') && spec.matches('/').count() == 1;
    if !looks_like_hf_repo {
        return Err(format!("model directory not found: {spec}"));
    }

    let slug = spec.replace('/', "--");
    // Choose the same target revision with and without MTP. A head from
    // another cached revision need not match this target's hidden states.
    let selected = |dir: PathBuf| {
        let head = dir.join(bare_model::qwen35::MTP_FILE);
        if mtp && ModelKind::detect(&dir)? == ModelKind::Qwen35 && !head.is_file() {
            return Err(format!("missing {} for the selected target revision", head.display()));
        }
        Ok(dir)
    };
    let bare_dir = home_dir().join(".cache/bare/models").join(&slug);
    if has_required_files(&bare_dir, need_spec) {
        return selected(bare_dir);
    }

    let hub = hf_hub_dir();
    let repo = hub.join(format!("models--{slug}"));
    let hf_snaps = repo.join("snapshots");
    if let Ok(revision) = fs::read_to_string(repo.join("refs/main")) {
        let snap = hf_snaps.join(revision.trim());
        if has_required_files(&snap, need_spec) {
            return selected(snap);
        }
    }
    if let Ok(entries) = fs::read_dir(&hf_snaps) {
        for entry in entries.flatten() {
            let snap = entry.path();
            if snap.is_dir() && has_required_files(&snap, need_spec) {
                return selected(snap);
            }
        }
    }

    fs::create_dir_all(&bare_dir)
        .map_err(|e| format!("failed to create {}: {e}", bare_dir.display()))?;
    // config.json first: the model type decides which files the checkpoint has.
    download_hf_file(spec, &bare_dir, "config.json")?;
    let kind = ModelKind::detect(&bare_dir)?;
    let mut files = vec![String::from("tokenizer.json")];
    if kind != ModelKind::Qwen35 {
        files.push("hf_quant_config.json".into());
    }
    match kind {
        ModelKind::Qwen3Moe | ModelKind::Qwen35 => {
            if kind == ModelKind::Qwen35 && mtp {
                files.push(bare_model::qwen35::MTP_FILE.into());
            }
            files.push(if kind == ModelKind::Qwen35 { "chat_template.jinja" } else { "tokenizer_config.json" }.into());
            download_hf_file(spec, &bare_dir, "model.safetensors.index.json")?;
            files.extend(index_shards(&bare_dir, kind == ModelKind::Qwen35).filter(|s| !s.is_empty()).ok_or_else(|| String::from("model.safetensors.index.json has no valid shards"))?);
        }
        ModelKind::Inkling => {
            files.push(String::from("model-00001-of-00001.safetensors"));
            if need_spec {
                files.push(String::from("mtp.safetensors"));
            }
        }
    }
    for f in &files {
        download_hf_file(spec, &bare_dir, f)?;
    }
    Ok(bare_dir)
}

fn resolve_max_seq_len(
    explicit: Option<usize>,
    guard: &MemoryGuard,
    weights_bytes: u64,
    use_spec: bool,
) -> Result<usize, String> {
    resolve_max_seq_len_for_copies(explicit, guard, weights_bytes, use_spec, 1)
}

fn resolve_max_seq_len_for_copies(
    explicit: Option<usize>,
    guard: &MemoryGuard,
    weights_bytes: u64,
    use_spec: bool,
    kv_copies: usize,
) -> Result<usize, String> {
    if let Some(n) = explicit {
        return Ok(n);
    }
    let budget = guard.compute_budget(weights_bytes).map_err(|e| e.to_string())?;
    Ok(MemoryGuard::recommend_max_seq_len_for_copies(&budget, use_spec, kv_copies))
}

fn run_diag(args: &[String]) -> Result<(), String> {
    let mut cfg = MemoryGuardConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--max-mem-gb" => {
                let gb = parse_u64_flag(args, &mut i, "--max-mem-gb")?;
                cfg.max_mem_bytes = Some(gb.saturating_mul(GIB));
            }
            "--os-reserve-gb" => {
                let gb = parse_u64_flag(args, &mut i, "--os-reserve-gb")?;
                cfg.os_reserve_bytes = Some(gb.saturating_mul(GIB));
            }
            "-h" | "--help" => {
                print_help();
                return Ok(());
            }
            other => return Err(format!("unknown option for `bare diag`: {other}")),
        }
        i += 1;
    }

    let report = run_system_diag(cfg)?;
    print!("{report}");
    Ok(())
}

fn run_inspect(args: &[String]) -> Result<(), String> {
    let mut mtp = 0;
    let mut model_dir: Option<PathBuf> = None;
    let mut context = None;
    let mut mem_cfg = MemoryGuardConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mtp" | "-mtp" => mtp = parse_mtp_flag(args, &mut i)?,
            "--max-seq-len" => context = Some(parse_u64_flag(args, &mut i, "--max-seq-len")? as usize),
            "--max-mem-gb" => {
                let gb = parse_u64_flag(args, &mut i, "--max-mem-gb")?;
                mem_cfg.max_mem_bytes = Some(gb.saturating_mul(GIB));
            }
            "-h" | "--help" => {
                println!("USAGE: bare inspect <model_dir> [--max-mem-gb <N>] [--max-seq-len <N> (qwen3_5)] [-mtp <1..=3> (qwen3_5); --mtp defaults to 1]");
                return Ok(());
            }
            other if !other.starts_with('-') && model_dir.is_none() => {
                model_dir = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument for `bare inspect`: {other}")),
        }
        i += 1;
    }

    let model_spec = model_dir.ok_or_else(|| String::from("usage: bare inspect <model_dir_or_hf_repo>"))?;
    let dir = resolve_model_dir(&model_spec.to_string_lossy(), true, mtp != 0)?;
    if ModelKind::detect(&dir)? == ModelKind::Qwen35 {
        return qwen35_cli::inspect(&dir, context, mem_cfg, mtp);
    }
    if mtp != 0 {
        return Err("--mtp requires qwen3_5".into());
    }
    if context.is_some() {
        return Err("inspect --max-seq-len requires qwen3_5".into());
    }
    let t0 = Instant::now();

    let cfg = InklingModelConfig::from_file(dir.join("config.json"))?;
    let quant = QuantConfig::from_file(dir.join("hf_quant_config.json"))?;

    let main_st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors"))?;
    let mtp_st = SafetensorsArchive::open(dir.join("mtp.safetensors"))?;

    let text_weights = InklingTextWeights::bind(&main_st, &cfg, &quant, ShardConfig::default())?;
    let dspark_weights =
        DsparkWeights::bind(&mtp_st, &cfg.mtp_config, cfg.text_config.vocab_size)?;

    let tokenizer = BareTokenizer::from_dir(&dir)?;
    let sample = "Hello, DGX Spark!";
    let ids = tokenizer.encode(sample, false)?;
    let decoded = tokenizer.decode(&ids, true)?;
    if decoded != sample {
        return Err(format!(
            "tokenizer round-trip mismatch: '{sample}' -> {ids:?} -> '{decoded}'"
        ));
    }

    let total_weights_bytes = (text_weights.total_bytes + dspark_weights.total_bytes) as u64;
    let guard = MemoryGuard::new(mem_cfg);
    let budget = guard
        .compute_budget(total_weights_bytes)
        .map_err(|e| e.to_string())?;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!("=== BARE Model Inspect ===");
    println!("Model dir     : {}", dir.display());
    println!(
        "Architecture  : {} physical layers -> {} effective passes (loop {}..{} x{})",
        cfg.text_config.num_hidden_layers,
        cfg.text_config.effective_num_layers(),
        cfg.text_config.loop_config.core_start,
        cfg.text_config.loop_config.core_end,
        cfg.text_config.loop_config.num_passes
    );
    println!(
        "Main Weights  : {} bound tensors ({:.2} GiB) from {} total archive tensors",
        text_weights.tensor_count,
        text_weights.total_bytes as f64 / GIB as f64,
        main_st.len()
    );
    println!(
        "DSpark Weights: {} bound tensors ({:.2} MiB) from {} total archive tensors",
        dspark_weights.tensor_count,
        dspark_weights.total_bytes as f64 / MIB as f64,
        mtp_st.len()
    );
    println!(
        "Tokenizer     : vocab={} | round-trip PASS ({} tokens)",
        tokenizer.vocab_size(),
        ids.len()
    );
    println!(
        "Anti-Zombie   : profile={} | weights={:.2} GiB | max_kv_arena={:.2} GiB",
        budget.profile,
        budget.weights_bytes as f64 / GIB as f64,
        budget.kv_arena_bytes as f64 / GIB as f64
    );
    println!("Cold-Load Time: {:.1} ms", elapsed_ms);
    Ok(())
}

/// Images spliced into a prompt: (token offset of the image, image payload, image token count).
type ImageSpans<T> = Vec<(usize, T, usize)>;
/// A tokenized multimodal prompt: token ids, the encoded image embeddings, and where they go.
type MultimodalPrompt = (Vec<u32>, Vec<DeviceBuffer>, ImageSpans<u64>);

fn build_multimodal_prompt(
    tokenizer: &BareTokenizer,
    text: &str,
    image_sources: &[String],
    reasoning_effort: f32,
    vision: &VisionEngine,
    engine: &InklingEngine,
) -> Result<MultimodalPrompt, String> {
    let mut ids = tokenizer.encode(
        &format!("<|message_system|><|content_text|>Thinking effort level: {reasoning_effort}<|end_message|>"),
        false,
    )?;
    let mut bufs = Vec::with_capacity(image_sources.len());
    let mut spans = Vec::with_capacity(image_sources.len());
    let placeholder = image_placeholder_token_id();

    for src in image_sources {
        let bytes = load_image_source(src)?;
        let (buf, num_tokens) = vision.encode_image(engine.stream(), &bytes)?;
        let ptr = buf.as_device_ptr();
        bufs.push(buf);

        let prefix = tokenizer.encode("<|message_user|><|content_image|>", false)?;
        ids.extend_from_slice(&prefix);
        let vis_start = ids.len();
        ids.resize(vis_start + num_tokens, placeholder);
        spans.push((vis_start, ptr, num_tokens));
        let suffix = tokenizer.encode("<|end_message|>", false)?;
        ids.extend_from_slice(&suffix);
    }

    let suffix = if reasoning_effort == 0.0 { "<|content_text|>" } else { "" };
    let text_turn = tokenizer.encode(
        &format!("<|message_user|><|content_text|>{text}<|end_message|><|message_model|>{suffix}"),
        false,
    )?;
    ids.extend_from_slice(&text_turn);
    Ok((ids, bufs, spans))
}

fn run_inference(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut prompt = String::from("What is the capital of France? Answer in one word.");
    let mut images: Vec<String> = Vec::new();
    let mut max_tokens: usize = 64;
    let mut max_seq_len: Option<usize> = None;
    let mut draft_steps: usize = DRAFT_STEPS_AUTO;
    let mut raw_prompt = false;
    let mut prefill_chunk: Option<usize> = None;
    let mut exact_prefill = false;
    let mut fp8_dense = false;
    let mut use_spec = false;
    let mut drafter_choice = DrafterChoice::Dspark;
    let mut sampling = SamplingParams::default();
    let mut reasoning_effort = None;
    let mut mem_cfg = MemoryGuardConfig::default();

    let mut qwen35_flags = qwen35_cli::TargetOnlyFlags::default();
    let mut mtp = 0;
    let mut i = 0;
    while i < args.len() {
        qwen35_flags.observe(&args[i]);
        match args[i].as_str() {
            "--mtp" | "-mtp" => mtp = parse_mtp_flag(args, &mut i)?,
            "--prompt" => prompt = parse_str_flag(args, &mut i, "--prompt")?,
            "--image" => images.push(parse_str_flag(args, &mut i, "--image")?),
            "--max-tokens" => {
                max_tokens = parse_u64_flag(args, &mut i, "--max-tokens")? as usize;
            }
            "--max-seq-len" => {
                max_seq_len = Some(parse_u64_flag(args, &mut i, "--max-seq-len")? as usize);
            }
            "--draft-steps" => {
                draft_steps = parse_draft_steps_flag(args, &mut i)?;
            }
            "--prefill-chunk" => prefill_chunk = Some(parse_prefill_chunk_flag(args, &mut i)?),
            "--exact-prefill" => exact_prefill = true,
            "--fp8-dense" => fp8_dense = true,
            "--drafter" => {
                drafter_choice = parse_drafter_flag(args, &mut i)?;
                use_spec = true;
            }
            "--temperature" => sampling.temperature = parse_f32_flag(args, &mut i, "--temperature")?,
            "--top-p" => sampling.top_p = parse_f32_flag(args, &mut i, "--top-p")?,
            "--seed" => sampling.seed = Some(parse_u64_flag(args, &mut i, "--seed")?),
            "--stop" => sampling.stop.push(parse_str_flag(args, &mut i, "--stop")?),
            "--reasoning-effort" => {
                let s = parse_str_flag(args, &mut i, "--reasoning-effort")?;
                reasoning_effort = Some(parse_reasoning_effort_str(&s)?);
            }
            "--max-mem-gb" => {
                let gb = parse_u64_flag(args, &mut i, "--max-mem-gb")?;
                mem_cfg.max_mem_bytes = Some(gb.saturating_mul(GIB));
            }
            "--raw" => raw_prompt = true,
            "--spec" => use_spec = true,
            "-h" | "--help" => {
                println!(
                    "USAGE: bare run <model_dir_or_hf_repo> [--prompt <text>] [--image <path>] [--max-tokens <N>] [--max-seq-len <N>] [--draft-steps <auto|1..=7>] [--prefill-chunk <1..=4096>] [--exact-prefill] [--temperature <F>] [--top-p <F>] [--seed <N>] [--stop <S>] [--reasoning-effort <level>] [--raw] [--spec | --drafter <name-or-path>] [-mtp <1..=3> (qwen3_5); --mtp defaults to 1]"
                );
                return Ok(());
            }
            other if !other.starts_with('-') && model_dir.is_none() => {
                model_dir = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument for `bare run`: {other}")),
        }
        i += 1;
    }

    let model_spec = model_dir.ok_or_else(|| String::from("usage: bare run <model_dir_or_hf_repo> ..."))?;
    let dir = resolve_model_dir(&model_spec.to_string_lossy(), use_spec, mtp != 0)?;
    let kind = ModelKind::detect(&dir)?;
    if mtp != 0 && kind != ModelKind::Qwen35 {
        return Err("--mtp requires qwen3_5".into());
    }
    if kind == ModelKind::Qwen35 {
        qwen35_flags.check()?;
        let accelerator = qwen_accelerator(&drafter_choice, use_spec, mtp)?;
        if raw_prompt && reasoning_effort.is_some() {
            return Err("--reasoning-effort requires a chat prompt".into());
        }
        return qwen35_cli::run(
            &dir,
            max_seq_len,
            mem_cfg,
            qwen35_cli::Prompt {
                text: &prompt,
                effort: (!raw_prompt).then(|| reasoning_effort.unwrap_or(0.9)),
            },
            max_tokens,
            &sampling,
            &accelerator,
        );
    }
    let reasoning_effort = reasoning_effort.unwrap_or(0.0);
    if kind == ModelKind::Qwen3Moe {
        warn_no_spec(use_spec, draft_steps);
        let opts = qwen_cli::QwenOpts { max_seq_len, prefill_chunk, exact_prefill, fp8_lm_head: fp8_dense, mem_cfg };
        return qwen_cli::run_inference(&dir, opts, &prompt, raw_prompt, max_tokens, &sampling, reasoning_effort);
    }
    let t_load = Instant::now();

    let cfg = InklingModelConfig::from_file(dir.join("config.json"))?;
    let quant = QuantConfig::from_file(dir.join("hf_quant_config.json"))?;
    let main_st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors"))?;
    let text_weights = InklingTextWeights::bind(&main_st, &cfg, &quant, ShardConfig::default())?;
    let tokenizer = BareTokenizer::from_dir(&dir)?;

    let guard = MemoryGuard::new(mem_cfg);
    let eff_max_seq_len = resolve_max_seq_len(
        max_seq_len,
        &guard,
        text_weights.total_bytes as u64,
        use_spec,
    )?;
    let dev = CudaDevice::get(0).map_err(|e| e.to_string())?;
    let ctx = CudaContext::primary(&dev).map_err(|e| e.to_string())?;
    let comm = Arc::new(NoopCommunicator);

    let mut engine = InklingEngine::new(
        ctx,
        &main_st,
        &text_weights,
        cfg.clone(),
        &guard,
        comm,
        eff_max_seq_len,
    )?;
    if fp8_dense {
        engine.enable_fp8_dense(&guard)?;
    }
    if let Some(n) = prefill_chunk {
        engine.set_prefill_chunk(n);
    }
    engine.set_exact_prefill(exact_prefill);

    let mut dspark_opt = if use_spec {
        Some(load_drafter(
            &drafter_choice,
            &dir,
            &cfg,
            &engine,
            &guard,
            eff_max_seq_len,
        )?)
    } else {
        None
    };
    let vision_opt = if !images.is_empty() {
        let vcfg = cfg
            .vision_config
            .clone()
            .ok_or_else(|| String::from("model config.json has no vision_config"))?;
        Some(VisionEngine::load(&dir, vcfg, &guard)?)
    } else {
        None
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let (prompt_ids, _vis_bufs, vis_spans) = if let Some(vision) = vision_opt.as_ref() {
        build_multimodal_prompt(&tokenizer, &prompt, &images, reasoning_effort, vision, &engine)?
    } else {
        let formatted = if raw_prompt {
            prompt.clone()
        } else {
            format_chat_prompt(None, &prompt, reasoning_effort)
        };
        (tokenizer.encode(&formatted, false)?, Vec::new(), Vec::new())
    };

    if let Some(dspark) = dspark_opt.as_mut() {
        let gen = generate_speculative_sampled_stream(
            &mut engine,
            dspark,
            &prompt_ids,
            &vis_spans,
            max_tokens,
            draft_steps,
            &sampling,
            &mut |_| true,
        )?;
        let text = tokenizer.decode(&gen.token_ids, false)?;
        println!(
            "=== BARE Inference (DSpark Speculative, K={}, mean_K={:.2}) ===",
            format_draft_steps(gen.draft_steps),
            gen.mean_draft_steps
        );
        println!("Cold Load  : {:.1} ms (mode={})", load_ms, engine.load_mode());
        println!("Prompt Toks: {}", prompt_ids.len());
        println!("Prefill    : {:.1} ms", gen.prefill_ms);
        println!(
            "Decode     : {} tokens in {:.1} ms ({:.2} tok/s | steps={} | mean_accept={:.2})",
            gen.token_ids.len(),
            gen.decode_ms,
            gen.decode_tok_s,
            gen.steps,
            gen.mean_accept_len
        );
        println!("Token IDs  : {:?}", gen.token_ids);
        println!("Output     : {text}");
    } else {
        let gen = engine.generate_sampled_multimodal_stream(
            &prompt_ids,
            &vis_spans,
            max_tokens,
            &sampling,
            &mut |_| true,
        )?;
        let text = tokenizer.decode(&gen.token_ids, false)?;

        println!("=== BARE Inference ===");
        println!(
            "Cold Load  : {:.1} ms (mode={})",
            load_ms,
            engine.load_mode()
        );
        println!("Graph Cap  : {:.1} ms", engine.graph_capture_ms);
        println!("Prompt Toks: {}", prompt_ids.len());
        println!("Prefill    : {:.1} ms", gen.prefill_ms);
        println!(
            "Decode     : {} tokens in {:.1} ms ({:.2} tok/s)",
            gen.token_ids.len(),
            gen.decode_ms,
            gen.decode_tok_s
        );
        println!("Token IDs  : {:?}", gen.token_ids);
        println!("Output     : {text}");
    }
    Ok(())
}

fn run_bench(args: &[String]) -> Result<(), String> {
    let mut mtp = 0;
    let mut model_dir: Option<PathBuf> = None;
    let mut tokens: usize = 64;
    let mut max_seq_len: Option<usize> = None;
    let mut draft_steps: usize = DRAFT_STEPS_AUTO;
    let mut prompt = String::from("The capital of France is");
    let mut chat = false;
    let mut reasoning_effort = None;
    let mut prefill_chunk: Option<usize> = None;
    let mut exact_prefill = false;
    let mut fp8_dense = false;
    let mut use_spec = false;
    let mut drafter_choice = DrafterChoice::Dspark;
    let mut mem_cfg = MemoryGuardConfig::default();

    let mut qwen35_flags = qwen35_cli::TargetOnlyFlags::default();
    let mut i = 0;
    while i < args.len() {
        qwen35_flags.observe(&args[i]);
        match args[i].as_str() {
            "--tokens" => tokens = parse_u64_flag(args, &mut i, "--tokens")? as usize,
            "--mtp" | "-mtp" => mtp = parse_mtp_flag(args, &mut i)?,
            "--max-seq-len" => {
                max_seq_len = Some(parse_u64_flag(args, &mut i, "--max-seq-len")? as usize);
            }
            "--draft-steps" => {
                draft_steps = parse_draft_steps_flag(args, &mut i)?;
            }
            "--prefill-chunk" => prefill_chunk = Some(parse_prefill_chunk_flag(args, &mut i)?),
            "--exact-prefill" => exact_prefill = true,
            "--fp8-dense" => fp8_dense = true,
            "--drafter" => {
                drafter_choice = parse_drafter_flag(args, &mut i)?;
                use_spec = true;
            }
            "--prompt" => prompt = parse_str_flag(args, &mut i, "--prompt")?,
            "--chat" => chat = true,
            "--reasoning-effort" => {
                let value = parse_str_flag(args, &mut i, "--reasoning-effort")?;
                reasoning_effort = Some(parse_reasoning_effort_str(&value)?);
            }
            "--spec" => use_spec = true,
            "--max-mem-gb" => {
                let gb = parse_u64_flag(args, &mut i, "--max-mem-gb")?;
                mem_cfg.max_mem_bytes = Some(gb.saturating_mul(GIB));
            }
            "-h" | "--help" => {
                println!(
                    "USAGE: bare bench <model_dir_or_hf_repo> [--tokens <N>] [--max-seq-len <N>] [--draft-steps <auto|1..=7>] [--prefill-chunk <1..=4096>] [--exact-prefill] [--prompt <text>] [--chat [--reasoning-effort <level>]] [-mtp <1..=3> (qwen3_5); --mtp defaults to 1] [--spec | --drafter <name-or-path>] [--fp8-dense]"
                );
                return Ok(());
            }
            other if !other.starts_with('-') && model_dir.is_none() => {
                model_dir = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument for `bare bench`: {other}")),
        }
        i += 1;
    }

    if !chat && reasoning_effort.is_some() {
        return Err("--reasoning-effort requires --chat in bare bench".into());
    }
    let reasoning_effort = reasoning_effort.unwrap_or(0.9);
    let model_spec = model_dir.ok_or_else(|| String::from("usage: bare bench <model_dir_or_hf_repo> ..."))?;
    let dir = resolve_model_dir(&model_spec.to_string_lossy(), use_spec, mtp != 0)?;
    let kind = ModelKind::detect(&dir)?;
    if mtp != 0 && kind != ModelKind::Qwen35 {
        return Err("--mtp requires qwen3_5".into());
    }
    if kind == ModelKind::Qwen35 {
        qwen35_flags.check()?;
        let accelerator = qwen_accelerator(&drafter_choice, use_spec, mtp)?;
        return qwen35_cli::bench(
            &dir,
            max_seq_len,
            mem_cfg,
            qwen35_cli::Prompt {
                text: &prompt,
                effort: chat.then_some(reasoning_effort),
            },
            tokens,
            &accelerator,
        );
    }
    if kind == ModelKind::Qwen3Moe {
        warn_no_spec(use_spec, draft_steps);
        let opts = qwen_cli::QwenOpts { max_seq_len, prefill_chunk, exact_prefill, fp8_lm_head: fp8_dense, mem_cfg };
        let prompt = if chat {
            bare_model::render_qwen_chat(
                &[serde_json::json!({"role": "user", "content": prompt})],
                reasoning_effort,
            )
        } else {
            prompt
        };
        return qwen_cli::run_bench(&dir, opts, &prompt, tokens);
    }
    let t_load = Instant::now();

    let cfg = InklingModelConfig::from_file(dir.join("config.json"))?;
    let quant = QuantConfig::from_file(dir.join("hf_quant_config.json"))?;
    let main_st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors"))?;
    let text_weights = InklingTextWeights::bind(&main_st, &cfg, &quant, ShardConfig::default())?;
    let tokenizer = BareTokenizer::from_dir(&dir)?;

    let guard = MemoryGuard::new(mem_cfg);
    let eff_max_seq_len = resolve_max_seq_len(
        max_seq_len,
        &guard,
        text_weights.total_bytes as u64,
        use_spec,
    )?;
    let dev = CudaDevice::get(0).map_err(|e| e.to_string())?;
    let ctx = CudaContext::primary(&dev).map_err(|e| e.to_string())?;
    let comm = Arc::new(NoopCommunicator);

    let mut engine = InklingEngine::new(
        ctx,
        &main_st,
        &text_weights,
        cfg.clone(),
        &guard,
        comm,
        eff_max_seq_len,
    )?;
    if fp8_dense {
        engine.enable_fp8_dense(&guard)?;
    }
    if let Some(n) = prefill_chunk {
        engine.set_prefill_chunk(n);
    }
    engine.set_exact_prefill(exact_prefill);

    let mut dspark_opt = if use_spec {
        Some(load_drafter(
            &drafter_choice,
            &dir,
            &cfg,
            &engine,
            &guard,
            eff_max_seq_len,
        )?)
    } else {
        None
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let prompt = if chat {
        format_chat_prompt(None, &prompt, reasoning_effort)
    } else {
        prompt
    };
    let prompt_ids = tokenizer.encode(&prompt, false)?;
    if let Some(dspark) = dspark_opt.as_mut() {
        let gen = generate_speculative_sampled_stream(
            &mut engine,
            dspark,
            &prompt_ids,
            &[],
            tokens,
            draft_steps,
            &SamplingParams::default(),
            &mut |_| true,
        )?;
        println!(
            "=== BARE Benchmark ({} Speculative, K={}) ===",
            dspark.name(),
            format_draft_steps(gen.draft_steps)
        );
        println!("Cold Load      : {:.1} ms (mode={})", load_ms, engine.load_mode());
        println!("Prompt Toks    : {}", prompt_ids.len());
        println!("Generated Toks : {}", gen.token_ids.len());
        println!("Prefill        : {:.1} ms", gen.prefill_ms);
        println!(
            "Prefill Chunk  : {} rows (engine arena {:.0} MiB)",
            engine.prefill_chunk().min(engine.prefill_capacity()),
            engine.arena_bytes() as f64 / (1024.0 * 1024.0)
        );
        println!(
            "Decode         : {} tokens in {:.1} ms ({:.2} tok/s | steps={} | tokens/step={:.2})",
            gen.token_ids.len(),
            gen.decode_ms,
            gen.decode_tok_s,
            gen.steps,
            gen.mean_accept_len
        );
        println!(
            "TPOT / Spec    : mean={:.2} ms | median={:.2} ms | accept_rate={:.1}% | unique_experts/layer={:.1}",
            gen.mean_tpot_ms,
            gen.median_tpot_ms,
            gen.accept_rate_pct,
            gen.mean_unique_experts_per_layer
        );
        println!(
            "Draft Length   : mean_K={:.2} | k_switches={}",
            gen.mean_draft_steps, gen.k_switches
        );
        if let Some(lookup_steps) = gen.lookup_steps {
            println!("Suffix Lookup  : lookup_steps={lookup_steps}/{}", gen.steps);
        }
        println!("Output Hash    : {:016x}", fnv1a_tokens(&gen.token_ids));
        println!(
            "Breakdown      : draft={:.1} ms | verify={:.1} ms | commit={:.1} ms",
            gen.draft_ms, gen.verify_ms, gen.commit_ms
        );
    } else {
        // Warmup (triggers CUDA Graph capture)
        let _ = engine.generate_greedy(&prompt_ids, 4)?;
        let graph_ms = engine.graph_capture_ms;

        // Timed benchmark
        engine.reset_caches()?;
        let gen = engine.generate_greedy(&prompt_ids, tokens)?;
        let eff_gb_s = gen.decode_tok_s * 5.35;

        println!("=== BARE Benchmark ===");
        println!("Cold Load    : {:.1} ms (mode={})", load_ms, engine.load_mode());
        println!("Graph Capture: {:.1} ms", graph_ms);
        println!("Prompt Toks  : {}", prompt_ids.len());
        println!("Prefill      : {:.1} ms", gen.prefill_ms);
        println!(
            "Decode       : {} tokens in {:.1} ms ({:.2} tok/s | ~{:.1} GB/s effective)",
            gen.token_ids.len(),
            gen.decode_ms,
            gen.decode_tok_s,
            eff_gb_s
        );
    }
    Ok(())
}

fn response_schema(format: &ResponseFormat) -> Result<Option<Schema>, String> {
    match format {
        ResponseFormat::Text => Ok(None),
        ResponseFormat::JsonObject => Ok(Some(Schema::object())),
        ResponseFormat::JsonSchema(value) => Schema::compile(value).map(Some),
    }
}

/// Shared, non-speculative target decoding from the already-prefilled logits.
#[allow(clippy::too_many_arguments)] // engine, step closure, sampler and the request's accounting
fn decode_structured<E: BareModelEngine>(
    engine: &mut E,
    initial_logits: Option<Vec<f32>>,
    mut advance: impl FnMut(&mut E, u32) -> Result<&[f32], String>,
    sampler: &mut StructuredSampler<'_>,
    params: &GenerateParams,
    prompt_tokens: usize,
    t_request: Instant,
    on_event: &mut dyn FnMut(StreamEvent) -> bool,
) -> Result<GenerateStats, String> {
    let sampling = SamplingParams {
        temperature: params.temperature,
        top_p: params.top_p,
        seed: params.seed,
        stop: Vec::new(),
    };
    let started = Instant::now();
    let mut stats = GenerateStats {
        prompt_tokens,
        finish_reason: "length".into(),
        ..Default::default()
    };
    let vocab = engine.vocab_size();
    let mut logits = initial_logits.as_deref().unwrap_or_else(|| engine.logits());
    for step in 0..params.max_tokens {
        let token = sampler.next(logits, vocab, &sampling)?;
        stats.completion_tokens += 1;
        let event = match sampler.accept(token)? {
            StructuredEvent::Boundary => None,
            StructuredEvent::Reasoning(text) if !text.is_empty() => {
                Some(StreamEvent::Reasoning(text))
            }
            StructuredEvent::Content(text) if !text.is_empty() => Some(StreamEvent::Content(text)),
            StructuredEvent::End => {
                stats.finish_reason = "stop".into();
                break;
            }
            _ => None,
        };
        if let Some(event) = event {
            stats
                .ttft_ms
                .get_or_insert_with(|| t_request.elapsed().as_secs_f64() * 1000.0);
            if !on_event(event) {
                break;
            }
        }
        if sampler.closed() {
            stats.finish_reason = "stop".into();
            break;
        }
        if step + 1 == params.max_tokens || engine.pos() >= engine.max_seq_len() {
            if sampler.complete() {
                stats.finish_reason = "stop".into();
            }
            break;
        }
        logits = advance(engine, token)?;
    }
    stats.decode_tok_s =
        Some(stats.completion_tokens.saturating_sub(1) as f64 / started.elapsed().as_secs_f64());
    Ok(stats)
}

struct BareBackend {
    prefix: PrefixCache,
    vision: Option<VisionEngine>,
    dspark: Option<SpecDrafter>,
    engine: InklingEngine,
    tokenizer: BareTokenizer,
    model_id: String,
    model_dir: PathBuf,
    guard: MemoryGuard,
    draft_steps: usize,
    structured_vocab: std::sync::OnceLock<Result<TokenVocabulary, String>>,
}

struct MultiLaneBareBackend {
    inner: BareBackend,
    batch: InklingBatchEngine,
    max_lanes: usize,
}

struct ActiveHttpLane {
    slot: usize,
    job_idx: usize,
    choice_idx: usize,
    prompt_tokens: usize,
    max_tokens: usize,
    stops: Vec<String>,
    parser: InklingStreamParser,
    content_tail: String,
    t_req: Instant,
    t_dec: Instant,
    ttft_ms: Option<f64>,
    emitted: usize,
    stopped_by_seq: bool,
}

impl MultiLaneBareBackend {
    fn emit_lane_token(
        tokenizer: &BareTokenizer,
        lane: &mut ActiveHttpLane,
        job: &BatchRequest,
        tok: u32,
    ) -> bool {
        if lane.ttft_ms.is_none() {
            lane.ttft_ms = Some(lane.t_req.elapsed().as_secs_f64() * 1000.0);
        }
        lane.emitted += 1;
        for ev in lane.parser.push_token(tok, tokenizer) {
            let mapped = match ev {
                ParsedDelta::Reasoning(r) => StreamEvent::Reasoning(r),
                ParsedDelta::Content(c) => {
                    if !lane.stops.is_empty() {
                        lane.content_tail.push_str(&c);
                        if let Some(cut) = find_stop_suffix(&lane.content_tail, &lane.stops) {
                            let keep_len = lane.content_tail.len() - cut;
                            let emit_part = if c.len() > keep_len {
                                c[..c.len() - keep_len].to_string()
                            } else {
                                String::new()
                            };
                            lane.stopped_by_seq = true;
                            if !emit_part.is_empty() && !job.event(lane.choice_idx, StreamEvent::Content(emit_part)) {
                                return false;
                            }
                            return false;
                        }
                        if lane.content_tail.len() > 256 {
                            let trim = lane.content_tail.len() - 256;
                            if lane.content_tail.is_char_boundary(trim) {
                                lane.content_tail.drain(..trim);
                            }
                        }
                    }
                    StreamEvent::Content(c)
                }
                ParsedDelta::ToolCall { index, id, name, arguments } => {
                    StreamEvent::ToolCall { index, id, name, arguments }
                }
            };
            if !job.event(lane.choice_idx, mapped) {
                return false;
            }
        }
        !lane.stopped_by_seq
    }

    fn finish_lane(lane: ActiveHttpLane, job: &BatchRequest) {
        let dec_s = lane.t_dec.elapsed().as_secs_f64();
        let decode_tok_s = (dec_s > 0.0 && lane.emitted > 1)
            .then_some((lane.emitted - 1) as f64 / dec_s);
        let finish_reason = if lane.emitted >= lane.max_tokens && !lane.stopped_by_seq {
            "length"
        } else {
            "stop"
        };
        let _ = job.finish(
            lane.choice_idx,
            Ok(GenerateStats {
                prompt_tokens: lane.prompt_tokens,
                cached_tokens: 0,
                completion_tokens: lane.emitted,
                finish_reason: finish_reason.into(),
                ttft_ms: lane.ttft_ms,
                decode_tok_s,
                prefix_cache_hit: Some(false),
                ..Default::default()
            }),
        );
    }
}

impl BatchInferenceBackend for MultiLaneBareBackend {
    fn model_id(&self) -> &str {
        InferenceBackend::model_id(&self.inner)
    }

    fn max_batch_size(&self) -> usize {
        self.max_lanes
    }

    fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
        <BareBackend as InferenceBackend>::validate_response_format(format)
    }

    fn run_batch(&mut self, jobs: Vec<BatchRequest>) {
        let mut batchable = Vec::new();
        let mut solo = Vec::new();
        for (job_idx, job) in jobs.iter().enumerate() {
            if job.count_only {
                job.finish_count(self.inner.count_tokens(&job.params));
                continue;
            }
            for choice_idx in 0..job.choices {
                if job.is_cancelled() {
                    break;
                }
                let params = job.choice_params(choice_idx);
                if !params.response_format.is_structured() && params.image_urls.is_empty() {
                    batchable.push((job_idx, choice_idx, params));
                } else {
                    solo.push((job_idx, choice_idx, params));
                }
            }
        }

        if batchable.len() == 1 {
            solo.insert(0, batchable.pop().unwrap());
        }

        for chunk in batchable.chunks(self.max_lanes) {
            let mut active: Vec<ActiveHttpLane> = Vec::with_capacity(chunk.len());
            for (job_idx, choice_idx, params) in chunk {
                let job = &jobs[*job_idx];
                if job.is_cancelled() {
                    continue;
                }
                let t_req = Instant::now();
                let prompt_ids = match inkling_request_tokens(&self.inner.tokenizer, params) {
                    Ok(ids) if !ids.is_empty() => ids,
                    Ok(_) => {
                        let _ = job.finish(*choice_idx, Err("prompt produced zero tokens".into()));
                        continue;
                    }
                    Err(e) => {
                        let _ = job.finish(*choice_idx, Err(e));
                        continue;
                    }
                };
                let prompt_tokens = prompt_ids.len();
                if !job.event(*choice_idx, StreamEvent::Start { prompt_tokens, cached_tokens: 0 }) {
                    continue;
                }
                let sampling = SamplingParams {
                    temperature: params.temperature,
                    top_p: params.top_p,
                    seed: params.seed,
                    stop: params.stop.clone(),
                };
                let slot = match self.batch.admit_sampled(
                    &mut self.inner.engine,
                    &prompt_ids,
                    params.max_tokens.max(1),
                    sampling,
                ) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = job.finish(*choice_idx, Err(e));
                        continue;
                    }
                };
                let first_tok = self.batch.lane(slot).unwrap().generated[0];
                let seq_done = self.batch.lane(slot).unwrap().done;
                let mut lane = ActiveHttpLane {
                    slot,
                    job_idx: *job_idx,
                    choice_idx: *choice_idx,
                    prompt_tokens,
                    max_tokens: params.max_tokens.max(1),
                    stops: params.stop.clone(),
                    parser: InklingStreamParser::for_prompt(params.is_chat, &prompt_ids),
                    content_tail: String::new(),
                    t_req,
                    t_dec: Instant::now(),
                    ttft_ms: None,
                    emitted: 0,
                    stopped_by_seq: false,
                };
                let keep_going = Self::emit_lane_token(&self.inner.tokenizer, &mut lane, job, first_tok);
                if !keep_going || seq_done {
                    let _ = self.batch.release(slot);
                    if keep_going || lane.stopped_by_seq {
                        Self::finish_lane(lane, job);
                    }
                } else {
                    lane.t_dec = Instant::now();
                    active.push(lane);
                }
            }

            while !active.is_empty() {
                let mut kept = Vec::with_capacity(active.len());
                for lane in active {
                    if jobs[lane.job_idx].is_cancelled() {
                        let _ = self.batch.release(lane.slot);
                    } else {
                        kept.push(lane);
                    }
                }
                active = kept;
                if active.is_empty() {
                    break;
                }

                if let Err(e) = self.batch.step(&mut self.inner.engine) {
                    for lane in active.drain(..) {
                        let _ = self.batch.release(lane.slot);
                        let _ = jobs[lane.job_idx].finish(lane.choice_idx, Err(e.clone()));
                    }
                    break;
                }

                let mut next_active = Vec::with_capacity(active.len());
                for mut lane in active {
                    let job = &jobs[lane.job_idx];
                    let seq = self.batch.lane(lane.slot).unwrap();
                    let tok = *seq.generated.last().unwrap();
                    let seq_done = seq.done;
                    let keep_going = Self::emit_lane_token(&self.inner.tokenizer, &mut lane, job, tok);
                    if !keep_going || seq_done {
                        let _ = self.batch.release(lane.slot);
                        if keep_going || lane.stopped_by_seq {
                            Self::finish_lane(lane, job);
                        }
                    } else {
                        next_active.push(lane);
                    }
                }
                active = next_active;
            }
        }

        for (job_idx, choice_idx, params) in solo {
            let job = &jobs[job_idx];
            if job.is_cancelled() {
                continue;
            }
            let result = self.inner.generate_stream(&params, &mut |ev| job.event(choice_idx, ev));
            let _ = job.finish(choice_idx, result);
        }
    }
}

fn inkling_request_tokens(tokenizer: &BareTokenizer, params: &GenerateParams) -> Result<Vec<u32>, String> {
    let formatted = if params.is_chat && !params.messages.is_empty() {
        render_chat_prompt(
            &params.messages, params.tools.as_deref(), params.tool_choice.as_ref(), params.reasoning_effort,
        )?
    } else if params.is_chat {
        format_chat_prompt(None, &params.prompt, params.reasoning_effort)
    } else {
        params.prompt.clone()
    };
    let mut ids = tokenizer.encode(&formatted, false)?;
    if params.response_format.is_structured() && params.reasoning_effort == 0.0
        && ids.last() != Some(&TOK_CONTENT_TEXT)
    {
        ids.push(TOK_CONTENT_TEXT);
    }
    Ok(ids)
}

fn inkling_message_boundary(
    tokenizer: &BareTokenizer, params: &GenerateParams, prompt: &[u32],
) -> Result<Option<usize>, String> {
    let Some(history) = history_before_last_input(&params.messages) else { return Ok(None) };
    let rendered = render_chat_history(
        history, params.tools.as_deref(), params.tool_choice.as_ref(), params.reasoning_effort,
    )?;
    Ok(strict_token_prefix(prompt, &tokenizer.encode(&rendered, false)?))
}

fn prefill_inkling_prefix(
    engine: &mut InklingEngine, drafter: &mut Option<SpecDrafter>, tokens: &[u32],
    visual_spans: &[(usize, u64, usize)],
) -> Result<(), String> {
    engine.prefill_chunked(tokens, visual_spans, |engine, pos, taps, count| {
        if let Some(drafter) = drafter.as_mut() {
            drafter.commit_context(engine, taps, pos, count)?;
        }
        Ok(())
    })?;
    Ok(())
}

fn expand_request_images<T>(
    ids: Vec<u32>,
    sources: &[String],
    mut encode: impl FnMut(&[u8]) -> Result<(T, usize), String>,
) -> Result<(Vec<u32>, ImageSpans<T>), String> {
    if sources.is_empty() {
        return Ok((ids, Vec::new()));
    }
    let placeholder = image_placeholder_token_id();
    let marker = bare_model::image_content_token_id();
    let mut expanded = Vec::with_capacity(ids.len());
    let mut images = Vec::new();
    let mut sources = sources.iter();
    for token in ids {
        if token == placeholder && expanded.last() == Some(&marker) {
            let src = sources.next().ok_or("image placeholder without an image")?;
            if src.starts_with("http://") || src.starts_with("https://") {
                return Err("remote image downloads are unavailable; supply a base64 image".into());
            }
            let (data, count) = encode(&load_image_source(src)?)?;
            images.push((expanded.len(), data, count));
            expanded.resize(expanded.len() + count, placeholder);
        } else {
            expanded.push(token);
        }
    }
    if sources.next().is_some() {
        return Err("request image was missing its prompt placeholder".into());
    }
    Ok((expanded, images))
}

impl InferenceBackend for BareBackend {
    fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
        response_schema(format).map(|_| ())
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
        let ids = inkling_request_tokens(&self.tokenizer, params)?;
        let (expanded, _) = expand_request_images(ids, &params.image_urls, |bytes| {
            let (_, rows, cols) = bare_model::preprocess_image_bytes(bytes)?;
            Ok(((), rows * cols))
        })?;
        Ok(expanded.len())
    }

    fn generate_stream(
        &mut self,
        params: &GenerateParams,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        let t_request = Instant::now();
        let ids = inkling_request_tokens(&self.tokenizer, params)?;
        if !params.image_urls.is_empty() && self.vision.is_none() {
            let config = self.engine.config().vision_config.clone()
                .ok_or("model config.json has no vision_config")?;
            self.vision = Some(VisionEngine::load(&self.model_dir, config, &self.guard)?);
        }
        let (prompt_ids, images) = expand_request_images(ids, &params.image_urls, |bytes| {
            self.vision.as_ref().ok_or("vision encoder unavailable")?.encode_image(self.engine.stream(), bytes)
        })?;
        let vis_spans: Vec<_> = images.iter().map(|(pos, data, count)| (*pos, data.as_device_ptr(), *count)).collect();
        let prompt_tokens = prompt_ids.len();

        let visual = !vis_spans.is_empty();
        let mut pick = if params.choice_index > 0 {
            let reuse = self.prefix.restore_prompt(&mut self.engine, self.dspark.as_ref(), &prompt_ids, visual)?
                .unwrap_or(0);
            if reuse == 0 {
                self.engine.reset_caches()?;
            }
            bare_model::PrefixPick {
                reuse, restored_slot: None, evicted_slot: None, ssd_restored: false, ssd_spilled: false,
            }
        } else {
            self.prefix.prepare(&mut self.engine, self.dspark.as_mut(), &prompt_ids, visual)?
        };
        let reuse = pick.reuse;
        if reuse > 0 {
            match pick.restored_slot {
                Some(i) => eprintln!("[prefix-cache] restored slot {i}: reused {reuse} / {prompt_tokens} tokens"),
                None => eprintln!("[prefix-cache] reused {reuse} / {prompt_tokens} tokens"),
            }
        } else if let Some(i) = pick.evicted_slot {
            eprintln!("[prefix-cache] miss: stored previous conversation in slot {i}");
        }
        let sampling = SamplingParams {
            temperature: params.temperature,
            top_p: params.top_p,
            seed: params.seed,
            stop: params.stop.clone(),
        };

        if !on_event(StreamEvent::Start { prompt_tokens, cached_tokens: reuse }) {
            return Ok(GenerateStats { prompt_tokens, cached_tokens: reuse, ssd_spilled: pick.ssd_spilled, ssd_restored: pick.ssd_restored, ..Default::default() });
        }

        let mut prefilled = reuse;
        if !visual && params.choice_index == 0 && self.prefix.ssd_tier().is_some() {
            if let Some(boundary) = inkling_message_boundary(&self.tokenizer, params, &prompt_ids)? {
                if boundary >= prefilled && self.prefix.needs_checkpoint(&prompt_ids[..boundary]) {
                    if prefilled < boundary {
                        prefill_inkling_prefix(&mut self.engine, &mut self.dspark, &prompt_ids[prefilled..boundary], &[])?;
                        prefilled = boundary;
                    }
                    pick.ssd_spilled |= self.prefix.checkpoint_prefix(&self.engine, self.dspark.as_ref());
                }
            }
        }
        let checkpoint = prompt_tokens.saturating_sub(1);
        let save_prompt = params.choice_count > 1
            || (!visual && params.retain_prompt && self.prefix.retains_prefixes());
        if params.choice_index == 0 && save_prompt && checkpoint > 0 {
            if checkpoint > prefilled {
                prefill_inkling_prefix(
                    &mut self.engine, &mut self.dspark, &prompt_ids[prefilled..checkpoint], &vis_spans,
                )?;
                prefilled = checkpoint;
            }
            let visual_tokens = visual.then_some(&prompt_ids[..checkpoint]);
            if let Err(e) = self.prefix.save_prompt(&self.engine, self.dspark.as_ref(), visual_tokens) {
                if params.choice_count > 1 { return Err(e); }
                eprintln!("[prefix-cache] could not save prompt for retry: {e}");
            }
        }
        let active_prompt = &prompt_ids[prefilled..];
        let active_visual = if prefilled > 0 { &[][..] } else { &vis_spans[..] };

        if let Some(schema) = response_schema(&params.response_format)? {
            let vocabulary = self
                .structured_vocab
                .get_or_init(|| TokenVocabulary::from_dir(&self.model_dir))
                .as_ref()
                .map_err(Clone::clone)?;
            let boundary = (prompt_ids.last() != Some(&TOK_CONTENT_TEXT)).then_some(TOK_CONTENT_TEXT);
            let stop_ids = [
                self.engine.config().eos_token_id,
                TOK_END_SAMPLING,
                TOK_END_MESSAGE,
            ];
            let mut sampler = StructuredSampler::new(
                &schema,
                vocabulary,
                boundary,
                &[TOK_CONTENT_THINKING, TOK_MSG_MODEL, TOK_END_MESSAGE],
                &stop_ids,
                params.seed,
            );
            let result = if let Some(drafter) = self.dspark.as_mut() {
                let mut ttft_ms = None;
                generate_speculative_structured_stream(
                    &mut self.engine, drafter, active_prompt, &prompt_ids, active_visual,
                    params.max_tokens, self.draft_steps, &sampling, &mut sampler,
                    &mut |event| {
                        let event = match event {
                            StructuredEvent::Reasoning(text) if !text.is_empty() => StreamEvent::Reasoning(text),
                            StructuredEvent::Content(text) if !text.is_empty() => StreamEvent::Content(text),
                            _ => return true,
                        };
                        ttft_ms.get_or_insert_with(|| t_request.elapsed().as_secs_f64() * 1000.0);
                        on_event(event)
                    },
                ).map(|generated| GenerateStats {
                    prompt_tokens,
                    cached_tokens: reuse,
                    ssd_spilled: pick.ssd_spilled,
                    ssd_restored: pick.ssd_restored,
                    completion_tokens: generated.completion_tokens,
                    finish_reason: if generated.stopped { "stop" } else { "length" }.into(),
                    stop_sequence: None,
                    ttft_ms,
                    decode_tok_s: Some(generated.decode_tok_s),
                    accept_rate_pct: (generated.examined > 0).then(|| 100.0 * generated.accepted as f64 / generated.examined as f64),
                    mean_k: (generated.steps > 0).then(|| generated.drafted as f64 / generated.steps as f64),
                    prefix_cache_hit: Some(reuse > 0),
                })
            } else {
                (|| {
                    self.engine.prefill_chunked(active_prompt, active_visual, |_, _, _, _| Ok(()))?;
                    let logits = self.engine.prefill_logits().to_vec();
                    decode_structured(
                        &mut self.engine,
                        Some(logits),
                        |engine, token| {
                            // Use the same target arithmetic as speculative verification.
                            engine.verify_block_argmax(&[token])?;
                            engine.commit_verified(1)?;
                            engine.record_committed_tokens(&[token], visual);
                            Ok(engine.logits_row_slice(0))
                        },
                        &mut sampler,
                        params,
                        prompt_tokens,
                        t_request,
                        on_event,
                    ).map(|mut stats| {
                            stats.cached_tokens = reuse;
                            stats.ssd_spilled = pick.ssd_spilled;
                            stats.ssd_restored = pick.ssd_restored;
                            stats.prefix_cache_hit = Some(reuse > 0);
                            stats
                        })
                })()
            };
            if result.is_err() {
                self.engine.reset_caches()?;
            }
            return result;
        }

        let mut parser = InklingStreamParser::for_prompt(params.is_chat, &prompt_ids);
        let tokenizer = &self.tokenizer;
        let stops = &params.stop;
        let mut content_tail = String::new();
        let mut stopped_by_seq = false;
        let mut ttft_ms: Option<f64> = None;

        let mut handle_toks = |new_toks: &[u32]| -> bool {
            if ttft_ms.is_none() && !new_toks.is_empty() {
                ttft_ms = Some(t_request.elapsed().as_secs_f64() * 1000.0);
            }
            for &tok in new_toks {
                for ev in parser.push_token(tok, tokenizer) {
                    let mapped = match ev {
                        ParsedDelta::Reasoning(r) => StreamEvent::Reasoning(r),
                        ParsedDelta::Content(c) => {
                            if !stops.is_empty() {
                                content_tail.push_str(&c);
                                if let Some(cut) = find_stop_suffix(&content_tail, stops) {
                                    let keep_len = content_tail.len() - cut;
                                    let emit_part = if c.len() > keep_len {
                                        c[..c.len() - keep_len].to_string()
                                    } else {
                                        String::new()
                                    };
                                    stopped_by_seq = true;
                                    if !emit_part.is_empty() && !on_event(StreamEvent::Content(emit_part)) {
                                        return false;
                                    }
                                    return false;
                                }
                                if content_tail.len() > 256 {
                                    let trim = content_tail.len() - 256;
                                    if content_tail.is_char_boundary(trim) {
                                        content_tail.drain(..trim);
                                    }
                                }
                            }
                            StreamEvent::Content(c)
                        }
                        ParsedDelta::ToolCall {
                            index,
                            id,
                            name,
                            arguments,
                        } => StreamEvent::ToolCall {
                            index,
                            id,
                            name,
                            arguments,
                        },
                    };
                    if !on_event(mapped) {
                        return false;
                    }
                }
                if stopped_by_seq {
                    return false;
                }
            }
            true
        };

        let (completion_tokens, decode_tok_s, accept_rate_pct, mean_k) = if let Some(dspark) = self.dspark.as_mut() {
            let gen = if sampling.is_greedy() {
                generate_speculative_with_lookup_history(
                    &mut self.engine, dspark, active_prompt, &prompt_ids, active_visual,
                    params.max_tokens, self.draft_steps, &mut handle_toks,
                )?
            } else {
                generate_speculative_sampled_stream(
                    &mut self.engine,
                    dspark,
                    active_prompt,
                    active_visual,
                    params.max_tokens,
                    self.draft_steps,
                    &sampling,
                    &mut handle_toks,
                )?
            };
            let spec = gen.steps > 0;
            (
                gen.token_ids.len(),
                gen.decode_tok_s,
                spec.then_some(gen.accept_rate_pct),
                spec.then_some(gen.mean_draft_steps),
            )
        } else {
            let gen = self.engine.generate_sampled_multimodal_stream(
                active_prompt,
                active_visual,
                params.max_tokens,
                &sampling,
                &mut handle_toks,
            )?;
            (gen.token_ids.len(), gen.decode_tok_s, None, None)
        };

        let finish_reason = if parser.saw_tool_call {
            String::from("tool_calls")
        } else if completion_tokens >= params.max_tokens && !stopped_by_seq {
            String::from("length")
        } else {
            String::from("stop")
        };

        Ok(GenerateStats {
            prompt_tokens,
            cached_tokens: reuse,
            ssd_spilled: pick.ssd_spilled,
            ssd_restored: pick.ssd_restored,
            completion_tokens,
            finish_reason,
            stop_sequence: None,
            ttft_ms,
            decode_tok_s: Some(decode_tok_s),
            accept_rate_pct,
            mean_k,
            prefix_cache_hit: Some(reuse > 0),
        })
    }
}

struct QwenServingBackend {
    prefix: bare_model::QwenPrefixCache,
    q: qwen_cli::LoadedQwen,
    model_id: String,
    vocabulary: TokenVocabulary,
    think_start: Option<u32>,
    think_end: Option<u32>,
    stop_ids: Vec<u32>,
}

impl InferenceBackend for QwenServingBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn validate_response_format(format: &ResponseFormat) -> Result<(), String> {
        response_schema(format).map(|_| ())
    }

    fn count_tokens(&mut self, params: &GenerateParams) -> Result<usize, String> {
        qwen_cli::request_tokens(&self.q, params).map(|tokens| tokens.len())
    }

    fn generate_stream(
        &mut self,
        params: &GenerateParams,
        on_event: &mut dyn FnMut(StreamEvent) -> bool,
    ) -> Result<GenerateStats, String> {
        let t_request = Instant::now();
        let prompt = qwen_cli::request_tokens(&self.q, params)?;
        let (pick, prefilled) = qwen_cli::prepare_prefix(&mut self.prefix, &mut self.q, &prompt, params)?;
        let reuse = pick.reuse;
        if !on_event(StreamEvent::Start { prompt_tokens: prompt.len(), cached_tokens: reuse }) {
            return Ok(GenerateStats { prompt_tokens: prompt.len(), cached_tokens: reuse, ssd_spilled: pick.ssd_spilled, ssd_restored: pick.ssd_restored, ..Default::default() });
        }

        let mut in_think = params.is_chat && params.reasoning_effort > 0.0;
        if let Some(schema) = response_schema(&params.response_format)? {
            let boundary = if in_think {
                Some(
                    self.think_end
                        .ok_or("Qwen tokenizer does not define </think>")?,
                )
            } else {
                None
            };
            let controls: Vec<_> = self.think_start.into_iter().collect();
            let mut sampler = StructuredSampler::new(
                &schema,
                &self.vocabulary,
                boundary,
                &controls,
                &self.stop_ids,
                params.seed,
            );
            self.q.engine.prefill(&prompt[prefilled..])?;
            let mut stats = decode_structured(
                &mut self.q.engine,
                None,
                |engine, token| {
                    engine.decode_step(token)?;
                    Ok(engine.logits())
                },
                &mut sampler,
                params,
                prompt.len(),
                t_request,
                on_event,
            )?;
            stats.cached_tokens = reuse;
            stats.ssd_spilled = pick.ssd_spilled;
            stats.ssd_restored = pick.ssd_restored;
            stats.prefix_cache_hit = Some(reuse > 0);
            return Ok(stats);
        }

        let sampling = SamplingParams {
            temperature: params.temperature,
            top_p: params.top_p,
            seed: params.seed,
            stop: params.stop.clone(),
        };
        let mut utf8_tokens = Vec::new();
        let mut read = 0;
        let mut prefix = 0;
        let mut ttft_ms = None;
        let mut content = String::new();
        let mut content_started = false;
        let mut stopped = false;
        let tokenizer = &self.q.tokenizer;
        let generated = bare_model::generate_stream(
            &mut self.q.engine,
            &prompt[prefilled..],
            params.max_tokens,
            &sampling,
            &mut |tokens| {
                ttft_ms.get_or_insert_with(|| t_request.elapsed().as_secs_f64() * 1000.0);
                for &token in tokens {
                    if self.stop_ids.contains(&token) {
                        stopped = true;
                        return false;
                    }
                    if Some(token) == self.think_start {
                        in_think = true;
                        continue;
                    }
                    if Some(token) == self.think_end {
                        in_think = false;
                        continue;
                    }

                    utf8_tokens.push(token);
                    let prev = tokenizer
                        .decode(&utf8_tokens[prefix..read], false)
                        .unwrap_or_default();
                    let now = tokenizer
                        .decode(&utf8_tokens[prefix..], false)
                        .unwrap_or_default();
                    if now.ends_with('\u{FFFD}') {
                        continue;
                    }
                    let Some(delta) = now.get(prev.len()..).filter(|s| !s.is_empty()) else {
                        continue;
                    };
                    prefix = read;
                    read = utf8_tokens.len();
                    if in_think {
                        if !on_event(StreamEvent::Reasoning(delta.into())) {
                            return false;
                        }
                        continue;
                    }

                    let delta = if content_started {
                        delta
                    } else {
                        delta.trim_start_matches('\n')
                    };
                    if delta.is_empty() {
                        continue;
                    }
                    content_started = true;
                    if !params.stop.is_empty() {
                        content.push_str(delta);
                        if let Some(cut) = find_stop_suffix(&content, &params.stop) {
                            let emit = delta.len().saturating_sub(content.len() - cut);
                            if emit > 0 {
                                on_event(StreamEvent::Content(delta[..emit].into()));
                            }
                            stopped = true;
                            return false;
                        }
                    }
                    if !on_event(StreamEvent::Content(delta.into())) {
                        return false;
                    }
                }
                true
            },
        )?;
        let completion_tokens = generated.token_ids.len();
        let finish = if completion_tokens >= params.max_tokens && !stopped {
            "length"
        } else {
            "stop"
        };
        Ok(GenerateStats {
            prompt_tokens: prompt.len(),
            cached_tokens: reuse,
            ssd_spilled: pick.ssd_spilled,
            ssd_restored: pick.ssd_restored,
            completion_tokens,
            finish_reason: finish.into(),
            ttft_ms,
            decode_tok_s: Some(generated.decode_tok_s),
            prefix_cache_hit: Some(reuse > 0),
            ..Default::default()
        })
    }
}

fn run_qwen_serve(
    dir: &Path,
    opts: qwen_cli::QwenOpts,
    bind: &str,
    model_id: String,
    config: ServeConfig,
    prefix_slots: Option<usize>,
    ssd: Option<SsdCacheConfig>,
) -> Result<(), String> {
    let vocabulary = match TokenVocabulary::from_dir(dir) {
        Ok(vocabulary) => vocabulary,
        Err(e) => {
            eprintln!("structured output unavailable for this tokenizer: {e}");
            return qwen_cli::run_serve(dir, opts, bind, model_id, config, prefix_slots, ssd);
        }
    };
    let (q, prefix, total) = qwen_cli::load_for_serve(dir, opts, prefix_slots, ssd)?;
    let single = |text: &str| {
        let ids = q.tokenizer.encode(text, false).ok()?;
        (ids.len() == 1).then(|| ids[0])
    };
    let think_start = single("<think>");
    let think_end = single("</think>");
    let mut stop_ids = vec![q.engine.config().eos_token_id];
    stop_ids.extend(single("<|endoftext|>"));
    println!(
        "bare serve listening on http://{bind} (qwen3_moe, loaded in {:.1} ms, max_seq_len={}, prefix_slots={total}, auth={})",
        q.load_ms, q.engine.max_seq_len, config.api_key.is_some()
    );
    serve_http_with_config(
        bind,
        QwenServingBackend {
            prefix,
            q,
            model_id,
            vocabulary,
            think_start,
            think_end,
            stop_ids,
        },
        config,
    )
}

struct EngineOptions {
    max_seq_len: Option<usize>,
    ssd_dir: Option<PathBuf>,
    ssd_bytes: Option<u64>,
    exact_prefill: bool,
    fp8_dense: bool,
    draft_steps: usize,
    use_spec: bool,
    drafter_choice: DrafterChoice,
    mem_cfg: MemoryGuardConfig,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            max_seq_len: None,
            ssd_dir: None,
            ssd_bytes: None,
            exact_prefill: false,
            fp8_dense: false,
            draft_steps: DRAFT_STEPS_AUTO,
            use_spec: false,
            drafter_choice: DrafterChoice::Dspark,
            mem_cfg: MemoryGuardConfig::default(),
        }
    }
}

impl EngineOptions {
    fn parse_flag(&mut self, args: &[String], i: &mut usize) -> Result<bool, String> {
        match args[*i].as_str() {
            "--max-seq-len" => self.max_seq_len = Some(parse_u64_flag(args, i, "--max-seq-len")? as usize),
            "--draft-steps" => self.draft_steps = parse_draft_steps_flag(args, i)?,
            "--exact-prefill" => self.exact_prefill = true,
            "--fp8-dense" => self.fp8_dense = true,
            "--drafter" => {
                self.drafter_choice = parse_drafter_flag(args, i)?;
                self.use_spec = true;
            }
            "--spec" => self.use_spec = true,
            "--ssd-cache-dir" => self.ssd_dir = Some(PathBuf::from(parse_str_flag(args, i, "--ssd-cache-dir")?)),
            "--ssd-cache-gb" => self.ssd_bytes = Some(parse_ssd_gib(&parse_str_flag(args, i, "--ssd-cache-gb")?)?),
            "--max-mem-gb" => {
                self.mem_cfg.max_mem_bytes = Some(parse_u64_flag(args, i, "--max-mem-gb")?.saturating_mul(GIB));
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn ssd_config(&self) -> Result<Option<SsdCacheConfig>, String> {
        if self.ssd_dir.is_none() && self.ssd_bytes.is_none() {
            return Ok(None);
        }
        let dir = self.ssd_dir.clone().or_else(ssd_dir_from_env).filter(|p| !p.as_os_str().is_empty())
            .ok_or("SSD cache options require a directory from --ssd-cache-dir or BARE_SSD_CACHE_DIR")?;
        Ok(Some(SsdCacheConfig::new(dir, self.ssd_bytes.unwrap_or_else(ssd_budget_from_env))))
    }

    fn qwen_options(&self) -> qwen_cli::QwenOpts {
        qwen_cli::QwenOpts {
            max_seq_len: self.max_seq_len,
            prefill_chunk: None,
            exact_prefill: self.exact_prefill,
            fp8_lm_head: self.fp8_dense,
            mem_cfg: self.mem_cfg.clone(),
        }
    }
}

fn load_inkling_backend(
    dir: PathBuf,
    options: &EngineOptions,
    prefix_slots: Option<usize>,
    batch_lanes: usize,
    ssd: Option<SsdCacheConfig>,
) -> Result<(BareBackend, usize), String> {
    let cfg = InklingModelConfig::from_file(dir.join("config.json"))?;
    let quant = QuantConfig::from_file(dir.join("hf_quant_config.json"))?;
    let main_st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors"))?;
    let text_weights = InklingTextWeights::bind(&main_st, &cfg, &quant, ShardConfig::default())?;
    let tokenizer = BareTokenizer::from_dir(&dir)?;

    let guard = MemoryGuard::new(options.mem_cfg.clone());
    // Prefix-cache conversations retained (live + stored): auto-sized by memory profile.
    // When multi-lane batching is active, reserve memory for the 262K paged KV pool unless
    // `--prefix-slots` was explicitly requested.
    let prefix_slots = match prefix_slots {
        Some(n) => n,
        None if batch_lanes > 1 => 1,
        None => {
            let budget = guard
                .compute_budget(text_weights.total_bytes as u64)
                .map_err(|e| e.to_string())?;
            MemoryGuard::default_prefix_slots(&budget)
        }
    };
    let eff_max_seq_len = resolve_max_seq_len_for_copies(
        options.max_seq_len,
        &guard,
        text_weights.total_bytes as u64,
        options.use_spec,
        prefix_slots.max(1),
    )?;
    let dev = CudaDevice::get(0).map_err(|e| e.to_string())?;
    let ctx = CudaContext::primary(&dev).map_err(|e| e.to_string())?;
    let comm = Arc::new(NoopCommunicator);

    let mut engine = InklingEngine::new(
        ctx,
        &main_st,
        &text_weights,
        cfg.clone(),
        &guard,
        comm,
        eff_max_seq_len,
    )?;
    if options.fp8_dense {
        engine.enable_fp8_dense(&guard)?;
    }

    engine.set_exact_prefill(options.exact_prefill);

    let dspark = if options.use_spec {
        Some(load_drafter(
            &options.drafter_choice,
            &dir,
            &cfg,
            &engine,
            &guard,
            eff_max_seq_len,
        )?)
    } else {
        None
    };

    let prefix = PrefixCache::new_with_ssd_config(prefix_slots, &engine, dspark.as_ref(), &guard, ssd)?;
    let backend = BareBackend {
        vision: None,
        dspark,
        engine,
        tokenizer,
        model_id: String::from("thinkingmachines/Inkling-2-Mini"),
        model_dir: dir,
        guard,
        draft_steps: options.draft_steps,
        prefix,
        structured_vocab: std::sync::OnceLock::new(),
    };
    Ok((backend, prefix_slots))
}

fn run_serve(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = None;
    // Loopback unless the operator opts in to network exposure (--host or BARE_HOST).
    let mut host = env::var("BARE_HOST")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| String::from("127.0.0.1"));
    let mut port: u64 = 8080;
    let mut cors_origin: Option<String> = env::var("BARE_CORS_ORIGIN").ok().filter(|s| !s.is_empty());
    let mut prefix_slots: Option<usize> = None;
    let mut api_key: Option<String> = env::var("BARE_API_KEY").ok().filter(|s| !s.is_empty());
    let mut max_queue: usize = 32;
    let mut batch_lanes: usize = 1;

    let mut engine_options = EngineOptions::default();
    let mut mtp = 0;
    let mut qwen35_flags = qwen35_cli::TargetOnlyFlags::default();
    let mut i = 0;
    while i < args.len() {
        qwen35_flags.observe(&args[i]);
        if engine_options.parse_flag(args, &mut i)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--host" => host = parse_str_flag(args, &mut i, "--host")?,
            "--mtp" | "-mtp" => mtp = parse_mtp_flag(args, &mut i)?,
            "--port" => port = parse_u64_flag(args, &mut i, "--port")?,
            "--prefix-slots" => {
                prefix_slots = if args.get(i + 1).is_some_and(|value| value == "auto") {
                    i += 1;
                    None
                } else {
                    Some(parse_u64_flag(args, &mut i, "--prefix-slots")? as usize)
                };
            }
            "--api-key" => api_key = Some(parse_str_flag(args, &mut i, "--api-key")?),
            "--cors-origin" => cors_origin = Some(parse_str_flag(args, &mut i, "--cors-origin")?),
            "--max-queue" => max_queue = parse_u64_flag(args, &mut i, "--max-queue")? as usize,
            "--batch-lanes" => {
                batch_lanes = parse_u64_flag(args, &mut i, "--batch-lanes")? as usize;
                if !(1..=MAX_LANES).contains(&batch_lanes) {
                    return Err(format!("--batch-lanes must be 1..={MAX_LANES}, got {batch_lanes}"));
                }
            }
            "-h" | "--help" => {
                println!(
                    "USAGE: bare serve <model_dir_or_hf_repo> [--host 127.0.0.1] [--port 8080] [-mtp <1..=3> (qwen3_5); --mtp defaults to 1] [--spec | --drafter <name>] [--draft-steps auto|1..=7] [--batch-lanes 1..=8] [--max-seq-len <auto>] [--prefix-slots <auto|N>] [--exact-prefill] [--ssd-cache-dir <path>] [--ssd-cache-gb <float>] [--api-key <key>] [--cors-origin <origin>] [--max-queue 32]"
                );
                println!("--host defaults to BARE_HOST, else 127.0.0.1; --api-key to BARE_API_KEY; --cors-origin to BARE_CORS_ORIGIN (unset: no CORS headers).");
                println!("SSD capacity defaults to 32.0 GiB. Flags override BARE_SSD_CACHE_DIR and BARE_SSD_CACHE_GB.");
                return Ok(());
            }
            other if !other.starts_with('-') && model_dir.is_none() => {
                model_dir = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument for `bare serve`: {other}")),
        }
        i += 1;
    }

    let port = u16::try_from(port).map_err(|_| format!("--port must be 0..=65535, got {port}"))?;
    let serve_config = ServeConfig { api_key, max_queue, cors_origin, ..Default::default() };
    let bind_addr = bare_server::bind_address(&host, port);
    if let Some(warning) = bare_server::network_auth_warning(&host, port, &serve_config) {
        eprintln!("{warning}");
    }

    let model_spec = model_dir.ok_or_else(|| String::from("usage: bare serve <model_dir_or_hf_repo> ..."))?;
    let dir = resolve_model_dir(&model_spec.to_string_lossy(), engine_options.use_spec, mtp != 0)?;
    let kind = ModelKind::detect(&dir)?;
    if mtp != 0 && kind != ModelKind::Qwen35 {
        return Err("--mtp requires qwen3_5".into());
    }
    if kind == ModelKind::Qwen35 {
        qwen35_flags.check()?;
        let accelerator =
            qwen_accelerator(&engine_options.drafter_choice, engine_options.use_spec, mtp)?;
        if batch_lanes != 1 {
            return Err("qwen3_5 supports one live sequence".into());
        }
        if prefix_slots.is_some_and(|n| n > 0) {
            return Err("qwen3_5 cannot reuse a prefix; use --prefix-slots 0 or auto".into());
        }
        return qwen35_cli::serve(
            &dir,
            engine_options.max_seq_len,
            engine_options.mem_cfg,
            &bind_addr,
            model_spec.to_string_lossy().into_owned(),
            serve_config,
            &accelerator,
        );
    }
    let ssd = engine_options.ssd_config()?;
    if kind == ModelKind::Qwen3Moe {
        warn_no_spec(engine_options.use_spec, engine_options.draft_steps);
        let opts = engine_options.qwen_options();
        let model_id = model_spec.to_string_lossy().trim_end_matches('/').to_string();
        return run_qwen_serve(
            &dir, opts, &bind_addr, model_id, serve_config,
            prefix_slots, ssd,
        );
    }
    let t_load = Instant::now();

    let (backend, prefix_slots) = load_inkling_backend(dir, &engine_options, prefix_slots, batch_lanes, ssd)?;
    let use_spec = engine_options.use_spec;
    let draft_steps = engine_options.draft_steps;
    let eff_max_seq_len = backend.engine.max_seq_len;
    let batch = if batch_lanes > 1 {
        Some(InklingBatchEngine::new(&backend.engine, &backend.guard, batch_lanes, DEFAULT_POOL_TOKENS)?)
    } else {
        None
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    if let Some(ref b) = batch {
        println!(
            "bare serve listening on http://{bind_addr} (loaded in {load_ms:.1} ms, batch_lanes={batch_lanes}, paged_kv_pool={} tok ({:.2} GiB), spec={use_spec}, K={}, max_seq_len={eff_max_seq_len}, prefix_slots={prefix_slots}, auth={})",
            b.pool().capacity_tokens(),
            b.pool().bytes() as f64 / GIB as f64,
            format_draft_steps(draft_steps),
            serve_config.api_key.is_some()
        );
    } else {
        println!(
            "bare serve listening on http://{bind_addr} (loaded in {load_ms:.1} ms, spec={use_spec}, K={}, max_seq_len={eff_max_seq_len}, prefix_slots={prefix_slots}, auth={})",
            format_draft_steps(draft_steps),
            serve_config.api_key.is_some()
        );
    }

    if let Some(batch) = batch {
        serve_http_with_config(
            &bind_addr,
            MultiLaneBareBackend { inner: backend, batch, max_lanes: batch_lanes },
            serve_config,
        )
    } else {
        serve_http_with_config(&bind_addr, backend, serve_config)
    }
}

fn parse_ssd_gib(value: &str) -> Result<u64, String> {
    let bytes = value.parse::<f64>().unwrap_or(f64::NAN) * GIB as f64;
    if !(1.0..u64::MAX as f64).contains(&bytes) {
        return Err(format!("--ssd-cache-gb requires a positive finite GiB value, got {value}"));
    }
    Ok(bytes as u64)
}

fn ssd_dir_from_env() -> Option<PathBuf> {
    env::var_os("BARE_SSD_CACHE_DIR").filter(|p| !p.is_empty()).map(PathBuf::from)
}

fn ssd_budget_from_env() -> u64 {
    env::var("BARE_SSD_CACHE_GB").ok()
        .and_then(|value| parse_ssd_gib(value.trim()).ok())
        .unwrap_or(32 * GIB)
}

const SSD_MAGIC: &[u8; 8] = b"BARESSD1";

// ssd_cache's v1 header starts with a fixed 96-byte record followed by u32
// token ids. The payload itself is checked when the engine restores an entry.
fn ssd_header_tokens(reader: &mut impl std::io::Read, file_bytes: u64) -> Result<u64, String> {
    use bare_model::prefix_cache::ssd_cache::checksum;

    let mut header = [0u8; 96];
    reader.read_exact(&mut header).map_err(|e| e.to_string())?;
    let u32_at = |i| u32::from_le_bytes(header[i..i + 4].try_into().unwrap());
    let u64_at = |i| u64::from_le_bytes(header[i..i + 8].try_into().unwrap());
    if &header[..8] != SSD_MAGIC || u32_at(8) != 1 || checksum(&header[..80]) != u64_at(80) {
        return Err("invalid v1 header".into());
    }
    let tokens = u64_at(48);
    let header_len = u64::from(u32_at(12));
    let aligned = |n: u64| n.checked_add(4095).map(|n| n & !4095);
    let total = aligned(header_len).and_then(|h| aligned(u64_at(56)).and_then(|p| h.checked_add(p)));
    if tokens == 0 || tokens != u64_at(40)
        || tokens.checked_mul(4).and_then(|n| n.checked_add(96)) != Some(header_len)
        || total != Some(file_bytes) || header_len > 8 * MIB
    {
        return Err("invalid header lengths".into());
    }
    let mut token_bytes = vec![0u8; header_len as usize - 96];
    reader.read_exact(&mut token_bytes).map_err(|e| e.to_string())?;
    if checksum(&token_bytes) != u64_at(72) {
        return Err("invalid token checksum".into());
    }
    Ok(tokens)
}

fn cache_command(args: &[String], out: &mut impl std::io::Write) -> Result<(), String> {
    use std::io::Read;
    let usage = "USAGE: bare cache <status|clear> [--dir <path>]";
    let action = match args.first().map(String::as_str) {
        Some("status") => "status",
        Some("clear") => "clear",
        Some("--help" | "-h") => {
            writeln!(out, "{usage}").map_err(|e| e.to_string())?;
            return Ok(());
        }
        _ => return Err(usage.into()),
    };
    let dir = match &args[1..] {
        [] => ssd_dir_from_env().ok_or("set BARE_SSD_CACHE_DIR or supply --dir")?,
        [flag, dir] if flag == "--dir" && !dir.is_empty() => PathBuf::from(dir),
        _ => return Err(usage.into()),
    };
    let entries = match fs::read_dir(&dir) {
        Ok(entries) => entries.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && action == "status" => Vec::new(),
        Err(e) => return Err(format!("{}: {e}", dir.display())),
    };
    let mut entries = entries;
    entries.sort_by_key(|entry| entry.file_name());
    let (mut count, mut invalid, mut bytes, mut tokens) = (0u64, 0u64, 0u64, 0u64);
    for entry in entries {
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("bssd")
            || !entry.file_type().map_err(|e| e.to_string())?.is_file()
        {
            continue;
        }
        let mut file = fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let meta = file.metadata().map_err(|e| e.to_string())?;
        if action == "clear" {
            let mut magic = [0u8; 8];
            if file.read_exact(&mut magic).is_ok() && &magic == SSD_MAGIC {
                fs::remove_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                count += 1;
                bytes += meta.len();
            }
            continue;
        }
        bytes += meta.len();
        let result = ssd_header_tokens(&mut file, meta.len());
        if let Ok(n) = result {
            tokens += n;
            count += 1;
        } else {
            invalid += 1;
        }
        let age = meta.modified().ok().and_then(|time| time.elapsed().ok())
            .map_or_else(|| "unknown".into(), |age| format!("{}s", age.as_secs()));
        let detail = match result {
            Ok(n) => format!("{n} tokens"),
            Err(e) => format!("invalid ({e})"),
        };
        writeln!(out, "{}  {detail}  {} bytes  age {age}", entry.file_name().to_string_lossy(), meta.len())
            .map_err(|e| e.to_string())?;
    }
    if action == "clear" {
        writeln!(out, "Cleared {count} entries, freed {bytes} bytes").map_err(|e| e.to_string())?;
    } else {
        let cap = fs::read_to_string(dir.join(SSD_LIMIT_FILE)).ok()
            .and_then(|text| text.trim().parse::<u64>().ok()).filter(|&n| n > 0)
            .unwrap_or_else(ssd_budget_from_env);
        writeln!(out, "{count} entries, {invalid} invalid, {tokens} tokens, {bytes} bytes ({:.3} / {:.3} GiB)",
            bytes as f64 / GIB as f64, cap as f64 / GIB as f64).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_help();
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        "-h" | "--help" | "help" => {
            print_help();
            ExitCode::SUCCESS
        }
        "-V" | "--version" => {
            println!("bare {VERSION}");
            ExitCode::SUCCESS
        }
        "diag" => match run_diag(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        "inspect" => match run_inspect(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        "run" => match run_inference(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        "bench" => match run_bench(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        "cache" => match cache_command(&args[1..], &mut std::io::stdout().lock()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        "chat" => match chat_cli::run(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        "serve" => match run_serve(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        other => {
            eprintln!("error: unknown command '{other}'\n");
            print_help();
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    use bare_model::prefix_cache::ssd_cache::checksum;

    #[test]
    fn status_and_clear_validate_and_scope_ssd_files() {
        let dir = env::temp_dir().join(format!("bare-cache-cli-{}-{:?}", std::process::id(), std::thread::current().id()));
        fs::create_dir(&dir).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
        }
        let _cleanup = Cleanup(dir.clone());
        let mut file = vec![0u8; 8192];
        file[..8].copy_from_slice(SSD_MAGIC);
        file[8..12].copy_from_slice(&1u32.to_le_bytes());
        file[12..16].copy_from_slice(&104u32.to_le_bytes());
        file[40..48].copy_from_slice(&2u64.to_le_bytes());
        file[48..56].copy_from_slice(&2u64.to_le_bytes());
        file[56..64].copy_from_slice(&64u64.to_le_bytes());
        file[96..104].copy_from_slice(&0x1020304u64.to_le_bytes());
        let token_sum = checksum(&file[96..104]);
        file[72..80].copy_from_slice(&token_sum.to_le_bytes());
        let header_sum = checksum(&file[..80]);
        file[80..88].copy_from_slice(&header_sum.to_le_bytes());
        fs::write(dir.join("valid.bssd"), &file).unwrap();
        file[96] ^= 1;
        fs::write(dir.join("corrupt.bssd"), &file).unwrap();
        fs::write(dir.join("unrelated.bssd"), b"not a cache").unwrap();
        fs::write(dir.join("live.bssd.tmp"), &file).unwrap();
        fs::write(dir.join(SSD_LIMIT_FILE), (3 * GIB).to_string()).unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(dir.join("valid.bssd"), dir.join("symlink.bssd")).unwrap();

        let run = |action: &str| {
            let mut output = Vec::new();
            cache_command(&[action.into(), "--dir".into(), dir.to_string_lossy().into()], &mut output).unwrap();
            String::from_utf8(output).unwrap()
        };
        let status = run("status");
        assert!(status.contains("valid.bssd  2 tokens  8192 bytes  age"));
        assert!(status.contains("corrupt.bssd  invalid") && !status.contains("symlink"));
        assert!(status.contains("1 entries, 2 invalid, 2 tokens"));
        assert!(status.contains("/ 3.000 GiB"));
        assert_eq!(run("clear"), "Cleared 2 entries, freed 16384 bytes\n");
        assert!(dir.join("live.bssd.tmp").exists() && dir.join("unrelated.bssd").exists());
        #[cfg(unix)]
        assert!(fs::symlink_metadata(dir.join("symlink.bssd")).unwrap().file_type().is_symlink());
        assert!(run("status").contains("0 entries, 1 invalid, 0 tokens"));
        assert_eq!(parse_ssd_gib("1.25").unwrap(), GIB + GIB / 4);
        assert!(parse_ssd_gib("NaN").is_err() && parse_ssd_gib("-1").is_err());
    }
}
