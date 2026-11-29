use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use bare_cuda::{CudaContext, CudaDevice, DeviceBuffer};
use bare_model::{
    format_chat_prompt, generate_speculative_multimodal_stream, image_placeholder_token_id,
    load_image_source, BareTokenizer, DsparkEngine, DsparkWeights, InklingEngine,
    InklingModelConfig, InklingTextWeights, QuantConfig, SafetensorsArchive, ShardConfig,
    VisionEngine,
};
use bare_runtime::comm::NoopCommunicator;
use bare_runtime::diag::run_system_diag;
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig, GIB, MIB};
use bare_server::{serve_http, GenerateParams, GenerateStats, InferenceBackend};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    println!(
        "bare {VERSION} — Blackwell Accelerated Runtime Engine (GB10)\n\n\
USAGE:\n    bare <COMMAND> [OPTIONS]\n\n\
COMMANDS:\n    diag     Run GB10 CUDA Driver, unified memory, and Anti-Zombie budget diagnostics\n    inspect  Zero-copy mmap and validate Inkling-2-Mini + DSpark + tokenizer\n    run      Run greedy inference on Inkling-2-Mini\n    bench    Run inference benchmark (Phase 1B/1C)\n    serve    Start OpenAI-compatible HTTP server (Phase 1C)\n\n\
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

fn parse_str_flag(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    let next = args
        .get(*idx + 1)
        .ok_or_else(|| format!("missing value for {flag}"))?;
    *idx += 1;
    Ok(next.clone())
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
    let mut model_dir: Option<PathBuf> = None;
    let mut mem_cfg = MemoryGuardConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--max-mem-gb" => {
                let gb = parse_u64_flag(args, &mut i, "--max-mem-gb")?;
                mem_cfg.max_mem_bytes = Some(gb.saturating_mul(GIB));
            }
            "-h" | "--help" => {
                println!("USAGE: bare inspect <model_dir> [--max-mem-gb <N>]");
                return Ok(());
            }
            other if !other.starts_with('-') && model_dir.is_none() => {
                model_dir = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument for `bare inspect`: {other}")),
        }
        i += 1;
    }

    let dir = model_dir.ok_or_else(|| String::from("usage: bare inspect <model_dir>"))?;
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

fn build_multimodal_prompt(
    tokenizer: &BareTokenizer,
    text: &str,
    image_sources: &[String],
    reasoning_effort: f32,
    vision: &VisionEngine,
    engine: &InklingEngine,
) -> Result<(Vec<u32>, Vec<DeviceBuffer>, Vec<(usize, u64, usize)>), String> {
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

    let text_turn = tokenizer.encode(
        &format!("<|message_user|><|content_text|>{text}<|end_message|><|message_model|><|content_text|>"),
        false,
    )?;
    ids.extend_from_slice(&text_turn);
    Ok((ids, bufs, spans))
}

fn run_inference(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut prompt = String::from("What is the capital of France? Answer in one word.");
    let mut images: Vec<String> = Vec::new();
    let mut max_tokens: usize = 16;
    let mut max_seq_len: usize = 4096;
    let mut draft_steps: usize = 7;
    let mut raw_prompt = false;
    let mut use_spec = false;
    let mut mem_cfg = MemoryGuardConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" => prompt = parse_str_flag(args, &mut i, "--prompt")?,
            "--image" => images.push(parse_str_flag(args, &mut i, "--image")?),
            "--max-tokens" => {
                max_tokens = parse_u64_flag(args, &mut i, "--max-tokens")? as usize;
            }
            "--max-seq-len" => {
                max_seq_len = parse_u64_flag(args, &mut i, "--max-seq-len")? as usize;
            }
            "--draft-steps" => {
                draft_steps = parse_u64_flag(args, &mut i, "--draft-steps")? as usize;
                if !(1..=7).contains(&draft_steps) {
                    return Err(format!("--draft-steps must be 1..=7, got {draft_steps}"));
                }
            }
            "--max-mem-gb" => {
                let gb = parse_u64_flag(args, &mut i, "--max-mem-gb")?;
                mem_cfg.max_mem_bytes = Some(gb.saturating_mul(GIB));
            }
            "--raw" => raw_prompt = true,
            "--spec" => use_spec = true,
            "-h" | "--help" => {
                println!(
                    "USAGE: bare run <model_dir> [--prompt <text>] [--image <path>] [--max-tokens <N>] [--max-seq-len <N>] [--raw] [--spec]"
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

    let dir = model_dir.ok_or_else(|| String::from("usage: bare run <model_dir> ..."))?;
    let t_load = Instant::now();

    let cfg = InklingModelConfig::from_file(dir.join("config.json"))?;
    let quant = QuantConfig::from_file(dir.join("hf_quant_config.json"))?;
    let main_st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors"))?;
    let text_weights = InklingTextWeights::bind(&main_st, &cfg, &quant, ShardConfig::default())?;
    let tokenizer = BareTokenizer::from_dir(&dir)?;

    let guard = MemoryGuard::new(mem_cfg);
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
        max_seq_len,
    )?;

    let mut dspark_opt = if use_spec {
        let mtp_st = SafetensorsArchive::open(dir.join("mtp.safetensors"))?;
        let dspark_w =
            DsparkWeights::bind(&mtp_st, &cfg.mtp_config, cfg.text_config.vocab_size)?;
        Some(DsparkEngine::load(
            &mtp_st,
            &dspark_w,
            &engine,
            &guard,
            max_seq_len,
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
        build_multimodal_prompt(&tokenizer, &prompt, &images, 0.0, vision, &engine)?
    } else {
        let formatted = if raw_prompt {
            prompt.clone()
        } else {
            format_chat_prompt(None, &prompt, 0.0)
        };
        (tokenizer.encode(&formatted, false)?, Vec::new(), Vec::new())
    };

    if let Some(dspark) = dspark_opt.as_mut() {
        let gen = generate_speculative_multimodal_stream(
            &mut engine,
            dspark,
            &prompt_ids,
            &vis_spans,
            max_tokens,
            draft_steps,
            &mut |_| true,
        )?;
        let text = tokenizer.decode(&gen.token_ids, false)?;
        println!("=== BARE Inference (DSpark Speculative) ===");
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
        let gen = engine.generate_greedy_multimodal(&prompt_ids, &vis_spans, max_tokens)?;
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
    let mut model_dir: Option<PathBuf> = None;
    let mut tokens: usize = 64;
    let mut max_seq_len: usize = 4096;
    let mut draft_steps: usize = 7;
    let mut prompt = String::from("The capital of France is");
    let mut use_spec = false;
    let mut mem_cfg = MemoryGuardConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tokens" => tokens = parse_u64_flag(args, &mut i, "--tokens")? as usize,
            "--max-seq-len" => max_seq_len = parse_u64_flag(args, &mut i, "--max-seq-len")? as usize,
            "--draft-steps" => {
                draft_steps = parse_u64_flag(args, &mut i, "--draft-steps")? as usize;
                if !(1..=7).contains(&draft_steps) {
                    return Err(format!("--draft-steps must be 1..=7, got {draft_steps}"));
                }
            }
            "--prompt" => prompt = parse_str_flag(args, &mut i, "--prompt")?,
            "--spec" => use_spec = true,
            "--max-mem-gb" => {
                let gb = parse_u64_flag(args, &mut i, "--max-mem-gb")?;
                mem_cfg.max_mem_bytes = Some(gb.saturating_mul(GIB));
            }
            "-h" | "--help" => {
                println!(
                    "USAGE: bare bench <model_dir> [--tokens <N>] [--max-seq-len <N>] [--draft-steps <K>] [--prompt <text>] [--spec]"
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

    let dir = model_dir.ok_or_else(|| String::from("usage: bare bench <model_dir> ..."))?;
    let t_load = Instant::now();

    let cfg = InklingModelConfig::from_file(dir.join("config.json"))?;
    let quant = QuantConfig::from_file(dir.join("hf_quant_config.json"))?;
    let main_st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors"))?;
    let text_weights = InklingTextWeights::bind(&main_st, &cfg, &quant, ShardConfig::default())?;
    let tokenizer = BareTokenizer::from_dir(&dir)?;

    let guard = MemoryGuard::new(mem_cfg);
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
        max_seq_len,
    )?;

    let mut dspark_opt = if use_spec {
        let mtp_st = SafetensorsArchive::open(dir.join("mtp.safetensors"))?;
        let dspark_w =
            DsparkWeights::bind(&mtp_st, &cfg.mtp_config, cfg.text_config.vocab_size)?;
        Some(DsparkEngine::load(
            &mtp_st,
            &dspark_w,
            &engine,
            &guard,
            max_seq_len,
        )?)
    } else {
        None
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let prompt_ids = tokenizer.encode(&prompt, false)?;
    if let Some(dspark) = dspark_opt.as_mut() {
        let gen = generate_speculative_multimodal_stream(
            &mut engine,
            dspark,
            &prompt_ids,
            &[],
            tokens,
            draft_steps,
            &mut |_| true,
        )?;
        println!("=== BARE Benchmark (DSpark Speculative, K={}) ===", gen.draft_steps);
        println!("Cold Load      : {:.1} ms (mode={})", load_ms, engine.load_mode());
        println!("Prompt Toks    : {}", prompt_ids.len());
        println!("Generated Toks : {}", gen.token_ids.len());
        println!("Prefill        : {:.1} ms", gen.prefill_ms);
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

struct BareBackend {
    vision: Option<VisionEngine>,
    dspark: Option<DsparkEngine>,
    engine: InklingEngine,
    tokenizer: BareTokenizer,
    model_id: String,
    model_dir: PathBuf,
    guard: MemoryGuard,
}

impl InferenceBackend for BareBackend {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn generate_stream(
        &mut self,
        params: &GenerateParams,
        on_chunk: &mut dyn FnMut(&str) -> bool,
    ) -> Result<GenerateStats, String> {
        self.engine.reset_caches()?;
        let (prompt_ids, _vis_bufs, vis_spans) = if !params.image_urls.is_empty() {
            if self.vision.is_none() {
                let vcfg = self
                    .engine
                    .config()
                    .vision_config
                    .clone()
                    .ok_or_else(|| String::from("model config.json has no vision_config"))?;
                self.vision = Some(VisionEngine::load(&self.model_dir, vcfg, &self.guard)?);
            }
            let vision = self.vision.as_ref().unwrap();
            build_multimodal_prompt(
                &self.tokenizer,
                &params.prompt,
                &params.image_urls,
                params.reasoning_effort,
                vision,
                &self.engine,
            )?
        } else {
            let formatted = if params.is_chat {
                format_chat_prompt(None, &params.prompt, params.reasoning_effort)
            } else {
                params.prompt.clone()
            };
            (self.tokenizer.encode(&formatted, false)?, Vec::new(), Vec::new())
        };
        let prompt_tokens = prompt_ids.len();

        let completion_tokens = if let Some(dspark) = self.dspark.as_mut() {
            let mut acc_ids: Vec<u32> = Vec::new();
            let mut emitted_len = 0usize;
            let tokenizer = &self.tokenizer;
            let gen = generate_speculative_multimodal_stream(
                &mut self.engine,
                dspark,
                &prompt_ids,
                &vis_spans,
                params.max_tokens,
                7,
                &mut |new_toks| {
                    acc_ids.extend_from_slice(new_toks);
                    if let Ok(full) = tokenizer.decode(&acc_ids, true) {
                        if full.len() > emitted_len {
                            let delta = &full[emitted_len..];
                            emitted_len = full.len();
                            return on_chunk(delta);
                        }
                    }
                    true
                },
            )?;
            gen.token_ids.len()
        } else {
            let gen = self.engine.generate_greedy_multimodal(
                &prompt_ids,
                &vis_spans,
                params.max_tokens,
            )?;
            let text = self.tokenizer.decode(&gen.token_ids, true)?;
            let _ = on_chunk(&text);
            gen.token_ids.len()
        };

        Ok(GenerateStats {
            prompt_tokens,
            completion_tokens,
        })
    }
}

fn run_serve(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut host = String::from("0.0.0.0");
    let mut port: u64 = 8080;
    let mut max_seq_len: usize = 2048;
    let mut use_spec = false;
    let mut mem_cfg = MemoryGuardConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--host" => host = parse_str_flag(args, &mut i, "--host")?,
            "--port" => port = parse_u64_flag(args, &mut i, "--port")?,
            "--max-seq-len" => max_seq_len = parse_u64_flag(args, &mut i, "--max-seq-len")? as usize,
            "--max-mem-gb" => {
                let gb = parse_u64_flag(args, &mut i, "--max-mem-gb")?;
                mem_cfg.max_mem_bytes = Some(gb.saturating_mul(GIB));
            }
            "--spec" => use_spec = true,
            "-h" | "--help" => {
                println!(
                    "USAGE: bare serve <model_dir> [--host 0.0.0.0] [--port 8080] [--spec] [--max-seq-len 2048]"
                );
                return Ok(());
            }
            other if !other.starts_with('-') && model_dir.is_none() => {
                model_dir = Some(PathBuf::from(other));
            }
            other => return Err(format!("unexpected argument for `bare serve`: {other}")),
        }
        i += 1;
    }

    let dir = model_dir.ok_or_else(|| String::from("usage: bare serve <model_dir> ..."))?;
    let t_load = Instant::now();

    let cfg = InklingModelConfig::from_file(dir.join("config.json"))?;
    let quant = QuantConfig::from_file(dir.join("hf_quant_config.json"))?;
    let main_st = SafetensorsArchive::open(dir.join("model-00001-of-00001.safetensors"))?;
    let text_weights = InklingTextWeights::bind(&main_st, &cfg, &quant, ShardConfig::default())?;
    let tokenizer = BareTokenizer::from_dir(&dir)?;

    let guard = MemoryGuard::new(mem_cfg);
    let dev = CudaDevice::get(0).map_err(|e| e.to_string())?;
    let ctx = CudaContext::primary(&dev).map_err(|e| e.to_string())?;
    let comm = Arc::new(NoopCommunicator);

    let engine = InklingEngine::new(
        ctx,
        &main_st,
        &text_weights,
        cfg.clone(),
        &guard,
        comm,
        max_seq_len,
    )?;

    let dspark = if use_spec {
        let mtp_st = SafetensorsArchive::open(dir.join("mtp.safetensors"))?;
        let dspark_w =
            DsparkWeights::bind(&mtp_st, &cfg.mtp_config, cfg.text_config.vocab_size)?;
        Some(DsparkEngine::load(
            &mtp_st,
            &dspark_w,
            &engine,
            &guard,
            max_seq_len,
        )?)
    } else {
        None
    };

    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let bind_addr = format!("{host}:{port}");
    println!(
        "bare serve listening on http://{bind_addr} (loaded in {load_ms:.1} ms, spec={use_spec})"
    );

    let mut backend = BareBackend {
        vision: None,
        dspark,
        engine,
        tokenizer,
        model_id: String::from("thinkingmachines/Inkling-2-Mini"),
        model_dir: dir,
        guard,
    };
    serve_http(&bind_addr, &mut backend)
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
