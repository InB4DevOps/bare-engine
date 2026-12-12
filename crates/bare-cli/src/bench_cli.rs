//! Human-readable `bare bench` report, styled after `bare monitor`.

use std::io::{self, BufRead, BufReader, IsTerminal};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bare_runtime::mem_guard::HostMemInfo;
use bare_server::monitor::{MonitorSnapshot, MONITOR_PATH};
use serde_json::{json, Value};

use crate::chat_cli::{next_sse_payload, HttpConnection};
use crate::monitor_cli::duration;

pub(crate) const HTTP_DEFAULT_TOKENS: usize = 256;
pub(crate) const HTTP_CODE_PROMPT: &str = "Write a clean, self-contained Rust implementation of a binary search tree and an LRU cache backed by a Vec arena, including insert, get, and unit tests. Output Rust code only, no prose.";
pub(crate) const HTTP_PROSE_PROMPT: &str = "Write a detailed, technically grounded essay explaining how unified CPU-GPU memory architectures, speculative decoding, and paged KV caches work together in modern LLM inference engines.";

const BLUE: &str = "38;2;100;207;235";
const MUTED: &str = "90";
const GIB: f64 = (1_u64 << 30) as f64;
const PREFILL_2K_BLOCKS: usize = 21;

static BENCH_NONCE_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy)]
pub(crate) struct Presentation {
    pub json: bool,
    pub no_color: bool,
}

pub(crate) struct HttpBench {
    pub url: String,
    pub api_key: Option<String>,
    pub model: Option<String>,
    /// `None` runs the default 3-workload suite (`Prefill 2K`, `Code`, `Prose`).
    pub prompt: Option<String>,
    pub tokens: usize,
    pub warmup: usize,
    pub iters: usize,
    pub reasoning_effort: String,
    pub json: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct IterStat {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: usize,
    pub decode_tok_s: f64,
    pub ttft_ms: f64,
    pub took_ms: f64,
    pub prefill_tok_s: f64,
    pub accept_rate_pct: f64,
    pub mean_k: f64,
}

struct SuiteSummary {
    prefill: WorkloadAvg,
    code: WorkloadAvg,
    prose: WorkloadAvg,
    iters: usize,
}

#[derive(Clone, Debug)]
struct WorkloadAvg {
    label: &'static str,
    is_prefill_only: bool,
    prompt_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    decode_tok_s: f64,
    decode_best: f64,
    prefill_tok_s: f64,
    ttft_ms: f64,
    took_ms: f64,
    accept_rate_pct: f64,
    mean_k: f64,
}

struct MemoryStats {
    used_bytes: u64,
    total_bytes: u64,
    available_bytes: u64,
}

pub(crate) struct BenchView {
    model_id: String,
    mode_summary: String,
    iterations: Vec<IterStat>,
    suite: Option<SuiteSummary>,
    memory: Option<MemoryStats>,
    rss_mib: Option<u64>,
    gpu_power_mw: Option<u32>,
    /// `Some` selects the local prompt caption (`cold load`).
    cold_load_ms: Option<f64>,
    output_hash: Option<String>,
    endpoint_host: Option<String>,
    emit_json: bool,
    json: Value,
}

#[derive(Default)]
struct Observation {
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    server_ttft_ms: Option<f64>,
    server_decode_tok_s: Option<f64>,
    accept_rate_pct: Option<f64>,
    mean_k: Option<f64>,
    first_token_ms: Option<f64>,
    last_token_ms: Option<f64>,
    took_ms: f64,
}

struct Tile {
    title: String,
    value: String,
    detail: String,
    caption: String,
}

pub(crate) fn path_label(dir: &Path) -> String {
    dir.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| dir.display().to_string())
}

pub(crate) fn join_mode(head: &str, tags: &[&str], warmup: usize, iters: usize) -> String {
    let n = iters.max(1);
    let mut parts = Vec::with_capacity(tags.len() + 3);
    parts.push(head.to_owned());
    for tag in tags {
        parts.push((*tag).to_owned());
    }
    parts.push(format!("warmup {warmup}"));
    parts.push(if n == 1 {
        "1 iter".to_owned()
    } else {
        format!("{n} iters")
    });
    parts.join(" · ")
}

pub(crate) fn color_enabled(no_color: bool) -> bool {
    !no_color && io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none()
}

pub(crate) fn terminal_cols() -> usize {
    if io::stdout().is_terminal() {
        crossterm::terminal::size()
            .map(|(width, _)| width as usize)
            .unwrap_or(92)
            .max(20)
    } else {
        92
    }
}

pub(crate) struct LocalReport {
    pub model_id: String,
    pub mode_summary: String,
    pub iterations: Vec<IterStat>,
    pub cold_load_ms: f64,
    pub output_hash: Option<String>,
    pub json: Value,
    pub presentation: Presentation,
}

pub(crate) fn render_local(report: LocalReport) -> String {
    let view = BenchView {
        model_id: clean(&report.model_id),
        mode_summary: report.mode_summary,
        iterations: report.iterations,
        suite: None,
        memory: host_memory(),
        rss_mib: rss_mib(),
        gpu_power_mw: sample_gpu_power_mw(),
        cold_load_ms: Some(report.cold_load_ms),
        output_hash: report.output_hash,
        endpoint_host: None,
        emit_json: report.presentation.json,
        json: report.json,
    };
    format_report(
        &view,
        color_enabled(report.presentation.no_color),
        terminal_cols(),
    )
}

fn next_nonce() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let seq = BENCH_NONCE_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{nanos:x}-{seq}")
}

/// Deterministic ~2,048-token uncached technical Rust context prefixed with a unique nonce
/// so `bare serve` L1 / `.bssd` prefix caches never short-circuit cold prefill measurement.
fn build_prefill_2k_prompt(nonce: &str) -> String {
    let mut out = String::with_capacity(9600);
    out.push_str(&format!("// Benchmark session {nonce}\n"));
    let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ nonce.bytes().fold(0_u64, |acc, b| {
        acc.wrapping_mul(0x100_0000_01b3) ^ u64::from(b)
    });
    for i in 0..PREFILL_2K_BLOCKS {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let digest = state & 0xffff_ffff_ffff;
        out.push_str(&format!(
            "// Module stage_{i:04} (digest 0x{digest:012x})\n\
             pub fn transform_{i:04}(x: u64, k: u32) -> u64 {{ \
             x.rotate_left(k & 63).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add({}) }}\n",
            i * 17 + 3
        ));
    }
    out.push_str("\nReply with the single word OK.");
    out
}

fn uncached_prompt(base: &str) -> String {
    format!("[bench-{}]\n{base}", next_nonce())
}

pub(crate) fn benchmark_http(opts: &HttpBench) -> Result<BenchView, String> {
    let connection = HttpConnection::new(
        &opts.url,
        opts.api_key.clone(),
        Duration::from_secs(300),
        Duration::from_secs(15),
    )?;
    let endpoint = connection.endpoint_url();
    let model = discover_model(&connection, &endpoint, opts.model.clone())?;
    let iters = opts.iters.max(1);
    let warmup_tokens = opts.tokens.min(16);

    if let Some(prompt) = &opts.prompt {
        for _ in 0..opts.warmup {
            let _ = chat_once(
                &connection,
                &model,
                prompt,
                warmup_tokens,
                &opts.reasoning_effort,
            )?;
        }
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            samples.push(chat_once(
                &connection,
                &model,
                prompt,
                opts.tokens,
                &opts.reasoning_effort,
            )?);
        }
        let snapshot = connection
            .get_json(MONITOR_PATH)
            .ok()
            .and_then(|value| serde_json::from_value::<MonitorSnapshot>(value).ok());
        return Ok(view_from_http(
            opts,
            &endpoint,
            &model,
            samples,
            snapshot.as_ref(),
            iters,
        ));
    }

    for _ in 0..opts.warmup {
        let _ = chat_once(
            &connection,
            &model,
            &uncached_prompt(HTTP_CODE_PROMPT),
            warmup_tokens,
            &opts.reasoning_effort,
        )?;
    }
    let mut prefill_runs = Vec::with_capacity(iters);
    let mut code_runs = Vec::with_capacity(iters);
    let mut prose_runs = Vec::with_capacity(iters);
    for _ in 0..iters {
        let prefill_prompt = build_prefill_2k_prompt(&next_nonce());
        prefill_runs.push(chat_once(
            &connection,
            &model,
            &prefill_prompt,
            1,
            &opts.reasoning_effort,
        )?);
        code_runs.push(chat_once(
            &connection,
            &model,
            &uncached_prompt(HTTP_CODE_PROMPT),
            opts.tokens,
            &opts.reasoning_effort,
        )?);
        prose_runs.push(chat_once(
            &connection,
            &model,
            &uncached_prompt(HTTP_PROSE_PROMPT),
            opts.tokens,
            &opts.reasoning_effort,
        )?);
    }
    let snapshot = connection
        .get_json(MONITOR_PATH)
        .ok()
        .and_then(|value| serde_json::from_value::<MonitorSnapshot>(value).ok());
    Ok(view_from_http_suite(
        opts,
        &endpoint,
        &model,
        prefill_runs,
        code_runs,
        prose_runs,
        snapshot.as_ref(),
        iters,
    ))
}

pub(crate) fn format_report(view: &BenchView, color: bool, width: usize) -> String {
    let width = width.max(20);
    let mut out = String::new();
    out.push_str(&split_line(
        width,
        " BARE / BENCHMARK",
        &view.model_id,
        &format!("1;{BLUE}"),
        "",
        color,
    ));
    out.push_str(&split_line(
        width,
        " ● COMPLETED",
        &view.mode_summary,
        BLUE,
        MUTED,
        color,
    ));
    if let Some(suite) = &view.suite {
        let col_w = suite_column_widths(width);
        let inner_min = col_w
            .map(|(l, r)| l.min(r).saturating_sub(2))
            .unwrap_or_else(|| width.saturating_sub(2));
        let tiles = suite_tiles(view, suite, inner_min);
        out.push_str(&render_tiles_with(&tiles, width, col_w, color));
        out.push_str(&render_workloads(suite, color));
    } else {
        let col_w = column_widths(width);
        out.push_str(&render_tiles_with(&summary_tiles(view), width, col_w, color));
        out.push_str(&render_iterations(view, color));
    }
    if view.emit_json {
        out.push_str(&format!("BARE_BENCH_JSON {}\n", view.json));
    }
    out
}

fn discover_model(
    connection: &HttpConnection,
    display_url: &str,
    prefer: Option<String>,
) -> Result<String, String> {
    let response = connection.get_json("/v1/models").map_err(|err| {
        format!(
            "Could not connect to {display_url} ({err}). Start bare serve <model> or run bare bench <model_dir_or_hf_repo> directly."
        )
    })?;
    prefer
        .filter(|id| !id.is_empty())
        .or_else(|| {
            response["data"].as_array().and_then(|models| {
                models.iter().find_map(|model| {
                    model["id"]
                        .as_str()
                        .filter(|id| !id.is_empty())
                        .map(str::to_owned)
                })
            })
        })
        .ok_or_else(|| "no model ID found at /v1/models; specify --model <id>".to_owned())
}

fn chat_once(
    connection: &HttpConnection,
    model: &str,
    prompt: &str,
    max_tokens: usize,
    reasoning_effort: &str,
) -> Result<IterStat, String> {
    let request = json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": true,
        "stream_options": {"include_usage": true},
        "reasoning_effort": reasoning_effort,
    });
    let started = Instant::now();
    let body = connection.post("/v1/chat/completions", &request)?;
    let mut reader = BufReader::new(body);
    let observation = read_observation(&mut reader, started)?;
    Ok(iter_from_observation(&observation))
}

fn read_observation(reader: &mut impl BufRead, started: Instant) -> Result<Observation, String> {
    let mut line = String::new();
    let mut data = String::new();
    let mut observation = Observation::default();
    while let Some(payload) = next_sse_payload(reader, &mut line, &mut data)? {
        let now_ms = started.elapsed().as_secs_f64() * 1000.0;
        let delta = &payload["choices"][0]["delta"];
        let text = delta["content"].as_str().unwrap_or("");
        let reasoning = delta["reasoning_content"].as_str().unwrap_or("");
        if !text.is_empty() || !reasoning.is_empty() {
            observation.first_token_ms.get_or_insert(now_ms);
            observation.last_token_ms = Some(now_ms);
        }
        apply_usage(&payload["usage"], &mut observation);
    }
    observation.took_ms = started.elapsed().as_secs_f64() * 1000.0;
    Ok(observation)
}

fn apply_usage(usage: &Value, observation: &mut Observation) {
    if let Some(count) = usage["prompt_tokens"].as_u64() {
        observation.prompt_tokens = count as usize;
    }
    if let Some(count) = usage["completion_tokens"].as_u64() {
        observation.completion_tokens = count as usize;
    }
    if let Some(count) = usage["prompt_tokens_details"]["cached_tokens"].as_u64() {
        observation.cached_tokens = count as usize;
    }
    if let Some(value) = finite(usage["ttft_ms"].as_f64()) {
        observation.server_ttft_ms = Some(value);
    }
    if let Some(value) = finite(usage["decode_tok_s"].as_f64()) {
        observation.server_decode_tok_s = Some(value);
    }
    if let Some(value) = finite(usage["accept_rate_pct"].as_f64()) {
        observation.accept_rate_pct = Some(value);
    }
    if let Some(value) = finite(usage["mean_k"].as_f64()) {
        observation.mean_k = Some(value);
    }
}

fn finite(value: Option<f64>) -> Option<f64> {
    value.filter(|number| number.is_finite())
}

fn iter_from_observation(observation: &Observation) -> IterStat {
    let ttft_ms = observation
        .server_ttft_ms
        .or(observation.first_token_ms)
        .unwrap_or(observation.took_ms);
    let decode_tok_s = observation
        .server_decode_tok_s
        .unwrap_or_else(|| fallback_decode(observation));
    IterStat {
        prompt_tokens: observation.prompt_tokens,
        cached_tokens: observation.cached_tokens,
        output_tokens: observation.completion_tokens,
        decode_tok_s,
        ttft_ms,
        took_ms: observation.took_ms,
        prefill_tok_s: new_prompt_prefill(
            observation.prompt_tokens,
            observation.cached_tokens,
            ttft_ms,
        ),
        accept_rate_pct: observation.accept_rate_pct.unwrap_or(0.0),
        mean_k: observation.mean_k.unwrap_or(0.0),
    }
}

fn fallback_decode(observation: &Observation) -> f64 {
    match (observation.first_token_ms, observation.last_token_ms) {
        (Some(first), Some(last)) if observation.completion_tokens > 1 && last > first => {
            (observation.completion_tokens - 1) as f64 / ((last - first) / 1000.0)
        }
        _ => 0.0,
    }
}

fn new_prompt_prefill(prompt: usize, cached: usize, ttft_ms: f64) -> f64 {
    if prompt > cached && ttft_ms > 0.0 {
        (prompt - cached) as f64 / (ttft_ms / 1000.0)
    } else {
        0.0
    }
}

fn average_workload(
    label: &'static str,
    is_prefill_only: bool,
    runs: &[IterStat],
) -> WorkloadAvg {
    let n = runs.len().max(1) as f64;
    let mean = |field: fn(&IterStat) -> f64| runs.iter().map(field).sum::<f64>() / n;
    WorkloadAvg {
        label,
        is_prefill_only,
        prompt_tokens: shared_count(runs.iter().map(|r| r.prompt_tokens)),
        cached_tokens: shared_count(runs.iter().map(|r| r.cached_tokens)),
        output_tokens: shared_count(runs.iter().map(|r| r.output_tokens)),
        decode_tok_s: mean(|r| r.decode_tok_s),
        decode_best: runs.iter().map(|r| r.decode_tok_s).fold(0.0, f64::max),
        prefill_tok_s: mean(|r| r.prefill_tok_s),
        ttft_ms: mean(|r| r.ttft_ms),
        took_ms: runs.iter().map(|r| r.took_ms).sum::<f64>(),
        accept_rate_pct: mean(|r| r.accept_rate_pct),
        mean_k: mean(|r| r.mean_k),
    }
}

#[allow(clippy::too_many_arguments)]
fn view_from_http_suite(
    opts: &HttpBench,
    endpoint: &str,
    model: &str,
    prefill_runs: Vec<IterStat>,
    code_runs: Vec<IterStat>,
    prose_runs: Vec<IterStat>,
    snapshot: Option<&MonitorSnapshot>,
    iters: usize,
) -> BenchView {
    let prefill = average_workload("Prefill 2K", true, &prefill_runs);
    let code = average_workload("Code", false, &code_runs);
    let prose = average_workload("Prose", false, &prose_runs);
    let spec = code.mean_k > 0.0
        || code.accept_rate_pct > 0.0
        || prose.mean_k > 0.0
        || prose.accept_rate_pct > 0.0;
    let took_ms = prefill.took_ms + code.took_ms + prose.took_ms;
    let tok_tag = format!("{} tok", opts.tokens);
    let json = json!({
        "model": model,
        "endpoint": endpoint,
        "spec": spec,
        "warmup": opts.warmup,
        "iters": iters,
        "prompt_tokens": prefill.prompt_tokens,
        "cached_tokens": prefill.cached_tokens,
        "completion_tokens": code.output_tokens,
        "ttft_ms": prefill.ttft_ms,
        "prefill_tok_s": prefill.prefill_tok_s,
        "prefill_2k_tok_s": prefill.prefill_tok_s,
        "prefill_2k_ttft_ms": prefill.ttft_ms,
        "prefill_2k_tokens": prefill.prompt_tokens,
        "decode_tok_s": code.decode_tok_s,
        "decode_tok_s_best": code.decode_best,
        "code_decode_tok_s": code.decode_tok_s,
        "code_mean_k": code.mean_k,
        "code_accept_rate_pct": code.accept_rate_pct,
        "prose_decode_tok_s": prose.decode_tok_s,
        "prose_mean_k": prose.mean_k,
        "prose_accept_rate_pct": prose.accept_rate_pct,
        "mean_k": code.mean_k,
        "accept_rate_pct": code.accept_rate_pct,
        "took_ms": took_ms,
    });
    BenchView {
        model_id: clean(model),
        mode_summary: join_mode(endpoint, &[&tok_tag], opts.warmup, iters),
        iterations: Vec::new(),
        suite: Some(SuiteSummary {
            prefill,
            code,
            prose,
            iters,
        }),
        memory: snapshot.and_then(memory_from_snapshot),
        rss_mib: None,
        gpu_power_mw: snapshot.and_then(|shot| shot.gpu_power_mw),
        cold_load_ms: None,
        output_hash: None,
        endpoint_host: Some(endpoint_host(endpoint)),
        emit_json: opts.json,
        json,
    }
}

fn view_from_http(
    opts: &HttpBench,
    endpoint: &str,
    model: &str,
    samples: Vec<IterStat>,
    snapshot: Option<&MonitorSnapshot>,
    iters: usize,
) -> BenchView {
    let n = samples.len().max(1) as f64;
    let mean = |field: fn(&IterStat) -> f64| samples.iter().map(field).sum::<f64>() / n;
    let prompt_tokens = samples
        .last()
        .map(|sample| sample.prompt_tokens)
        .unwrap_or(0);
    let cached_tokens = samples
        .last()
        .map(|sample| sample.cached_tokens)
        .unwrap_or(0);
    let completion_tokens = samples
        .iter()
        .map(|sample| sample.output_tokens)
        .sum::<usize>()
        / samples.len().max(1);
    let decode_best = samples
        .iter()
        .map(|sample| sample.decode_tok_s)
        .fold(0.0, f64::max);
    let spec = samples
        .iter()
        .any(|sample| sample.mean_k > 0.0 || sample.accept_rate_pct > 0.0);
    let took_ms = samples.iter().map(|sample| sample.took_ms).sum::<f64>();
    let json = json!({
        "model": model,
        "endpoint": endpoint,
        "spec": spec,
        "warmup": opts.warmup,
        "iters": iters,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": mean(|sample| sample.ttft_ms),
        "prefill_tok_s": mean(|sample| sample.prefill_tok_s),
        "decode_tok_s": mean(|sample| sample.decode_tok_s),
        "decode_tok_s_best": decode_best,
        "mean_k": mean(|sample| sample.mean_k),
        "accept_rate_pct": mean(|sample| sample.accept_rate_pct),
        "took_ms": took_ms,
    });
    BenchView {
        model_id: clean(model),
        mode_summary: join_mode(endpoint, &[], opts.warmup, iters),
        iterations: samples,
        suite: None,
        memory: snapshot.and_then(memory_from_snapshot),
        rss_mib: None,
        gpu_power_mw: snapshot.and_then(|shot| shot.gpu_power_mw),
        cold_load_ms: None,
        output_hash: None,
        endpoint_host: Some(endpoint_host(endpoint)),
        emit_json: opts.json,
        json,
    }
}

fn memory_from_snapshot(snapshot: &MonitorSnapshot) -> Option<MemoryStats> {
    let memory = snapshot
        .memory
        .as_ref()
        .filter(|memory| memory.total_bytes > 0)?;
    let available = memory.available_bytes.min(memory.total_bytes);
    Some(MemoryStats {
        used_bytes: memory.total_bytes - available,
        total_bytes: memory.total_bytes,
        available_bytes: available,
    })
}

fn endpoint_host(endpoint: &str) -> String {
    let authority = endpoint.strip_prefix("http://").unwrap_or(endpoint);
    if let Some(rest) = authority.strip_prefix('[') {
        rest.split(']')
            .next()
            .map(|host| format!("[{host}]"))
            .unwrap_or_else(|| authority.to_owned())
    } else {
        authority.split(':').next().unwrap_or(authority).to_owned()
    }
}

fn host_memory() -> Option<MemoryStats> {
    let info = HostMemInfo::read_proc_meminfo().ok()?;
    let total = info.mem_total_bytes;
    if total == 0 {
        return None;
    }
    let available = info.mem_available_bytes.min(total);
    Some(MemoryStats {
        used_bytes: total - available,
        total_bytes: total,
        available_bytes: available,
    })
}

fn rss_mib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        let Some(rest) = line.strip_prefix("VmRSS:") else {
            continue;
        };
        let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
        return Some(kb / 1024);
    }
    None
}

fn sample_gpu_power_mw() -> Option<u32> {
    #[cfg(target_os = "linux")]
    {
        bare_server::GpuPowerReader::milliwatts()
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn decode_workload_tile(title: &str, w: &WorkloadAvg, iters: usize, inner_min: usize) -> Tile {
    let tpot = if w.decode_tok_s > 0.0 {
        1000.0 / w.decode_tok_s
    } else {
        0.0
    };
    let detail = if iters > 1 {
        format!("best {:.1} tok/s · TPOT {tpot:.1} ms", w.decode_best)
    } else {
        format!("TPOT {tpot:.1} ms · {} tokens", w.output_tokens)
    };
    let caption = if w.mean_k > 0.0 || w.accept_rate_pct > 0.0 {
        if inner_min >= 43 {
            format!(
                "Speculative · {:.2} tok/step · {:.1}% accept",
                w.mean_k, w.accept_rate_pct
            )
        } else {
            format!("Spec · {:.2} tok/step · {:.1}%", w.mean_k, w.accept_rate_pct)
        }
    } else {
        "Greedy target decode".to_owned()
    };
    Tile {
        title: title.into(),
        value: format!("{:.1} tok/s", w.decode_tok_s),
        detail,
        caption,
    }
}

fn suite_tiles(view: &BenchView, suite: &SuiteSummary, inner_min: usize) -> [Tile; 4] {
    let code_tile = decode_workload_tile("Code decode", &suite.code, suite.iters, inner_min);
    let prose_tile = decode_workload_tile("Prose decode", &suite.prose, suite.iters, inner_min);
    let prefill_value = if suite
        .prefill
        .prompt_tokens
        .saturating_sub(suite.prefill.cached_tokens)
        == 0
    {
        "Prefix cached".to_owned()
    } else {
        format!("{:.1} tok/s", suite.prefill.prefill_tok_s)
    };
    let prefill_tile = Tile {
        title: "Prompt processing (2K)".into(),
        value: prefill_value,
        detail: format!(
            "TTFT {} · {} tokens",
            duration(suite.prefill.ttft_ms),
            suite.prefill.prompt_tokens
        ),
        caption: format!("Cold prefill · {} reused", suite.prefill.cached_tokens),
    };
    let took_total = suite.prefill.took_ms + suite.code.took_ms + suite.prose.took_ms;
    let output_total =
        (suite.prefill.output_tokens + suite.code.output_tokens + suite.prose.output_tokens)
            * suite.iters.max(1);
    let sys_tile = match (
        view.memory.as_ref().filter(|m| m.total_bytes > 0),
        view.gpu_power_mw,
    ) {
        (Some(mem), Some(mw)) => {
            let used = mem.used_bytes as f64 / GIB;
            let total = mem.total_bytes as f64 / GIB;
            let avail = mem.available_bytes as f64 / GIB;
            let fraction = (mem.used_bytes as f64 / mem.total_bytes as f64).clamp(0.0, 1.0);
            let blocks = ((fraction * 12.0).round() as usize).min(12);
            let bar = format!(
                "{}{} {:.0}%",
                "█".repeat(blocks),
                "░".repeat(12 - blocks),
                fraction * 100.0
            );
            let watts = f64::from(mw) / 1000.0;
            let detail = if watts > 0.0 && suite.code.decode_tok_s > 0.0 {
                format!("{bar} · {:.1} tok/J", suite.code.decode_tok_s / watts)
            } else {
                bar
            };
            Tile {
                title: "Memory & GPU power".into(),
                value: format!("{used:.1} / {total:.1} GiB · {watts:.1} W"),
                detail,
                caption: format!("{avail:.1} GiB free · Took {}", duration(took_total)),
            }
        }
        (Some(_), None) => {
            let mut tile = memory_tile(view);
            tile.caption
                .push_str(&format!(" · Took {}", duration(took_total)));
            tile
        }
        (None, _) => {
            let (title, value, detail, caption) = power_tile(
                view,
                suite.code.decode_tok_s,
                took_total,
                suite.iters,
                output_total,
            );
            Tile {
                title,
                value,
                detail,
                caption,
            }
        }
    };
    [code_tile, prose_tile, prefill_tile, sys_tile]
}

fn summary_tiles(view: &BenchView) -> [Tile; 4] {
    let n = view.iterations.len();
    let n_f = (n as f64).max(1.0);
    let mean = |field: fn(&IterStat) -> f64| view.iterations.iter().map(field).sum::<f64>() / n_f;
    let mean_decode = mean(|sample| sample.decode_tok_s);
    let best_decode = view
        .iterations
        .iter()
        .map(|sample| sample.decode_tok_s)
        .fold(0.0, f64::max);
    let mean_ttft = mean(|sample| sample.ttft_ms);
    let mean_prefill = mean(|sample| sample.prefill_tok_s);
    let mean_k = mean(|sample| sample.mean_k);
    let mean_accept = mean(|sample| sample.accept_rate_pct);
    let prompt = shared_count(view.iterations.iter().map(|sample| sample.prompt_tokens));
    let cached = shared_count(view.iterations.iter().map(|sample| sample.cached_tokens));
    let output_each = shared_count(view.iterations.iter().map(|sample| sample.output_tokens));
    let output_total: usize = view
        .iterations
        .iter()
        .map(|sample| sample.output_tokens)
        .sum();
    let took_total: f64 = view.iterations.iter().map(|sample| sample.took_ms).sum();
    let tpot = if mean_decode > 0.0 {
        1000.0 / mean_decode
    } else {
        0.0
    };
    let decode_detail = if n > 1 {
        format!("best {best_decode:.1} tok/s · TPOT {tpot:.1} ms")
    } else {
        format!("TPOT {tpot:.1} ms · {output_each} tokens")
    };
    let decode_caption = if mean_k > 0.0 || mean_accept > 0.0 {
        format!("Speculative · {mean_k:.2} tok/step · {mean_accept:.1}% accept")
    } else {
        "Greedy target decode".to_owned()
    };
    let prefill_value = if prompt.saturating_sub(cached) == 0 {
        "Prefix cached".to_owned()
    } else {
        format!("{mean_prefill:.1} tok/s")
    };
    let prefill_caption = if let Some(load) = view.cold_load_ms {
        format!("{prompt} prompt · cold load {}", duration(load))
    } else {
        format!("{prompt} prompt · {cached} reused")
    };
    let (power_title, power_value, power_detail, power_caption) =
        power_tile(view, mean_decode, took_total, n, output_total);
    [
        Tile {
            title: "Decode throughput".into(),
            value: format!("{mean_decode:.1} tok/s"),
            detail: decode_detail,
            caption: decode_caption,
        },
        memory_tile(view),
        Tile {
            title: "Prompt processing".into(),
            value: prefill_value,
            detail: format!("TTFT {}", duration(mean_ttft)),
            caption: prefill_caption,
        },
        Tile {
            title: power_title,
            value: power_value,
            detail: power_detail,
            caption: power_caption,
        },
    ]
}

fn power_tile(
    view: &BenchView,
    mean_decode: f64,
    took_total: f64,
    iters: usize,
    output_total: usize,
) -> (String, String, String, String) {
    if let Some(milliwatts) = view.gpu_power_mw {
        let watts = f64::from(milliwatts) / 1000.0;
        let detail = if watts > 0.0 && mean_decode > 0.0 {
            format!("{:.2} tok/J", mean_decode / watts)
        } else {
            String::new()
        };
        (
            "GPU power".into(),
            format!("{watts:.1} W"),
            detail,
            format!("Took {} · {}", duration(took_total), iter_phrase(iters)),
        )
    } else {
        let caption = if let Some(hash) = &view.output_hash {
            format!("Hash {}", short_hash(hash))
        } else {
            view.endpoint_host.clone().unwrap_or_default()
        };
        (
            "Run summary".into(),
            duration(took_total),
            format!("{output_total} output tokens"),
            caption,
        )
    }
}

fn memory_tile(view: &BenchView) -> Tile {
    let Some(memory) = view.memory.as_ref().filter(|memory| memory.total_bytes > 0) else {
        return Tile {
            title: "Unified memory".into(),
            value: "—".into(),
            detail: String::new(),
            caption: String::new(),
        };
    };
    let used = memory.used_bytes as f64 / GIB;
    let total = memory.total_bytes as f64 / GIB;
    let available = memory.available_bytes as f64 / GIB;
    let fraction = (memory.used_bytes as f64 / memory.total_bytes as f64).clamp(0.0, 1.0);
    let blocks = ((fraction * 12.0).round() as usize).min(12);
    let bar = format!(
        "{}{} {:.0}%",
        "█".repeat(blocks),
        "░".repeat(12 - blocks),
        fraction * 100.0
    );
    let mut caption = format!("{available:.1} GiB available");
    if let Some(rss) = view.rss_mib {
        caption.push_str(&format!(" · RSS {rss} MiB"));
    }
    Tile {
        title: "Unified memory".into(),
        value: format!("{used:.1} / {total:.1} GiB"),
        detail: bar,
        caption,
    }
}

fn shared_count(values: impl Iterator<Item = usize>) -> usize {
    let values: Vec<usize> = values.collect();
    if values.is_empty() {
        0
    } else if values.iter().all(|value| *value == values[0]) {
        values[0]
    } else {
        values.iter().sum::<usize>() / values.len()
    }
}

fn iter_phrase(n: usize) -> String {
    let n = n.max(1);
    if n == 1 {
        "1 iter".to_owned()
    } else {
        format!("{n} iters")
    }
}

fn short_hash(hash: &str) -> &str {
    let mut end = hash.len();
    for (index, (byte, _)) in hash.char_indices().enumerate() {
        if index == 12 {
            end = byte;
            break;
        }
    }
    &hash[..end]
}

fn render_tiles_with(
    tiles: &[Tile; 4],
    width: usize,
    columns: Option<(usize, usize)>,
    color: bool,
) -> String {
    let mut out = String::new();
    if let Some((left, right)) = columns {
        out.push_str(&side_by_side(&tiles[0], &tiles[1], left, right, color));
        out.push_str(&side_by_side(&tiles[2], &tiles[3], left, right, color));
    } else {
        for tile in tiles {
            for line in draw_tile(tile, width, color) {
                out.push_str(&line);
                out.push('\n');
            }
        }
    }
    out
}

/// Balanced 50/50 columns for the 3-workload (`Code` / `Prose` / `Prefill 2K` / `System`) suite.
fn suite_column_widths(width: usize) -> Option<(usize, usize)> {
    if width < 68 {
        return None;
    }
    let gap = 1;
    let left = (width - gap) / 2;
    Some((left, width - gap - left))
}

/// Outer widths of the two tile columns for single-prompt runs. The left column stays wide
/// enough for `Speculative · 4.74 tok/step · 86.3% accept` once the terminal is 80 columns.
fn column_widths(width: usize) -> Option<(usize, usize)> {
    if width < 68 {
        return None;
    }
    let gap = 1;
    let left_min = 46;
    let right_min = 24;
    let mut left = (width - gap) / 2;
    if left < left_min && width - gap >= left_min + right_min {
        left = left_min;
    }
    Some((left, width - gap - left))
}

fn side_by_side(
    left: &Tile,
    right: &Tile,
    left_width: usize,
    right_width: usize,
    color: bool,
) -> String {
    let left_lines = draw_tile(left, left_width, color);
    let right_lines = draw_tile(right, right_width, color);
    let mut out = String::new();
    for (left_line, right_line) in left_lines.iter().zip(right_lines.iter()) {
        out.push_str(left_line);
        out.push(' ');
        out.push_str(right_line);
        out.push('\n');
    }
    out
}

fn draw_tile(tile: &Tile, outer: usize, color: bool) -> [String; 5] {
    let outer = outer.max(4);
    let inner = outer - 2;
    [
        border_top(&tile.title, outer, color),
        content_line(&pad(&tile.value), inner, "1", color),
        content_line(&pad(&tile.detail), inner, BLUE, color),
        content_line(&pad(&tile.caption), inner, MUTED, color),
        border_bottom(outer, color),
    ]
}

fn pad(text: &str) -> String {
    if text.is_empty() {
        String::new()
    } else {
        format!(" {text}")
    }
}

fn border_top(title: &str, outer: usize, color: bool) -> String {
    let prefix = "┌─";
    let suffix = "┐";
    let fixed = prefix.chars().count() + suffix.chars().count();
    let max_label = outer.saturating_sub(fixed + 1);
    let mut label = format!(" {title} ");
    if label.chars().count() > max_label {
        let keep = max_label.saturating_sub(1);
        let text: String = title.chars().take(keep).collect();
        label = format!(" {text}");
        if label.chars().count() > max_label {
            label = label.chars().take(max_label).collect();
        }
    }
    let dashes = outer.saturating_sub(fixed + label.chars().count());
    format!(
        "{}{}{}{}",
        paint(prefix, MUTED, color),
        paint(&label, BLUE, color),
        paint(&"─".repeat(dashes), MUTED, color),
        paint(suffix, MUTED, color),
    )
}

fn border_bottom(outer: usize, color: bool) -> String {
    format!(
        "{}{}{}",
        paint("└", MUTED, color),
        paint(&"─".repeat(outer.saturating_sub(2)), MUTED, color),
        paint("┘", MUTED, color),
    )
}

fn content_line(text: &str, inner: usize, style: &str, color: bool) -> String {
    format!(
        "{}{}{}",
        paint("│", MUTED, color),
        paint(&fit(text, inner), style, color),
        paint("│", MUTED, color),
    )
}

fn render_workloads(suite: &SuiteSummary, color: bool) -> String {
    let mut out = String::new();
    out.push_str(&paint(" Workloads", BLUE, color));
    out.push('\n');
    out.push_str(&paint(
        &workload_row([
            "Workload", "Status", "Prompt", "Reused", "Output", "Tok/s", "TTFT", "Took",
        ]),
        MUTED,
        color,
    ));
    out.push('\n');
    let n = suite.iters.max(1) as f64;
    for w in [&suite.prefill, &suite.code, &suite.prose] {
        let rate = if w.is_prefill_only {
            w.prefill_tok_s
        } else {
            w.decode_tok_s
        };
        out.push_str(&workload_row([
            w.label,
            "Done",
            &w.prompt_tokens.to_string(),
            &w.cached_tokens.to_string(),
            &w.output_tokens.to_string(),
            &format!("{rate:.1}"),
            &duration(w.ttft_ms),
            &duration(w.took_ms / n),
        ]));
        out.push('\n');
    }
    out
}

fn workload_row([name, status, prompt, reused, output, toks, ttft, took]: [&str; 8]) -> String {
    format!(
        "{name:<13}{status:<9}{prompt:>6}   {reused:>6}   {output:>6}   {toks:>6}    {ttft:>5}    {took:>5}"
    )
}

fn render_iterations(view: &BenchView, color: bool) -> String {
    let mut out = String::new();
    out.push_str(&paint(" Iterations", BLUE, color));
    out.push('\n');
    out.push_str(&paint(
        &iter_row([
            "Iter", "Status", "Prompt", "Reused", "Output", "Tok/s", "TTFT", "Took",
        ]),
        MUTED,
        color,
    ));
    out.push('\n');
    for (index, sample) in view.iterations.iter().enumerate() {
        out.push_str(&iter_row([
            &format!("#{}", index + 1),
            "Done",
            &sample.prompt_tokens.to_string(),
            &sample.cached_tokens.to_string(),
            &sample.output_tokens.to_string(),
            &format!("{:.1}", sample.decode_tok_s),
            &duration(sample.ttft_ms),
            &duration(sample.took_ms),
        ]));
        out.push('\n');
    }
    out
}

fn iter_row([iter, status, prompt, reused, output, toks, ttft, took]: [&str; 8]) -> String {
    format!(
        "{iter:<7}{status:<11}{prompt:>6}   {reused:>6}   {output:>6}    {toks:>5}     {ttft:>4}     {took:>4}"
    )
}

fn split_line(
    width: usize,
    left: &str,
    right: &str,
    left_style: &str,
    right_style: &str,
    color: bool,
) -> String {
    let left_width = left.chars().count();
    let room = width.saturating_sub(left_width + 1);
    let right: String = right.chars().take(room).collect();
    let gap = width.saturating_sub(left_width + right.chars().count());
    format!(
        "{}{}{}\n",
        paint(left, left_style, color),
        " ".repeat(gap),
        paint(&right, right_style, color),
    )
}

fn paint(text: &str, style: &str, color: bool) -> String {
    if color && !text.is_empty() && !style.is_empty() {
        format!("\x1b[{style}m{text}\x1b[0m")
    } else {
        text.to_owned()
    }
}

fn fit(text: &str, width: usize) -> String {
    let mut out: String = text.chars().take(width).collect();
    let missing = width.saturating_sub(out.chars().count());
    out.extend(std::iter::repeat_n(' ', missing));
    out
}

fn clean(text: &str) -> String {
    text.chars().filter(|ch| !ch.is_control()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(decode: f64, mean_k: f64, accept: f64, cached: usize) -> IterStat {
        IterStat {
            prompt_tokens: 42,
            cached_tokens: cached,
            output_tokens: 128,
            decode_tok_s: decode,
            ttft_ms: 75.0,
            took_ms: 1000.0,
            prefill_tok_s: if cached >= 42 { 0.0 } else { 426.666 },
            accept_rate_pct: accept,
            mean_k,
        }
    }

    fn view(iterations: Vec<IterStat>, power: Option<u32>, local: bool) -> BenchView {
        BenchView {
            model_id: "fixture-model".into(),
            mode_summary: if local {
                "local · warmup 1 · 1 iter".into()
            } else {
                "http://127.0.0.1:8080 · warmup 0 · 1 iter".into()
            },
            iterations,
            suite: None,
            memory: Some(MemoryStats {
                used_bytes: 76 << 30,
                total_bytes: 128 << 30,
                available_bytes: 52 << 30,
            }),
            rss_mib: local.then_some(4096),
            gpu_power_mw: power,
            cold_load_ms: local.then_some(1500.0),
            output_hash: local.then_some("abcdef0123456789".into()),
            endpoint_host: (!local).then_some("127.0.0.1".into()),
            emit_json: false,
            json: json!({"decode_tok_s": 146.0}),
        }
    }

    fn plain(view: &BenchView, width: usize) -> String {
        format_report(view, false, width)
    }

    #[test]
    fn iteration_table_matches_the_monitor_columns() {
        let text = plain(&view(vec![sample(146.0, 0.0, 0.0, 0)], None, true), 80);
        assert!(
            text.contains("Iter   Status     Prompt   Reused   Output    Tok/s     TTFT     Took")
        );
        assert!(
            text.contains("#1     Done           42        0      128    146.0     75ms     1.0s")
        );
        assert!(!text.contains('\u{1b}'));
        assert!(!text.contains("BARE_BENCH_JSON"));
    }

    #[test]
    fn suite_renders_code_prose_and_2k_prefill_tiles_and_table() {
        let opts = HttpBench {
            url: "http://127.0.0.1:8080".into(),
            api_key: None,
            model: None,
            prompt: None,
            tokens: 256,
            warmup: 0,
            iters: 1,
            reasoning_effort: "off".into(),
            json: false,
        };
        let prefill = vec![IterStat {
            prompt_tokens: 2088,
            cached_tokens: 0,
            output_tokens: 1,
            decode_tok_s: 0.0,
            ttft_ms: 1450.0,
            took_ms: 1460.0,
            prefill_tok_s: 1440.0,
            accept_rate_pct: 0.0,
            mean_k: 0.0,
        }];
        let code = vec![IterStat {
            prompt_tokens: 58,
            cached_tokens: 0,
            output_tokens: 256,
            decode_tok_s: 162.1,
            ttft_ms: 90.0,
            took_ms: 1670.0,
            prefill_tok_s: 644.4,
            accept_rate_pct: 90.1,
            mean_k: 5.24,
        }];
        let prose = vec![IterStat {
            prompt_tokens: 54,
            cached_tokens: 0,
            output_tokens: 256,
            decode_tok_s: 67.4,
            ttft_ms: 88.0,
            took_ms: 3880.0,
            prefill_tok_s: 613.6,
            accept_rate_pct: 51.0,
            mean_k: 1.94,
        }];
        let mut report = view_from_http_suite(
            &opts,
            "http://127.0.0.1:8080",
            "qwen4-live",
            prefill,
            code,
            prose,
            None,
            1,
        );
        report.memory = Some(MemoryStats {
            used_bytes: 57 << 30,
            total_bytes: 121 << 30,
            available_bytes: 64 << 30,
        });
        report.gpu_power_mw = Some(11_200);
        let text = plain(&report, 92);
        assert!(text.contains("Code decode"), "{text}");
        assert!(text.contains("Prose decode"), "{text}");
        assert!(text.contains("Prompt processing (2K)"), "{text}");
        assert!(text.contains("Memory & GPU power"), "{text}");
        assert!(text.contains("162.1 tok/s"), "{text}");
        assert!(text.contains("67.4 tok/s"), "{text}");
        assert!(text.contains("1440.0 tok/s"), "{text}");
        assert!(text.contains("Workloads"), "{text}");
        assert!(text.contains("Prefill 2K"), "{text}");
        assert!(text.contains("Code"), "{text}");
        assert!(text.contains("Prose"), "{text}");
    }

    #[test]
    fn tiles_cover_speculative_cached_and_power_states() {
        // 80 columns splits into ~39-wide tiles, which clips this caption.
        let spec = plain(
            &view(vec![sample(146.0, 4.74, 86.3, 0)], Some(36_800), false),
            120,
        );
        assert!(spec.contains("Speculative · 4.74 tok/step · 86.3% accept"));
        let eighty = plain(
            &view(vec![sample(146.0, 4.74, 86.3, 0)], Some(36_800), false),
            80,
        );
        assert!(eighty.contains("Speculative · 4.74 tok/step · 86.3% accept"));
        assert!(eighty
            .lines()
            .find(|line| line.contains("Decode throughput"))
            .unwrap()
            .contains("Unified memory"));
        assert!(spec.contains("426.7 tok/s"));
        assert!(spec.contains("42 prompt · 0 reused"));
        assert!(spec.contains("36.8 W"));
        assert!(spec.contains("tok/J"));
        assert!(spec.contains("GPU power"));
        assert!(!spec.contains("Run summary"));
        let titles = spec
            .lines()
            .find(|line| line.contains("Decode throughput"))
            .unwrap();
        assert!(titles.contains("Unified memory"));

        let cached = plain(&view(vec![sample(10.0, 0.0, 0.0, 42)], None, false), 80);
        assert!(cached.contains("Prefix cached"));
        assert!(cached.contains("42 prompt · 42 reused"));
        assert!(cached.contains("Greedy target decode"));
        assert!(cached.contains("Run summary"));
        assert!(cached.contains("127.0.0.1"));
        assert!(!cached.contains("0.0% accept"));
        assert!(!cached.contains("0.00 tok/step"));
        assert!(!cached.contains("mean_k"));
        assert!(!cached.contains("GPU power"));

        let local = plain(&view(vec![sample(146.0, 0.0, 0.0, 0)], None, true), 120);
        assert!(local.contains("42 prompt · cold load 1.5s"));
        assert!(local.contains("Hash abcdef012345"));
        assert!(local.contains("RSS 4096 MiB"));
        assert!(local.contains("76.0 / 128.0 GiB"));
        assert!(local.contains("███████░░░░░ 59%"));
        assert!(local.contains("52.0 GiB available"));

        let narrow = plain(
            &view(vec![sample(146.0, 0.0, 0.0, 0)], Some(1000), false),
            40,
        );
        let top = narrow
            .lines()
            .find(|line| line.contains("Decode throughput"))
            .unwrap();
        assert!(!top.contains("Unified memory"));
    }

    #[test]
    fn multi_iter_detail_shows_the_best_decode_rate() {
        let text = plain(
            &view(
                vec![sample(100.0, 0.0, 0.0, 0), sample(150.0, 0.0, 0.0, 0)],
                None,
                false,
            ),
            80,
        );
        assert!(text.contains("best 150.0 tok/s · TPOT"));
        assert!(text.contains("#2"));
    }

    #[test]
    fn color_escapes_do_not_change_the_visible_text() {
        let report = view(vec![sample(146.0, 4.74, 86.3, 10)], Some(36_800), true);
        let colored = format_report(&report, true, 80);
        let plain = format_report(&report, false, 80);
        assert!(colored.contains("\x1b[38;2;100;207;235m"));
        assert!(colored.contains("\x1b[90m"));
        assert!(colored.contains("\x1b[1m"));
        assert_eq!(strip_ansi(&colored), plain);
    }

    #[test]
    fn json_line_is_opt_in() {
        let mut report = view(vec![sample(146.0, 0.0, 0.0, 0)], None, false);
        report.emit_json = true;
        let text = format_report(&report, false, 80);
        assert!(text.contains("BARE / BENCHMARK"));
        assert!(text.contains("BARE_BENCH_JSON {"));
        assert!(text.contains("\"decode_tok_s\":146.0"));
    }

    #[test]
    fn server_usage_wins_and_cached_prefixes_are_not_divided_by_ttft() {
        let server = iter_from_observation(&Observation {
            prompt_tokens: 42,
            cached_tokens: 10,
            completion_tokens: 128,
            server_ttft_ms: Some(75.0),
            server_decode_tok_s: Some(146.0),
            accept_rate_pct: Some(86.3),
            mean_k: Some(4.74),
            first_token_ms: Some(10.0),
            last_token_ms: Some(20.0),
            took_ms: 1000.0,
        });
        assert_eq!(server.decode_tok_s, 146.0);
        assert_eq!(server.ttft_ms, 75.0);
        assert!((server.prefill_tok_s - (32.0 / 0.075)).abs() < 1e-6);

        let fallback = iter_from_observation(&Observation {
            prompt_tokens: 8,
            cached_tokens: 0,
            completion_tokens: 5,
            server_ttft_ms: None,
            server_decode_tok_s: None,
            accept_rate_pct: None,
            mean_k: None,
            first_token_ms: Some(100.0),
            last_token_ms: Some(200.0),
            took_ms: 250.0,
        });
        assert_eq!(fallback.ttft_ms, 100.0);
        assert!((fallback.decode_tok_s - 40.0).abs() < 1e-9);
        assert!((fallback.prefill_tok_s - 80.0).abs() < 1e-9);

        let cached = iter_from_observation(&Observation {
            prompt_tokens: 40,
            cached_tokens: 40,
            completion_tokens: 4,
            server_ttft_ms: Some(10.0),
            server_decode_tok_s: Some(12.0),
            ..Observation::default()
        });
        assert_eq!(cached.prefill_tok_s, 0.0);
    }

    fn strip_ansi(text: &str) -> String {
        let mut out = String::new();
        let mut chars = text.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\u{1b}' && chars.peek() == Some(&'[') {
                chars.next();
                for next in chars.by_ref() {
                    if next.is_ascii_alphabetic() {
                        break;
                    }
                }
            } else {
                out.push(ch);
            }
        }
        out
    }
}
