//! Qwen4 CLI plumbing: default drafter resolution, dynamic context sizing, protocol
//! helpers, and the explicit Wave 3 engine hook used by `run` / `chat` / `bench` / `serve`.

use std::path::{Path, PathBuf};

use bare_model::qwen4_config::drafter_dir_for;
use bare_model::{DraftShortlist, Qwen4ChatEncoder, Qwen4Config, Qwen4StreamParser, Qwen4Tokenizer};
use bare_runtime::mem_guard::{MemoryGuard, MemoryGuardConfig, GIB};
use serde_json::Value;

/// Default advertised context for a Qwen4 lane.
pub const DEFAULT_QWEN4_CONTEXT: usize = 262_144;
/// Hard architectural cap (`max_position_embeddings`).
pub const MAX_QWEN4_CONTEXT: usize = 1_048_576;

/// Parsed Qwen4-specific options shared by the four inference commands.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Qwen4CliOptions {
    pub fp8_dense: bool,
    pub use_spec: bool,
    pub drafter: Option<PathBuf>,
    pub max_seq_len: Option<usize>,
    pub lanes: usize,
    pub max_mem_gb: Option<u64>,
    pub reasoning_effort: Option<String>,
}

impl Qwen4CliOptions {
    pub fn new() -> Self {
        Self { lanes: 1, ..Self::default() }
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

/// Qwen4 chat renderer (reasoning / XML tool calling lives in `qwen4_protocol`).
#[allow(dead_code)] // wired by the Wave 3 engine backend
pub fn chat_encoder(tokenizer: &Qwen4Tokenizer) -> Qwen4ChatEncoder<'_> {
    Qwen4ChatEncoder::new(tokenizer)
}

/// Incremental decoded-text stream parser for OpenAI/Anthropic SSE responses.
#[allow(dead_code)] // wired by the Wave 3 engine backend
pub fn stream_parser<'a>(tools: &'a [Value], id_prefix: impl Into<String>, in_think: bool) -> Qwen4StreamParser<'a> {
    Qwen4StreamParser::new(tools, id_prefix, in_think)
}

/// Frequency-ranked draft shortlist for speculative decoding.
#[allow(dead_code)] // wired by the Wave 3 engine backend
pub fn shortlist(model_dir: &Path, cap: usize) -> Result<DraftShortlist, String> {
    DraftShortlist::for_qwen4(model_dir, cap)
}

fn option_summary(opts: &Qwen4CliOptions, drafter: Option<&Path>) -> String {
    format!(
        "fp8_dense={}, spec={}, drafter={}, lanes={}",
        opts.fp8_dense,
        opts.use_spec,
        drafter.map_or_else(|| String::from("none"), |p| p.display().to_string()),
        opts.lanes.max(1)
    )
}

/// Wave 3 integration point. The Qwen4 engine (`qwen4_engine.rs`, owned by the engine
/// wave) will replace this with engine construction, speculative wiring and the HTTP
/// backend; keeping it here means `bare run/chat/bench/serve` already parse and validate
/// Qwen4 options today.
pub fn wave3_hook(
    command: &str,
    model_dir: &Path,
    opts: &Qwen4CliOptions,
) -> Result<(), String> {
    let drafter = resolve_drafter_dir(model_dir, opts)?;
    let guard = MemoryGuard::new(MemoryGuardConfig {
        max_mem_bytes: opts.max_mem_gb.map(|gb| gb * GIB),
        ..MemoryGuardConfig::default()
    });
    let cfg = Qwen4Config::from_dir(model_dir)?;
    let context = plan_max_seq_len(&cfg, opts, &guard)?;
    Err(format!(
        "Qwen4 `{command}` engine arrives in Wave 3 ({}, max_seq_len={context}); `bare inspect` validates this checkpoint today",
        option_summary(opts, drafter.as_deref())
    ))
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
        let opts = Qwen4CliOptions::new();
        assert_eq!(resolve_drafter_dir(dir, &opts).unwrap(), None);
        let opts = Qwen4CliOptions {
            use_spec: true,
            drafter: Some(dir.join("Dflash2")),
            ..Qwen4CliOptions::new()
        };
        assert_eq!(resolve_drafter_dir(dir, &opts).unwrap(), Some(dir.join("Dflash2")));
    }

    #[test]
    fn dynamic_context_matches_memory_budget() {
        let weights = MemoryGuard::qwen4_active_text_weights_bytes(false);
        let ok = plan_max_seq_len_from_budget(128 * GIB, 12 * GIB, weights, 0, 1, 262_144, 1_048_576);
        assert_eq!(ok.unwrap(), 262_144);
        let max = plan_max_seq_len_from_budget(128 * GIB, 12 * GIB, weights, 0, 1, MAX_QWEN4_CONTEXT, 1_048_576);
        assert_eq!(max.unwrap(), MAX_QWEN4_CONTEXT);
        let small = plan_max_seq_len_from_budget(64 * GIB, 8 * GIB, weights, 0, 1, MAX_QWEN4_CONTEXT, 1_048_576);
        assert!(small.is_err(), "1M context must not fit in 64 GiB");
        let lanes = plan_max_seq_len_from_budget(128 * GIB, 12 * GIB, weights, 0, 8, MAX_QWEN4_CONTEXT, 1_048_576);
        assert!(lanes.is_err(), "8 lanes must shrink the context");
        assert!(plan_max_seq_len_from_budget(128 * GIB, 12 * GIB, weights, 0, 1, 0, 1_048_576).is_err());
    }

    #[test]
    fn wave3_hook_reports_a_clear_engine_boundary() {
        let dir = Path::new("/tmp/qwen4-synth");
        if !dir.join("config.json").is_file() {
            return;
        }
        let err = wave3_hook("run", dir, &Qwen4CliOptions::new()).unwrap_err();
        assert!(err.contains("Wave 3"), "{err}");
        assert!(err.contains("max_seq_len="), "{err}");
    }
}
