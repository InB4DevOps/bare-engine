# Muse Glimmer 1.5 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the official 30B NVFP4 text checkpoint through BARE.

**Architecture:** Bind packed text tensors using `ShardedSafetensors`. Extend BARE's GB10 kernels for Muse-specific operations, expose a `BareModelEngine`, and use one loader for CLI and HTTP.

**Tech Stack:** Rust 1.100.1, CUDA Driver API, CUDA 13, serde_json.

**Spec:** `docs/superpowers/specs/2026-12-19-muse-glimmer-design.md`

## Global Constraints

- GB10 `sm_121a`; run GPU work under `flock /tmp/bare-gpu.lock`.
- Keep BF16 KV, W4A16_NVFP4 attention and calibrated NVFP4 MLP activations.
- Honor `--max-mem-gb 64`; no changes to EXACT pins or server dependencies.

## Review Focus

- Missing or incompatible scale tensors fail before GPU allocation.
- Text imitating control tokens cannot change message boundaries.
- Window wrap retains exactly 2048 local keys and all global keys.
- Invalid tokens or overlong prompts cannot advance the cache.
- Chat returns user-directed text, excluding internal recipient messages.

---

### Task 1: Checkpoint and prompt contracts

**Files:** `crates/bare-model/src/{muse_glimmer.rs,qwen3_moe.rs,qwen4_shortlist.rs}`, `crates/bare-model/tests/muse_glimmer.rs`.

**Interfaces:** `MuseGlimmerConfig::from_dir(&Path) -> Result<Self,String>`, `MuseGlimmerBinding::bind(&MuseGlimmerConfig,&ShardedSafetensors) -> Result<Self,String>`, `render_muse_glimmer_chat(&[serde_json::Value], &MuseGlimmerChatOptions) -> Result<String,String>`.

- [x] Add `rejects_missing_mlp_scale` and `escapes_controls` (`<|eot|>` becomes `< |eot|>`); check the official layout including F32 `[]` and `[1]` scales.
- [x] Run `cargo test --locked -p bare-model --test muse_glimmer`; expect missing backend before implementation.
- [x] Bind the eight projections and four norms per layer plus embeddings, final norm and head. Validate text geometry, quantization and stop IDs. Implement the text template and reject speculative shortlists.
- [x] Verify the above tests after the missing CUDA module and engine in task 2 are present.

### Task 2: GPU forward pass and cache

**Files:** `crates/bare-cuda/{kernels/muse_glimmer.cu,src/muse_glimmer_kernels.rs,tests/muse_glimmer.rs}`, `crates/bare-model/src/muse_glimmer/engine.rs`, `crates/bare-model/tests/muse_glimmer.rs`.

**Interfaces:** consume task 1; expose `MuseGlimmerEngine::load(&Path,CudaContext,&MemoryGuard,usize) -> Result<Self,String>` and `BareModelEngine`.

- [x] Add `window_boundary` (at position 2048, key 0 affects global only), `invalid_prompt_preserves_position`, and CPU-reference checks for scaled inputs, norm, gating and logits.
- [x] Run `flock /tmp/bare-gpu.lock cargo test --locked -p bare-cuda --test muse_glimmer`; expect missing kernels.
- [x] Implement packed embedding lookup, RMS norms, Q/K scale 3.87, per-layer RoPE, gated GQA, calibrated MLP, residuals and `20*tanh(logits*0.19611613513818404/20)`. Size weights, KV and scratch with checked arithmetic before upload.
- [x] Run `flock /tmp/bare-gpu.lock cargo test --locked -p bare-model -p bare-cuda --test muse_glimmer -- --include-ignored`; require green reference and cache checks.

### Task 3: User-facing routes and validation

**Files:** `crates/bare-cli/src/{main.rs,model_cache.rs,chat_cli.rs,muse_glimmer_cli.rs}`, `recipes/muse-glimmer-1.5-30b-nvfp4.md`, `README.md`.

**Interfaces:** consume tasks 1–2 via `BareModelEngine`, `generate_stream` and `InferenceBackend`.

- [x] Add `muse_glimmer_cache_files` and `muse_glimmer_recipient_boundaries`; assert incomplete shards fail and `to=self` is excluded across streamed chunks.
- [x] Run `cargo test --locked -p bare-cli muse_glimmer`; expect missing routes.
- [x] Wire inspect, run, bench, chat and serve, including budget reporting and unsupported-option errors. Document invocation and verified limits.
- [x] Run `flock /tmp/bare-gpu.lock cargo test --workspace --locked` and `cargo clippy --workspace --all-targets --locked -- -D warnings`; expect zero failures or warnings.
- [x] Compare fixed-prompt greedy predictions against an independent reference, repeat for deterministic hashes, and smoke-test chat over HTTP. Record results and any unavailable checks in the recipe.
