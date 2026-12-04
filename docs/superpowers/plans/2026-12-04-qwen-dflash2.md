# Qwen DFlash2 Implementation Plan

> **For agentic workers:** Use `executing-plans` or `subagent-driven-development`. Complete the `run`/`bench` gate before enabling `serve`.

**Goal:** Add opt-in native DFlash2 to the Qwen3.8-27B NVFP4 target on GB10.

**Architecture:** Reuse the block-diffusion, convolution and selector kernels; separate target-specific embedding, head and hidden-feature access from the Inkling implementation. Qwen owns verification and commits only target-confirmed state.

**Tech stack:** Rust, CUDA, Safetensors, existing Qwen CLI and HTTP backend.

**Spec:** `docs/superpowers/specs/2026-12-04-qwen-dflash2-design.md`

## Global constraints

- Baseline `d0daada`; target checkpoint `f0b7c9e722f5565102fff8481c99e4d86ae099c7`; drafter `z-lab/Qwen3.8-27B-DFlash2` revision `50307d4c4cde6860d4eee73e2547cd786fe8e8a4`.
- Batch one, one GPU job under `/tmp/bare-gpu.lock`, MTP off. Use the fixed block of eight (one current token and at most seven proposed). No width sweep.
- Identical greedy BARE output IDs; time decode after the first prediction, excluding model loading and prefill. Preserve target-only and Inkling behavior.

## Review focus

Wrong target or checkpoint; missing prefill rows at a chunk boundary; rejection of a middle proposal with stale recurrent or drafter state; EOS or exhausted budget inside a block; cancellation followed by a fresh or sampled request.

### 1. Load and validate the Qwen drafter

- [ ] In `crates/bare-model/src/dflash2.rs`, test parsing the actual Qwen config: five taps `[5,19,33,47,61]`, no required final-logit softcap, block eight, mask ID `248070`. Keep existing Inkling conventions. Run the new unit test before and after the change.
- [ ] Validate FC width, layer tensor shapes, vocabulary compatibility and memory budget before GPU upload. Check the real archive rather than inferring tensor layout from the config. Reject an Inkling checkpoint for this target and surface a missing-file error for an incomplete explicit directory.

### 2. Produce real proposals from target features

- [ ] In `crates/bare-model/src/qwen35/engine.rs`, collect committed token rows on device in configured tap order. The existing diagnostic observer returns only the final row; leave that API intact. Test the last row of one prefill chunk and the first row of the next against reference features.
- [ ] In `crates/bare-model/src/dflash2.rs` and a Qwen adapter under `crates/bare-model/src/qwen35/engine/`, supply Qwen token embeddings, its quantized output head and sampleable vocabulary. Respect the checkpoint's sliding window and RoPE. Compare raw draft candidates and selected path with a pinned reference on the same target features.

### 3. Verify and expose `run` / `bench`

- [ ] Extend the target verifier under `crates/bare-model/src/qwen35/engine/` independently of the MTP head. For a first implementation, checkpoint the block-entry hybrid state and replay only the committed prefix on rejection. Bound rows by remaining context and generation budget. Commit drafter features for accepted inputs only.
- [ ] Test forced first/middle/last rejection, all accepted, a one-token budget, both EOS markers and reset. Check both emitted IDs **and the next prediction** against target-only. Ensure saved device pointers stay valid for graph replay.
- [ ] Update `crates/bare-cli/src/{main,qwen35_cli}.rs` and `crates/bare-cli/tests/qwen35_dispatch.rs`: resolve Qwen's default drafter or explicit directory for `run` and `bench`, reject conflicting MTP flags, preserve plain target-only dispatch. Print proposed and accepted counts in benchmarks.
- [ ] Run normal CLI smoke tests and three alternating-order comparisons on Rust, prose, 128, 512, 1024, 2048 and 4096 prompt tokens. Record per-prompt decode medians, exact ID checks and acceptance in `recipes/qwen3.8-27b-nvfp4.md`, including any regressions. Confirm actual proposals on real inputs.

### 4. Enable and verify `serve`

- [ ] After the CLI measurements, add the same drafter selection to Qwen `serve`. Use its existing single-sequence queue. For sampled requests retain baseline sampling; clear pending tokens and both histories at request boundaries.
- [ ] Exercise streaming and nonstreaming HTTP generation, stop strings and cancellation, then submit another request to the same process. Compare greedy outputs with `run`, and sampled outputs with the seeded target-only path. Finish with the workspace suite and Clippy.
