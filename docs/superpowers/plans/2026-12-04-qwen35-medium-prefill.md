# Qwen35 medium-context prefill implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Improve DFlash2 prefill at 8,192 and 16,384 tokens on GB10.

**Architecture:** Keep the 64-row prefill interface. Prototype reusing each packed weight fragment across two 16-row activation tiles within the same warp in Bare’s native projection kernel. This targets both FP8 and NVFP4 without changing the order of arithmetic within an output.

**Tech stack:** Rust, CUDA MMA, Nsight Systems, release exact-ID benchmark on GB10.

**Spec:** `docs/superpowers/specs/2026-12-04-qwen35-medium-prefill-design.md`

## Global constraints

Same checkpoints, greedy 256-token generation, 64 GiB profile, batch one, no prefix reuse. Time outside the profiler for acceptance. Keep the current ABI, numerical precision and decode dispatch.

## Review focus

Check short final chunks, one-row decode, distinct NVFP4 scale layouts, FP8 per-row scales, and both BF16 and widened BF16 output storage.

### Task 1: Identify the bottleneck and compare the reference implementation

- [x] Trace `/tmp/opencode/qwen-review-bench/target/release/examples/qwen35_bench_ids` on both exact inputs under `flock /tmp/bare-gpu.lock`. Isolate measured prefill between the first 64-row hidden norm and the prompt’s final LM head. Traces: `/tmp/opencode/qwen-prefill-8k16k.NKOXci`.
- [x] Compare the actual vLLM backend log with source at `62d4bc3c`. vLLM selects FlashInfer CUTLASS for NVFP4, CUTLASS scaled MM for per-channel FP8, and FlashInfer GDN prefill. Its GB10 blockwise FP8 cache swizzle is a distinct implementation: it addresses reuse of weights larger than L2 across M tiles. Bare already schedules its four M tiles consecutively; do not assume porting the swizzle unchanged will save traffic.
- [x] Rank by kernel time. The three target projection kernels together account for 14.89 s at 8k and 30.06 s at 16k. Target attention costs 3.91 s and 15.60 s respectively. Start with projection weight reuse; leave attention as a separate experiment.

### Task 2: Reuse weight fragments across prompt rows

**Files:** `crates/bare-cuda/kernels/qwen35.cu`, `crates/bare-cuda/src/qwen35_kernels.rs`, `crates/bare-cuda/tests/kbench.rs`.

- [ ] Extend `kbench_qwen35_projection` to compare current and candidate output bytes on full 64-row inputs in the wide FP8, paired NVFP4 and tiled-scale NVFP4 layouts. Cover nonuniform activations/scales and both output widths. Check fallback at 1 and 63 rows.
- [ ] Add a full-64-row-only projection dispatch. Keep separate accumulators, activation fragments and row scales for the two 16-row tiles; reuse weight fragments and weight scales across them. Retain the current path for decode and partial chunks.
- [ ] Run `cargo test --release -p bare-cuda --test kbench kbench_qwen35_projection -- --ignored --nocapture`. Require exact agreement. Check the actual 64-row projection shapes before selecting which layouts to enable.

### Task 3: Verify the end-to-end gain

- [ ] Use independent release build directories and three alternating process pairs per length (`A/B`, `B/A`, `A/B`). Use the `bare.sh` benchmark arguments from `/tmp/opencode/qwen-review-bench/` with an immutable baseline executable. Check 256 output IDs against baseline for every run and nonzero DFlash2 proposals.
- [ ] Report median and range for prefill and decode. If either prefill median fails to improve or decode regresses outside repeat variation, do not ship the candidate. Verify pinned `qwen35_parity` and workspace tests before committing a winner and recording results in `recipes/qwen3.8-27b-nvfp4.md`.
