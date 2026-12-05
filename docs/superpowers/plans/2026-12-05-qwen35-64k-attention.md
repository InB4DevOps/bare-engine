# Qwen35 64k attention implementation plan

> **For agentic workers:** Use `superpowers:executing-plans` for native execution.

**Goal:** Improve 64k prefill and decode against `b076afa` and measure both against fully warmed vLLM.

**Architecture:** Keep `full_attention` and its normal generation callers. Specialize long attention through CUDA kernel geometry and position-based dispatch; keep the existing scratch layout.

**Tech stack:** Rust, CUDA on GB10, Nsight Systems, vLLM 0.34.0.

**Spec:** [64k design](../specs/2026-12-05-qwen35-64k-attention-design.md)

## Global constraints

Match the 65,536 prompt IDs, 256 output IDs, 255 timed tokens, seven candidates, 223/223 Bare counters, and no prefix reuse. Serialize on `/tmp/bare-gpu.lock`. Use immutable binaries and individual commits for A/B tests. Final comparison uses three full-warmup runs for each engine.

## Review focus

Unaligned starts and incomplete query tiles; no duplicate scalar stores across value groups; fully initialized shared K and V before warp loads; original numerical order; no measured full-length JIT.

### Task 1: Verify 64k decode

- [ ] In `crates/bare-cuda/kernels/qwen35_flash.cuh` and `crates/bare-cuda/src/qwen35_kernels.rs`, split 256 verifier channels into two block-owned groups at position 65,536 and above; keep all QK channels and four key partitions.
- [ ] Compare one, seven and eight rows including nonaligned positions against the base cubin: all partials, merged outputs and guards must match. A/B the release benchmark. If duplicate QK work costs more than it saves, revert and test the profile's KV conversion cost independently.

### Task 2: Tune packed prompt attention

- [ ] In the same files, trial grouping more adjacent 16-query work units per CTA for the late prompt. Keep their absolute 64-query key bounds and channel ordering.
- [ ] Compare packed partials and outputs through the full projection chunk and ragged appends near 64k. A/B and record the result separately from verifier changes.

### Task 3: Confirm the combined runtime

- [ ] Use the full-warmup exact-ID benchmark on normal generation with three alternating before/after pairs at 64k and a 32k regression check. Compare to warmed vLLM TTFT, prefill and decode. Report any remaining gap.
- [ ] Run Clippy, workspace tests, pinned Qwen parity and DFlash rejection tests; record the measured branch, raw outputs and decisions. No implicit push.
