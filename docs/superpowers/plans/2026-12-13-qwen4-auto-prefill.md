# Automatic Qwen4 prefill implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Use the fastest fitting Qwen4 prefill width without starving later serving lanes.

**Architecture:** Select one capacity at load from the live and configured budgets. Use it as an upper bound on power-of-two passes, keeping the last partial tile exact.

**Tech Stack:** Rust, CUDA, existing MemoryGuard, GB10.

**Spec:** [Approved design](../specs/2026-12-13-qwen4-auto-prefill-design.md)

## Global Constraints

- Base 0ec9db0; 512/1024/2048/4096 only. Keep the scheduler and chat/cache boundaries. Serialize GPU runs under `/tmp/bare-gpu.lock`; keep port 8080 stopped.

## Review Focus

- Exact fit and one byte short at each tier.
- Short contexts including <512 and explicit override.
- Four lanes sharing a single weight allocation; no independent downgrade.
- FP8 drafter retains its original arena; adapter scratch scales with width.
- Restored prefix with 8/9-token tails.

### Task 1: Capacity and pass selection

**Files:** `crates/bare-model/src/qwen4_cuda_backend.rs`, `crates/bare-model/tests/qwen4_parity.rs`.

**Interfaces:** `prefill_pass_rows(remaining: usize, capacity: usize) -> usize`, `PrefillBudget::select(&self, requested: usize, max_seq_len: usize) -> Result<usize, String>`.

- [ ] Add failing tests: `assert_eq!(prefill_pass_rows(4091, 4096), 2048)`; test four lanes, every exact threshold and one byte below, cap 1024, context 511, overflow and insufficient 512.
- [ ] Run `cargo test --locked -p bare-model --lib prefill_budget` and observe failure.
- [ ] Replace the binary fallback with checked budget selection and dispatch the largest fitting pass. Keep exact allocation checks and report active vs requested.
- [ ] Rerun tests, expect all green; commit selection.

### Task 2: Whole-load accounting and parity

**Files:** `crates/bare-model/src/{qwen4_engine,qwen4_cuda_backend,dflash2,lora}.rs`, `crates/bare-cli/src/qwen4_cli.rs`, `crates/bare-model/tests/qwen4_parity.rs`.

**Interfaces:** Select once before the lane loop; pass a fixed plan to each backend. Feed local load the configured drafter, shortlist and adapters. Reuse Task 1 selection.

- [ ] Add tests for multi-lane memory limits, FP8 drafter and adapter costs, and default GPU parity vs explicit 1024 including `assert_snapshots_bitexact` after restore and continuation.
- [ ] Run focused tests serially and confirm the missing reservations or behavior.
- [ ] Account for shared memory once and all per-lane costs before allocation. Include retained BF16 and FP8 arenas, shortlist, taps, padded KV and adapter scratch. Propagate guard errors.
- [ ] Verify `cargo test --workspace --locked -- --test-threads=1` and `cargo build --release --locked --bin bare`; compare four-lane GB10 dispatch, outputs and TTFT to stock with no prefix reuse. Commit tested changes.
- [ ] Independent whole-branch review and final verification.
