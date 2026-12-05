# Qwen4 Gated DeltaNet prefill implementation plan

> **For agentic workers:** use `executing-plans` for inline implementation.

**Goal:** Reduce prefill time on GB10 while retaining tokenwise logits.
**Architecture:** One tile projection for `in_proj_qkv/a/b/z`, followed by
the existing per-position convolution, recurrence, gating and output projection.
**Tech stack:** Rust, CUDA Driver API, sm_121a, pinned RadixArk weights.
**Spec:** [GDN prefill design](../specs/2026-12-05-qwen4-gdn-prefill.md).

## Global constraints and review focus

Preserve dot-product order, BF16 rounding and original matrix layout.
Cover partial and full tiles, a one-token call, nonzero starting position,
and recurrence after reset. Bound device scratch for both memory budgets.

### Task 1: Project and consume a tile

- [ ] In `bare-model/src/qwen4/ops.rs`, test four packed projection slices
  for distinct inputs against independent scalar `Ops::linear` calls.
- [ ] Add a typed launch in `bare-cuda/src/qwen4_kernels.rs` and a CUDA
  kernel in `kernels/qwen4.cu` that shares weight loads across token rows.
- [ ] Split projection from causal updates in `qwen4/attention.rs`.
  Gather attention inputs and inject outputs in `qwen4/engine.rs`, keeping
  `Gdn::forward` as the one-token reference. Run the exact-logit state test.
- [ ] Verify the workspace suite and Clippy. Compare Nsight traces, the
  125-position quality fixture and 8192+128 runs at 64/128 GiB to `3d0326c`.
