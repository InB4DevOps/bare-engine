# GPU hyperconnection prefill implementation plan

> For agentic workers: use `executing-plans` for inline implementation.

**Goal:** Reduce uncached 8K prefill time on GB10.
**Architecture:** Keep four residual streams and their injection gates resident
during multi-token prefill. Use the existing scalar projection math with a
token grid dimension. Download mixed inputs for the current attention/MoE paths.
**Tech stack:** Rust, CUDA Driver API, sm_121a.
**Spec:** [GPU hyperconnections](../specs/2026-12-05-qwen4-hyper-prefill-design.md).

## Constraints and review focus

Match the scalar path at each BF16 boundary. Cover full and partial tiles,
one-token decode, reset/replay, and the layer-1 PLE history update.

### Task 1: GPU-resident hyperconnections for multi-token prefill

- [x] In `qwen4/layers.rs`, compare tiled mixed inputs and injected residuals
  for distinct tokens against `hyper_read` and `inject`.
- [x] In `kernels/qwen4.cu` and `src/qwen4_kernels.rs`, batch the dense
  projections and implement normalization, gating and injection on one stream.
- [x] In `qwen4/ops.rs` and `qwen4/engine.rs`, wire bounded scratch and
  prefill dispatch through all layers; preserve the scalar reference.
- [x] Verify prompt-boundary and next-token logits, workspace tests and Clippy;
  run the 128-token profile and the 8192+128 benchmark at 64 and 128 GiB.

## GB10 results

Single request, fixed 8192+128 greedy workload, context 8848, default OS
reserve. Prefill excludes cold load. Baselines: the prior GDN-tiled measurement
at 64 GiB and the fresh pre-change run at 128 GiB.

| Budget | Baseline prefill | Final prefill | Input tok/s | Decode tok/s (before → after) |
|---|---:|---:|---:|---:|
| 64 GiB | 232.913 s | 168.183 s | 48.71 | 14.47 → 14.26 |
| 128 GiB | 232.932 s | 166.513 s | 49.20 | 14.28 → 14.51 |

Each timing is one run. Both retained hash `fcc25c5cc2b5c325`.
The 128-input, one-output CUDA trace measured 2.392 s of profiled prefill
(previously 3.587 s) and retained `8000fe9bf84adcd9`.

The kernel comparisons covered tiles of 1, 3, 5 and 16 distinct inputs;
the engine tests compared all 248,320 logits at the prompt boundary and
after a scalar decode and checked reset/chunk replay. A separate GPU test
checks the bits for a subnormal down projection and a negative-zero mix.
Workspace: 112 passed, 41 ignored by default; the four Qwen4 kernel tests
and three checkpoint parity tests were run explicitly. Workspace Clippy
passed with `-D warnings`.
