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

- [ ] In `qwen4/layers.rs`, compare tiled mixed inputs and injected residuals
  for distinct tokens against `hyper_read` and `inject`.
- [ ] In `kernels/qwen4.cu` and `src/qwen4_kernels.rs`, batch the dense
  projections and implement normalization, gating and injection on one stream.
- [ ] In `qwen4/ops.rs` and `qwen4/engine.rs`, wire bounded scratch and
  prefill dispatch through all layers; preserve the scalar reference.
- [ ] Verify prompt-boundary and next-token logits, workspace tests and Clippy;
  run the 128-token profile and the 8192+128 benchmark at 64 and 128 GiB.
