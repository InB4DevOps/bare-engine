# NVFP4 gate/up fusion implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans for inline execution. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce median prefill and decode time on the same GB10 8k workload versus `0544cd7`.

**Architecture:** Quantize the shared input once and launch a fused gate/up projection returning the BF16 SwiGLU result. Feed it into the existing down projection; preserve the separate sequence for ineligible requests.

**Tech stack:** Rust, native SM121 CUDA MMA, Nsight Systems, release exact-ID benchmark.

**Spec:** `docs/superpowers/specs/2026-12-04-qwen35-nvfp4-gate-up-design.md`

## Global Constraints

NVFP4 only; batch one; 8,192 prompt IDs; 256 emitted IDs; seven speculative tokens. Preserve BF16 rounding and scalar-scale semantics. Exclude loading and warmup from phase timings.

## Review Focus

Distinct gate/up weights and scales; non-identical input divisors; BF16 rounding before and during SwiGLU; partial verifier and prompt chunks; FP8 MLP fallback.

### Task 1: Compare the kernels on GB10

- [x] Compare the current separate projections plus SwiGLU to a throwaway fused kernel on `K=5120,N=17408`, at 64 and eight rows. Use distinct weights and divisors, nonuniform activations and scales, and require byte equality.
- [x] Record CUDA-event medians outside the source tree. At `/tmp/opencode/nvfp4-8k-next.h0i2W6/probe.log`, four warps at 64 rows measured 0.425 ms vs 0.599 ms; eight warps at eight rows measured 0.412 ms vs 0.417 ms. The latter is a small kernel-level signal, not proof of a decode win.

### Task 2: Integrate and verify the fused path

- [ ] In `crates/bare-model/src/qwen35/weights.rs`, compare the normal engine layout's fused BF16 output byte-for-byte to two projections plus SwiGLU at 64 and eight rows with unequal weight divisors. Cover fallback at 7 and 63 rows, unequal input divisors and FP8.
- [ ] In `crates/bare-cuda/kernels/qwen35.cu`, specialize `qwen35_nvfp4_gate_up` on the two measured geometries. Use one token tile per warp and unroll two stripes. Preserve the existing quantization and BF16 SwiGLU sequence.
- [ ] In `crates/bare-cuda/src/qwen35_kernels.rs`, load the symbol and launch via the existing quantizer and stream. In `crates/bare-model/src/qwen35/engine.rs`, dispatch in `Chunk::mlp` only for `reuse_gate_input`, two NVFP4 weight descriptors, supported shapes and required pointer alignment. Pass separate weight global divisors; send the output to the existing down projection.
- [ ] Run the new device comparison, pinned Qwen parity and DFlash2 rejection/budget tests, workspace tests and Clippy. Require no differing bytes or test failures.

### Task 3: Measure through the normal generation loop

- [ ] Build an independent release binary; use `/tmp/opencode/nvfp4-8k-pass/final/new` as immutable baseline. Lock the GPU and alternate `A/B`, `B/A`, `A/B` on the same 8,192-ID file with DFlash2 and `--max-mem-gb 64`.
- [ ] Compare all outputs, proposal counts, prefill and decode medians and ranges. If decode is within noise, collect more pairs before claiming an improvement; if no repeatable win is found, don't ship under this acceptance criterion. Record a winner in `recipes/qwen3.8-27b-nvfp4.md`.
