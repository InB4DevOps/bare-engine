# Qwen target projection layout implementation plan

> **For agentic workers:** Use `executing-plans` for native implementation; keep the independent whole-change review.

**Goal:** Bring the measured GB10 single-sequence target-only decode improvement into `feature/qwen3.8_27B`, gated on long-context prefill and numerical parity.

**Architecture:** Reorder FP8 and packed NVFP4 target matrix bytes during upload. Each 128-byte device fragment holds the next 16 bytes from each of eight output rows. Weight scales stay in checkpoint order. Only kernels that consume this representation change their addressing.

**Tech stack:** Rust loader, CUDA SM121a, existing Qwen exact-ID and projection fixtures.

**Spec:** Weights-only experiment and acceptance criteria from the current session; baseline and parity fixtures in `recipes/qwen3.8-27b-nvfp4.md`.

## Global constraints

- One sequence, pinned Qwen checkpoint, same greedy IDs and logits. No MTP benchmarks.
- Preserve the low-level row-major projection interface and other model backends.
- Bound staging memory, preserve arena offsets, and do not retain a second device copy.

## Review focus

The vocabulary projection uses a separate call site. Shared target weights must have a consistent layout across callers. The last upload chunk can be short. Scale tensors are not packed weights. Public kernel tests pass weights in checkpoint order, including for non-tile-aligned output sizes.

## Tasks

- [ ] **Prefill gate:** Finish the existing 128–65,536 token sweep. Compare the 32k/64k medians and first IDs with matched target-only baselines. If a length regresses, repeat the comparison at equal capacity before deciding to integrate.
- [ ] **Test first:** In `crates/bare-model/src/qwen35/weights.rs`, check byte order over multiple eight-row tiles and the final upload chunk with distinct row/fragment bytes. In `crates/bare-cuda/tests/kbench.rs`, compare the repacked FP8 and NVFP4 paths against the existing frozen projection outputs. Keep the existing row-major cases.
- [ ] **Implement:** Mark projection matrices when binding them in `crates/bare-model/src/qwen35/weights.rs`; consume that designation in `engine.rs`. In `crates/bare-cuda/{src/qwen35_kernels.rs,kernels/qwen35.cu}`, distinguish interleaved weight addresses from row-major addresses without changing quantization, scale reads, or accumulation order. Use the interleaved path for target projections and the shared LM head.
- [ ] **Verify and review:** Run the frozen target logits and sequence parity tests on GB10 under the GPU lock, then compare release load times and three fresh target-only Rust/prose decode runs against stock. Run workspace tests and Clippy; obtain the requested independent review. Document timing boundaries, load cost, medians, and parity in the recipe before committing the integration.
