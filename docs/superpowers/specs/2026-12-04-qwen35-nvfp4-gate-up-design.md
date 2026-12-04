# Fused NVFP4 gate and up projections at 8k

Improve both prefill and DFlash2 decode over `0544cd7` on GB10 for the 8,192-ID benchmark. Compute the two MLP projections together only when their input quantization is identical. Reuse the activation fragment, keep independent accumulators and weight scales, round both projections to BF16, and apply the existing SwiGLU rounding sequence.

## Approaches

Fusing just SwiGLU with down-input quantization would address little of the measured time. The approved experiment instead combines gate and up at 64 prompt rows and eight verifier rows, measuring these shapes separately. All other shapes and incompatible input scales use the existing path. No new checkpoint layout, scratch allocation, or dependency is required.

## Acceptance

Require exact activation bytes against the separate kernels and exact 256-token output and draft acceptance on the real checkpoint. Compare three alternating baseline/candidate pairs using the same prompt and memory settings. Ship only a repeatable improvement in both phases; report inconclusive decode results as such.
