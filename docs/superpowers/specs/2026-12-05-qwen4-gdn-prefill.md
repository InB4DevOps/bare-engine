# Batch Gated DeltaNet input projections in Qwen4 prefill

The selected next optimization is the four dense projections (`qkv`, `a`,
`b`, `z`) in each of the 30 Gated DeltaNet layers. They depend on the input
of the layer, not on its recurrent state. Across an existing tile of up to
16 tokens, gather those inputs, run the four projections and then consume
the results in position order. PLE history, convolution, recurrent matrices
and output gating must advance exactly as in the tokenwise reference.

## Approaches

Batching these inputs is narrower than changing every dense projection to
a new GEMM. Use the same FP32 warp dot/reduction order and BF16 result as
scalar `q4_dense`. Reuse weights across tokens without repacking them or
changing decode. Group the four projections into a single launch, upload
one tile and download its results once. Existing bounded scratch is large
enough. Keep scalar execution for a single token and for verification.

Use the preceding `3d0326c` build for performance comparison. Verify partial
and full tiles, prompt logits, next-token state, the broader teacher-forced
trace and the same 8K+128 output hash. Report measured prefill and decode
at 64 and 128 GiB. SGLang release parity is independent of this change.
