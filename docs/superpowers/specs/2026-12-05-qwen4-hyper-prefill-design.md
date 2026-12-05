# GPU hyperconnections for tiled Qwen4 prefill

The approved next step after `aca7de3` is to move the two hyperconnection
reads and residual updates per transformer layer onto the GPU across a tile.
Each read normalizes four residual streams, computes down/up mixing and
injection projections, and returns the mixed attention or MLP input. Keep the
intermediate tensors and injection gates on the GPU. Preserve PLE order,
scalar decode, the FP32 reduction order and the BF16 rounding boundaries.

## Approaches

Batching only the dense projections would still transfer each intermediate.
Changing to a new GEMM would make numerical differences harder to isolate.
Use tile-wide operations with the existing warp dot product first. Verify
all logits before and after the next decode step, then time the existing
8192+128 workload against 232.759 s at 128 GiB and hash `fcc25c5cc2b5c325`.
