# SoloSpec across BARE

Run Qwen3.8-27B NVFP4 chat in one process on GB10, with the same pinned NVIDIA
SoloSpec adapter and LiteTree files used by `run`, `serve` and local `bench`.
`bare chat <model> --drafter solospec[:dir]` streams through the existing
Qwen35 backend. History and system messages use its chat template. Greedy
turns can draft; sampled turns use the target. Thinking effort and visibility
remain independent settings.

## Approaches

An HTTP-only client would require a second process. A separate local generator
would duplicate model resolution, streaming and cancellation. Reusing the
backend gives both transports one source of per-generation counts.

Report SoloSpec separately from linear drafters: `55/217 nodes · 7 trees`
includes sibling alternatives. Distinguish a loaded drafter, sampled target-only
turns and greedy requests that never built a tree. Use optional fields in
usage and telemetry so older servers still work. Both the embedded and
attached monitors read the same snapshot. Benchmark totals count measured
iterations, excluding warmup. No kernel changes or cross-model comparisons.
