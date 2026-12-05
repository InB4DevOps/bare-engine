# Match compiled vLLM throughput at 8k and 16k on GB10

The measured comparison is batch one, the pinned Qwen3.8-27B NVFP4 target and
BF16 DFlash2, seven draft candidates, pre-tokenized inputs, no reusable prefix,
256 emitted IDs, and 255 timed after the first. Keep the 64 GB cap for Bare.
Measure prefill through the first token; exclude model loading and warmup.
Use three alternating before/after pairs for the final candidate and compare
all IDs and Bare's accepted/proposed counters. Record every A/B optimization
in its own commit; revert rejected variants without deleting their results.

| Prompt | Compiled vLLM prefill | Compiled vLLM decode |
|---|---:|---:|
| 8,192 | 2.954 s | 65.49 tok/s |
| 16,384 | 6.425 s | 64.75 tok/s |

Same-checkpoint vLLM and prompt/output JSONs: `/tmp/opencode/qwen-review-bench/`.
Paired runner and results: `/tmp/opencode/nvfp4-8k-next.h0i2W6/`.

| Experiment | Observation | Decision |
|---|---|---|
| `08d1324`, shared gate/up activation | Prefill improved; decode won 4/9 pairs | Retain fusion, change verifier geometry |
| `7b3496b`, transposed verifier | 9/9 8k pairs faster in both phases; 16k 45.35 s and 45.72 tok/s vs 47.56 s and 45.32 | Retain |
| `11af561`, 512-token chunk | 8k 18.68 → 16.54 s, 16k 45.39 → 40.50 s | Retain |
| `421c76c`, MMA grouped attention | Same output IDs, 16k acceptance changed to 222/224 | Reverted (`4cdedce`) |
| `30c8d2a`, batch draft vocabulary projection | 8k 48.53 → 60.13 tok/s, 16k 45.65 → 56.34 | Retain |
| `1036bb3`, reuse verified winners/logits | 8k 60.01 → 61.24 tok/s, 16k 56.34 → 57.03 | Retain |
| `3aef0e9`, device argmax on unpadded vocabulary | 8k 61.20 → 62.20 tok/s, 16k 56.87 → 58.20 | Retain |
| `eaf847b`, double-buffered FP8 prefill | 8k FP8 kernel time 6.460 → 1.452 s | Retain |
| `062464e`, triple-buffered FP8 prefill | 8k FP8 kernel time 1.452 → 1.295 s; exact BF16/F32 probe across seven shapes | Retain |

Remaining independent work: grouped causal attention at long context, tiled
NVFP4 prompt GEMMs, smaller FP8 decode GEMMs, BF16 draft backbone, and GDN
prefill kernels. Measure each through generation and remeasure the integrated
build at both lengths before claiming that any target has been met.
