# Faster 32k generation on GB10

Improve both prefill and decode for batch-one Qwen3.8-27B NVFP4 with DFlash2 at 32,768 prompt IDs on `feature/qwen3.8_27B`. Baseline `41c8345` took 16.504 s through the first token and decoded at 59.976 tok/s. Warm vLLM 0.34.0 took 14.954 s and decoded at 61.629 tok/s. Use those as performance targets and use matched before/after runs to attribute improvements.

**Approaches.** Start with attention rather than retuning projections: in the baseline 32k trace, packed prompt attention took 5.901 s and verifier attention took 0.662 s during generation. Changing draft length or model precision would change the comparison. Tune prompt and verifier attention separately so gains and regressions are attributable.

Preserve the exact prompt, checkpoints, all 256 emitted IDs, and Bare's 223/223 draft counters. Check 16k for regressions and keep each A/B-tested optimization in its own commit. For the final 32k comparison, warm both engines with a complete matching generation, disable prefix reuse, and measure three runs per engine. Report prefill rate, request-to-first-token latency and the rate of the 255 subsequent tokens. Loading, warmup and cache reset are outside those intervals.
