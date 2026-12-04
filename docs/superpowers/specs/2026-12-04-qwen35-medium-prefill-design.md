# Faster Qwen prefill at 8k and 16k on GB10

Reduce batch-one time through the first generated ID with the pinned NVFP4 target and DFlash2, starting from `b990098`. Compare exact 8,192- and 16,384-ID prompts on the same GB10. Keep a change only if median prefill improves at both lengths across three alternating baseline/candidate pairs, the same 256 IDs are emitted, and decode stays within observed run-to-run variation.

## Approaches

Profile the existing path first, rather than enlarging the 64-row chunk speculatively: projections, growing attention cost and drafter context processing respond to different changes. Compare the selected vLLM 0.34.0 backends and its SM121 specializations against Bare; distinguish ideas applicable to this dense model from code executed only for other quantization schemes, models or hardware. Optimize a measured bottleneck without changing model semantics.
