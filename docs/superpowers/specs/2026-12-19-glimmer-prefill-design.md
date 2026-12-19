# Muse Glimmer: faster uncached prefill through 2K

## Goal and constraints

On the GB10, raise Muse Glimmer 1.5 30B NVFP4 prefill throughput by **at
least 50%** versus `19bd825`, with **identical greedy token IDs**. Start at
2,048 input tokens including the template. Measure prose and Rust separately,
both target-only and with the matching DFlash-2 assistant in auto mode. Each
of the four cases must pass on its own. Also check shorter prompts for
regressions. Longer-context tuning, model changes and approximate modes are
out of scope.

The first standalone `bare chat` measurements, in tokens/s, are:

| 2K input | Target | Target × 1.5 | DFlash-2 | DFlash-2 × 1.5 |
|---|---:|---:|---:|---:|
| Prose | 90.37 | 135.56 | 88.71 | 133.06 |
| Rust | 90.22 | 135.32 | 88.71 | 133.06 |

These are planning estimates. Use paired measurements for the final verdict.
Keep the official packed weights, activation scaling, BF16 KV, assistant
context, both stop tokens, resident-prefix behavior and 64 GB memory limit.
Do not count cached prompts or time moved from prefill into decode as gains.

## Approaches

`MuseGlimmerEngine::run` currently runs all 52 layers for eight rows at a
time. On the profiled 2K prose prefill with the assistant, the DP4A MLP
projections took 63.35% of GPU kernel time, the other eight-row projections
22.24%, and attention 9.75%. Attention alone cannot deliver the target.

Benchmark all three as separate experiments. Keep the prototypes outside
the branch and report the numbers before deciding what to integrate.

1. **Wider exact batches first.** Test 16 and 32 rows, reusing packed
   weights across more input rows. Keep the existing per-row accumulation
   order. Larger tiles can increase register pressure; test 64 or 128 only
   if measurements justify widening the current 32-token chat chunk.
2. **Tensor Core projections.** Evaluate native block-scaled NVFP4 MLP
   operations. They may change rounding. Reject any path that changes a
   generated ID. For an exact alternative, evaluate integer dot products
   inside each 16-element scale group, followed by the current FP32 scale,
   accumulation and reduction order. Compare against the eight-row path
   before integrating. Do not spend a performance win on lower precision.
3. **Combine changes.** Measure the best compatible projection and
   tile choices together. Only optimize causal attention if the new profile
   warrants it. Report mismatches even for rejected experiments.
   Prefer the simplest passing configuration. If none meets
   both gates, report the best exact result and remaining bottleneck.

## Integration boundaries

Use a distinct prefill dispatch. Leave decode and verification widths 1–8
alone and retain them for short tails and reference comparisons. Size
scratch and sliding KV rings for the largest concurrent prefill write so
the first query retains its entire window. Preserve global attention,
RoPE positions, cancellation and progress, cache reset and reuse. Project
all five assistant tap streams in order, splitting them into existing
eight-row assistant tiles if useful. Include new buffers in the arena and
memory checks. Kernel layout, launch geometry and dispatch cutoffs are
implementation choices to settle by measurement.

## Acceptance

- Pin the same official checkpoints and tokenizer as the decode benchmark.
  Freeze the two original 2K chat inputs, template date, effort `low`,
  temperature 0, `--max-seq-len 33024 --max-mem-gb 64`, and 256 output
  tokens. Check rendered input IDs before comparing. Record full generated
  ID arrays from `19bd825` target-only and compare every candidate and
  assistant run against those arrays, including the first prediction and
  hidden tokens. Check length and stop behavior. Fail on the first mismatch;
  neither a visible transcript nor a hash alone is sufficient.
- Time uninstrumented release `bare chat` under the GPU lock, fresh process,
  zero reused tokens, at least three alternating baseline/candidate pairs
  per case. Compare median input tokens/s using the same prefill interval
  as before (displayed TTFT minus queued time); report raw times, visible
  TTFT and decode throughput separately. Use separate ID capture runs if
  needed. Record reproducible inputs, commands and results.
- Check short and non-aligned lengths, tile boundaries, the 2,048-token
  window crossing, prefix extension, reset, cancellation and DFlash-2
  continuation. Compare greedy IDs with the original path; test kernel
  outputs against reference math. Run checkpoint-backed tests, workspace
  tests, release build and strict Clippy before committing a winner to
  `feature/glimmer15`.
