# Muse Glimmer: another 50% faster prefill from PR #47

## What counts as a win

Reduce the wait for the first prediction on GB10 by increasing uncached
Muse Glimmer 1.5 30B NVFP4 prefill throughput at least **50% over `9d6c725`**,
the 32-row implementation in PR #47. The earlier eight-row baseline does
not count. Each of the four 2,048-token cases must pass on its own with
identical greedy IDs. Screen shorter inputs for regressions. Longer-context
tuning, new model formats and changes to decode are out of scope.

| Case | PR #47 integrated run (tok/s) | Approximate goal (tok/s) |
|---|---:|---:|
| Target, prose | 171.81 | 257.72 |
| Target, Rust | 171.84 | 257.76 |
| DFlash-2 auto, prose | 166.83 | 250.25 |
| DFlash-2 auto, Rust | 167.01 | 250.52 |

These are planning estimates. Use fresh paired measurements for acceptance.

## Approaches

Profile `9d6c725` first. The original profile predates its integer Tensor
Core kernels. Measure all three approaches separately against `9d6c725`:

1. **Wider integer MLP.** Test 64 and 128 real rows per tile. Share packed
   weight loads across more prompt rows; simply issuing extra `mma32`
   launches is a control, not the optimization. Keep other projections and
   attention on the existing math. Wider tiles cost scratch space, can spill
   registers and can delay cancellation.
2. **Optimize the 32-row path.** Test sharing KV reads across query heads,
   reusing unpacked weights in BF16 projections, and skipping unused
   intermediate output projections and host logits transfers. The chat
   loop currently requests a prediction for each chunk but consumes only
   the last one. Measure individual contributions; the benefit is limited
   by the time still spent in the MLP.
3. **Combine** the fastest compatible exact changes. This is the preferred
   route if neither independent approach meets the goal. Measure the combined
   result directly because the savings can overlap. Prefer the simpler,
   more responsive path when results are within run-to-run variation.

Keep experimental switches out of production. The implementer chooses
kernel geometry, staging, fusion and dispatch cutoffs from measurements.
Native block-scaled FP4 previously changed IDs; retain the per-group
integer products, FP32 accumulation and reduction order, calibrated
activation quantization, BF16 KV and packed checkpoint weights.

## Integration and cancellation

- Keep decode and verification widths 1–8 and exact short tails. Never
  write padding into either cache. Size local target rings for
  `min(max_seq_len, 2048 + largest_concurrent_write - 1)` and preserve
  absolute positions, global attention, sliding windows and all five
  assistant taps. Check target and assistant buffer sizes and launch
  arithmetic before use; include allocations in the 64 GB budget.
- Keep the public `prefill` prediction and logits contract. Only internal
  non-final chunks may omit logits. Preserve sampling, both stop tokens,
  prefix extension, pending prediction invalidation and reset on error.
- Allow chunks up to 128 tokens if needed. Check cancellation between
  chunks, emit progress only for completed GPU work, and leave the engine
  reusable after cancellation. Avoid queuing the whole prompt ahead of
  those checks. Prefer narrower chunks if they meet the throughput gate.
  In a separate loaded-backend probe, request cancellation just after a
  chunk starts at early, middle and late positions of a 2K prompt. Report
  median and worst observed time from request to return, including GPU
  drain, for baseline and candidate in both modes. Confirm the committed
  prefix matches reported progress and the next request is correct.

## Measurement and acceptance

- Reuse the two frozen PR #47 chat inputs and the same official target
  (`10be8b0`) and assistant (`29586ef`) revisions. Hold the template date
  at `2026-12-19` for both arms. Use `--reasoning-effort low --temperature 0
  --max-tokens 256 --max-seq-len 33024 --max-mem-gb 64` with no drafter or
  with the matching assistant in auto mode. Require zero reuse.
- Use separate, labeled release binaries and clean build directories.
  Check embedded CUDA modules against fresh compilations of each source
  revision, including headers, flags and `sm_121a`. Serialize GPU work
  under `/tmp/bare-gpu.lock`. Record revisions, build hashes and raw times.
- Screen all three approaches on the four cases. For the production
  finalist use at least three alternating baseline/candidate pairs per
  case in fresh, uninstrumented `bare chat` processes. Require
  `median(candidate tok/s) / median(baseline tok/s) >= 1.50` using
  `2,048 / (TTFT - queued time)` in seconds. Report visible TTFT, decode
  throughput, assistant acceptance and memory separately. No moving work
  into decode, caching inputs or changing timing boundaries.
- In separate captures verify the rendered input arrays and compare all
  256 generated IDs per case, including hidden tokens and the first
  prediction, with `9d6c725` target-only. Verify the baseline assistant
  also matches. Record the first mismatch and reject any differing path.
  Repeat shorter probes at 256, 513 and 1,024 inputs with 64 outputs.
- Check kernel output parity, full logits around tile and window boundaries,
  assistant KV bytes across ring wrap, prefix extension, cancellation,
  reset and speculative continuation. Run checkpoint-backed Muse tests,
  workspace tests, strict Clippy, release build and pinned EXACT checks.
  Document the winning measurements in the recipe. If no path passes,
  report the best exact result and remaining bottleneck without promoting
  a failed candidate.
