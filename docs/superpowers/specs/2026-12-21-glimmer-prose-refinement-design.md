# Faster visible Glimmer prose on GB10

The goal is at least 10% more visible prose tokens per second **in each of
EXACT and FAST** over upstream `d3e6b51`. Generating different text, hiding
reasoning time in the answer metric or changing the numeric contract is a
failure. The three experiments below were selected together. Test each on
its own first; combine only measured wins. Smaller repeatable wins are worth
reporting separately if we miss the goal.

## Approaches

1. **Condition a second DFlash-2 pass on its first choice.** On historical
   primary prompts, 241/266 proposals with first-choice probability at least
   0.8 got token one right, but 124 then missed at token two or three.
   My initial gate is `rows >= 2 && prob[1] >= 0.8` on automatic trees only.
   Re-embed the anchor and that first choice followed by masks. Reuse the
   same speculative assistant slots, preserving committed KV. Retain the
   first edge, then grow descendants from row one using the second pass at
   their original depths. Keep the 16-row cap, ancestry and target checks.
   This sacrifices alternative first tokens and may put the assistant
   outside its training distribution. Charge the confidence read, second
   graph and any extra synchronization to decode. Reject if fewer steps
   cannot cover the cost; do not infer a speedup from acceptance alone.
2. **Lossless scale packing.** The 52 target MLPs read 11.66 GB of weights
   and scales per verification step. Try per-matrix 31-entry E4M3 byte
   dictionaries with five-bit indices and an escape to exact bytes. Measure
   metadata, exceptions and decode work against an optimistic 2.5–2.7%
   overall gain. Check all 156 scale tensors byte for byte, including
   outliers. Reject if a cheaper optimistic reader already loses, or if
   exact recovery, bounded memory or end-to-end gains fail.
3. **MLP layout.** Test grouping adjacent output rows by input stripe so a
   warp or TMA tile reads adjacent sectors. Permute bytes at load, never the
   order of dot products, reduction, scaling or rounding. Compare original
   and striped reads at both real projection shapes, then measure any wins
   with packing separately. Measure load time and peak memory too. Layout
   and encoding details are the builder's call; the two modes need not use
   the same implementation.

## Boundaries and checks

Use the existing Rust/CUDA graph path, official assistant and unchanged
16-row target tile. No training, changes to checkpoints, precision, KV
format, template, sampling, stopping or explicit linear drafts. Preserve
lookup, adapter, prefill, mode changes, shortlist invalidation, partial
tiles and ring wrap. No per-token allocation. Account for all additional
storage under the memory guard; prefer in-place repacking or small bounded
scratch and keep the original path for unsupported layouts. Maintain the
canonical prefill view, including when switching modes. Require bitwise
projection checks and same-mode token parity, not cross-mode equality.

Use isolated, source-labelled Cargo exports and targets, verify transitive
headers, architecture and flags, independently recompile every module and
check the executable's embedded bytes before GPU work. Time one workload
at a time on GB10. Use the existing frozen five primary and four held-out
prompts, no adapter, greedy low effort, 2026-12-19 template date, 384-token
cap, 33,024 context and 64 GiB limit. Time from answer marker to last
visible token, excluding stop tokens, prefill and reasoning. Prompts without
visible text count for parity only. Compare full input and generated IDs
against the same-mode control. Track steps, accepted tokens, draft calls
and elapsed time. Use pooled tokens / pooled seconds and individual prompt
results. Screen cheaply before balanced AB/BA repeats; confirm gains across
both orders and reject repeatable prompt regressions. Apply the 10% goal to
each mode's primary pool. Require a positive held-out result per mode for
confirmation and report its magnitude independently. Run workspace and
checkpoint tests plus separate
adapter parity for retained changes. Discard experimental paths that lose.
