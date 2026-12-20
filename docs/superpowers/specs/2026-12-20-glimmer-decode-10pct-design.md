# Glimmer: another 10% in visible prose decode on GB10

## What counts

Speed up single-user Muse Glimmer 1.5 30B NVFP4 chat with the official
NVFP4 DFlash-2 assistant. Compare against `f017472` (includes #49 and #50),
not the earlier baseline of #50. No adapter in either benchmark arm.
Target at least 1.10 times the fresh baseline's sustained visible tokens/s
**in each of EXACT and FAST separately**. Report each result even if only
one meets the threshold. Prior rates of 26.99 and 29.92 tok/s are estimates
for planning, not the new controls. Faster prefill, shorter reasoning,
different text or a switch from EXACT to FAST cannot count toward the gain.

## Approaches

The user chose to pursue both paths below. Keep independently measurable
changes so that one can be dropped if it costs more time than it saves.

1. **Reduce time per step.** At the old EXACT acceptance rate, 99.70 ms
   needs to become at most 90.63 ms. Profile the merged release in both
   modes. Attribute time to settling the old tree, drafting, target
   projections, attention, the output head and synchronization. The previous
   hotspot was the 16-row target MLP; FAST uses different arithmetic, so
   prefer shared work where the new profiles justify it. Investigate reuse
   of packed inputs across output channels and avoiding intermediate memory
   traffic in projection and winner selection. Compare rotating weight sets
   as well as end-to-end runs. Preserve each mode's rounding, precision and
   reduction order. Keep the existing fallback for unsupported geometries.
2. **Increase correct tokens per step.** At unchanged cost, the old EXACT
   workload needs 2.96 visible tokens/step instead of 2.69. The assistant
   already builds a best-first tree of up to 15 proposals from 16 candidates
   at each depth. Measure misses due to candidate coverage separately from
   misses due to tree selection. Test whether allocating the tree differently
   based on uncertainty or widening the candidate pool before parent scoring
   increases accepted prefix length enough to pay for its GPU cost.
   First reproduce the stock tree and round counts from recorded scores;
   use replay only for screening. Evaluate survivors through the actual
   `Draft::propose` → `draft_tree` → `score` path. Keep the 16-row target
   tile, bounded scratch, graph replay, explicit linear draft settings and
   target verification of every emitted token. Avoid extra host round trips.

Combine the best compatible candidates and compare with each arm alone.
The relevant relation is visible tokens per step divided by seconds per
step; a gain in either factor is insufficient if the other erases it.
Simple global score-temperature tuning and prompt lookup previously failed
to generalize. Replacing or retraining weights, reducing precision, fitting
to benchmark answers and changing sampling or stopping rules are out of scope.
Kernel layouts, selector formulas, instrumentation and experiment order
are implementation decisions guided by measured costs.

## Measurement and correctness

- Freeze the existing five prompts (hotel story, piano dialogue, seaside
  description, tree-water explanation, 2,048-input-token technical essay)
  before tuning. Preserve prompt bytes and hashes in the benchmark record.
  Reserve the fishing boat, bus stop, forest and snowflake prompts for a
  generalization check. Report their aggregate separately; reject repeatable
  regressions there or in a primary workload. Do not select by prompt identity.
  The prior GB10 harness is `/tmp/opencode/prose-effc7ed/holdout.py`
  (imports `bench.py`). Its nine prompts, serialized with Python
  `json.dumps(prompts, sort_keys=True).encode()`, have SHA-256
  `a1c0da7f0992528bac9d3367912025bc7a27c1fbb912159c125d992d5563375c`.
- Use identical target `10be8b0` and assistant `29586ef`, temperature 0,
  low reasoning effort, fixed template date `2026-12-19`, 384 generation
  token cap, 33,024 context, 64 GiB limit and uncached fresh processes.
  Run under the GPU lock, paired A/B then B/A per prompt per mode, with
  identical timestamp instrumentation. Compare all input and generated IDs
  against the same-mode control, including reasoning and termination.
- Time from the answer marker to the last visible token, excluding any
  terminal control token. Divide total visible tokens by summed durations,
  not the mean of per-prompt speeds. Report paired gains, absolute rates,
  steps, actual draft rounds, acceptance and time per step. Count terminal
  target-only steps separately. Repeat inconclusive pairs in opposite
  orders and include all valid results. Confirm gains on held-out prompts
  before retaining a proposal change. If the threshold is missed, report
  the shortfall and measured bottleneck rather than extrapolating a win.
- Use separate source-labelled build directories. Check Cargo tracking of
  CUDA dependencies, transitive headers, environment, flags and toolchain.
  Independently compile every `sm_121a` module and match embedded bytes in
  each actual executable before GPU use. Rebuild and relink on any mismatch.
- Verify changed kernels against independent references, including all
  affected widths and split inputs. For changes to proposals, test branch
  settlement, reset, capacity, ring wrap, greedy and seeded sampling parity
  against the target, and unchanged explicit draft settings. Check adapter
  compatibility separately from performance. Require workspace tests,
  strict all-target Clippy and unchanged pinned reference hashes. Keep only
  validated changes; distinguish experimental results from release results.
