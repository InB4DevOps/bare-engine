# Faster SoloSpec decode for long coding sessions on GB10

## Goal and scope

Speed up greedy generation after the first token in agentic coding turns
above 32K through a 256K context. Target this branch's pinned Unsloth
Qwen3.8-27B NVFP4 and NVIDIA SoloSpec adapter on one GB10. Preserve the
target's greedy tokens, including tool arguments, and the ability to reuse a
prefix after edits and tool responses. The user selected all three approaches
below, in order. Benchmark details and implementation choices are proposals.

Keep the existing single-sequence `--drafter solospec` interface. Sampling,
other drafters, prompt processing, model weights, context size, and tool
execution are out of scope. Do not truncate target history, approximate
verification, change cache precision, or count skipped prefill as faster decode.

## Approaches

1. **Exact attention.** Reduce time per draft and verification pass. This
   benefits novel code as well as repeated edits, but still reads the full
   history. Start here to establish a faster exact reference.
2. **Smarter proposals.** Reduce passes per emitted token or bypass a draft
   when earlier code predicts the continuation. Incorrect guesses waste a
   verification pass, so judge the trade-off on new code as well as copies.
3. **Sparse draft attention.** Read less history in the adapter pass. This
   can hurt proposals that depend on distant code. Only keep it where the
   saved time outweighs lost acceptance. Full verification remains mandatory.

Trial each against the best retained build, even if a previous trial loses.
Keep only measured wins and document negative results.

## Workload and measurement

Extend the existing exact-ID sweep or add a companion benchmark. Pin baseline
`d02e2d3` and the recipe's checkpoint revisions. Create deterministic,
tool-formatted histories from tracked source at that revision, with file reads,
search results, diffs and compiler/test diagnostics. Use distinct content
rather than cycling a short prompt. Include three endings: generating a new
implementation, editing previously seen code, and diagnosing a failure and
making a tool call. Use a fixed common history per length where practical.
Do not run generated commands. Freeze the rendered IDs, report their hashes
and actual lengths, and keep dialogue and tool boundaries intact when sizing.

Use 32,768 (control), 65,536, 131,072, 196,608 and 261,856 prompt tokens,
allowing a 256-token budget and 32 spare rows within 262,144. Test the tight
limit separately. Include a short Rust control and the previous synthetic
repeat as diagnostics. Inspect baseline completions for realistic behavior;
freeze any fixture corrections before comparisons. Include natural EOS.

Serialize release runs with `/tmp/bare-gpu.lock`. Warm both builds. A saved
prompt checkpoint may amortize repeated prefill if restored identically,
with correct history, logits, cleared counters and no prior generated suffix.
Validate replay against a cold run. Time only tokens after the first through
the last emitted token using the engine's decode interval. Use separate
profiling runs for draft, verification, attention and lookup time. Record
IDs, stop reason, decode time, trees, accepted nodes/tree, lookup hits and
adapter calls. Report per-case rates and the aggregate (total timed tokens
divided by total decode seconds) per length.

Screen trials at 64K and 128K. For retention compare three paired warmed
runs, alternating order, at affected lengths and controls. Compare medians
and ranges; repeat noisy borderline cases. Require a reproducible aggregate
improvement beyond run-to-run noise for the lengths enabled, no repeatable
regression above 2% at any tested length or on short controls, and disclose
individual workload trade-offs. Narrow dispatch or discard a losing trial.
Compare the combined build with the original across the full matrix.

## Implementation boundaries

**A — CUDA attention.** Profile `solo_prefix`, `solo_tail` and `solo_long`
in `bare-cuda`. The current grouped path shares FP8 loads for 32 queries
per tile, but a verifier starting at position modulo 256 above 224 falls
back to per-node scans. Trial grouping queries by their actual split width
at crossings, and tune KV reuse and conversion for the common path. For
example, two prefix launches may each own only heads at one width; write
every output once and resume the correct fourth partial for each node's
tail. Preserve the four partition boundaries per query, stripe order,
masking, FP32 reductions and rounding. Leave a correct fallback. Require
identical partials, final attention outputs, draft choices and counters.

**B — history proposals.** In `bare-model`'s `qwen35/engine/solo.rs`, compare
the current most-recent 16-ID match with ranking earlier continuations by
longer matching context and agreement. Trial shorter matches only with
corroborating evidence; fall back to the existing draft on low confidence.
Use bounded search work, deterministic ties and exact ID comparisons. Start
with the existing consumed history, avoiding mutable indexing unless profiling
justifies it. Preserve valid overlapping repeats, root plus 31 nodes, path
ordering, and the normal verifier and commit logic.

**C — sparse adapter.** Start with a fixed initial prefix and recent window
of complete stripes plus all current draft rows, skipping only the middle
of long contexts. Use original absolute positions and RoPE. Partition the
selected keys without double counting, handling empty ranges safely. Keep
the full resident cache and recurrent state; select sparsity explicitly only
for `Pass::Draft`. Verification must overwrite temporary draft rows and
attend densely along each node's true path. Use dense drafting at short
lengths, for overlapping windows and where sparsity fails the throughput
gate. Guard against non-finite scores and invalid proposals. Keep dispatch
correct across CUDA graph reuse and changes in prefix length.

For B and C, proposal counts and draft logits may change; only the full
target selects emitted tokens. Tune geometry, match thresholds, window
sizes and dispatch cutoffs on development cases, then check on held-out
coding turns. Prefer automatic position-based dispatch over new user flags.
Charge any extra persistent or scratch allocation to the memory plan and
verify fit under the 64 GiB profile.

## Correctness and delivery

Compare every emitted ID and EOS/length outcome to greedy target-only on
the same inputs. Add focused GPU checks for aligned and ragged stripes,
split crossings (including depth 31), sparse ranges and full-window parity.
Compare consumed-path target logits and the next step after forced rejection,
noncontiguous sibling selection, cancellation, reset, prefix continuation,
rewind and tight budgets. Confirm no rejected KV or history becomes live.
Test sampled fallback and both short and long positions in one engine.

Run relevant Rust and pinned GB10 parity tests, formatting and Clippy.
Update the Qwen3.8 recipe with reproducible commands, measured results,
acceptance trade-offs and limitations. The builder chooses the benchmark
file layout, profiling tools, kernel geometry and tuning parameters subject
to the gates above. If no variant wins, report the measured bottleneck and
retain only useful benchmark coverage and findings.
