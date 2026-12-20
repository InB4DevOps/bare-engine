# Glimmer prose decode on GB10 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver at least 1.10× sustained visible prose throughput over `f017472` in each of EXACT and FAST, with identical same-mode output IDs.

**Architecture:** Measure the cost and useful output of each DFlash-2 step separately. Optimize 16-row execution and proposal selection independently, then measure their interaction on the same captured GPU graph path. Ship only changes that survive end-to-end testing.

**Tech Stack:** Rust, CUDA Driver API, NVCC (`sm_121a`), Nsight Systems, Python 3, GB10.

**Spec:** [Approved design](../specs/2026-12-20-glimmer-decode-10pct-design.md)

## Global Constraints

- Fixed NVFP4 target `10be8b0`, assistant `29586ef`, `--drafter dflash2`, no adapter for timing. No weight, precision, arithmetic-order, sampling or stop-rule changes.
- Greedy, low effort, `2026-12-19` template, 384 generation tokens, 33,024 context, 64 GiB limit. One fresh uncached process per prompt. Five primary and four held-out prompts per spec.
- Serialize GPU work under `/tmp/bare-gpu.lock`. Use isolated source-labelled targets. Before running any binary, check Cargo input tracking and compare every embedded module against fresh NVCC output including transitive headers, flags, tools and architecture. Force clean rebuild and relink on mismatch.
- Keep the 16-row target tile, bounded scratch, graph replay, linear draft settings and target verification. No prompt-specific dispatch, extra host synchronization or changes to reference pins.

## Review Focus

1. A final target-only step and an answer crossing a draft boundary must not inflate visible throughput.
2. Different gate/up scales must use different packed inputs even on a shared-input fast path.
3. Distinct BF16 logits can tie after soft-capping; the smallest vocabulary ID must win.
4. Invalid scores, skipped vocabulary regions and explicit draft lengths must not corrupt tree ancestry.
5. A rejected sibling near ring wrap, reset or capacity must not contaminate the next decode.

---

### Task 1: Establish a fresh control and a trustworthy timer

**Files:** Under `R=/tmp/opencode/glimmer-f017472`, adapt `job.py`, `bench.py`, `holdout.py`, `compare.py` and `verify_multi.py` from `/tmp/opencode/prose-effc7ed/`. Create `test_measure.py`, `prompts.json` and `results.md` there. Instrument only snapshot copies of `crates/bare-cli/src/muse_glimmer_cli.rs` and `crates/bare-model/src/muse_glimmer/engine.rs`.

**Interfaces:** `measure(data: dict) -> dict` returns `n, sec, steps, draft_rounds, target_only, accepted, proposed, per, ms, tps`. `compare(mode: str, out: str, label: str, count: int) -> float` returns the ratio of aggregate rates for one prompt set. Preserve `bench.py build LABEL` and `bench.py bench LABELS NAMES MODE COUNT OUT`; `all` always means only `story,dialogue,creative,explain,essay`.

- [ ] Write `test_measure.py` using a synthetic trace with short elapsed gaps, terminal control ID, answer marker and one target-only step. Require `assert (m["n"], m["steps"], m["draft_rounds"]) == (3, 2, 1)` for two visible tokens from one draft and one from the last step. Require `assert abs(m["sec"] - .025) < 1e-9` for a 25 ms visible span.
- [ ] Add `test_crossing_marker` where the first visible token reuses the marker's tile and the terminal control requires a new step. With cumulative verification counts `[1, 1, 2, 3]` at marker, visible tokens and control, require `assert (m["n"], m["steps"]) == (2, 1)`.
- [ ] Run `python3 -m unittest test_measure` in `R`. Expect the old 30 ms gap heuristic to fail.
- [ ] In both snapshots record cumulative counts per emission, incrementing verification on successful `verify_tile`, assistant calls on `draft`, and target-only steps on `!wide`. Keep lookup separate: `dflash2_rounds()` includes multirow lookup. Count deltas from the answer marker to the last visible token. Require zero cache hits and matching full input/output IDs.
- [ ] Rerun `python3 -m unittest test_measure`; require PASS.
- [ ] Freeze the nine prompts, check the spec digest, export `git archive f017472` and validate all exported blobs. Remove old hard-coded trace references and the 1.5× threshold. Use fresh experiment IDs; reject reused traces with mismatched source, executable, flags or prompt hashes.
- [ ] Run `python3 scripts/test_cuda_build.py` from the checkout. Build `trace-stock` from the export and verify it with the independent compiler and ELF checks in `/tmp/opencode/glimmer-edit-c3dfca9/check.py`. Apply the same gate to all later debug, release, probe and test executables.
- [ ] Run `python3 "$R/bench.py" bench trace-stock all "$mode" 1 control` for `exact` and `fast` on the five primary prompts. Profile a separate story run with `profile` instead of `bench`. Record step time, accepted tokens, and GPU time for settle, draft, MLP, attention, head and synchronization. Never mix profiler timings into speed claims. Save control metadata in `R/results.md`.

### Task 2: Reduce verification cost without changing arithmetic

**Files:** `crates/bare-cuda/kernels/{muse_glimmer_dp4a.cuh,muse_glimmer_decode.cuh,muse_glimmer_fast.cuh}`, `crates/bare-cuda/src/muse_glimmer_kernels.rs`, `crates/bare-cuda/tests/muse_glimmer.rs`; adapt `R/micro.py` and `R/stream.py` from the prior harness.

**Interfaces:** Keep `MuseGlimmerKernels::gate_up(&self, s: &CudaStream, m: GateUp, rows: u32) -> Result<(), CudaError>` and `winners(&self, s: &CudaStream, x: u64, out: u64, n: u32, rows: u32) -> Result<(), CudaError>`. Produce a `trace-kernel` build with stock proposals.

- [ ] Extend `muse_glimmer_fused_kernels_match_separate_launches_at_every_width` to compare equal and distinct input pointers against independent BF16 output bytes: `assert_eq!(got_bytes, reference_bytes, "rows={rows}, shared={shared}")`. Add `muse_glimmer_winners_breaks_capped_ties` with large positive BF16 values at IDs 1025 and 3 that both cap to 20, and `assert_eq!(winner, 3)`. Verify sensitivity with deliberate pointer alias and raw-argmax mutations in disposable snapshots.
- [ ] Set a failing time budget from the control profile: `assert candidate_step_ms <= control_step_ms / 1.10` at constant acceptance. Measure rotating matrices rather than one hot buffer. Keep per-mode deficits for Task 3 even when only partial speedups are possible.
- [ ] In separate snapshots test a shared-input `gate_up<16>` specialization dispatching once on `m.x[0] == m.x[1]`, then cooperative staging of packed activation stripes across warps. Preserve split inputs, per-lane group order, existing SwiGLU rounding and all other geometries' fallbacks.
- [ ] For FAST evaluate reuse in `fast_gate_up` with its existing MMA accumulation sequence. Compare output bytes with stock for every supported width and measure each change against stock before combining.
- [ ] Measure an independent `winners` variant using warp-local `(soft_cap(value), lowest_id)` reductions and one shared result per warp. Preserve raw head output for sampling. Reject extra complexity if the profile or measured savings are negligible.
- [ ] Build `cargo test --locked -p bare-cuda --test muse_glimmer --no-run --message-format=json`; verify then run the test executable with `--test-threads=1`. Require zero failures. Compare primary traces in both modes; require unchanged proposal counts and IDs. Commit only independently beneficial verified variants as `perf(muse): reduce Glimmer verification cost`.

### Task 3: Increase accepted prefixes within the same tile

**Files:** Adapt `R/probe.py`, `R/sim.py`, `R/sim.cpp`; edit `crates/bare-cuda/kernels/muse_glimmer_decode.cuh`, `crates/bare-cuda/src/muse_glimmer_kernels.rs`, `crates/bare-model/src/muse_glimmer/engine/draft.rs` and `crates/bare-cuda/tests/muse_glimmer.rs` only for surviving policies.

**Interfaces:** Keep `Draft::propose(&self, e: &MuseGlimmerEngine) -> Result<(), CudaError>` and the `Step` layout. `replay(trace: dict, candidates: int, policy: str) -> dict` in `R/sim.py` returns `trees, steps, coverage_misses, selection_misses`. Build `trace-policy` on stock kernels and `trace-both` on Task 2 survivors.

- [ ] Capture ordered trees, candidate scores and target prefixes in a probe-only snapshot. For both modes require `assert replay(d, 16, "stock")["trees"] == d["trees"]` and exact visible step counts before evaluating any new policy. Separate missing gold tokens from missed branches. Compute `required_steps = floor(control_seconds / (1.10 * candidate_seconds_per_step))` for each mode.
- [ ] Test uncertainty-based allocation by ranking children with parent path probability times normalized conditional probability, adjusting the latter's temperature by the top-two score margin. Separately screen 32 candidates before parent scoring, retaining 15 proposals. Charge additional selection time to the candidate. Drop policies that do not reduce predicted total time on primary traces. Do not tune against held-out answers.
- [ ] For survivors add `muse_glimmer_tree_matches_reference` checking `assert_eq!(gpu_ids, reference_ids)` and `assert_eq!(gpu_parents, reference_parents)` against a small independent best-first tree with ties, invalid scores and gap remapping. Check `chain` 1 through 15 against the stock linear path. Run the verified CUDA test executable filtered to that name and require the new policy fixture to fail on stock before changing production dispatch.
- [ ] Implement the best surviving policy only for automatic trees. Preserve stock top-16 and `.7f` on explicit chains. If widening wins, use Glimmer-local bounded scratch and a dedicated wider selection path; leave other model families' `topk16` unchanged. Rerun tree tests and the model tests from Task 4. Require passing parity and actual paired speedups on primary and reserved prompts. Commit accepted changes as `perf(muse): improve DFlash-2 proposal selection`.

### Task 4: Validate release behavior and the 10% claim

**Files:** `R/results.md`, `R/compare.py`, `crates/bare-model/tests/muse_glimmer.rs`, `crates/bare-model/src/muse_glimmer/{engine.rs,engine/draft.rs,prefill.rs}` (existing checkpoint tests).

**Interfaces:** Consume Task 1 traces with labels from Tasks 2–3. Return a per-mode report with release hashes, complete per-prompt outcomes and `ratio >= 1.10` evaluated without rounding.

- [ ] Build `cargo test --workspace --locked --no-run --message-format=json` and `cargo build --release --locked --bin bare` from the final uninstrumented tree. Verify all embedded kernels and run each workspace test executable under the GPU lock. Require zero failures.
- [ ] Run verified model test executables with `--ignored --test-threads=1 muse_glimmer`. Check that `muse_glimmer_settles_verified_branches` and `muse_glimmer_dflash_matches_target_through_reset_and_capacity` both run and pass, along with wide prefill, greedy, seeded sampling and both-mode losslessness. Run `--ignored muse_adapter_target_parity` separately with the adapter. Clear the adapter for all timings.
- [ ] Run `cargo clippy --workspace --all-targets --locked -- -D warnings`, `git diff --check` and `python3 scripts/bare_reference.py --model /tmp/opencode/mg-qwen4 check --bare "$release"` with `BARE_REF_LORA_HERMES=/tmp/opencode/q38-dec4/hermes-23d0a25`. Require clean diagnostics and 21/21 unchanged pins.
- [ ] Run `python3 "$R/bench.py" bench "trace-stock,$label" all "$mode" 2 "$out"` for each retained arm and combination in each mode. Alternate A/B then B/A per prompt. Repeat separately for `radio,bus,forest,snow`. Use only the instrumented copies whose production sources match the verified releases.
- [ ] Pool visible tokens and seconds per arm, preserving every valid pair. If pairs disagree on a regression or on clearing 1.10×, add a reversed pair block and include it. Reject reproducible slowdowns; report mixed or inconclusive results explicitly. Record absolute rates, IDs checked, step and acceptance breakdown, held-out gains and remaining gap in `R/results.md`. Keep only verified improvements and report any missed target honestly.
