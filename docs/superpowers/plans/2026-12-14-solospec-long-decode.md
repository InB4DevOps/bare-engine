# Long-context SoloSpec Decode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Improve greedy decode tokens/s for agentic coding turns above 32K through 256K on GB10.

**Architecture:** Freeze tool-formatted inputs and replay prompt checkpoints with the existing Qwen3.8 engine. Compare exact grouped attention, history proposals, then draft-only sparse attention against the best retained release binary. The unadapted target always verifies every proposed path.

**Tech Stack:** Rust, native CUDA `sm_121a`, Nsight Systems, Python standard library for JSONL comparisons.

**Spec:** [Approved SoloSpec long-decode design](../specs/2026-12-14-solospec-long-decode-design.md)

## Global Constraints

- Baseline `d02e2d3`; use the recipe's pinned Unsloth Qwen3.8-27B NVFP4 and NVIDIA SoloSpec revisions. Use `--locked --release`, one GB10 and `flock /tmp/bare-gpu.lock` for every GPU run. Store binaries, prompts, traces and JSONL outside the repo under `/tmp/opencode`.
- Keep `--drafter solospec`, one sequence, full FP8 target KV, existing weights, sampling, other drafters, prompt processing and 262,144 limit. No generated command execution. Account for all storage under the 64 GiB profile.
- Freeze 32,768, 65,536, 131,072, 196,608 and 261,856 input IDs, 256 output budget, natural EOS. Include short Rust and synthetic repeat controls. Require target-only IDs and stop reason for every case.
- Screen A, B and C at 64K and 128K, independently, even after losses. Apply Task 5's gate before retaining each. No user-visible tuning flags. Do not mix profiling with timing.

## Review Focus

- Restoring a prompt after a different tool result must discard the previous reply and reset counters.
- Nodes from different branches in one tile must each use the correct split even when parent order differs from depth order.
- A common boilerplate suffix with divergent continuations must not trigger a weak short match.
- A ragged recent window must neither drop nor double-count keys, including the root and 31 masked draft positions.
- Cancellation near the model limit must expose only consumed rows on the next request, including a switch to sampling.

---

### Task 1: Reproducible coding turns and baseline

**Files:** Create `crates/bare-model/examples/qwen35_agentic.rs` and `crates/bare-model/examples/qwen35_agentic/fixtures.rs`; modify `crates/bare-model/src/qwen35/engine/solo.rs` for diagnostic counts. Reference `crates/bare-model/examples/qwen35_drafter_sweep.rs`.

**Interfaces:** `fixtures::cases(model: &Path, n: usize) -> Result<Vec<(String, Vec<u32>)>, String>`; `Qwen35Engine::solospec_lookup_hits(&self) -> usize`; example `qwen35_agentic <target|solospec> <length|controls> <replays>` emits JSONL. Denote the frozen executable by `$B`.

- [ ] Add two ignored pinned-checkpoint tests: `fixture_lengths_and_turns` asserting `assert_eq!(ids.len(), n)`, stable SHA-256 of little-endian IDs across two generations, distinct endings and complete tool pairs; `cold_and_restored_turns` asserting `assert_eq!(cold.token_ids, replay.token_ids)` and `assert_eq!(engine.solospec_counts(), (0,0))` before decoding after an edit and exact replay.
- [ ] Run `cargo test --locked --release -p bare-model --example qwen35_agentic --no-run`; expect missing fixture/count interfaces.
- [ ] Render through `Qwen35ChatTemplate::render_with_tools` and `BareTokenizer` at effort zero. Read sorted tracked source blobs via `git show d02e2d3:<path>`; escape special-token literals. Use a shared sequence of reads, searches, diffs and diagnostic turns. Size only the final source excerpt inside a tool response, then re-encode and verify. End with new code, an edit, and a failure requiring a tool call. Reserve different files and a different edit for held-out checks. Reuse the sweep's short Rust and 32K repeat as controls.
- [ ] Count verified lookup trees in `Solo`, resetting in `clear`; adapter calls = trees minus hits. Load at 262,144 with two checkpoint slots. Save the common prefix and prompt end; use `begin_request`, prefill only missing IDs, restore the saved first prediction on exact replay, `model_engine::generate_prefilled_stream`, then `finish_request`. Check actual reuse and restored logits; avoid replacing the common checkpoint when changing endings. Validate against cold prefill before amortizing. Emit case, hash, length, run, stop, IDs, `decode_ms`, `decode_tok_s`, trees, accepted, hits and adapter calls. Label warmups separately.
- [ ] Run `flock /tmp/bare-gpu.lock cargo test --locked --release -p bare-model --example qwen35_agentic -- --include-ignored --test-threads=1`; expect both tests green. Build with `cargo build --locked --release -p bare-model --example qwen35_agentic`. Freeze the harness-only baseline, inspect decoded completions, then record target IDs and warmed SoloSpec runs for all lengths and controls. Verify the baseline shares the original engine's outputs.
- [ ] Profile separately with `flock /tmp/bare-gpu.lock nsys profile -t cuda -o "$RUN/base" "$B" solospec 65536 1`. Identify adapter passes by LoRA kernels and verification by `solo_recur`; time host lookup and synchronized draft/verify calls with temporary `Instant` probes in a profiling-only build. Record kernel and pass times. Commit harness and counters only: `git commit -m "Benchmark warmed SoloSpec decode on reproducible coding turns"` after staging named files.

### Task 2: Exact grouped CUDA attention

**Files:** `crates/bare-cuda/src/qwen35_kernels/solo.rs`, `crates/bare-cuda/kernels/qwen35_solo.cuh`, `crates/bare-cuda/kernels/qwen35_flash.cuh`. Put GPU tests in the Rust module to access the reference kernels.

**Interfaces:** Keep `Qwen35Kernels::solo_attention` unchanged. Add private `fn split_groups(pos: u32, draft: bool) -> u32` returning 1 or 2 for grouped launches. Use the existing `solo_long` path as the per-node oracle.

- [ ] Add `solo_split_groups` asserting `assert_eq!(split_groups(65_536-31, false), 2)` and 1 for `65_536-32` or draft. Add ignored `solo_grouped_matches_nodes` using finite deterministic FP8 cache data, chain depth 31, branched nonmonotone paths and null draft paths at `65536 - {33,32,31,1,0}` and `261856`. Assert byte equality of `32*24*4*258` floats and all merged BF16 outputs against the oracle, with untouched guard bytes.
- [ ] Run `cargo test --locked --release -p bare-cuda --lib solo_split_groups`; confirm missing dispatch helper.
- [ ] Keep existing short paths. For crossings launch grouped prefix work for both possible widths, choosing width by `(pos + paths[row*33])/256`. Skip tiles without owners, predicate final stores per head, and let one tail resume each row's own unscaled split 3. Preserve reduction order; do not assume sorted depths. For ordinary prefixes separately trial 64 queries per block (`ValueWarps=1`, three tiles per KV/split) against 32, measuring register pressure and conversion cost. Keep the per-node fallback.
- [ ] Run `flock /tmp/bare-gpu.lock cargo test --locked --release -p bare-cuda --lib solo_ -- --include-ignored --test-threads=1`; expect byte parity and guards intact. Screen crossing and ordinary variants separately; require identical tree/acceptance counts and proposal IDs in a diagnostic run. Apply Task 5; commit only passing variants with `git commit -m "Share long SoloSpec prefix scans across equal-width queries"`.

### Task 3: Better code continuations

**Files:** `crates/bare-model/src/qwen35/engine/solo.rs`, colocated tests.

**Interfaces:** Keep `Tree::lookup(history: &[u32]) -> Option<Self>` and `Tree::push`. Consume only `Solo::history` through the current root.

- [ ] Add `lookup_prefers_context` using an older 24-ID match followed by 71 and a recent 16-ID match followed by 99: `assert_eq!(tree.tokens[1], 71)`. Add `lookup_requires_agreement` with two 12-ID matches: `assert!(conflict.is_none())` for different first tokens, `assert_eq!(&agreed.tokens[1..9], &expected[..8])` for matching eight-token continuations. Pad above 32K with unrelated IDs. Include equal-length recency ties and overlapping periodic text.
- [ ] Run `cargo test --locked --release -p bare-model --lib lookup_`; expect the older context and corroborated short cases to fail on current policy.
- [ ] Above 32K scan backwards once for up to 16 exact 12-ID matches. Extend left up to 64 IDs. Prefer longest matches of at least 16, breaking ties by agreement on the next eight available IDs then recency. Otherwise require two independent earlier matches agreeing on eight subsequent IDs without borrowing the live suffix. Never fabricate agreement by cycling. Keep the established 31-node continuation and ordinary draft fallback. Trial the short-match rule separately.
- [ ] Rerun `cargo test --locked --release -p bare-model --lib lookup_` and Task 5's model checks. Require reset/rewind, rejection and overlap parity. Screen and gate on total decode time, including failed lookups. Commit wins with `git commit -m "Rank SoloSpec history proposals by matching code context"`.

### Task 4: Sparse draft only

**Files:** Same CUDA and Rust files as Task 2; `crates/bare-model/src/qwen35/engine/solo.rs` for end-to-end tests. `engine.rs` already enqueues full attention eagerly and supplies null paths only for `Pass::Draft`.

**Interfaces:** `fn draft_ranges(pos: u32, draft: bool, recent: u32) -> Option<(u32,u32)>` returns exclusive sink end and inclusive recent start, in original positions. `None` uses dense dispatch.

- [ ] Add `draft_ranges_are_disjoint`: `assert_eq!(draft_ranges(65_537,true,32_768),Some((1024,32768)))`; require `None` for verification, ≤32K, overlap and full-window. Add ignored `solo_sparse_matches_selected` checking selected absolute positions versus an independently gathered dense prefix using the same prepared queries, including `pos%32` of 0, 1 and 31. Check every draft row, finite merge, full-window bit parity and sentinel guards.
- [ ] Run `cargo test --locked --release -p bare-cuda --lib draft_ranges`; expect missing helper.
- [ ] Start with 1,024 initial keys and the most recent 32,768 complete keys ending at `pos/32*32`. Map compact 32-key stripes to the two absolute ranges. Compute four compact splits using the logical draft length, then resume split 3 for the ragged suffix and 32 current rows. Keep original query preparation, RoPE and cache addresses. Initialize empty partitions to negative infinity/zero mass. Preserve `Tree::build` finite checks and `draft_solo` ID validation. No sparse verifier or permanent compact cache. Compare 16K and 64K recent windows if acceptance falls.
- [ ] Add ignored `solo_long_interrupted_reuse` comparing target-only consumed logits and next winners with sparse proposals followed by forced disagreement, interruption, tool continuation, rewind and sampled fallback. Assert `assert_eq!(history, &prompt[..reuse])` after restore. Exercise short then long then short using one engine; test last 31 positions with insufficient tree room.
- [ ] Run Task 2's GPU suite and Task 5's model suite. Require all passing and dense verifier IDs on held-out turns. Gate the best window and threshold; commit wins with `git commit -m "Limit SoloSpec adapter scans while verifying the full context"`.

### Task 5: Retention gate and final report

**Files:** Create `scripts/compare_qwen35_agentic.py`; update `recipes/qwen3.8-27b-nvfp4.md`. Use the comparator starting with Task 2.

**Interfaces:** `python3 scripts/compare_qwen35_agentic.py TARGET.jsonl BASE.jsonl TRIAL.jsonl` returns nonzero on missing cases, prompt/ID/stop mismatch or insufficient pairs.

- [ ] Feed a deliberately mismatched token and a missing case to the comparator; require failure. For two case rows with 10 and 50 timed tokens over 1 and 3 seconds assert `assert aggregate == 15.0` to distinguish a pooled rate from a mean of rates. Reject warmups and unpaired trials from timing.
- [ ] Implement matching by case, prompt hash and length; per run sum `len(ids)-1` over summed decode seconds. Report per-case and per-length paired medians, ranges, accepted/tree, hits, adapter calls and stop reasons. Verify the negative and arithmetic checks.
- [ ] For each contender run `flock /tmp/bare-gpu.lock "$B" solospec "$N" 1` per pair member, alternating AB/BA/AB across three warmed pairs at enabled lengths and controls. Save immutable binaries and label runs externally. Repeat borderline cases. Require reproducible aggregate gain beyond noise, exact target IDs, no repeatable regression above 2% at any tested length or short controls. Narrow dispatch and recheck or drop losers. Reuse original runs when identical. Compare final vs original across all lengths including held-out cases.
- [ ] Run `flock /tmp/bare-gpu.lock cargo test --locked --release -p bare-model --lib qwen35::engine::solo:: -- --include-ignored --test-threads=1` with pinned environment and the Task 2 suite. Run `cargo test --locked --release -p bare-model --lib qwen35::`, `cargo fmt --all -- --check`, `cargo clippy --locked --release -p bare-model -p bare-cuda --all-targets` and `git diff --check`. Require passing checks; identify pre-existing diagnostics against baseline. Verify actual 64 GiB profile load with SoloSpec at full capacity.
- [ ] Document commands, hashes, environment, rates, profiling findings, acceptance and workload trade-offs, rejected variants and limitations. Commit the comparison and results with `git commit -m "Report GB10 agentic decode through 256K"` after staging named files. If all trials lose, retain only the benchmark and findings.
