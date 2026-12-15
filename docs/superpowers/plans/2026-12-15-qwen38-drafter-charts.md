# Qwen3.8 Drafter Charts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Compare target-only, MTP-1, DFlash2 and SoloSpec at 16K and 32K on GB10.

**Architecture:** Reuse the warmed agentic example for all four modes. Validate the measurements against target-only before rendering the two charts.

**Tech Stack:** Rust, CUDA, Python, SVG, librsvg.

**Spec:** [Drafter charts design](../specs/2026-12-15-qwen38-drafter-charts-design.md)

## Global Constraints

- One GB10, pinned NVFP4 target and adapters, `--locked --release`, GPU lock `/tmp/bare-gpu.lock`. No changes to inference.
- Exactly 16,384 and 32,768 input tokens. Greedy, batch one, 256 output tokens or EOS. One warmup and three measured runs per cell.
- Use all four coding cases and one synthetic repeat at each length. Compare prompt hashes, output IDs and stop reasons.

## Review Focus

- Confirm MTP is active at depth one and both external drafters propose tokens.
- Ensure 16K and 32K repeats use the same cycling sequence as the existing sweep.
- Detect missing cases and output differences even on warmups.
- Count short EOS replies correctly when pooling across coding tasks.
- Use the matching workload and length for every speedup denominator.

---

### Task 1: Run the matched benchmark

**Files:** `crates/bare-model/examples/qwen35_agentic.rs`, raw runs under `/tmp/opencode/qwen38-charts/`.

**Interfaces:** `qwen35_agentic <target|mtp1|dflash2|solospec> <length|controls|repeat16k|repeat32k> 3`; retain existing JSONL and report proposed and accepted counts by mode.

- [ ] Test `repeat_lengths`: `assert_eq!(repeat(32768)[..16384], repeat(16384))` and check against the sweep's prose/Rust cycle. Run `cargo test --locked --release -p bare-model --example qwen35_agentic repeat_lengths` and expect missing helper.
- [ ] Extract `repeat(n: usize) -> Vec<u32>`, add both repeat inputs, and load native MTP depth one and DFlash2 via the sweep's model paths. Keep target, controls and SoloSpec behavior.
- [ ] Run `flock /tmp/bare-gpu.lock cargo test --locked --release -p bare-model --example qwen35_agentic -- --include-ignored --test-threads=1`; expect fixture and restore tests plus repeat test green.
- [ ] Build the example and run each mode at `16384`, `32768`, `repeat16k`, `repeat32k` under the GPU lock. Require 160 rows, zero target proposals and positive draft counts. Commit the benchmark changes locally.

### Task 2: Validate and chart

**Files:** `recipes/qwen3.8-drafters-16k-32k.csv`, `assets/qwen3.8-drafters-{coding,repeat}.svg`, matching 2× PNG exports under `/tmp/opencode/qwen38-charts/`.

**Interfaces:** Use Task 1 JSONL. CSV includes prompt/output hashes, mode, workload, length, case, run, stop, timed tokens and decode milliseconds.

- [ ] Validate with `/tmp/opencode/qwen38-charts/report.py`: reject removed cases, changed warmup IDs and stop mismatches. Assert `rate([(11,1000),(51,3000)]) == 15.0` for `(output_count, ms)` pairs.
- [ ] Require every combination of mode, length, case and runs 0–3 exactly once. Compare to target before excluding run 0. Calculate `1000 * sum(output_count - 1) / sum(decode_ms)` per run, then median and ratio to the matching target median.
- [ ] Render two grouped horizontal bar charts, label rates and ratios, and inspect both PNGs. Independently recalculate all 16 cells from the CSV, confirm zero baselines and shared axes within each chart, and run `git diff --check`. Commit CSV and SVG locally; deliver both formats and the comparison table.
