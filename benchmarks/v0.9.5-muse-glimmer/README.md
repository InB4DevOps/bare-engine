# Muse Glimmer 1.5 30B NVFP4 on BARE v0.9.5

Measured on 2026-12-21 on one NVIDIA DGX Spark (GB10, 128 GB unified memory,
`sm_121a`), driver `580.159.03`, CUDA 13.0, with the `v0.9.5` engine
(`12ba603`, tag `v0.9.5`).

Target: `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + the auto-discovered
`-assistant` (`DFlash-2`, `B=16` tree, 128K lossless shortlist, prompt
lookup). No `--adapter`. Each cell is `bare bench … --json` with
`--warmup 0 --iters 1 --max-mem-gb 40 --max-seq-len 40960`, arms interleaved
`A B B A` (2 runs per arm per case), the other production service stopped.

The four prompts are the frozen `WORKLOADS` in
[`../../scripts/bench_muse.py`](../../scripts/bench_muse.py), so this table is
reproducible from the checkout. (The `v0.9.4` experiment used a scratch
harness under `/tmp/opencode/` that is no longer on disk; the in-tree harness
is the reference from here.)

## Decode — `v0.9.4` control (`f017472`, PRs #49–#51) vs `v0.9.5` (`12ba603`)

| Mode | Workload | Cap | Control tok/s | `v0.9.5` tok/s | Ratio | Accept | Plain `M=1` | Output hash |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `EXACT` | Prose | 128 | 62.04 | 62.02 | 1.000 | 31.8% | 13.68 | `814f99741601f72f` |
| `EXACT` | Rust code | 128 | 45.39 | 45.34 | 0.999 | 21.6% | 13.71 | `a446aecc558d01a9` |
| `EXACT` | Math reasoning | 256 | 80.54 | 80.56 | 1.000 | 43.3% | 13.66 | `5b0da49b02bb00f6` |
| `EXACT` | Code copy/edit | 256 | 63.83 | 63.84 | 1.000 | 32.9% | 13.63 | `1ebfa1dee3b8cc31` |
| `FAST` | Prose | 128 | 73.32 | 72.69 | 0.991 | 37.9% | 13.38 | `5e8e935280b08188` |
| `FAST` | Rust code | 128 | 61.01 | 60.48 | 0.991 | 31.5% | 13.38 | `71ae22b2d9009cae` |
| `FAST` | Math reasoning | 256 | 75.60 | 75.11 | 0.994 | 39.3% | 13.36 | `1a19ed90621b39e8` |
| `FAST` | Code copy/edit | 256 | 66.76 | 66.62 | 0.998 | 33.8% | 13.33 | `25bf0bbcbd4a60d2` |

Pooled (Σ tokens / Σ seconds over the four workloads of each mode):

| Mode | Control | `v0.9.5` | Ratio |
| :--- | ---: | ---: | ---: |
| `EXACT` | 62.95 tok/s | 62.94 tok/s | **0.9998** |
| `FAST` | 69.17 tok/s | 68.72 tok/s | **0.9935** |

A second, tighter A/B against the `v0.9.4` tag (`d3e6b51`, which already
contains PR #52) gives the same picture: `EXACT` 62.92 → 62.95 (1.0004),
`FAST` 69.09 → 69.20 (1.0016).

**Honest result against the plan.** The 2026-12-20 design asked for
≥ 1.10× in each mode. Measured: 1.000× (`EXACT`) and 0.994× (`FAST`) — the
target was not met; the merged kernel changes are within run-to-run noise on
these four workloads. The bottleneck stayed where the profile put it: the
16-row target tile is memory-bound, and the two changes that shipped
(`gqa_split16` with 8 queries per warp, single-stripe prefetch in
`step_fused`) do not move weight/activation traffic enough to show up.
Acceptance is unchanged (identical percentages in both arms), so the
proposal-selection side of the plan contributed nothing that survived the
paired runs.

## Parity

All eight cases: one output hash per case across both arms, and the plain
`M=1` run matches it — so DFlash-2 stays lossless and `EXACT` stays
bit-for-bit against the control in both modes.

## Cold prefill

From the same `scripts/bench_muse.py` run (plain, `BARE_MUSE_PREFILL_CHUNK=1024`
in both arms): 32,768-token prefill 86.55 s (control) vs 86.37 / 86.46 s
(`v0.9.5`) — unchanged, as expected: PR #55 touched only the decode-side
Glimmer kernels. The `v0.9.3`/`v0.9.4` prefill table (2,839 tok/s at 2K,
2,165 tok/s at 32K in `FAST`) is in
[`../v0.9.3-muse-glimmer/README.md`](../v0.9.3-muse-glimmer/README.md).

## Instrumentation notes

- `mean_k` reads `0.0` in `B=16` tree mode; only the linear-chain path fills
  it. Acceptance (`accept_rate_pct`) is the usable spec metric here.
- `cargo test --workspace --locked` needs `--test-threads=1` on this box: two
  GPU tests (`qwen4_lora_dynamic_matches_merge`,
  `qwen4_batch_mixed_adapters_share_cache_without_contamination`) fail under
  the default parallel runner and pass single-threaded.
- `scripts/bench_muse.py` matched decode A/B labels with `label.endswith(l)`,
  which never matched the `decode/<name>/plain` form; it now splits on `/`.

## Files

- `muse-decode-f017472-ab.json`: raw per-run JSON for the table above.
- `muse-decode-v0.9.4-ab.json`: raw per-run JSON for the `v0.9.4`-tag A/B.
- [`../../scripts/bench_muse.py`](../../scripts/bench_muse.py): the harness
  (`--mode exact|fast`, `--suite decode`).
- [`../../docs/superpowers/plans/2026-12-20-glimmer-decode-10pct.md`](../../docs/superpowers/plans/2026-12-20-glimmer-decode-10pct.md):
  the plan these numbers close out.
