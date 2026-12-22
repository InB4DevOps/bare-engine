# Muse Glimmer 1.5 30B NVFP4 on BARE v0.10.0

Measured on one NVIDIA DGX Spark (GB10, 128 GB unified memory, `sm_121a`),
CUDA 13.0, using `meta-models/Muse-Glimmer-1.5-30B-NVFP4` paired with the
auto-discovered `Muse-Glimmer-1.5-30B-NVFP4-assistant` (`DFlash-2`). All changes
in this release landed across PRs `#57–#63` since `v0.9.5` (`12ba603`).

![BARE v0.10.0 Muse Glimmer 1.5 30B Peak Benchmark](../bare-v0.10.0-muse-glimmer-benchmark.png)

## Highlights (highest measured, default `FAST` settings, co-drafter off)

| Metric | Peak | Configuration |
| :--- | ---: | :--- |
| Decode (copy/edit) | **272.0 tok/s** | `M=64` wide-tree, BF16 KV, 384-token reply |
| Structured JSON schema | **184.1 tok/s** | `M=64` wide-tree, BF16 KV, 768-token reply, sampled `0.2/0.8/8` (`180.8` greedy) |
| Code (Rust) | **91.2 tok/s** | Multi-turn agentic Rust debug, `M=32`, NVFP4 KV, sampled `0.2/0.8/8` (`77.8` greedy on 768-token `rust_edit_3turn`) |
| Prose | **53.5 tok/s** | Technical prose, `M=32`, NVFP4 KV, greedy (`50.8` at 32K NVFP4 greedy) |
| Cold prefill (2K / 8K / 32K) | **2,839 / 2,611 / 2,165 tok/s** | Uncached 1,024-row TMA/NVFP4 + Flash (unchanged from `v0.9.4`; `0.721 s` TTFT at 2K) |

## `flash_tree` Tensor Core attention (`FAST` only, PR #60)

52-layer attention latency (CUDA events, 13 global + 39 local + merge):

| KV | Width | 2K | 8K | 32K |
| :--- | --: | --: | --: | --: |
| BF16 | `M=16` | `5.80 → 1.83 ms` (**-68%**) | `11.08 → 2.65 ms` (**-76%**) | `32.41 → 6.28 ms` (**-81%**) |
| NVFP4 | `M=16` | `5.89 → 1.93 ms` (**-67%**) | `10.38 → 2.88 ms` (**-72%**) | `28.28 → 6.83 ms` (**-76%**) |

Controlled real 30B `FAST` DFlash-2 A/B/B/A (repeated-text workload):

- **BF16 KV:** **+5.9%** at 2K (`187.40 → 198.40 tok/s`), **+10.2%** at 8K (`177.40 → 195.42`), **+31.2%** at 32K (`142.02 → 186.38`).
- **NVFP4 KV:** **+5.1%** at 2K (`187.85 → 197.51 tok/s`), **+8.6%** at 8K (`177.90 → 193.18`), **+25.1%** at 32K (`143.75 → 179.84`).
- `scripts/bench_muse.py --suite v010` (`v0.9.5` `5240f0d` vs `08f4992`): 32K gains of **+32.4%** Prose NVFP4 greedy (`38.39 → 50.83 tok/s`), **+31.5%** Agentic NVFP4 sampled (`44.28 → 58.23`), and **+25.8%** Copy/Edit BF16 sampled (`125.21 → 157.45`).
- `EXACT` control runs stayed flat (`-0.7%` to `+0.3%`, identical hashes).

## One-pass TMA-staged `M=17..64` verify tiles (PR #59)

52-layer MLP + projections + LM head (L2 flushed, CUDA graph, median of 9):

| Path | `M=1` | `M=16` | `M=32` | `M=48` | `M=64` |
| :--- | --: | --: | --: | --: | --: |
| `step16x` (production) | 69.64 ms | 71.41 ms | 142.07 ms | 212.73 ms | 284.41 ms |
| **`wide_verify` (TMA)** | `= step` | `= step` | **70.97 ms (-0.6%)** | **72.58 ms (+1.6%)** | **74.49 ms (+4.3%)** |

Zero differing bytes vs `M=1` and 16-row kernels across all 13 tested widths (`1..=64`).

## End-to-end wide-tree `FAST` verification (PR #63)

Measured on top of `flash_tree` (`08f4992` `M=16` baseline, default co-drafter off):

| Config | Workload | `M=16` | Winner | Gain |
| :--- | :--- | --: | --: | --: |
| BF16 KV (192-tok) | Greedy geomean | `1.000×` | **`M=64` (`1.156×`)** | **+15.6%** |
| BF16 KV (192-tok) | Sampled `0.2/0.8/8` geomean | `1.000×` | **`M=64` (`1.133×`)** | **+13.3%** |
| BF16 KV (768-tok) | Sampled `0.2/0.8/8` geomean | `1.000×` | **`M=64` (`1.152×`)** | **+15.2%** |
| BF16 KV (192-tok) | Copy/Edit greedy / sampled | `136.6 / 115.8` | **`229.9 / 176.8 tok/s`** (`M=64`) | **+68% / +53%** |
| BF16 KV (768-tok) | JSON Schema greedy / sampled | `112.8 / 114.2` | **`180.8 / 184.1 tok/s`** (`M=64`) | **+60% / +61%** |
| BF16 KV (192-tok) | Rust Greenfield greedy / sampled | `57.1 / 48.5` | **`66.7 / 57.0 tok/s`** (`M=32`) | **+17% / +18%** |
| BF16 KV (192-tok) | Agentic Debug (3-turn) greedy | `55.7` | **`63.2 tok/s`** (`M=32`) | **+13.5%** |
| BF16 KV (768-tok) | Rust Edit sampled | `63.4` | **`72.1 tok/s`** (`M=64`) | **+14%** |
| NVFP4 KV (192-tok) | Greedy / sampled geomean | `1.000×` | **`M=32` (`1.106× / 1.098×`)** | **+10.6% / +9.8%** |

Shipping defaults (`261d4b4`): unset/`auto` chooses `M=64` with BF16 KV and
`M=32` with `--nvfp4-kv`; `--verify-width <16|32|48|64>` or
`BARE_MUSE_VERIFY_WIDTH` overrides both. The CPU co-drafter is opt-in
(`--codrafter`, `--workspace-index`, `--codrafter-calib`, or
`BARE_WORKSPACE_INDEX`) and defaults OFF because DFlash-2 already captures
repeats well and low-acceptance grafted rows dipped greedy JSON by 9–10% at `M=64`.

## `EXACT` NVFP4 KV 6-row `gqa_tree` (PR #57)

Bit-exact 6-row historical KV sharing for `EXACT` NVFP4 KV verification
(`M=10..=16`):

- Real 30B A/B/B/A (`5240f0d` baseline): **+6.2%** at 8K (`151.51 → 160.95 tok/s`) and **+7.5%** at 32K (`130.76 → 140.56 tok/s`), 0 byte diff across 532 synthetic configs and 48 real 30B runs.
- `EXACT` reference hashes remain unchanged: `3e6fceddff6aade1` (32 tokens) and `b564c84f2ab56665` (512 tokens).

## Quality & width invariance

- **Width invariance:** `0` differing tokens or final logit bytes between `M=1` plain decoding and `M=16, 32, 48, 64` (greedy and seeded sampling, BF16 and NVFP4 KV, co-drafter off and on, across both 2,175-slot local ring wraps).
- **Held-out teacher-forced evaluation (24,576 predictions, PR #61):** 8 distinct held-out docs (Docs, Rust, Python, JSON) at 2K and 8K context, scoring all 202,048 vocabulary logits (4,096 predictions per KV format per mode):

| KV | Mode | NLL | MAE | KL | Top-1 % | Top-5 % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| BF16 | `EXACT` | 0.79786 | 0.00000 | 0.00000 | 100.00 | 100.00 |
| BF16 | `v0.9.5` `FAST` | 0.79501 | 0.49673 | 0.01360 | 96.34 | 85.29 |
| BF16 | `flash_tree` `FAST` | 0.79569 | 0.49040 | 0.01323 | 96.19 | 85.51 |
| NVFP4 | `EXACT` | 0.80102 | 0.00000 | 0.00000 | 100.00 | 100.00 |
| NVFP4 | `v0.9.5` `FAST` | 0.79604 | 0.52761 | 0.01866 | 95.75 | 83.97 |
| NVFP4 | `flash_tree` `FAST` | 0.79776 | 0.52573 | 0.01987 | 95.65 | 84.28 |

  - Under a strict zero-tolerance point-estimate screen, `flash_tree` `FAST` had small pooled deltas vs `v0.9.5` `FAST`: BF16 NLL `+0.00068` nats (95% CI `[-0.00177, +0.00323]`, straddling zero) and Top-1 `-0.15 pp`, while improving MAE (`-0.00633`), KL (`-0.00037`), and Top-5 (`+0.22 pp`). NVFP4 NLL was `+0.00171` nats (95% CI `[-0.00322, +0.00717]`), KL `+0.00122`, and Top-1 `-0.10 pp`, while improving MAE (`-0.00188`) and Top-5 (`+0.31 pp`). In both KV formats, `flash_tree` `FAST` NLL remained lower than `EXACT`.

## Parallel workspace suffix index & `.bssd` hardening (PR #61)

- **Grace ARM64 `WorkspaceSuffixIndex`** (277 repo files, 2,190,000 Muse tokens, 32,812,605 entries): build time **`8.56 s → 0.216 s` (39.7× faster)**, resident RAM **`1.056 → 0.830 GiB` (-21%)**, mean query **`1.33 µs`**, identical 20K query checksum (`ecfe019769f23f67`).
- **Shared `.bssd` CUDA context binding (`ssd_cache.rs`):** binds the primary CUDA context on unbound SSD worker threads before `cuMemHostRegister_v2`. Verified on real 30B request #1 (`NULL` initial context, 0 warm-up): **`0 / 808,192` differing logit bytes** in both `EXACT` and `FAST`. Covers both Muse Glimmer and Qwen4.

## Files

- `chart.py`: renders [`../bare-v0.10.0-muse-glimmer-benchmark.png`](../bare-v0.10.0-muse-glimmer-benchmark.png).
- [`../../scripts/bench_muse.py`](../../scripts/bench_muse.py): multi-context A/B harness (`--suite v010`, PR #62).
- [`../../recipes/muse-glimmer-1.5-30b-nvfp4.md`](../../recipes/muse-glimmer-1.5-30b-nvfp4.md): full setup guide and CLI reference.
- Previous Muse Glimmer records: [`../v0.9.5-muse-glimmer/README.md`](../v0.9.5-muse-glimmer/README.md) and [`../v0.9.3-muse-glimmer/README.md`](../v0.9.3-muse-glimmer/README.md).
