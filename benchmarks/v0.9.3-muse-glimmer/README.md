# Muse Glimmer 1.5 30B NVFP4 on BARE v0.9.3

Measured on 2026-12-20 on one NVIDIA DGX Spark (GB10, 128 GB unified memory, `sm_121a`), driver `580.178.04`, CUDA `13.0.88`, with the `v0.9.3` engine code (`98316b3` vs the `98ca674` baseline binary; the `v0.9.3` version bump followed without changing kernels, and `e9d14c4` added fresh-thread CUDA context binding for `.bssd` restores).

The target model was `meta-models/Muse-Glimmer-1.5-30B-NVFP4`, paired with the auto-discovered `Muse-Glimmer-1.5-30B-NVFP4-assistant` (`DFlash-2`, `B=16` tree + 128K lossless merge-order shortlist + prompt lookup). Runs used interleaved `A B C C B A` ordering (2 pairs for 2K/8K prefill and all decode suites; 1 pair for 32K prefill). Power figures below are single-sample NVML snapshots from local `bare bench`, not time-integrated energy.

## Decode (256 tokens, chat template)

| Workload | Baseline (`98ca674`) | `EXACT` | `FAST` | `FAST` W / tok/J |
| :--- | ---: | ---: | ---: | ---: |
| Copy / edit (`DFlash-2` + lookup) | 35.71 tok/s | 58.19 tok/s | 69.15 tok/s | 51.3 W / 1.35 |
| Code (Rust, `B=16` tree) | 34.44 tok/s | 56.59 tok/s | 56.72 tok/s | 51.2 W / 1.10 |
| Prose (`B=16` tree) | 33.24 tok/s | 48.17 tok/s | 51.53 tok/s | 50.8 W / 1.02 |
| Sampled `T=1.0`, Rust (`seed=42`) | 12.85 tok/s | 43.84 tok/s | 46.02 tok/s | — |
| Sampled `T=1.0`, Prose (`seed=42`) | 12.83 tok/s | 37.59 tok/s | 41.88 tok/s | — |
| Plain `M=1` (no drafter) | 13.18 tok/s | 13.52 tok/s | 13.21 tok/s | 44.3 W / 0.30 |

## Cold prefill (uncached, wide TMA/NVFP4)

| Context | Baseline (`98ca674`) | `EXACT` | `FAST` | `FAST` TTFT | `FAST` vs base |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2K (2,048 tok) | 185.0 tok/s | 511.8 tok/s (4.01 s) | 2,536.1 tok/s | 0.81 s | 13.7× |
| 8K (8,192 tok) | 156.9 tok/s | 469.8 tok/s (17.44 s) | 2,348.0 tok/s | 3.49 s | 15.0× |
| 32K (32,768 tok) | 113.4 tok/s | 379.2 tok/s (86.41 s) | 2,010.6 tok/s | 16.30 s | 17.7× |

## Serving (`bare serve`)

| Capability | `EXACT` | `FAST` |
| :--- | ---: | ---: |
| 2.2K cold TTFT | 4,410.0 ms | 980.2 ms |
| Turn 2 L1 hit TTFT | 203.8 ms | 143.3 ms |
| First fresh-process `.bssd` restore TTFT (no warm-up) | 197.5 ms | 174.3 ms |
| ATEM tool call decode (`finish_reason: "tool_calls"`) | 68.30 tok/s | 78.43 tok/s |
| `json_schema` decode (valid JSON) | 52.37 tok/s | 69.69 tok/s |
| 448×448 `--image` lazy ViT-G/14 (TTFT / decode) | 5,947.6 ms / 81.37 tok/s | 4,904.4 ms / 65.66 tok/s |

## Reference pins

- `The capital of France is` (`--max-mem-gb 64`): `3e6fceddff6aade1` at 32 tokens, `b564c84f2ab56665` at 512 tokens.
- `EXACT` matches `98ca674` bit-for-bit across all pinned cases (`plain == DFlash-2`).
- `FAST` is opt-in (same precision, reordered MMA / Flash sums only) and matched `plain == DFlash-2` on all pinned cases; on these 8 reference pins `FAST` emitted the same hashes as `EXACT`.

## Files

- `chart.py`: draws [`../bare-muse-glimmer-1.5-benchmark.png`](../bare-muse-glimmer-1.5-benchmark.png).
- [`../reference/muse-glimmer-1.5-30b-nvfp4.json`](../reference/muse-glimmer-1.5-30b-nvfp4.json): reference hashes and complete raw GB10 benchmark JSON.
- [`../../scripts/bench_muse.py`](../../scripts/bench_muse.py): benchmark harness.
- [`../../recipes/muse-glimmer-1.5-30b-nvfp4.md`](../../recipes/muse-glimmer-1.5-30b-nvfp4.md): full setup guide, power/KV tables, and honest floor/aim notes.
