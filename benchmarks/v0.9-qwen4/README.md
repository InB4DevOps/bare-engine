# Qwen4-35B-A3B on BARE v0.9.1

Measured on 2026-12-14 on one NVIDIA DGX Spark (GB10, 128 GB unified memory), with the v0.9.1 code: master at commit `6d5aea9`, which has every v0.9.1 engine change. The binary still reported 0.9.0 because the version bump came later, so the raw reports say `0.9.0`.

The model was `RadixArk/Qwen4-35B-A3B-NVFP4`, the base model with no LoRA, run with `--fp8-dense` and the DFlash2 drafter (64K FP8 shortlist). Each number is the median of 3 runs at temperature 0.

## Decode (single stream)

| Workload | Prompt | Tokens | Decode tok/s | Accept | tok/step |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Copy / edit | Rename a struct in [copy_prompt.txt](copy_prompt.txt) | 384 | 224.5 | 99.1% | 7.53 |
| JSON schema | 8 cities, strict [schema.json](schema.json) | 256 | 141.4 | 80.1% | 4.13 |
| Code (Rust) | LRU cache, effort off | 256 | 138.1 | 81.8% | 4.13 |
| Reasoning | Two proofs, effort high | 384 | 103.8 | 70.1% | 2.95 |
| Prose | Technical essay, effort off | 256 | 78.0 | 55.6% | 2.03 |
| Plain target | Same code prompt, no drafter | 256 | 53.1 | — | — |

- Copy/edit, code, reasoning and prose ran over HTTP against `bare serve … --drafter dflash2 --fp8-dense`, using `bare bench --url … --prompt`.
- JSON schema and the plain baseline ran as standalone engines, using `bare bench <model> --chat`.

**Lossless:** with `--verify-baseline`, DFlash2 produced the same output hash as the plain run on the code prompt (`975921900103185955`).

## Cold prefill

Each prompt was an exact size with no prefix reuse, followed by 32 decoded tokens (`bare bench --ctx 2k,8k,32k,128k --tokens 32`).

| Context | Prefill tok/s | TTFT | Decode tok/s after |
| :--- | ---: | ---: | ---: |
| 2K | 3,115.3 | 0.66 s | 169.8 |
| 8K | 2,987.2 | 2.74 s | 169.4 |
| 32K | 2,836.9 | 11.55 s | 143.1 |
| 128K | 2,539.7 | 51.61 s | 117.2 |

## Files

- `run_bench.sh`: the whole run. It needs the `bare-qwen4` service stopped while it runs and starts it again afterwards.
- `*.json` and `*.jsonl`: the raw `bare bench` reports.
- `results.json`: the summary used for the charts.
- `chart.py`: draws `../bare-qwen4-decode-benchmark.png` and `../bare-qwen4-prefill-benchmark.png` from `results.json`.
