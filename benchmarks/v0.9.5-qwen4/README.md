# Qwen4-35B-A3B on BARE v0.9.5

Measured on 2026-12-21 on one NVIDIA DGX Spark (GB10, 128 GB unified memory,
`sm_121a`), driver `580.159.03`, CUDA 13.0, with the `v0.9.5` engine
(`12ba603`, tag `v0.9.5`).

This suite re-measures the [`v0.9-qwen4`](../v0.9-qwen4/README.md) decode
numbers on the current release. The Qwen4 kernels (`qwen4.cu`,
`qwen4_kernels.rs`, `qwen4_cuda_backend.rs`, `qwen4_spec.rs`) did change
between `v0.9.1` and `v0.9.5`, so the `v0.9.1` table is no longer the
reference for the shipped binary.

## Decode (single stream, HTTP, `temperature: 0`)

Driven by `python3 scripts/bench_qwen4.py --url http://127.0.0.1:8080
--model /home/decapostos/Qwen4-35B-A3B --iters 3 --tokens 256` against the
production unit `bare-qwen4.service`:

```
bare serve ~/Qwen4-35B-A3B --drafter dflash2 --fp8-dense \
  --default-temperature 0.4 --default-top-p 0.85 --default-top-k 12 \
  --default-presence-penalty 0.0 --default-repetition-penalty 1.0 \
  --port 8080 --ssd-cache-dir ~/.cache/bare/qwen4-ssd --ssd-cache-gb 16
```

The harness sends an explicit `temperature: 0`, so the server-side
`--default-*` values do not enter these numbers (explicit client values
always win).

| Workload | Prompt | Decode tok/s | `mean_k` | TTFT (ms) | Output hash |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Math & Reasoning (`--reasoning-effort high`) | Sum of the first *n* odd numbers is *n*² | 164.8 | 5.02 | 65.2 | `b4fe0965d8f38692` |
| Multi-turn `.bssd` prefix-cache hit (warm) | Summarise the previous answer | 128.3 | — | 78.6 | `7459e24ab089cf1e` |
| Code Generation | Rust JSON-line parser, code only | 111.6 | 3.41 | 80.8 | `f333d6fae07ba00b` |
| JSON Schema / Tool Calling | `{name, count}` object | 107.6 | 3.32 | 60.8 | `dadf4f8c27ad1984` |
| Long-Form Prose (`--reasoning-effort off`) | Quiet morning by the sea | 73.0 | 1.79 | 62.0 | `125692661f63e587` |

Gate: `bssd_warm_equals_cold` **PASS** (warm prefix restore reproduces the
cold output hash).

## Notes

- `mean_k` is the DFlash2 accepted-prefix length per verification step; the
  drafter is the bundled `Dflash2/` with the 64K FP8 shortlist.
- The `v0.9.1` suite also published cold prefill at 2K/8K/32K/128K
  (3,115 / 2,987 / 2,837 / 2,540 tok/s). Those were taken with
  `bare bench --ctx` and are unchanged in `v0.9.5`: PR #55 touched only the
  Muse Glimmer kernels, and PR #54 only the CLI/HTTP sampling defaults.
- Raw report: [`bench.json`](bench.json) and [`summary.md`](summary.md) (regenerate with the command above).
