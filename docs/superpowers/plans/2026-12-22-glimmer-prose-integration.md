# Glimmer prose integration implementation plan

**Goal:** combine the lossless MLP readers on upstream `122ab3a` while retaining its verification widths.
**Architecture:** one load-time layout per target projection, shared by EXACT and FAST. Rust chooses encoding before mutation; CUDA uses the existing stream, scratch and tensor maps.

- [x] Rebase and inspect upstream. Keep upstream GQA and 16/32/48/64-row verification.
- [x] Establish an isolated, traced upstream release and workspace control. Compare all embedded sm_121a modules with independent nvcc compilations.
- [x] Add failing projection equivalence and fallback tests in `bare-cuda` and `bare-model`. Exercise both scale encodings, tails and mode switching.
- [x] Add bounded stripe packing, eligibility and layout metadata to `muse_glimmer_kernels` and `engine.rs`. Check group alignment and scratch before mutation.
- [x] Implement the striped readers in the Glimmer CUDA headers. Preserve canonical maps, exact reduction order and FAST stage alignment. Wire narrow, wide and final-row paths through the Rust launchers.
- [x] Run `cargo test --workspace --locked` via verified executables, GPU parity tests and checkpoint tests. Check formatting and review the diff.
- [x] Run paired greedy `story` and `dialogue` in opposite orders, 384-token limit, official DFlash-2, no adapter. Compare IDs and counters and pool visible seconds by mode; check FAST 16 separately.

## Short comparison protocol

Use the [prototype controls](../specs/2026-12-21-glimmer-prose-refinement-design.md#boundaries-and-checks)
with one fresh process per run and the upstream verification policy: EXACT
16, FAST 64 with BF16 KV, and a separate FAST `--verify-width 16` comparison.
Time only the answer between the end of the final-channel header and the
last visible token. Compare all prompt and generated IDs, including reasoning
and stop tokens, and the per-token verification and draft counters. Pool by
dividing total visible tokens by total answer seconds within each build and
configuration.

1. Upstream first: “Tell a 600-word story about a night porter who finds a letter addressed to him in a hotel that has been closed for forty years.”
2. Combined first: “Write a long scene of dialogue between two sisters clearing out their childhood home. One wants to keep an old piano and one wants to sell it. Let the reader infer what they really disagree about.”

## Integrated GB10 results

Upstream `122ab3a` versus the combined engine (`crates` tree `81f78ff21437`).
Each row pools two prompts per build. All six pairs improved. The two
defaults fell short of 10% on this short sample. FAST 16 cleared 10% against
its own control, but default FAST still produced the most visible tokens
per second. The earlier prototypes used a different upstream revision
(`d3e6b51`) and a larger prompt pool.

| Mode / rows | Visible tokens | Steps | Upstream tok/s | Combined tok/s | Gain | Story | Dialogue |
|---|---:|---:|---:|---:|---:|---:|---:|
| EXACT 16 | 487 | 193 | 25.75 | 28.19 | +9.47% | +9.60% | +9.36% |
| FAST 64 | 361 | 113 | 31.62 | 34.47 | +9.02% | +9.01% | +9.03% |
| FAST 16 | 361 | 131 | 29.98 | 33.23 | +10.85% | +10.94% | +10.73% |

All 1,113 input IDs, 2,304 generated IDs and per-token counters matched
their same-configuration controls. Mean prefill times (upstream → combined)
were 576.9 → 542.9 ms, 137.2 → 126.8 ms and 136.0 → 127.8 ms respectively.
The decode rates exclude model loading, prefill and reasoning.

The workspace passed on upstream (654 passed, 138 ignored) and the combined
engine (655 passed, 139 ignored). Separate GPU checks passed for canonical
projection parity, mode switching on one packed model, DFlash-2 reset and
capacity, and adapter parity. Review fixes covered the consumer-only
barrier, canonical fallback for signed or nonfinite scales, and wide launch
limits before packing.

All 13 embedded CUDA modules matched independent `sm_121a` compilations.
Only `muse_glimmer` differed between builds (SHA-256 prefixes `645e6f5c3400`
→ `23aeaed3293d`). The uninstrumented combined release contained the same
modules as the timed build. Cargo tracked 240 kernel inputs including the
two new headers. In an isolated rebuild, changing only `nvfp4_mma.cuh`
recompiled and relinked `muse_glimmer`, `prefill_mma` and `qwen35`; all
three matched fresh compilations.
