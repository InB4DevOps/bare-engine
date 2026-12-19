# Muse Glimmer decode integration

**Goal:** Include the benchmarked GB10 kernel and DFlash-2 changes on `feature/glimmer15`.

**Architecture:** Compile the optimized CUDA code with the existing Muse module.
Use normal prompt tiles to seed the matching local NVFP4 assistant. The target
owns all token decisions; consume verified predictions one at a time through
`BareModelEngine::greedy_step`. Use the existing `--drafter` and `--draft-steps`
options, with auto for tree verification and explicit steps for linear verification.

### Task 1: Port the measured decode paths

**Files:** Muse kernels, launchers, build rules and tests in `crates/bare-cuda`;
shared DFlash-2 selector and callers; `crates/bare-model/src/muse_glimmer/`,
`crates/bare-model/tests/muse_glimmer.rs`, `crates/bare-cli/src/`, `README.md`
and `recipes/muse-glimmer-1.5-30b-nvfp4.md`.

- [x] Reproduce the rejection of a local assistant. Test attention isolation,
      cursor and cache behavior, and parity with target-only decode.
- [x] Port packed projections, DP4A MLP, normalization, attention, and argmax.
- [x] Validate assistant tensors and memory; port proposals and target verification.
- [x] Wire CLI and document options. Verify the raw prompt hash against `ac07da3`.
- [x] Run `cargo test --locked --workspace`, checkpoint-backed Muse tests, release
      build, Clippy and diff checks. Expected: no failures and matching tokens.
- [x] Commit the integration to the feature branch.
