# BARE zero-loss plan: handoff (2026-12-15)

This is for the coding agent that finishes the zero-loss speedup plan for BARE (Qwen4-35B-A3B on an NVIDIA DGX Spark GB10, sm_121a, 128 GB unified memory). The full plan, the Phase 0 measurements and the status table are in the research doc: https://claude.ai/artifact/6Teh58PNb86HLijhNpp98z ("Zero-loss plan" tab). This file is committed on `feat/exact-mode` as `HANDOFF.md`. `~/aldrise-research/zero-loss-plan.md` is an older copy of the plan; prefer this file.

## Read first

Everything below is meant to be enough on its own; these give the depth behind it. Read them before changing code.

- `~/bare-exact/CONTRIBUTING.md`: the repo's rules, including the GPU lock, the quality gates (both EXACT gates) and the speed-claim rules.
- `~/bare-engine/AGENTS.md` (untracked; read-only, never build or edit in `~/bare-engine`): engine notes. It explains why the 16-row MoE tile stays unmerged; the data is in `~/bare-engine/benchmarks/qwen4-prefill16/` (README, results.csv, kernels.csv).
- `~/bare-exact/docs/qwen4-spec.md` (§4) and `~/bare-exact/scripts/qwen4_oracle.py`: the reference numerics, op by op. Any EXACT kernel change must follow them exactly.
- `~/bare-exact/crates/bare-cuda/kernels/qwen4.cu`: all Qwen4 kernels; dispatch is in `crates/bare-cuda/src/qwen4_kernels.rs`, the forward pass in `crates/bare-model/src/qwen4_cuda_backend.rs`.
- Phase 0 raw data in `~/aldrise-research/phase0/`:
  - `gpu/`: the per-kernel profile (`serve_prof.sqlite`, `prof_*.json`), baseline hashes (`hashes.txt`), kbench timings (`kbench.txt`), lanes and SSD logs, and the 54K-token conversation (`turns.json`);
  - `replay_*.tsv` / `.json`: lookup replay at widths 8–128 under each backoff and ramp policy (script: `~/aldrise-research/lookup_replay.py`).
- Window results: `~/aldrise-research/phase1/`, `phase3/`, `lookup/`, `ssd-window.*/`.
- The research doc (needs claude.ai access; optional, since the above has the same data): https://claude.ai/artifact/6Teh58PNb86HLijhNpp98z, tabs "Zero-loss plan" and "Handoff".

You need `ssh e9b5` to work (an alias in the user's SSH config). If it doesn't, ask the user.

## Rules (non-negotiable)

- **BARE EXACT is the default and the defining guarantee.** Output must be bit-for-bit identical to the pinned reference hashes, for the same weights and flags. An EXACT change that alters any hash is rejected, not tuned.
- **BARE FAST is opt-in (`--mode fast`).** It may change the order of additions, but never the precision: no FP8 activations, no FP8 KV, no lossy approximations. Every reordered kernel is listed in `FAST_OPS` (`crates/bare-model/src/exec_mode.rs`) and reported in `X-Bare-Execution` and the bench JSON. Nothing changes silently.
- **Never weaken tests, tolerances, pins or gates.** EXACT pins change only with `scripts/bare_reference.py record --force --reason "…"`, and the reason goes into the manifest history.
- **Each mode is benchmarked and validated separately,** with automated hash comparisons for every optimization.
- **Ship only exact changes.** A change ships only if one of these holds: greedy output is byte-identical to today's plain run; the new kernel's outputs are byte-identical to the old kernel's; or, for sampled decoding, the distribution is mathematically unchanged.
- **Commits:** author `Full Context <262062184+thefullctx@users.noreply.github.com>`, with no co-author line and no Claude footer.
- **No push or PR without the user's OK. No merge into `feat/exact-mode` without the user's OK** (the user may delegate this explicitly).

## Host: e9b5 (ssh alias `e9b5`)

- The remote login shell is **fish**. Wrap scripts as `ssh e9b5 'bash -s' <<'EOF' … EOF`.
- Toolchain: `export PATH=$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH`.
- **Production service:** `bare-qwen4.service` (user unit) runs `~/bare-engine/target/release/bare serve ~/Qwen4-35B-A3B --drafter dflash2 --fp8-dense --port 8080 --lora hermes=… --default-lora hermes`. Health check: `curl localhost:8080/health`, which should return 200.
- **Never build in `~/bare-engine`.** It holds the service's binary, which is v0.9.1, the A/B baseline.
- A second copy of the real model does not fit beside the service. **Any real-model GPU work needs a window:**
  - get the user's explicit approval for each window;
  - stop the service under a `trap` that always restarts it and waits for health 200;
  - run GPU work under `flock /tmp/bare-gpu.lock`.
- Templates: `~/aldrise-research/phase3_window.sh`, `ssd_window.sh`, `lookup_window.sh`, `combined_window.sh`.
- Synthetic-weight kernel tests (kbench, parity) fit beside the service, but still take the GPU lock.
- **Disk is about 96% full** (about 35 GB free). Clean up any caches you write.
- Research outputs live in `~/aldrise-research/` (phase0, phase1, phase3, lookup, ssd-window.*; replay script `lookup_replay.py`).

## Code state

**Worktrees** (each separate from `~/bare-engine`):

| Worktree | Branch | State |
| --- | --- | --- |
| `~/bare-exact` | `feat/exact-mode` | Main branch, at 3545b98 |
| `~/bare-ssd` | `feat/ssd-async-spill` | Merged |
| `~/bare-lookup` | `feat/lookup-backoff` | Merged |

All three are local only; nothing is pushed. The base is origin/master 8054215 (v0.9.1). Sync source edits with `rsync -az --exclude target --exclude .git`, or edit on the host.

**Commits on `feat/exact-mode` since v0.9.1:**

| Commit | Change |
| --- | --- |
| 7a700b4 | EXACT and FAST execution modes, reported on every response (`--mode`, `X-Bare-Execution`, bench JSON) |
| 74fd7ee | Pinned EXACT reference hashes, engine digests, A/B and lanes checks (`scripts/bare_reference.py`) |
| e06baa5 | Synthetic-engine digests pinned from the v0.9.1 kernels |
| 49f21a3 | Last-layer tail skip on non-final prefill chunks; MoE input quantized once per token when experts share input scales |
| 7121c14, b64ec09 | 8K and 24K long-prompt reference cases, pinned from v0.9.1 |
| 57a2941 (merged 764ec58) | SSD prefix spills moved off the request path (background writer, atomic publish, drains on shutdown) |
| aaf9092 (merged 3545b98) | Looser lookup backoff (pause only when fewer than 4 tokens match), width-ramp scaffolding; verify width still 8 |

## How to verify (use all of these)

**1. Kernel byte tests (kbench):** `crates/bare-cuda/tests/qwen4_kbench.rs`. Compare the old and new kernel byte for byte, across:
- tile sizes and row counts, including the boundaries 8/9 and 511/512;
- balanced and skewed routing;
- LoRA on and off.

**2. Engine parity tests:** `crates/bare-model/tests/qwen4_parity.rs`.
- `qwen4_pinned_engine_digests` checks the synthetic engine against pinned digests. Re-record only with `BARE_RECORD_DIGESTS=<commit>` and a stated reason.
- `qwen4_tail_skip_is_bitexact`.
- `qwen4_verify_and_draft_are_lossless`.

**3. Workspace tests:** `cargo test --release --locked --workspace`, plus `cargo clippy --workspace --all-targets --locked -- -D warnings`. The current count is 370 passed.

**4. Reference hashes:** manifest `benchmarks/reference/qwen4-35b-a3b.json`, 21 cases. Every check must pass.
- `python3 scripts/bare_reference.py check --bare <binary>` must report 21/21 EXACT. It also requires plain == DFlash2 within each prompt group.
- `--mode fast` checks FAST. It falls back to the EXACT pins while `FAST_OPS` is empty.
- `bare_reference.py lanes` checks that output is the same whether a request runs alone or alongside others.

**5. Speed:** run `python3 scripts/bare_reference.py ab --baseline ~/bare-engine/target/release/bare --candidate <new> --case … --pairs 4 --iters 1` (interleaved A B B A runs, identical output required). Report median paired change and range. Use the long cases (`base/long8k/plain`, `base/long24k/plain`) for prefill, and `*/dflash2` cases for decode.

**6. Merge rule I used:**
- all tests pass;
- 21/21 EXACT;
- A/B output identical;
- the claimed gain is measured, or the change is explicit groundwork for a later phase.

## Measured so far (vs v0.9.1, all with identical output)

- **Prefill:** +1.4% at 24K tokens, +2.0% at 8K (tail skip plus quantize once).
- **54K-token conversation, turn 2:** 10.0 s → 0.52 s (SSD background write).
- **Decode:** unchanged (noise, ±1%).

## Open items for the current branch

1. Run one GPU window over the **merged** `feat/exact-mode` build: workspace tests, the 21-case check, lanes, and A/B. Each piece passed separately; the combination has not had its own run.
2. Ask the user before pushing or opening a PR.

## Remaining plan, in suggested order

Profile numbers come from Phase 0 (`~/aldrise-research/phase0/`, `profiles/`):
- **32K prefill:** hyper-connections (HC) 28%, QSA 24%, MoE 20%, dense 18%, DeltaNet 8%.
- **Decode:** dense GEMV 25–33%, MoE 31–38%, HC 16–17%.
- **Bandwidth:** MoE is at about 257 GB/s and FP8 dense at about 240 GB/s, of 273 GB/s peak.

### A. Phase 4: faster ordinary decoding (EXACT). Expected code decode +8–12%.

**A1. HC decode kernels toward ~85% of bandwidth.** HC decode reads about 640 MB of BF16 weights per step and is the clearest decode headroom. Keep each output's exact summation order (per-lane FMA order and `warp_sum` tree). Proof: kbench byte equality vs the current `hc_down_decode` / `hc_up_mix_decode` at m = 1..8.

**A2. Adaptive DFlash2 draft length,** decided one step ahead with no host sync. Output is unchanged by construction, since verification decides. Proof: plain == DFlash2 hashes on all cases.

**A3. Lookup continuations appended to DFlash2 drafts.** Same proof as A2.

**Stop rule:** drop kernel work if the kernels already exceed 80% of bandwidth.

### B. Phase 3 leftovers: exact prefill

**B1. HC prefill kernels.** About 24% of prefill:
- `hc_down_silu_prefill` 10.7%;
- `hc_up_mix_prefill` 7.5%;
- `hc_combine_rmsnorm` 6.0%.

They are BF16 CUDA-core kernels with a fixed per-lane FMA order:
- `hc_down_silu_prefill`: N = 256, K = 8192, 8 rows × 16 columns per block; lane k0 = lane*8 + 256j, then `warp_sum`;
- `hc_up_mix_prefill`: 32 rows × 8 columns.

Any EXACT rewrite (more rows per block, better reuse, fusing combine and rmsnorm) must keep that order exactly. Prove it with kbench byte equality vs the old kernel, then measure. `hc_mix` already sub-slices to 512 rows to stay inside L2.

**B2. Shared expert on a second stream** (item 9). Event-ordered; the arithmetic is unchanged. Proof: suite hashes.

**B3. 8,192-token chunks** (item 10). Needs new memory sizing (`MAX_PREFILL_B` is 4096). Proof: byte-identical to 4,096-token chunks.

**B4. Wider MoE tiles** (item 7). Parked: a 16-row trial gained about 1.6% (`~/bare-engine/benchmarks/qwen4-prefill16/README.md`, read-only). Revisit only with new profiling evidence.

### C. Phase 2: wide lookup verify at 16–32 rows (EXACT). Copy/edit target 224 → ~310–350 tok/s.

**C1. A separate wide verify path** built only from kernels that are already byte-identical to single-token decode: row GEMV, W4A4 MoE, QSA decode attention, DeltaNet recurrence. No tensor-core GEMMs. `MAX_LANES` is already separate from `MAX_VERIFY_B` (`paged_batch.rs`).

**C2. Turn on the width ramp** that `aaf9092` scaffolds: grow only on confirmed copies, with a disagreement cap and a prompt-side match index.

Replay at wider widths (copy_edit, tokens per step):

| Width | Before | With ramp |
| --- | --- | --- |
| 64 | 9.37 | 12.80 |
| 128 | 9.60 | 13.24 |

**C3. CUDA graphs** for widths 16, 24 and 32.

**Proof:** every verify row is bit-identical to M = 1 in kbench, and output hashes equal plain on every prompt.

**Accept:** copy/edit gains, while code, prose and JSON stay within ±1%.

**Stop rule:** stop if a 32-row step costs more than 2× an 8-row step. Phase 0 estimated about 2.0×, because MoE experts touched grow from 55 to 102, so measure first.

### D. BARE FAST: tensor-core prefill (opt-in only)

- Tensor-core HC prefill and WY DeltaNet prefill: same BF16/FP32 precision, different summation order. This is where large prefill gains are, likely well beyond the EXACT work.
- Build it only behind `--mode fast`, add each kernel to `FAST_OPS`, and record FAST pins with `bare_reference.py record --mode fast`.
- Validate FAST separately:
  - its own pins;
  - plain == DFlash2 within FAST;
  - lanes;
  - A/B against EXACT.
- EXACT pins must stay untouched, and EXACT must never route through FAST kernels.

### E. Phase 5: lookup at 64–128 rows. On hold.

Store each verified row's DeltaNet update and replay it on commit. Only worth it if Phase 2 shows that wide steps are cheaper than estimated. Stop if a 64-row step exceeds 80 ms.

### F. Phase 6: sampling and tree verification. Low priority.

- Lookup as a fixed proposal for exact speculative sampling.
- Port exact tree verification to Qwen4.
- Proof: chi-square over 100,000+ seeded samples per position must not reject at p < 0.01, and every tree node is bit-identical to its path's plain decode.

### G. Phase 7: context and serving

- Opt-in 512K and 1M context, with BF16 KV and memory accounting.
- More than 8 lanes. 8 lanes currently fail by 819 MiB against the 12 GB OS reserve.
- Turn-boundary snapshots are unneeded: SSD restore is already fast, and the async write is done.
- Proof:
  - outputs at 262K unchanged;
  - needle tests at 128K–1M;
  - snapshot restore byte-identical to fresh prefill.

## Licensing

Aldrise was used only as research input. No Aldrise code has been copied into BARE. Before reusing any Aldrise code directly, check its license and attribution requirements first (see the research doc, Tab 1).
