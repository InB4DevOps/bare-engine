# Task 6 — Qwen3.5 text engine and sequence parity

Worktree `/tmp/opencode/bare-qwen35-design`, branch `design/qwen35-text`, base `b0c7faa`. The engine loads revision `f0b7c9e722f5565102fff8481c99e4d86ae099c7` directly. All sequence comparisons use `fix1/reference/manifest.json`, SHA-256 `144a461e13d8541bbffed8f8a6e02780f9979506e8917d7f0159c0d8381d99e2`. It was frozen before this engine existed.

**Status: DONE.** Implementation and tests: `c3b6b06094996bd9598f7bf91de6321502198523`. All 13 fixture/chunk combinations passed the unchanged canonical bounds, including the actual self-fed trajectories and all 52 layer comparisons. Both forced and greedy logit hashes match the frozen serial oracle for all five fixtures.

## Interface and state

`bare_model::qwen35::Qwen35Engine::load(dir: &Path, ctx: CudaContext, guard: &MemoryGuard, max_seq_len: usize) -> Result<Self, String>` constructs one sequence. It validates the config and shard binding, checks the shared estimate against the live hard ceiling, uploads the typed text weights and untied head into their aligned arena, then initializes the stream and state. No checkpoint conversion or reference-runtime dependency. The projections consume the serialized scales; activation packing stays on device.

`BareModelEngine::{prefill,decode_step}` return the argmax of the last valid row and `logits()` exposes that row as 248,320 FP32 scores. Embedding rows are copied device-to-device. A chunk passes through 64 decoder layers, including 48 GDN layers with distinct persistent FP32 matrices and BF16 convolution histories and 16 full-attention layers with calibrated E4M3 K/V. Layers 0–55 use packed NVFP4 MLP projections and 56–63 use FP8. The head normalizes and projects only the last committed input row. `prefill_observed(tokens, layers, callback)` also reads that token's post-residual BF16 activation, widened to FP32, at the selected layers. No observation copies in ordinary generation.

The loader uses the task-2 plan: 21,646,588,928 weight-arena bytes; 32,768 KV bytes per context position; 150,994,944 recurrent and 2,949,120 history bytes; 993,280 device logits bytes plus a host mirror. Chunk workspace is `min(capacity,64) × 249856` bytes. Four BF16 hidden slabs and three FP32-sized intermediate slabs fit the existing estimate. Projected operands occupy the first intermediate slab; the last two are reused for packing, convolution intermediates or attention partials in stream order. The intermediate buffers do not grow with context.

Append validates the entire token slice and remaining capacity before enqueueing. It invalidates the sequence before the first enqueue and commits position/logits only after synchronization and a successful transfer. Invalid state hides logits and requires reset. Reset zeros both GDN state planes and moves the cursor to zero; rows beyond the cursor in KV are unreachable until overwritten. `prefix_reuse_len` returns zero. The lifecycle test fills position 65 with one append (64+1), rejects the next append with logits intact, rejects a bad ID after a valid prefix, then successfully continues. It interrupts a later append after layer 3, checks the old committed cursor and hidden logits, rejects continuation, and verifies reset+replay and a separate serial replay against fresh B over every final score.

## Reproduce

On the GB10 host:

```bash
cd /tmp/opencode/bare-qwen35-design
R=/tmp/opencode/qwen35-oracle/fix1
D="$R/engine"
export RUSTUP_HOME=/tmp/opencode/bare-rustup CARGO_HOME=/tmp/opencode/bare-cargo
export PATH="$CARGO_HOME/bin:$PATH" CARGO_TARGET_DIR=/tmp/opencode/bare-qwen35-build
export BARE_QWEN35_MODEL="$HOME/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-NVFP4/snapshots/f0b7c9e722f5565102fff8481c99e4d86ae099c7"
export BARE_QWEN35_REFERENCE="$R/reference/manifest.json"
export BARE_QWEN35_PROJECTIONS="$R/projection/real" BARE_QWEN35_DELTA="$R/delta/real65"
sha256sum "$BARE_QWEN35_REFERENCE"
(cd "$BARE_QWEN35_MODEL" && sha256sum model.safetensors config.json model.safetensors.index.json)
cargo test --release --locked -p bare-model --lib pinned_text_binding -- --ignored --nocapture
flock /tmp/bare-gpu.lock cargo test --release --locked -p bare-model --test qwen35_parity \
    -- --ignored --nocapture --test-threads=1 > "$D/final-all.log" 2>&1
flock /tmp/bare-gpu.lock cargo test --release --locked -p bare-cuda --test kbench \
    kbench_qwen35_ -- --ignored --nocapture --test-threads=1 > "$D/final-kbench.log" 2>&1
flock /tmp/bare-gpu.lock cargo test --workspace --locked > "$D/final-workspace.log" 2>&1
cargo clippy --workspace --all-targets --locked -- -D warnings > "$D/final-clippy.log" 2>&1
rustfmt --edition 2021 --check crates/bare-cuda/src/qwen35_kernels.rs \
    crates/bare-model/src/qwen35/mod.rs crates/bare-model/tests/qwen35_parity.rs
git diff b0c7faa --check
```

The checkpoint, oracle arrays, diagnostic scripts/binaries, and raw traces are outside the worktree. `$R/pod` acquires the same GPU lock and runs the pinned offline image (`785fd756b4ae`) with the task-1 settings. Additional reproductions on this host:

```bash
"$R/pod" /out/engine/trace.py        > "$D/ref-raw-repro.log" 2>&1
"$R/pod" /out/engine/trace-serial.py > "$D/ref-serial.log" 2>&1
"$R/pod" /out/engine/trace-all.py    > "$D/ref-all.log" 2>&1
"$R/pod" /out/engine/op2.py          > "$D/prof.log" 2>&1
"$R/pod" /out/engine/component.py rust > "$D/component.log" 2>&1
flock /tmp/bare-gpu.lock ~/ai-toolkit/.venv/bin/python "$D/m89-device.py" > "$D/m89-device.log"
for case in rust thinking_off thinking_on; do
    flock /tmp/bare-gpu.lock ~/ai-toolkit/.venv/bin/python "$D/online.py" "$case" online.cubin \
        > "$D/$case-online.log"
done
```

## What differed and how it was localized

* `red.log`: test initially failed to compile because there was no engine. Real lifecycle verification preceded numerical tuning. In `parity1.log`, the initial implementation failed the frozen gates. Capturing the raw `[42]` operator inputs/outputs in vLLM reproduced its frozen teacher-logits SHA `7a857ef4935c10566da71e8475836f4668291c1d05401de29058c0e6cbfd17c6`. Hidden RMS must use the **unrounded** FP32 residual sum, save a separately rounded BF16 residual, and use the forward's FP32 mean reduction order. SwiGLU must round SiLU to BF16 *before* multiplying by `up`; a single fused round differed in 4,471 of 17,408 layer-0 raw-prompt values. Correcting these recovered all four canonical layer checks on `[42]` and its actual greedy trajectory.
* The earlier BF16 A/B projection reproduced most individual gate words but a single bit persisted in recurrence. In the independent serial Rust trace, position 5, layer 2, B channel 43 was `0x3dc5` vs `0x3dc4`; five gated outputs differed at that position, and the difference spread in later positions. Profiling the actual merged `[B|A]` projection showed cuBLAS GEMV with a `[32,4,1]` block at M=1. The native kernel now issues one FP32 dot per warp with column `lane + 32*j`, then a warp sum and BF16 output round. Rows remain batched on the GPU; the reduction within each row is independent of chunk size. Isolated Rust replay with captured inputs matched all A/B, GDN gated outputs, RMS, SwiGLU and tested dense projection words across 64 layers and 28 serial positions.
* At M=8 and M=9 the **actual merged** PyTorch projection uses WMMA BF16 split-K partials, grid `[8,1,16]`, plus a reduction, not the one-row GEMV. The comparison used layer-0 normalized checkpoint rows and all 48 outputs per gate. Versus the merged batched reference, M=8 differed in 89/384 A and 92/384 B words; M=9 in 99/432 A and 104/432 B. Max absolute differences were 0.0625 (A) and 0.03125 (B) at both shapes. These are batch-shape effects; the task-5 split-weight fixture is not the merged batched operator. The BARE kernel deliberately implements the per-row reduction. Frozen sequence tests score all chunk sizes against **the same canonical single-run rows**.
* With the A/B correction, the next Rust divergence was at position 13, layer 23, gated attention channel 2051: `0xba68` vs `0xba67`; 20/6,144 words differed. Replaying with identical Q and byte-identical K/V and comparing directly to XQA reproduced it. An FP64 diagnostic isolated the rounded softmax probability at key 10. The reference forms the shared KV scale and the Q:V ratio separately: at layer 23, FP32 `(k_scale/v_scale)*v_scale` differs from `k_scale` by `3.7252903e-9`. Preserving that order resolved the discrepancy. Short attention uses BF16 tensor-core reductions for QK, the softmax row sum and PV. Across the 64-key boundary, the row sum incorporates an FP32 tile scale while the probabilities entering PV are rescaled in BF16. Rescaling two completed numerators instead produced different rows. `rust-online.log`, `thinking_off-online.log`, and `thinking_on-online.log` each show zero different gated BF16 outputs on independent serial operator inputs across all 16 full-attention layers, including positions 64–66 in thinking-on.
* The numerical gate uses all vocabulary scores and the fixed teacher ID, not sampled-token likelihoods. NLL uses FP64 log-sum-exp with the oracle's pairwise reduction: an ordinary left-to-right float64 sum can put an identical serial-row metric a few ULPs beyond an inclusive frozen bound. `$D/pairs.py` independently reproduces all five frozen serial NLL values at full precision. The tolerance file and acceptance rules were not modified.

The M=8/9 investigation had two controls. First, the original task-5 split-weight fixture matched the old BARE path for all A/B words at M=8 and all but one B word at M=9; QKV/Z matched at both sizes (`diffs1.txt`). Second, the final GPU path matched merged-weight **one-row** PyTorch GEMV on every gate word for both M=8 and M=9 (`m89-device.log`). Checks of mean absolute error against the batched WMMA runs gave A/B `0.00152365 / 0.00125014` at M=8 and `0.00148095 / 0.00132938` at M=9. This distinguishes reduction order from gate order, data layout and the subsequent recurrent transition.

## Sequence measurements

Each case has eight teacher-forced rows at the frozen positions and a separate reset followed by eight **self-fed** greedy predictions. Scores/hidden states are compared to `single`; teacher winners must also be observed at that position and within its case's near-tie bound. The entire emitted greedy path must occur in the manifest, with the canonical score gap checked at the first differing token. Four post-residual checks cover layers 0, 3, 55, 56. Inputs, forced tokens, reference hashes and full-precision bounds are in `$BARE_QWEN35_REFERENCE` under `cases.<name>`. `[42]` has only one possible prompt partition. The other cases run actual chunks of 1, 7 and 64 (e.g. 60 = eight 7s + 4); the lifecycle test also crosses the internal 64-row limit.

The prompts are raw `[42]`; Rust `fn sum_squares(xs: &[i32]) -> i32 {\n    xs.iter()`; prose `After the rain, the little garden behind the library`; and `Name one planet in the solar system.` with the shipped template rendered separately with thinking enabled and disabled.

All 13 runs passed every canonical gate. Metrics below are for eight positions per case; each tested chunk size gave the same metrics and hashes. The layer columns give maximum / mean absolute error across `8 × 5120` values (means rounded for display only). Full-precision candidate values and frozen upper bounds appear side by side in `final-all.log`.

| Case | Positions | Chunk sizes | Logit max | Logit mean | Mean abs NLL (nats) | Strict teacher top-1 |
|---|---|---|---:|---:|---:|---:|
| rust | 20–27 | 1, 7, 64 | 1.5390625 | 0.166979886 | 0.032492445 | 8/8 |
| prose | 9–16 | 1, 7, 64 | 1.125 | 0.135432150 | 0.102530054 | 8/8 |
| raw_ids | 0–7 | 1 | 0 | 0.000000000 | 0.000000000 | 8/8 |
| thinking_on | 59–66 | 1, 7, 64 | 8.359375 | 0.653552682 | 0.330367827 | 6/8 |
| thinking_off | 19–26 | 1, 7, 64 | 4.765625 | 0.183215642 | 0.189576743 | 8/8 |

| Case | Layer 0 | Layer 3 | Layer 55 | Layer 56 |
|---|---:|---:|---:|---:|
| rust | 0.0625 / 0.000406901 | 0.5 / 0.003654998 | 6.75 / 0.286030655 | 7 / 0.303498288 |
| prose | 0.0625 / 0.000551277 | 0.25 / 0.003628500 | 7 / 0.257376932 | 7.5 / 0.271729418 |
| raw_ids | 0 / 0.000000000 | 0 / 0.000000000 | 0 / 0.000000000 | 0 / 0.000000000 |
| thinking_on | 0.0625 / 0.000425789 | 0.625 / 0.003401535 | 18.203125 / 0.895862783 | 15.5 / 0.954445621 |
| thinking_off | 0.125 / 0.000401488 | 0.375 / 0.003169326 | 7 / 0.296101074 | 5.5 / 0.313958605 |

| Case | Actual greedy IDs | First difference from canonical (zero-based) |
|---|---|---|
| rust | [198, 285, 641, 2117, 21729, 87, 91, 830] | None |
| prose | [557, 264, 9156, 13, 561, 2748, 995, 978] | None |
| raw_ids | [3649, 1277, 54647, 175134, 188420, 1524, 30248, 80338] | None |
| thinking_on | [1596, 1144, 310, 4087, 1156, 25, 328, 657] | 2 |
| thinking_off | [44, 1506, 248046, 198, 248044, 248045, 248045, 248045] | None |

Thinking-on teacher rows 4 and 5 selected 364 and 264 instead of 310 and 799 (canonical score gaps 0.625 and 0.125). Its greedy path selects 310 instead of 4087 at row 2 (gap 2.25); the complete subsequent path matches the recorded serial run. The other four greedy trajectories match canonical exactly. Greedy EOS is fed back when seen to test the full eight-step trajectory.

Two independent invocations (`final-parity.log` and `final-all.log`) produced the same hashes over eight complete FP32 rows, including each repeated chunk schedule. Hashes below are **candidate** hashes, not the canonical scores used to set the gate.
| Case | Forced SHA-256 | Self-fed SHA-256 |
|---|---|---|
| rust | `3869a9b676b621a387f7da9ab064ecff5752863c1460e395922fe4003938496e` | `6039dc6d87f94af6cebb17a66783b473022cb95a027bd2b818861983e1ad674d` |
| prose | `dcaee1efddda9ca7d26bc24b2d7a38b7ab0d2dfefa4f4048e798dbb5af1b6fbe` | `4b851133ac89b0b128b4107c63c73465fb3843e954b19db8462c973a12924c9c` |
| raw_ids | `7a857ef4935c10566da71e8475836f4668291c1d05401de29058c0e6cbfd17c6` | `06736a99ce0b509b4fb4cfd6479b6a1a4ed33a43fe5a8ce44ec9781f4ca45d14` |
| thinking_on | `cbcd1288ac5d1b24b0ebd219e330a684b9785aa4a5692cf9f34874d4e33f1a07` | `dfd6099b4b327f54df1e53c2fc0acae254acdc07275bd34b85e191d1bc65dbf9` |
| thinking_off | `72390e2f735e19c9817084c9f773cedc2410feffca106d09f7afcdd4996789df` | `59eecbdcc55482ba3d04a6f21ee307c9434c554362296a378064a440f50e8cfe` |

For all five cases, both hashes also equal the independently frozen **serial** reference. This comparison is descriptive; the test always applies the canonical single-run bounds.

## Verification and limits

- `final-all.log`: 3/3 explicit release tests passed (manifest, real 65-token sequence lifecycle, checkpoint parity), 172.38 s. `final-parity.log`: separate full numerical run, 123.68 s. `final-metric-audit.log`: all 13 candidates' two hashes matched independently checksummed serial arrays, and the original Python capture formulas exactly reproduced the Rust comparison metrics. Reproduce the evidence tables with `python3 "$D/summarize-task6.py"` and the audit with `~/ai-toolkit/.venv/bin/python "$D/audit-task6.py" final-all.log` from the worktree.
- `final-binding.log`: pinned model binding passed, including the 1,620 text tensors and shared 128k plan. `source-verified.sha256`: actual safetensors payload, config and index hashes equal the manifest; payload SHA-256 `c473512c70eace07e2256fe9fd76596ac03e3295bee7d54cfb72676416afcc05`.
- `final-kbench.log`: all three release GPU regressions passed with real projection and GDN fixtures. Real length-65 GDN max state error was zero; sample warm one-layer timings were 0.0200 ms at M=1 and 0.1641 ms at M=65. The task-4 fixture had zero difference vs XQA at bases 0, 3 and 63, and passed the original bound at base 131,068 (one-row 4.551 ms / four-row 9.467 ms, attention only). These are not end-to-end throughput numbers.
- `final-workspace.log`: 115 passed, 0 failed, 36 ignored. Workspace Clippy passed with warnings denied, changed Rust modules passed rustfmt, scoped diff passed the whitespace check. No fixture, threshold, checkpoint, dependency or existing model's inference behavior changed.
- Whole-model evidence here covers the frozen fixtures and lifecycle at 65; the 131,068-position measurement is a kernel fixture. End-to-end 32k/65k/131k throughput and capacity are later work. Task 7 owns CLI/HTTP integration, chat rendering and both generation EOS IDs. This engine implements the existing single-ID trait method (`248044`); parity tests take eight actual predictions even if an EOS appears. Cancellation is tested at the state-management boundary via an observer error. A permanent device/driver failure can still make reset fail.
