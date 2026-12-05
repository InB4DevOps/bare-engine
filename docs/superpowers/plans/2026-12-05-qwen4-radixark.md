# RadixArk Qwen4 text inference implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate and stream text on GB10 directly from `RadixArk/Qwen4-35B-A3B-NVFP4`.

**Architecture:** Add a `qwen4_moe` text engine behind `BareModelEngine`, a native Qwen4 codec, and a CLI-owned HTTP adapter. Share checkpoint mapping and CUDA operations only where their contracts match; a Qwen3 attention layer, prefix-cache snapshot, or tokenizer cannot stand in for its Qwen4 counterpart.

**Tech stack:** Rust, CUDA Driver API, `sm_121a` kernels, mmap safetensors, tiktoken BPE ranks. SGLang is a verification tool only.

**Spec:** [Approved Qwen4 design](../specs/2026-12-05-qwen4-radixark-design.md)

**Follow-up results:** [Layer trace, SGLang precision controls, and tiled 8K prefill](2026-12-05-qwen4-prefill.md).

## Global constraints

- Validate revision `7d83fac3c8f038eebf69d6373e332853fb5001a7`; do not convert the checkpoint.
- Preserve group-16 W4A4, scalar activation scales, FP8 PLE with its common scale, and remaining native text weights. No Python at inference time.
- Single text request at a time; no vision/video, draft model, persistent prefix caching or multi-lane inference.
- Use `MemoryGuard` on both 64 and 128 GB budgets. Run GPU commands under `flock /tmp/bare-gpu.lock`. Keep CUDA out of `bare-server`.

## Review focus

1. A partial Hub snapshot must not be used as a complete checkpoint (task 2).
2. User-supplied protocol literals and UTF-8 crossing token boundaries must survive text and streaming paths (tasks 3 and 8).
3. Explicit context sizes must fail cleanly even if intermediate byte arithmetic overflows (task 4).
4. A partial compression group or tied sparse index score must not expose future tokens (task 6).
5. A disconnected stream must not leave the next request with old recurrence, PLE history or indexer state (tasks 7 and 8).

---

### Task 1: Capture the reference before implementing inference

**Files:** `scripts/qwen4_reference.py` (test-only capture), `crates/bare-model/tests/fixtures/qwen4/` (small reference IDs and provenance).
**Interface:** JSON cases containing input IDs, forced continuation IDs, per-position greedy IDs and forced-token log probabilities; manifest records model and engine revision, flags, hardware and state/indexer precision.

- [ ] Snapshot the pinned RadixArk revision once, reusing cached files. Validate the reference tokenizer against the literal-`<think>` example in its `README-tokenizer.md`.
- [ ] Test the trace reader rejects a mismatched model revision, missing position or non-finite log probability. Capture raw text and multi-turn chat cases; use fixed input IDs for model comparisons.
- [ ] Obtain reference outputs from SGLang `/generate` with deterministic greedy settings, no NEXTN/DFlash2, and input log probabilities for the supplied continuation. Verify the one-token shift by checking the first continuation token independently against the prompt's next-token distribution. Do not equate greedy generation after a divergence with teacher forcing.
- [ ] Cover short text, convolution boundaries and a prompt with more compressed candidates than `indexer_budget`. Record hashes for long inputs rather than duplicating checkpoint data. If a compatible reference host is unavailable, record the missing trace, continue native tasks, and keep the release gate closed. Commit the reproducible capture material.

### Task 2: Inspect the native checkpoint and resolve its files

**Files:** `crates/bare-model/src/qwen4/{mod.rs,weights.rs}`, `src/lib.rs` and `src/model_engine.rs` in that crate; `crates/bare-cli/src/{main.rs,chat_cli.rs}`; `crates/bare-model/tests/qwen4.rs`.
**Interfaces:** `Qwen4Config::from_dir(&Path) -> Result<Self,String>`; `Qwen4Weights::open(&Path, &Qwen4Config) -> Result<Self,String>` owns `ShardedSafetensors` and validated text bindings. `ModelKind::Qwen4Moe` selects these paths.

- [ ] Add failing tests: nested type is `qwen4_moe_text`; layer schedule has `(30,10)` recurrent/sparse layers; 128 PLE shards share one scale; missing `experts.0.gate_proj.input_scale`, a wrong packed extent, or a duplicate index binding yields a named error. Verify `has_required_files` rejects a missing shard and accepts a complete snapshot without root `tokenizer.json`.
- [ ] Run `cargo test -p bare-model --locked --test qwen4` and CLI resolver tests; verify the missing implementation explains the failures.
- [ ] Parse and validate the pinned config, quant metadata and index/header agreement using checked shape arithmetic. Separate `lm_head` and `model.language_model` text bindings from vision and MTP. Reuse `ShardedSafetensors`; preserve existing callers if extending its index validation. Keep other architecture dispatch explicit: until task 8, Qwen4 generation must return an unsupported error, never fall through to Inkling.
- [ ] In `main.rs` share one Qwen4 file manifest between cache detection and download: config, quant metadata, generation/tokenizer config, `tiktoken.model`, weight index, and its unique shards. Prevent competing resolvers from racing a `.part` file. Route `inspect` before the existing Inkling parser. Verify local and Hub inspection on the real checkpoint and repeat the tests; commit.

### Task 3: Implement Qwen4 text encoding and termination

**Files:** `crates/bare-model/src/qwen4/tokenizer.rs`, `crates/bare-model/{Cargo.toml,src/model_engine.rs}`, `Cargo.lock`, `crates/bare-model/tests/qwen4.rs`.
**Interfaces:** `Qwen4Tokenizer::{from_dir(&Path),encode_raw(&str),encode_chat(&[serde_json::Value], f32)}` return `Result<Self,String>` or `Result<Vec<u32>,String>` respectively; `BareModelEngine::is_eos(&self, u32) -> bool` defaults to equality with `eos_token_id()`.

- [ ] Assert exact reference ID arrays for raw Unicode, adjacent turns, reasoning modes and literal `<think>`. In the published high-effort example, assert user suffix `[13,361,26003,29]` and assistant suffix `[74455,198,248068]`. Test both 248046 and 248044 as Qwen4 terminators and leave single-EOS behavior intact.
- [ ] Run the targeted tests red. Read base64 byte/rank pairs using a Rust BPE implementation supporting the checkpoint's pre-tokenization pattern. Implement ordinary-text spans and explicit protocol IDs following the pinned `tokenization_qwen4.py` and `encoding_qwen4.py`. Reject unsupported message forms before encoding. Separate sampled vocabulary from tensor padding and implement incremental byte decoding for streaming.
- [ ] Use the EOS predicate in shared generation without changing existing callback semantics; suppress protocol terminators in the Qwen4 presentation path. Re-run Qwen4 and existing generation tests; commit.

### Task 4: Budget weights, scratch and complete hybrid state

**Files:** `crates/bare-model/src/qwen4/{memory.rs,weights.rs}`, `crates/bare-model/tests/qwen4.rs`.
**Interface:** `Qwen4MemoryPlan::for_context(&Qwen4Config, &Qwen4Weights, &MemoryBudget, Option<usize>) -> Result<Self,String>` returns context and separate byte counts for text weights, fixed state, context state and scratch.

- [ ] Test exact-budget and one-byte-short cases, `Some(0)`, `Some(usize::MAX)` and simulated 64/128 GB budgets. Assert the FP8 PLE data is counted once; exclude unbound vision/MTP payloads. Run red.
- [ ] Derive checked extents from validated tensors: KV, compressed keys and trailing indexer group, GDN matrix and conv history, PLE history, residual streams, aligned kernel workspaces and staging peaks. Map PLE shards read-only, retaining their lifetimes through GPU use; account for allocation/registration granularity. If a zero-copy CUDA mapping is unavailable, gather required rows into bounded scratch without staging the whole table.
- [ ] Wire this same plan into inspect and load before device allocation. Exercise a rejected explicit context and auto context under both budgets. Re-run focused tests; commit.

### Task 5: Validate experts, PLE and residual mixing independently

**Files:** `crates/bare-cuda/{build.rs,kernels/qwen4.cu,src/qwen4_kernels.rs,src/lib.rs,tests/kbench.rs}`; `crates/bare-model/src/qwen4/weights.rs`.
**Interface:** `Qwen4Kernels` contains typed launches for PLE lookup/projection, hyper-connection read/write, and routed-plus-shared expert evaluation. Bindings distinguish `input_scale`, `weight_scale`, and `weight_scale_2` for each gate/up/down matrix.

- [ ] Write `qwen4_ple`, `qwen4_hyper_connection` and `qwen4_experts` device tests against independent small scalar reference calculations. Use non-unit unequal scales, unequal routed logits, a nonzero shared gate, all four streams, and n-grams spanning both a chunk and shard boundary. Assert row IDs exactly and intermediate numerical errors against the reference dtype's rounding.
- [ ] Run `flock /tmp/bare-gpu.lock cargo test -p bare-cuda --locked --test kbench qwen4_` red. Follow the reference forward equations, including n-gram multipliers, history padding, shared gate, routing normalization, and per-projection activation quantization. Reuse the existing NVFP4 math only after checking layout and scale conventions. Compile wrappers for the existing `compute_121a,sm_121a` target.
- [ ] Run the same tests green and check one real layer's gathered PLE rows and scaled projections. Commit.

### Task 6: Implement causal Gated DeltaNet and Qwen Sparse Attention

**Files:** `crates/bare-cuda/{kernels/qwen4_attention.cu,src/qwen4_kernels.rs,build.rs,tests/kbench.rs}`, `crates/bare-model/src/qwen4/attention.rs`.
**Interface:** typed recurrent and sparse state views consumed by the corresponding layer launch; each call consumes contiguous positions and updates only that request's state.

- [ ] Test GDN convolution and recurrence on zero/nonzero initial state for one token, four tokens, and split chunks. Check every output row and final state against an independent scalar reference. For QSA check causal mask, partial rotary dimensions, output gate, compression ratio 4, local/trailing positions and top-budget selection. Make one fixture exceed the selection budget; perturb future tokens and assert earlier outputs remain unchanged.
- [ ] Run attention kernel tests red. Use the same-weight reference model's update/selection equations, including ordering and ties; do not implement ordinary dense attention as a substitute once pruning applies. Bind the pinned config's state precision and report reference overrides in comparisons.
- [ ] Run `flock /tmp/bare-gpu.lock cargo test -p bare-cuda --locked --test kbench qwen4_attention` green; commit.

### Task 7: Assemble and verify the whole engine

**Files:** `crates/bare-model/src/qwen4/{engine.rs,mod.rs}`, `crates/bare-model/src/{model_engine.rs,lib.rs}`, `crates/bare-model/tests/qwen4.rs`.
**Interface:** `Qwen4Engine::load(dir: &Path, ctx: CudaContext, guard: &MemoryGuard, max_seq_len: Option<usize>) -> Result<Self,String>` and the existing `BareModelEngine` contract.

- [ ] Add checkpoint-backed tests for whole-prompt versus chunked prefill, tokenwise decode versus teacher forcing, and request A/reset/request B versus fresh B. Compare intermediate layer outputs when locating drift. Check refusal of an overlong input *before* mutating state. Run on GB10 red.
- [ ] Bind the validated weights and memory plan; implement token embedding, PLE at `layers.1`, the configured 40 attention/MoE layers with hyper-connections, final mixing/norm and LM head. Use a single state-transition path first; optimize chunked prefill only against the verified path. Initially return zero from `prefix_reuse_len` and reset all request state on replay or failure.
- [ ] Under the GPU lock, verify finite logits and greedy hashes on repeated runs. Run task 1's teacher-forced traces, reporting first divergent token and mean next-token NLL; investigate systematic divergence rather than loosening tolerances. Commit engine and regression tests.

### Task 8: Connect all entry points and qualify the recipe

**Files:** `crates/bare-cli/src/{main.rs,chat_cli.rs,qwen4_cli.rs}`, `recipes/qwen4-35b-a3b.md`, `README.md`. Use the existing `bare-server::InferenceBackend` interface.

- [ ] Test local/raw and HTTP chat produce the same IDs for the same encoded prompt and sampling settings. Test SSE split UTF-8, both terminators, disconnect followed by unrelated chat, input length errors, and rejection of images/drafters/multi-lane or persistent-cache options without poisoning the next request. Verify the tests fail before routing.
- [ ] Add `Qwen4Backend` owning the engine and tokenizer. Connect `run`, `bench`, `chat` and `serve`; route structured messages through task 3 before generation. Implement serialized streaming and token counts using the existing server conventions. Preserve Qwen3 and Inkling dispatch.
- [ ] Run `flock /tmp/bare-gpu.lock cargo test --workspace --locked` and `cargo clippy --workspace --all-targets --locked -- -D warnings`. Smoke-test actual CLI commands, local multi-turn chat and both serving protocols. Lock the server or benchmark process for its entire lifetime.
- [ ] Benchmark single-stream 8K with fixed input IDs, prefix reuse and speculation disabled. Record time to first token, prefill/decode tok/s, host memory, context achieved, revision and flags on 128 GB and under `--max-mem-gb 64`; label a capped run as such. Match the Basalt GB10 workload at `cea5baa9`; label 93.45 tok/s as speculative, not a plain-decode target.
- [ ] Publish recipe/README support only with verified same-weight quality and actual GB10 results. Commit integration and verified recipe; otherwise report exactly which validation remains open.

## GB10 baseline measurements

Single request, greedy decoding, no drafter or prefix reuse. The host had 121.7 GiB of physical unified memory, driver 580.178.04 and CUDA toolkit 13.0.88. Both memory profiles ran on that same host. The 64 GiB result is a BARE memory-budget cap, not a second machine.

| `--max-mem-gb` | Prompt / generated tokens | Load | Prefill | Decode | Max process RSS | Output hash |
|---:|---:|---:|---:|---:|---:|---|
| 64 | 8192 / 128 | 10.48 s | 515.52 s (15.9 tok/s) | 14.03 tok/s | 21.51 GiB | `fcc25c5cc2b5c325` |
| 128 | 8192 / 128 | 52.04 s | 508.59 s (16.1 tok/s) | 14.19 tok/s | 21.50 GiB | `fcc25c5cc2b5c325` |

Process RSS is from `/usr/bin/time -v`; it does not measure total CUDA plus CPU allocations. The model binds 44,250,802,716 bytes of text weights including the mapped PLE table. The engine is tokenwise in both prefill and decode. The automatic 32,768-token allocation target is not a measured generation length.

Reproduce the prompt and workload (`b10d895` CLI, `e7dc99e` native forward):

```bash
prompt=$(python3 -c 'print(" History"*8187 + " The capital of France is", end="")')
flock /tmp/bare-gpu.lock /usr/bin/time -v target/release/bare bench \
  RadixArk/Qwen4-35B-A3B-NVFP4 --prompt "$prompt" \
  --tokens 128 --max-seq-len 8848 --max-mem-gb 64
```

The prompt is synthetic and fixed for repeatability. Basalt's published 93.45 tok/s uses its converted pack and DFlash2, so it is not a direct plain-decode comparison. The non-speculative, same-weight SGLang baseline is in `crates/bare-model/tests/fixtures/qwen4/sglang-gb10.json`, with the exact launch flags and per-token predictions.

On this host, three device tests passed (scaled expert dot product, recurrent state update, and selected KV rows). On the full checkpoint, reset plus split prefill/decode reproduced every final logit from whole-prompt prefill. Local chat, raw completion, OpenAI and Anthropic streaming, and an unrelated completion after client disconnect also passed.

The default GB10 SGLang recipe matched BARE's greedy ID at 11/12 forced positions. The first difference was case 1 offset 0: BARE `19` (`4`), SGLang `332` (`**`). On the same supplied continuations the mean NLL was 3.851703 (BARE) versus 4.345768 (SGLang). This small fixture is a regression probe, not a population quality estimate. The reference selected FP4 KV, an FP8 indexer and BF16 recurrent state; BARE used BF16 KV/indexer and FP32 recurrent state.

With BF16 KV and indexer in both engines, BARE matched 13/14 greedy IDs, including both predictions after the 2053-token prompt. Mean forced-token NLL was 3.301473 (BARE) versus 3.458286 (SGLang). The mismatch remained at the same math turn. Changing these cache dtypes did not eliminate it; the cause has not been isolated. Exact parity remains an open release gate. To reproduce the comparison:

```bash
export BARE_QWEN4_DIR="$HOME/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/7d83fac3c8f038eebf69d6373e332853fb5001a7"
export BARE_QWEN4_TRACE="$PWD/crates/bare-model/tests/fixtures/qwen4/sglang-gb10-bf16.json"
flock /tmp/bare-gpu.lock cargo test --release --locked -p bare-model --test qwen4 \
  qwen4_teacher_forced_parity -- --ignored --nocapture
```
