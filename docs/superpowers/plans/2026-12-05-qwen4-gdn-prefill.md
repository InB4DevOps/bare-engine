# Qwen4 Gated DeltaNet prefill implementation plan

> **For agentic workers:** use `executing-plans` for inline implementation.

**Goal:** Reduce prefill time on GB10 while retaining tokenwise logits.
**Architecture:** One tile projection for `in_proj_qkv/a/b/z`, followed by
the existing per-position convolution, recurrence, gating and output projection.
**Tech stack:** Rust, CUDA Driver API, sm_121a, pinned RadixArk weights.
**Spec:** [GDN prefill design](../specs/2026-12-05-qwen4-gdn-prefill.md).

## Global constraints and review focus

Preserve dot-product order, BF16 rounding and original matrix layout.
Cover partial and full tiles, a one-token call, nonzero starting position,
and recurrence after reset. Bound device scratch for both memory budgets.

### Task 1: Project and consume a tile

- [x] In `bare-model/src/qwen4/ops.rs`, test four packed projection slices
  for distinct inputs against independent scalar `Ops::linear` calls.
- [x] Add a typed launch in `bare-cuda/src/qwen4_kernels.rs` and a CUDA
  kernel in `kernels/qwen4.cu` that shares weight loads across token rows.
- [x] Split projection from causal updates in `qwen4/attention.rs`.
  Gather attention inputs and inject outputs in `qwen4/engine.rs`, keeping
  the four scalar projections as the one-token reference. Run the exact-logit state test.
- [x] Verify the workspace suite and Clippy. Compare Nsight traces, the
  125-position quality fixture and 8192+128 runs at 64/128 GiB to `3d0326c`.

## Baseline and correctness

The 128-token Nsight baseline at `3d0326c` spent 2.252 s in dense kernels
out of 2.549 s of GPU kernel time (5.089 s wall-clock prefill). The four
GDN inputs alone used 0.881 s in 15,360 launches, identified by the three
dense kernels immediately before each `q4_recurrent` and the one after it.
This attribution excludes copies and synchronization.

The GB10 projection test passed for 2, 5 and 16 distinct inputs against
four separate scalar projections per token. The multi-tile engine regression
matched all 248,320 logits at the prompt boundary and after the next decode.
The kernel reuses existing bounded staging buffers: a full tile writes
197,632 FP32 values into scratch with capacity 248,320.

On the identical 128-token Nsight workload the batched GDN inputs used 240
launches and 0.218 s kernel time (previously 15,360 and 0.881 s). Total
profiled prefill fell from 5.089 to 3.587 s with the same first-token hash.
The workspace passed (110 regular tests, 39 ignored); Clippy was clean.
The 125-position broad and 14-position sparse traces reproduced every
baseline greedy ID and printed forced-token log probability. Their strict
SGLang greedy assertions still fail as previously documented.

### Engine bench (8,192 input + 128 generated, greedy)

| BARE memory budget | `3d0326c` prefill | GDN-tiled prefill | Input tok/s | Decode tok/s |
|---|---:|---:|---:|---:|
| 64 GiB | 326.769 s | 232.913 s | 35.17 | 14.47 |
| 128 GiB | 327.680 s | 232.759 s | 35.20 | 14.45 |

Both completed with `fcc25c5cc2b5c325`, matching the original tokenwise
engine. These `bare bench` intervals run from the start of engine prefill
through selection of the first token, separate from the server/client
measurements below.

## Fresh 8K serving comparison

Single GB10, driver 580.178.04, local HTTP, one fresh process per engine
run sequentially under `/tmp/bare-gpu.lock`. Pinned RadixArk weights
(`7d83fac3c8f038eebf69d6373e332853fb5001a7`) already on disk. Identical
raw prompt: `" History" * 8187 + " The capital of France is"`, UTF-8 SHA256
`601bb24d9eb904932626072c4259fca2d7a1fa63b43935d7105bd6310e4eb412`.
Both reported 8192 prompt tokens, zero prefix cache hits and 128 generated
tokens at temperature 0, with no speculation. The continuations differed.

| Metric (one run, seconds unless noted) | BARE GDN tile | SGLang |
|---|---:|---:|
| Server process start → observed ready | 57.758 | 564.999 |
| Server process start → first streamed content | 292.715 | 566.770 |
| Request submission → first streamed content (TTFT) | 234.955 | 1.771 |
| Effective input tok/s (8192 ÷ request TTFT) | 34.87 | 4625.88 |
| Decode tok/s at client (127 intervals after first output) | 14.35 | 34.13 |
| Request submission → stream done | 243.807 | 5.492 |

The client used the host monotonic clock and timed nonempty content, not HTTP
headers or `[DONE]`. The full prompt was sent once after readiness. BARE's
server measured 234.952 s from tokenized prompt to first text (includes
cache reset); SGLang measured 1.763 s from scheduler forward entry to first
token receipt in its tokenizer process, including 1.748 s of engine prefill
(4687.24 input tok/s). The client TTFT row has the same boundaries on both.
Neither endpoint consumes a stream of individual prompt tokens.

BARE: release build, `bare serve <snapshot> --max-mem-gb 128 --max-seq-len
8848`; raw `/v1/completions`, `max_tokens: 128`, `stream: true`. SGLang:
unmodified `docker.io/lmsysorg/sglang:qwen4` (GB10 image manifest
`sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd`,
`0.5.24.dev1+gcd1dc28`), raw `/generate`, stream interval 1, same sampler
and output limit. Server flags:

```
--trust-remote-code --tp 1 --no-ple-offload-embedding --mem-fraction-static 0.65
--qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer
--linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16
--context-length 8848 --max-running-requests 1 --disable-radix-cache --enable-metrics
```

BARE used BF16 KV; SGLang used its default FP4 KV for this target. Startup
excludes image download, container creation and GPU lock wait. The SGLang
clock started immediately before exec of its Python server in a fresh
container, without a mounted compiler/autotune cache. Its logs show 183.49 s
loading weights and roughly 244 s autotuning, followed by CUDA graph
capture. These are first-launch timings, not warm-restart estimates.
