# Native text generation for RadixArk Qwen4 on GB10

## Outcome and approaches

Load `RadixArk/Qwen4-35B-A3B-NVFP4` from the Hub or a local copy with
`bare inspect`, `run`, `bench`, `chat`, and `serve`. The first milestone is
single-request text generation, including streaming, with no draft model.
Use revision `7d83fac3c8f038eebf69d6373e332853fb5001a7` for validation.

The selected approach is a native `qwen4_moe` implementation in BARE. A
Qwen3 recipe or alias would omit Qwen4 operations. Running Basalt as a
subprocess would require a converted pack, and running SGLang as the engine
would lose BARE's native deployment. Use those engines for comparison instead.
Vision, video, MTP, DFlash2, multi-lane batching and persistent prefix-cache
acceleration are outside this first milestone.

## Checkpoint and text protocol

Read `config.json` (outer `qwen4_moe`, nested `qwen4_moe_text`),
quantization metadata, and the indexed safetensors directly. Validate names,
dtypes, shapes, scales and extents before GPU allocation. Bind only the text
target's weights. Preserve the checkpoint's group-16 W4A4 routed experts,
static activation scales, scaled FP8 n-gram embedding, and native precision
for the remaining text tensors. Do not silently quantize the trunk or replace
the RadixArk checkpoint with the Basalt pack.

The root contains `tiktoken.model`, not `tokenizer.json`. Follow the
checkpoint's [text encoding protocol](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/blob/7d83fac3c8f038eebf69d6373e332853fb5001a7/README-tokenizer.md)
in Rust. Encode user text as ordinary pieces and insert protocol control IDs
separately. The compatibility Jinja output re-tokenized as a single string
is known to differ. Check raw prompts, role boundaries, multi-turn prompts,
reasoning mode and literal `<think>` in user content against reference IDs.
Honor both generation terminators (248046 and 248044), suppressing protocol
terminators in user-facing content. Extend the single-EOS engine contract
with a default preserving existing model behavior wherever necessary.

## Inference and integration

Implement `BareModelEngine` in `bare-model`, using typed GB10 launch wrappers
in `bare-cuda`. Follow the checkpoint's 40-layer schedule: 30 Gated DeltaNet
layers and 10 Qwen Sparse Attention layers, four residual streams with learned
hyper-connections, the layer-2 n-gram embedding (tensor path `layers.1.ple`),
and top-8 of 256 routed experts plus a gated shared expert. Reuse kernels only
where layouts, scaling and arithmetic agree with RadixArk. Validate the sparse
indexer on contexts long enough to make selection necessary.

Prefill and incremental decode must advance the same state: attention KV and
indexer state, recurrent and convolution state, n-gram history and position.
Start with reset and replay for new requests; reuse only an exact live prefix
whose complete state is available. Divergence, cancellation and reset must
never leak prior request state. Size mapped weights (especially the large PLE
table), state and scratch through `MemoryGuard`, avoiding a second resident
copy of the PLE table. Select context from the actual GB10 memory budget, not
the advertised million-token architectural ceiling. Fail before allocation if
an explicit context cannot fit.

The pinned index lists 46,861,194,748 bytes across 11 safetensors files.
The n-gram embedding has 128 `shard_N.weight` tensors and one common
`ngram_embedding.weight_scale`. Map these from the original files; counting
the whole checkpoint as live text weights would overstate the required budget.

Route text requests through the same backend for local CLI and HTTP; keep
CUDA out of `bare-server`. Report unsupported input modes/options explicitly.
Implementers choose kernel fusion, prefill chunk size and internal data
layouts subject to correctness and measured GB10 memory limits.

## Verification and release

- Compare fixed prompt IDs and teacher-forced next-token predictions to
  SGLang running the pinned **RadixArk** checkpoint without speculation.
  Record reference revision, flags, hardware, precision and input IDs.
  Obtain a reusable same-weight reference trace early. If SGLang cannot run
  locally, use a trace from a compatible host when available. Native testing
  can continue meanwhile; a missing reference blocks the correctness sign-off
  and supported-model listing, not implementation. No remote compute is assumed.
  Check repeatable greedy output hashes; where numeric paths diverge, report
  first divergent token and next-token NLL against the reference as required
  by `CONTRIBUTING.md`. Test chunk boundaries, incremental versus fresh
  prefill, a long prompt, and back-to-back unrelated requests.
- Exercise `inspect`, raw generation, local multi-turn chat, greedy/sampled
  serving and streaming. Run workspace tests and clippy, and lock GPU tests
  and benchmarks with `flock /tmp/bare-gpu.lock`. Report the actual 64/128 GB
  memory budget and largest context verified, separately from model limits.
- Use the [Basalt GB10 recipe and measurements](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/blob/main/receipts/spark1-sm121-rebase1263-tier3-20261204/SUMMARY.md)
  (engine `cea5baa9`) for workload and timing conventions. Report BARE's
  single-request 8K prefill, decode, and memory with speculation off. Label
  the published 93.45 tok/s as a *DFlash2* result; compare plain decode only
  to a separately identified plain-decode run. Basalt's pack requantizes
  non-expert tensors, so it cannot establish same-weight token parity.
- Publish a BARE recipe and list support only after native generation and the
  corresponding verification have run; record any unavailable comparisons.
