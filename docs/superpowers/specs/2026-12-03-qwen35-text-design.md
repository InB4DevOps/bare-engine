# Unsloth Qwen3.8-27B NVFP4 on GB10: target-only text backend

## Outcome and sequence

Load `unsloth/Qwen3.8-27B-NVFP4` directly in BARE. A user can inspect its memory requirements, generate text, benchmark it, and serve text chat/completions. The acceptance checkpoint is revision `f0b7c9e722f5565102fff8481c99e4d86ae099c7`. The architecture identifier is `qwen3_5`, with `text_config.model_type = qwen3_5_text`. Dispatch by configuration and validate the supported tensor layout; do not dispatch by repository name.

Release target-only text first, native multi-token prediction (MTP) second, external DFlash2 third. This design covers only the first release. No vision/video encoding, speculative verify, or speculative throughput claim in it. Text use of a multimodal checkpoint is supported; requests requiring an unavailable capability must fail clearly.

## Approaches

- **Selected:** a separate hybrid dense `Qwen35` engine implementing `BareModelEngine`. Share tokenizer, sampling, archive, CUDA and CLI/server components where their contracts match. Keep model-specific norms, attention, cache management and weight binding in the new path. This gives both future drafters an independently testable target.
- Extending `Qwen3MoeEngine` in place would couple the router/expert and KV-only assumptions to a dense model whose main state is recurrent. Reuse individual operations, not the MoE forward graph.
- Implementing the target and a drafter together would expose speculative speed sooner, but obscure whether a mismatch came from target math, drafting, or state rollback. Loading everything as BF16 is suitable as a diagnostic only; it would change the checkpoint's activation quantization and memory profile.

## Forward pass and checkpoint contract

Use the safetensors index and validate required keys, dtypes, dimensions and scales before GPU execution. Load only language-model parameters and the separate text LM head; the presence of visual/MTP tensors is not a request to allocate them. Interpret quantization using both the configuration and the tensors for each projection. The MLP targeting expressions overlap: layers 0–55 store packed NVFP4, while 56–63 store FP8. Reject incomplete or contradictory layouts.

- FP8 projections (attention, upper MLPs and LM head) use per-output-channel scales and dynamic per-token activation quantization. Packed NVFP4 projections use groups of 16, block scales and the serialized input/weight global scales. Validate nibble order, scale direction, activation rounding and accumulation against an independent implementation. Keep the remaining BF16/FP32 parameters in their intended roles.
- Follow `layer_types`: 48 gated delta-rule linear-attention layers with causal four-tap convolution and FP32 recurrent state; 16 full-attention layers with 24 query heads, four KV heads, gated output and partial rotary embedding over 64 of 256 head dimensions. For text-only input, reproduce the checkpoint's scalar positions under its interleaved rotary convention. Apply the checkpoint's normalization, gates, residuals and dense SiLU-gated MLP in reference order.
- Full-attention KV: honor the declared static FP8 cache scheme and per-layer `k_scale`/`v_scale`; compare against a reference with the same KV precision. Do not silently substitute BF16 KV or treat cache calibration scales as weight scales.

## State and memory

Prefill and decode advance one logical position for all 64 layers. Full-attention KV grows with sequence length. Each linear layer retains its convolution history and gated-delta recurrent matrix; these have fixed size per sequence. Chunk boundaries must preserve both. Reset all components together. Bounds-check a chunk before enqueue; a failed partial forward invalidates that sequence and requires reset before reuse. Initially allow a clean reset/recompute rather than arbitrary prefix reuse: a KV prefix alone cannot reconstruct recurrent state. Do not allocate speculative rollback slots in release one.

For MTP and then DFlash2, the invariant is that after accepting *k* proposals, the next target logits and state equal target-only replay of precisely those *k* tokens. A design for those releases must cover partial acceptance, rejection and tree siblings; do not commit to a particular snapshot strategy in this release.

Route weights, KV, recurrent state, convolution history and bounded prefill scratch through `MemoryGuard`. `inspect` reports each category for the selected context. Check the repository's 64 GiB limit and GB10 profile; if an explicitly requested configuration cannot fit, report required vs available memory. Select chunk size independently of maximum context; do not allocate a quadratic attention score buffer at 128k.

## Entry points

Register the architecture in `crates/bare-model/src/model_engine.rs` and route `inspect`, `run`, `bench`, and `serve` in `bare-cli`. Support raw text and text chat using the checkpoint tokenizer and chat-template semantics (including generation prompt). Use existing sampling/streaming behavior. Honor both generation EOS IDs (`248046`, `248044`) without changing existing backends' stopping behavior. Exercise HTTP cancellation/reset. Advertise only supported capabilities; reject image content and explicit drafter selection. No new server dependency on CUDA or `bare-model`.

## Evidence required before calling the backend supported

1. **Independent oracle first.** Pin the exact checkpoint, tokenizer/template, reference runtime/version, quantization and KV settings in the recipe. Use a runtime implementing `qwen3_5` and this compressed-tensors mix, or an independent layer-wise PyTorch reference consuming the same weights and scales. A BF16 parent or outputs from BARE itself are not the checkpoint oracle.
2. **Localize numerical failures.** Test packed projection and FP8 scale handling, one recurrent update, convolution history across a split, Q/K rotary and full-attention output, and selected early/late layer activations. Include reset, one-token prompts, partial chunks, and context-limit errors. Compare fixed Rust and prose token IDs, teacher-forced logits and greedy continuations against the oracle. Publish the prompts, top-1 agreement, mean next-token NLL difference and repeated output hashes. Establish tolerances from reference precision variation before tuning; investigate unexplained divergence rather than loosening thresholds after the fact.
3. **State and integration.** Compare chunked prefill to serial target replay followed by multiple decode steps, including across chunk boundaries. Test A → reset → B against a fresh B; test repeated/cancelled streaming requests and both EOS IDs. Confirm no change to Inkling or Qwen3 MoE in existing tests. Run workspace tests, Clippy, GPU kernel checks and HTTP smoke tests per `CONTRIBUTING.md`.
4. **Speed and capacity.** On GB10, measure target-only prefill and decode separately at actual prompt lengths 32,768, 65,536 and 131,072, plus a short Rust/prose baseline. Provide decode headroom, fix the prompt and decode budget, report actual emitted tokens and hashes, memory, chunk size and run-to-run spread. Use `flock /tmp/bare-gpu.lock`. Report unsupported configurations rather than substituting shorter prompts. No absolute throughput promise before measurements.

The checkpoint's own model card names vLLM as compatible. Try that first for the oracle and record the working version, rather than assuming a particular install supports this mixed FP8 head. Include chat-template token-ID fixtures for thinking enabled and disabled: the shipped template emits different assistant prefixes.

Deliver a recipe with reproduction commands. CUDA tiling, buffer layout and chunk scheduling are builder decisions, subject to the parity and memory checks above.
