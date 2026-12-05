# Qwen35 32k attention implementation plan

> **For agentic workers:** Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task-by-task.

**Goal:** Reduce 32k prefill latency and increase decode throughput against `41c8345`, then compare the retained build with fully warmed vLLM.

**Architecture:** Keep the existing FP8 KV layout, four softmax partitions, and merge order. Try warp layouts independently for packed prompt attention and the eight-row verifier; measure through normal generation before retaining either.

**Tech stack:** Rust, native CUDA on GB10, Nsight Systems, vLLM 0.34.0.

**Spec:** [Approved 32k design](../specs/2026-12-05-qwen35-32k-attention-design.md)

## Global constraints

Use the existing pinned checkpoints, seven draft candidates, a 64 GB Bare cap, identical batch-one input IDs and no prefix reuse. Serialize GPU runs on `/tmp/bare-gpu.lock`. Use isolated binaries for every trial. Commit each A/B-tested change and revert rejected variants.

## Review focus

Unaligned starts must retain absolute causal bounds; incomplete tiles must not write past the output; verifier value lanes must cover each channel exactly once; timing must exclude JIT and reset; a fast path that changes IDs or acceptance is a failure.

### Task 1: Measure first-token delivery and establish a matched baseline

- [ ] In `crates/bare-model/examples/qwen35_bench_ids.rs`, measure from just before `generate_stream` to its first nonempty token callback, expose `ttft_ms`, and allow full-prompt warmup followed by reset. Preserve existing benchmark defaults and `prefill_ms`/`decode_tok_s`. Confirm warmup does not contaminate the request's counters.
- [ ] Run the baseline with 16,384 and 32,768 IDs. Check finite positive timings, 256 output IDs, 255 timed, exact reference IDs and 223/223 counters. For comparison with vLLM, define effective prefill rate as prompt IDs divided by TTFT.

### Task 2: Reduce packed prompt attention time

- [ ] First trial in `crates/bare-cuda/kernels/qwen35_flash.cuh`: partition a packed query tile's value channels between two warps per 16-query group, cutting the number of accumulator fragments held by each lane. Update tile geometry in `crates/bare-cuda/src/qwen35_kernels.rs`. Keep the absolute 64-query partition bounds, stride of each packed plane and softmax reduction order.
- [ ] Compare scratch partials and final outputs with the baseline for a full tile, a partial tile and a nonaligned append near 32k. Check inactive rows with sentinels. Run a locked 32k generation pair and check IDs/counters before recording the result. If it loses, revert and use the kernel profile to choose the next trial.

### Task 3: Accelerate verifier attention independently

- [ ] In the same CUDA and Rust files, trial eight warps dividing 256 value channels for long-context verifier calls. Match shared-load strides to block size. Preserve the existing short-context path, four splits and merge ABI.
- [ ] Check all four partial vectors and their max/sum against the baseline for one and eight rows including an unaligned start. Check forced rejection and the next target logits with `engine::flash::` tests; then run the same locked 32k A/B and record a separate decision.

### Task 4: Verify the retained build and compare both engines

- [ ] Run three alternating before/after pairs at 32k and a 16k regression comparison. Reject output/counter drift. Check workspace Clippy, pinned Qwen parity and DFlash tests under the GPU lock.
- [ ] Rerun vLLM on the same 32k prompt with `vllm_full_warm.py` from `/tmp/opencode/qwen-fresh-16k-32k.9uDGCg/`; verify there is no timed JIT build. Compare three fully warmed timed runs per engine, verify all output IDs, and report median TTFT, effective prefill tok/s, and decode tok/s with ranges and raw results.
