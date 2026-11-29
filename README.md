# BARE Engine

A ground-up, zero-framework inference engine in pure Rust + raw CUDA Driver API (`libcuda.so.1`) + custom Blackwell (`sm_121a`) CUDA/PTX kernels for **Inkling-2-Mini** on **NVIDIA DGX Spark (GB10)** and **ASUS Ascent GX10**.

## Highlights
- **Zero Python / PyTorch / cuBLAS / cuDNN / Docker** — single static binary (`target/release/bare`) compiling `.cu` kernels to `.cubin` at build time via `nvcc` (`-gencode=arch=compute_121a,code=sm_121a`).
- **CUDA-Graphed Speculative Decoding (DSpark)** — parameterizable draft length (`--draft-steps 1..=7`, default `5`), fused 8-segment BF16 projections, hardware FP4/FP8 intrinsics (`__nv_cvt_fp4x2_to_halfraw2`, `__nv_cvt_fp8x2_to_halfraw2`), deterministic grouped MoE reduction, and FlashDecoding Split-K attention.
- **Sampling & Lossless Speculative Rejection Sampling** — supports `temperature`, `top_p`, `seed`, and `stop` sequences with exact speculative acceptance/residual sampling (`temperature > 0`) while keeping the greedy `argmax` CUDA-graph fast path untouched.
- **Reasoning, Tool Calls & Prefix KV Reuse** — supports Inkling-2-Mini `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or `0.0..=0.99`, default `0.9`), streams `delta.reasoning_content` and OpenAI `tool_calls`, and reuses matching multi-turn prefix KV-cache slots with zero extra VRAM.
- **1M-Context SWA Ring-Buffer KV Cache** — 40 local sliding-window layers use a fixed 1,024-slot ring buffer; only 8 global layers scale with `--max-seq-len` (auto-tuned on startup for 64 GB / 128 GB unified memory via `MemoryGuard`).
- **Hardened OpenAI HTTP/SSE Server & HF Auto-Download** — `bare serve` includes CORS headers + `OPTIONS` preflight, optional `--api-key` bearer auth, FIFO request queue (`--max-queue`), client-disconnect cancellation, and automatic Hugging Face repo download/caching under `~/.cache/bare/models/`.

## Crate Layout
- `crates/bare-cuda` — raw `libcuda.so.1` FFI, `CudaContext`/`CudaStream`/`CudaGraphExec`, and custom `.cu` kernels (`inkling2.cu`, `dspark.cu`, `vision.cu`).
- `crates/bare-runtime` — device/managed memory arenas (`UnifiedArena`), `MemoryGuard`, and communicator abstraction (`ShardConfig`, `NoopCommunicator`).
- `crates/bare-model` — parallel `pread` Safetensors loader, tokenizer, chat template + stream parser, sampling, `InklingEngine`, `DsparkEngine`, and `VisionEngine`.
- `crates/bare-server` — zero-dependency OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health` HTTP/SSE server.
- `crates/bare-cli` — `bare` CLI (`diag`, `inspect`, `run`, `bench`, `serve`).

## Build & Test
```bash
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
cargo test --workspace
cargo build --release
```

## Usage
```bash
# Speculative inference (local path or Hugging Face repo ID)
target/release/bare run thinkingmachines/Inkling-2-Mini \
  --prompt "The capital of France is" --max-tokens 64 --spec --draft-steps 5

# Sampled inference with reasoning effort & stop sequence
target/release/bare run thinkingmachines/Inkling-2-Mini \
  --prompt "Explain FlashDecoding briefly." --max-tokens 128 --spec \
  --temperature 0.7 --top-p 0.9 --seed 42 --reasoning-effort low

# Multimodal image + prompt
target/release/bare run <model_dir> --image /path/to/image.png --prompt "Describe this image." --max-tokens 128 --spec

# Benchmark
target/release/bare bench <model_dir> --prompt "..." --tokens 128 --max-seq-len 4096 --spec --draft-steps 5

# Hardened OpenAI-compatible server (auto-tunes max_seq_len, defaults to K=5)
target/release/bare serve thinkingmachines/Inkling-2-Mini \
  --host 0.0.0.0 --port 8080 --spec --api-key your-secret-key --max-queue 32
```

## Verified GB10 Performance (1× DGX Spark, Lossless Greedy Parity)
- **Cold Load:** ~2.0 s (`parallel_pread` into device-backed weight arenas)
- **Long Technical Prose (`2,103` prompt tokens, 128 generated, `--max-seq-len 4096`):**
  - `K=5` (default): **72.50 tok/s** (`mean TPOT=13.79 ms`, `median=12.10 ms`, `5.08 tok/step`, `88.8%` accept)
  - `K=6`: **71.84 tok/s** (`mean TPOT=13.92 ms`, `median=10.99 ms`, `5.52 tok/step`, `91.3%` accept)
  - `K=7`: **70.10 tok/s** (`mean TPOT=14.27 ms`, `median=11.71 ms`, `5.52 tok/step`, `86.1%` accept)
- **Short Prompt (`"The capital of France is"`, 64 generated, `K=6`):** **52.79 tok/s** (`mean TPOT=18.94 ms`, `median=11.78 ms`)
