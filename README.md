# BARE Engine

A ground-up, zero-framework inference engine in pure Rust + raw CUDA Driver API (`libcuda.so.1`) + custom Blackwell (`sm_121a`) CUDA/PTX kernels for **Inkling-2-Mini** on **NVIDIA DGX Spark (GB10)**.

## Highlights
- **Zero Python / PyTorch / cuBLAS / cuDNN / Docker** — single static binary (`target/release/bare`) compiling `.cu` kernels to `.cubin` at build time via `nvcc` (`-gencode=arch=compute_121a,code=sm_121a`).
- **CUDA-Graphed Speculative Decoding (DSpark)** — parameterizable draft length (`--draft-steps 1..=7`), fused 8-segment BF16 projections, hardware FP4/FP8 intrinsics (`__nv_cvt_fp4x2_to_halfraw2`, `__nv_cvt_fp8x2_to_halfraw2`), deterministic grouped MoE reduction, and FlashDecoding Split-K attention.
- **1M-Context SWA Ring-Buffer KV Cache** — 40 local sliding-window layers use a fixed 1,024-slot ring buffer; only 8 global layers scale with `--max-seq-len`.
- **Multimodal Vision + OpenAI HTTP/SSE Server** — built-in ViT vision encoder (`--image` and OpenAI `image_url`) and `bare serve`.

## Crate Layout
- `crates/bare-cuda` — raw `libcuda.so.1` FFI, `CudaContext`/`CudaStream`/`CudaGraphExec`, and custom `.cu` kernels (`inkling2.cu`, `dspark.cu`, `vision.cu`).
- `crates/bare-runtime` — device/managed memory arenas (`UnifiedArena`), `MemoryGuard`, and communicator abstraction.
- `crates/bare-model` — parallel `pread` Safetensors loader, tokenizer, `InklingEngine`, `DsparkEngine`, and `VisionEngine`.
- `crates/bare-server` — OpenAI-compatible `/v1/chat/completions` HTTP/SSE server.
- `crates/bare-cli` — `bare` CLI (`run`, `bench`, `serve`).

## Build & Test
```bash
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
cargo test --workspace
cargo build --release
```

## Usage
```bash
# Speculative inference
target/release/bare run <model_dir> --prompt "The capital of France is" --max-tokens 64 --spec --draft-steps 6

# Multimodal image + prompt
target/release/bare run <model_dir> --image /path/to/image.png --prompt "Describe this image." --max-tokens 128 --spec

# Benchmark
target/release/bare bench <model_dir> --prompt "..." --tokens 128 --max-seq-len 4096 --spec --draft-steps 5

# OpenAI-compatible server
target/release/bare serve <model_dir> --port 8000 --spec
```

## Verified GB10 Performance (1× DGX Spark, Lossless Greedy Parity)
- **Cold Load:** ~2.0 s (`parallel_pread` into device-backed weight arenas)
- **Long Technical Prose (`2,103` prompt tokens, 128 generated, `--max-seq-len 4096`):**
  - `K=5`: **72.48 tok/s** (`mean TPOT=13.80 ms`, `median=12.10 ms`, `5.08 tok/step`, `88.8%` accept)
  - `K=6`: **71.84 tok/s** (`mean TPOT=13.92 ms`, `median=10.99 ms`, `5.52 tok/step`, `91.3%` accept)
  - `K=7`: **70.10 tok/s** (`mean TPOT=14.27 ms`, `median=11.71 ms`, `5.52 tok/step`, `86.1%` accept)
- **Short Prompt (`"The capital of France is"`, 64 generated, `K=6`):** **52.79 tok/s** (`mean TPOT=18.94 ms`, `median=11.78 ms`)
