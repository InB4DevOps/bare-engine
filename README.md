# BARE — Blackwell Accelerated Runtime Engine

**A single static ARM64 Rust + raw CUDA (`sm_121a`) inference binary built exclusively for NVIDIA GB10 (DGX Spark & ASUS Ascent GX10, 64 GB & 128 GB).**

Zero Python. Zero PyTorch. Zero cuBLAS/cuDNN. Zero Docker. Just one ~7 MB native binary that cold-loads **Inkling-2-Mini** in **~2.2 seconds**, prefills a 2K-token prompt in **1.3 seconds** and streams at **73 tok/s** (512-token greedy decode, adaptive draft length).

---

## Why BARE?

| Metric (1× DGX Spark / GB10) | BARE v0.1 | vLLM (`inkling-2-mini`) |
| :--- | :--- | :--- |
| **Runtime Footprint** | Single static ARM64 binary | Docker + Python + PyTorch |
| **Cold Boot Time** | **2.23 s** (`parallel_pread` → `cuMemAlloc`) | ~5.5 min container warmup |
| **Peak Unified Memory Delta** | **20.80 GiB** (Anti-Zombie 64/128 GB guard) | — *(run Spark #2)* |
| **Prose tok/s** *(Native `bare bench`, 2,103 tok, 512 gen, `auto` K)* | **73.20 tok/s** (`13.71 / 13.00 ms` TPOT, `86.9%` accept, `5.87` tok/step) | — |
| **Code tok/s** *(Native `bare bench`, 2,361 tok, 512 gen, `auto` K)* | **38.23 tok/s** (`64.0%` accept; 52.26 tok/s with `--exact-prefill`, whose greedy continuation falls into an easy-to-draft repetition loop — see [benchmarks](benchmarks/v0.1-dgx-spark.md)) | — |
| **Prose tok/s** *(HTTP SSE `128 / 512`, `temp=0.0`, `auto` K)* | **40.43 / 32.45 tok/s** (`21.66 / 22.46 ms` median TPOT) | — *(run Spark #2)* |
| **Code tok/s** *(HTTP SSE `128 / 512`, `temp=0.0`, `auto` K)* | **34.77 / 32.87 tok/s** (`22.23 / 22.70 ms` median TPOT) | — *(run Spark #2)* |
| **Prose TTFT** *(Cold / 2nd-Turn Prefix-Cached, 2,150 tok)* | **1.53 s** / **213.7 ms** | — *(run Spark #2)* |
| **Code TTFT** *(Cold / 2nd-Turn Prefix-Cached, 2,375 tok)* | **1.56 s** / **233.2 ms** | — *(run Spark #2)* |

> Reproduce or compare against vLLM on Spark #2 using [benchmarks/README.md](benchmarks/README.md) and [scripts/bench_compare.py](scripts/bench_compare.py). Full Spark #1 results: [benchmarks/v0.1-dgx-spark.md](benchmarks/v0.1-dgx-spark.md).

---

## 30-Second Quickstart

```bash
# 1. Install the static ARM64 binary
curl -fsSL https://raw.githubusercontent.com/thefullctx/bare-engine/master/install.sh | bash

# 2. Verify GB10 CUDA driver & Anti-Zombie unified memory budget
bare diag

# 3. Serve Inkling-2-Mini (auto-downloads from HF & auto-tunes max_seq_len)
bare serve thinkingmachines/Inkling-2-Mini --spec
```

> **Systemd (Headless DGX Spark / GX10):** Copy `deploy/bare.service` to `/etc/systemd/system/bare.service` (optionally set `BARE_API_KEY=...` in `/etc/default/bare`) and run `sudo systemctl enable --now bare`.

---

## Key Features
- **CUDA-Graphed DSpark Speculative Decoding:** adaptive draft length by default (`--draft-steps auto`: K=5 → K=7 at ≥85% rolling acceptance, back to K=5/K=4 below 70%/50%; `--draft-steps 1..=7` pins K). Greedy output is bit-identical for every K; fused 8-segment BF16 projections, hardware FP4/FP8 intrinsics (`__nv_cvt_fp4x2_to_halfraw2`, `__nv_cvt_fp8x2_to_halfraw2`), deterministic grouped MoE reduction, and FlashDecoding Split-K attention.
- **Lossless Speculative Sampling:** `temperature`, `top_p`, `seed`, and `stop` sequences with exact speculative rejection sampling (`temperature > 0`) while keeping greedy `argmax` CUDA graphs untouched.
- **Reasoning & Tool Calling:** `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or `0.0..=0.99`, default `0.9`), streaming `delta.reasoning_content`, and OpenAI `tool_calls`.
- **Tensor-Core Batched Prefill:** prompts run in chunks of up to 4,096 tokens (2,048 on 64 GB / tight memory budgets; `--prefill-chunk`) on BF16 `mma.sync` (dense, NVFP4/MXFP8 MoE, FlashAttention-2-style attention): 2,103 tokens in 1.34 s (v0.1: 17.9 s), with identical next-token choices to the exact path in parity tests. `--exact-prefill` runs the bit-exact CUDA-core prefill (5.4 s). Decode kernels are untouched.
- **Multi-Slot LRU Prefix KV Cache:** `--prefix-slots <N>` keeps N conversations resident (default 2 on 128 GB, 1 on 64 GB, 0 = off); interleaved chats each resume with ~170–190 ms TTFT instead of a full re-prefill.
- **Prometheus `/metrics`:** request/token/prefix-cache counters plus last decode tok/s, TTFT, DSpark acceptance, mean K and live `MemAvailable` (unauthenticated, like `/health`).
- **1M-Context SWA Ring-Buffer KV Cache & ViT Vision:** 40 local sliding-window layers use a fixed ring buffer (1,024-token window + 1,023 batch slots); only 8 global layers scale with `--max-seq-len` (auto-sized by `MemoryGuard` for 64 GB and 128 GB units).
- **Hardened OpenAI HTTP/SSE Server:** CORS + `OPTIONS` preflight, optional `--api-key` / `BARE_API_KEY` bearer auth, FIFO request queue (`--max-queue`), and immediate client-disconnect cancellation.

---

## Supported Models

The model type is detected from `config.json`; `run`, `bench` and `serve` work the same for both.

| Model | Format | Decoding | 2K-token prefill | Decode (512 tok, greedy) |
| :--- | :--- | :--- | :--- | :--- |
| `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`) | NVFP4 / MXFP8 MoE + BF16 dense | DSpark speculative (`--spec`), K-invariant greedy | 1.34 s (2,103 tok) | 73.2 tok/s (81.7 with `--fp8-dense`) |
| `nvidia/Qwen3-30B-A3B-NVFP4` (`qwen3_moe`) | ModelOpt NVFP4 (all linears except router / LM head) | Plain (no draft model) | 0.53 s (2,019 tok) | 63.2 tok/s (68.7 with `--fp8-dense`) |

```bash
bare serve nvidia/Qwen3-30B-A3B-NVFP4   # auto-downloads the 4 shards (18.1 GB)
```

Qwen3-MoE notes: ChatML template with `<think>` streamed as `reasoning_content` (`reasoning_effort: "none"` disables thinking), single-slot prefix KV cache (2nd-turn TTFT ~86 ms), text only, no tool-call parsing yet.

## Client Setup Guides

### Open WebUI (Collapsible Thinking Blocks)
1. In **Admin Settings → Connections → OpenAI API**, add `http://<spark-ip>:8000/v1` (and your `--api-key` if enabled).
2. Select `thinkingmachines/Inkling-2-Mini`. BARE streams `<|content_thinking|>` into `delta.reasoning_content`, which Open WebUI renders automatically in collapsible thinking blocks.
3. Clicking **Stop** in Open WebUI immediately cancels GPU generation via socket disconnect detection.

### OpenCode / Tool Calling
Point any OpenAI-compatible agent (such as OpenCode) at `http://<spark-ip>:8000/v1`:
```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "thinkingmachines/Inkling-2-Mini",
    "messages": [{"role": "user", "content": "Check weather in Tokyo."}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
      }
    }],
    "reasoning_effort": "low"
  }'
```

### Python OpenAI SDK (Text + Multimodal Image)
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="your-key")

resp = client.chat.completions.create(
    model="thinkingmachines/Inkling-2-Mini",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What is in this image?"},
            {"type": "image_url", "image_url": {"url": "file:///path/to/image.png"}},
        ],
    }],
    temperature=0.7,
    top_p=0.9,
    extra_body={"reasoning_effort": "low"},
)
print(resp.choices[0].message.content)
```

---

## Build from Source
```bash
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
cargo test --workspace
cargo build --release --locked
```

## Roadmap
- **Phase 2 (`bare serve --cluster`):** Dual-Spark 200 Gb/s ConnectX-7 RDMA tensor/expert parallelism (hooks already in place via `ShardConfig` and `NoopCommunicator`).

## License
Apache-2.0 — see [LICENSE](LICENSE).
