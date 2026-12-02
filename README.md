# BARE — Blackwell Accelerated Runtime Engine

**A single static ARM64 Rust + native Blackwell CUDA (`sm_121a`) inference engine built exclusively for NVIDIA GB10 (DGX Spark & ASUS Ascent GX10, 64 GB & 128 GB).**

Zero Python. Zero PyTorch. Zero cuBLAS/cuDNN. Zero Docker. One ~11 MB native binary that cold-loads **Inkling-2-Mini** in **2.2 seconds**, prefills 2K tokens in **502 ms (`3,989 tok/s`)**, decodes single-stream at **91–140 tok/s**, scales to **188.6 tok/s** across 8 concurrent lanes on a shared **262K paged KV pool**, and serves both **OpenAI** and **Anthropic (`/v1/messages`)** clients with zero quality loss.

![BARE v0.4 Benchmark Card](benchmarks/bare-v0.4-benchmark.png)

---

## Performance on 1× NVIDIA DGX Spark (GB10, 128 GB Unified LPDDR5X)

All single-stream greedy modes are **100% lossless and K-invariant** (every emitted token is verified by the target model's exact argmax).

| Model & Mode | Workload | Prefill | Decode (512 gen) | Cold Load |
| :--- | :--- | :---: | :---: | :---: |
| **Inkling-2-Mini** (`DFlash2 + Lookup + FP8`) | 2K Copy (`2,003` tok) | **502 ms · 3,989 tok/s** | **140.3 tok/s** (`7.86` tok/step) | **2.27 s** |
| **Inkling-2-Mini** (`DFlash2 + Tree + FP8`) | 2K Code — Raw (`2,361` tok) | **607 ms · 3,890 tok/s** | **128.9 tok/s** (`7.63` tok/step) | **2.22 s** |
| **Inkling-2-Mini** (`DFlash2 + Tree + FP8`) | 2K Rust — Chat (`2,041` tok, `effort=none`) | **527 ms · 3,872 tok/s** | **90.8 tok/s** (`5.44` tok/step) | **2.22 s** |
| **Inkling-2-Mini** (`DFlash2 + Attn v2 + FP8`) | 2K Prose (`2,136` tok) | **557 ms · 3,835 tok/s** | **79.0 tok/s** (`4.48` tok/step) | **2.28 s** |
| **Inkling-2-Mini** (`DFlash2 + Attn v2 + FP8`) | 8K Long-Context (`8,544` tok) | **2.21 s · 3,867 tok/s** | **110.7 tok/s** (`6.20` tok/step) | **2.30 s** |
| **Inkling-2-Mini** (`DFlash2 + GPU Argmax + FP8`) | Structured `json_schema` (HTTP SSE) | — | **72.6 tok/s** (`1.71×` vs 1-tok) | **2.28 s** |
| **Inkling-2-Mini** (`--batch-lanes 8`, `262K` KV) | 8× Concurrent Lanes (Shared / Distinct) | — | **188.6 / 109.9 tok/s** | **2.65 s** |
| **Qwen3-30B-A3B-NVFP4** (`--fp8-dense`) | 2K Code / 2K Prose (`1,697` / `2,019` tok) | **293 ms · 5,786 tok/s** / **342 ms · 5,900 tok/s** | **72.7 / 70.5 tok/s** | **3.18 s** |

> Historical benchmark progression (`v0.1` → `v0.4`) and side-by-side harness instructions: [benchmarks/README.md](benchmarks/README.md) and [benchmarks/v0.1-dgx-spark.md](benchmarks/v0.1-dgx-spark.md).

---

## 30-Second Quickstart

```bash
# 1. Verify GB10 CUDA driver & Anti-Zombie unified memory budget
bare diag

# 2. Serve Inkling-2-Mini with DFlash2 speculative decoding, FP8 trunk, and NVMe SSD prefix tier
bare serve thinkingmachines/Inkling-2-Mini \
  --drafter dflash2 \
  --fp8-dense \
  --ssd-cache-dir ~/.cache/bare/ssd

# 3. Or serve with 8-lane continuous batching & shared 262K paged KV pool
bare serve thinkingmachines/Inkling-2-Mini \
  --drafter dflash2 \
  --fp8-dense \
  --batch-lanes 8

# 4. Serve Qwen3-30B-A3B-NVFP4 (auto-downloads 18.1 GB shards)
bare serve nvidia/Qwen3-30B-A3B-NVFP4 --fp8-dense --ssd-cache-dir ~/.cache/bare/ssd
```

> **Systemd (Headless DGX Spark / GX10):** Copy [deploy/bare.service](deploy/bare.service) to `/etc/systemd/system/bare.service` (optionally set `BARE_API_KEY=...` in `/etc/default/bare`) and run `sudo systemctl enable --now bare`.

---

## Architecture & Key Features

### Speed & `sm_121a` GPU Kernels
- **DFlash2 + Depth-1 Token-Tree Speculative Verification:** Supports both `incoai/Inkling-2-Mini-DFlash2` (`--drafter dflash2`, position-pointer CUDA graphs + NVFP4 drafter head) and bundled DSpark (`--drafter dspark`), with adaptive draft length (`--draft-steps auto|1..=7`), depth-1 runner-up branching trees, and zero-VRAM **10-gram verbatim suffix lookup**.
- **Fused Device-Resident Draft Acceptance (`verify_accept_commit`):** Captures target verification, greedy chain/tree acceptance, and conv/KV/taps state compaction inside a single CUDA graph with one host sync per step (10× lower commit overhead).
- **Native Blackwell Block-Scaled Tensor-Core Prefill:** Uses GB10's 5th-gen `mma.sync.aligned.block_scale` (`m16n8k64` `kind::mxf4nvf4` with checkpoint-exact `fouroversix_mae` activation quantization on layers 0–19, and `m16n8k32` `kind::mxf8f6f4` MXFP8 on layers 20–23) across adaptive 4,096-token chunks (`2,048` under 64 GB caps; `--exact-prefill` retains CUDA-core prefill).
- **Shared-KV Multi-Row Verify Attention v2:** Double-buffered `cp.async` Split-K FlashDecoding with fused sigmoid output gate, short-conv fusion, and bit-exact paged & tree visibility masks.
- **Speculative Structured Outputs (`response_format`):** Byte-level incremental JSON Schema / `json_object` FSM (`structured.rs`) verified across `DFlash2` draft blocks with an $O(1)$ GPU `argmax` fast-path (**72.6 tok/s**, byte-identical greedy JSON) plus exact grammar-masked rejection sampling for `temperature > 0`.

### Memory, Context & Tiered Prefix Caching
- **Shared 262K Paged Global-KV Pool (`--batch-lanes 1..=8`):** Only Inkling's 8 global-attention visits allocate 64-token pages (`32 KiB/token` = **8.00 GiB** at `262,144` tokens), while the 40 local visits use bounded sliding-window rings; automatically scales down under `MemoryGuard` (`--max-mem-gb 64`).
- **Zero-Copy Unified-Memory NVMe SSD Prefix Tier (`--ssd-cache-dir`, `--ssd-cache-gb`):** Spills evicted `Inkling + DFlash2` and `Qwen3-30B-A3B` conversations via `O_DIRECT` through CUDA `DEVICEMAP`-registered unified memory (zero host-to-device `memcpy`; restores 260 MiB in **53.8 ms** vs. 357 ms re-prefill with **0 differing bytes**). Inspect or prune disk entries anytime via `bare cache status` and `bare cache clear`.
- **Message-Boundary & Disconnect Checkpointing:** Retains reusable prefix checkpoints at multi-turn chat boundaries and across mid-stream SSE client disconnects, reporting `cached_tokens` / `cache_read_input_tokens` in usage responses.

### Agentic HTTP Server (`bare serve`)
- **Dual OpenAI + Anthropic Native Protocol:**
  - `POST /v1/chat/completions` (`n = 1..=8` choices, SSE streaming, `reasoning_content`, `tool_calls`, `response_format`, base64 vision images) & `POST /v1/completions`
  - `POST /v1/messages` & `POST /v1/messages/count_tokens` (native Anthropic SSE lifecycle with `thinking_delta`, `text_delta`, and `input_json_delta` tool streaming)
  - Auth via `Authorization: Bearer <key>` or `x-api-key: <key>`, HTTP `429` queue backpressure (`--max-queue`), and Prometheus `/metrics` (`bare_ssd_spills_total`, `bare_ssd_restores_total`, `bare_prefix_cached_tokens_total`, `bare_active_requests`, `MemAvailable`).
- **Stateless Tool-Refusal Guard:** Automatically detects repeated identical tool-permission denials in the current user turn (injecting a nudge at 3× and cleanly stopping at 8×; opt-out via `"refusal_guard": false`) so local coding agents never spin on unapproved shell commands.

---

## Agent & Client Setup

### Claude Code (Native Anthropic `/v1/messages`)
```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_API_KEY=bare-local \
claude --model thinkingmachines/Inkling-2-Mini
```

### OpenCode / OpenAI Tool Calling & Structured JSON
Point any OpenAI-compatible client (OpenCode, Aider, Open WebUI, Python SDK) at `http://<spark-ip>:8080/v1`:
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "thinkingmachines/Inkling-2-Mini",
    "reasoning_effort": "none",
    "messages": [{"role": "user", "content": "Return a JSON summary of GB10 memory bandwidth."}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "gb10_spec",
        "strict": true,
        "schema": {
          "type": "object",
          "required": ["chip", "bandwidth_gb_s"],
          "additionalProperties": false,
          "properties": {
            "chip": {"type": "string"},
            "bandwidth_gb_s": {"type": "number"}
          }
        }
      }
    }
  }'
```

### Multimodal Vision (Base64 / Local Image)
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="bare-local")
resp = client.chat.completions.create(
    model="thinkingmachines/Inkling-2-Mini",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "What is shown in this diagram?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_PNG>"}},
        ],
    }],
    extra_body={"reasoning_effort": "low"},
)
print(resp.choices[0].message.content)
```

---

## Build & Verify from Source

```bash
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
cargo test --workspace
cargo build --release --locked

# Native CLI benchmark (raw or chat-formatted)
./target/release/bare bench thinkingmachines/Inkling-2-Mini \
  --drafter dflash2 --fp8-dense --chat --reasoning-effort none \
  --tokens 512 --prompt "Implement a lock-free ring buffer in Rust."
```

## Roadmap
- **Dual-Spark ConnectX-7 Tensor/Expert Parallelism (`--tp 2`):** 200 Gb/s RDMA all-reduce across two linked DGX Sparks (`ShardConfig` / communicator hooks already wired).

## License
Apache-2.0 — see [LICENSE](LICENSE).
