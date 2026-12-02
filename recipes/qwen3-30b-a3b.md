# Recipe: `nvidia/Qwen3-30B-A3B-NVFP4` on NVIDIA DGX Spark (BARE v0.4)

Turnkey single-node playbook for serving **`nvidia/Qwen3-30B-A3B-NVFP4`** (30B MoE, 3B active, ModelOpt NVFP4) on 1× NVIDIA GB10 (`sm_121a`).

---

## 1. Recommended Launch

```bash
bare serve nvidia/Qwen3-30B-A3B-NVFP4 \
  --fp8-dense \
  --ssd-cache-dir ~/.cache/bare/qwen-ssd \
  --ssd-cache-gb 32 \
  --port 8080
```

- **Cold Load:** **~3.2 s** warm page-cache (`~7.0 s` cold NVMe across the 4 shards / 18.1 GB; auto-downloads from Hugging Face on first run)
- **2K Prefill:** **293 ms (`5,786 tok/s`)** on Code · **342 ms (`5,900 tok/s`)** on Prose (BF16-output FlashAttention + vectorized per-head QK RMSNorm)
- **Decode (`512` tok):** **72.7 tok/s** on Code · **70.5 tok/s** on Prose (`--fp8-dense` quantizes the BF16 LM head to row-scaled E4M3 FP8; `~64.7 tok/s` in pure BF16)
- **Prefix Caching:** Multi-slot L1 GPU LRU cache (`--prefix-slots auto|N`, 2nd-turn TTFT **~86 ms**) + zero-copy `O_DIRECT` NVMe SSD spill/restore (`0` differing bytes)

---

## 2. Chat, Thinking & Structured JSON Controls

- **ChatML & Reasoning:** Streams `<think>...</think>` into `reasoning_content` (OpenAI) or `thinking` blocks (Anthropic `/v1/messages`). Pass `"reasoning_effort": "none"` (or Anthropic `thinking: {"type": "disabled"}`) to skip thinking completely.
- **Structured Outputs:** Supports OpenAI `response_format` (`json_object` and strict `json_schema`).
- **64 GB Coexistence:** Add `--max-mem-gb 64` to cap unified memory usage when running alongside another service on the same DGX Spark.

```bash
# Quick CLI benchmark
bare bench nvidia/Qwen3-30B-A3B-NVFP4 --fp8-dense --tokens 512 \
  --prompt "Implement a concurrent work-stealing deque sketch in Rust."
```
