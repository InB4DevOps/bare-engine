# Recipe: `thinkingmachines/Inkling-2-Mini` on NVIDIA DGX Spark (BARE v0.4)

Turnkey single-node playbook for serving **`thinkingmachines/Inkling-2-Mini`** (26B looped MoE, 3.4B active across 48 layer visits) with **`incoai/Inkling-2-Mini-DFlash2`** speculative decoding on 1× NVIDIA GB10 (`sm_121a`) with **100% lossless target verification**.

---

## 1. Recommended Launch Modes

### Mode A: Maximum Single-Agent Speed (Claude Code / OpenCode / Solo Dev)
```bash
bare serve thinkingmachines/Inkling-2-Mini \
  --drafter dflash2 \
  --fp8-dense \
  --ssd-cache-dir ~/.cache/bare/inkling-ssd \
  --ssd-cache-gb 32 \
  --port 8080
```
- **Cold Load:** ~2.2 s (auto-downloads model + `incoai/Inkling-2-Mini-DFlash2` on first run)
- **2K Prefill:** **502–607 ms** (`3,872–3,989 tok/s`, native Blackwell `fouroversix_mae` FP4 + MXFP8 MMA)
- **Decode (`temp=0`):** **140.3 tok/s** (copy/edit) · **128.9 tok/s** (raw code) · **90.8 tok/s** (chat Rust, `effort=none`) · **79.0 tok/s** (prose) · **72.6 tok/s** (strict `json_schema`)
- **Prefix Caching:** 2 L1 GPU conversation slots (on 128 GB) + zero-copy `O_DIRECT` NVMe SSD tier (`53.8 ms` restore for 260 MiB state vs. `357 ms` re-prefill, 0 differing bytes)

### Mode B: Multi-Agent Continuous Batching (`2–8` Concurrent Streams, `262K` Context)
```bash
bare serve thinkingmachines/Inkling-2-Mini \
  --drafter dflash2 \
  --fp8-dense \
  --batch-lanes 8 \
  --ssd-cache-dir ~/.cache/bare/inkling-ssd \
  --port 8080
```
- Solo requests automatically take the fast `DFlash2` single-stream path (`90–140 tok/s`).
- Concurrent bursts and `n = 2..=8` multi-choice completions batch across up to **8 GPU lanes** backed by the shared **`262,144`-token (`8.00 GiB`) `PagedKvPool`**, delivering **109.9 tok/s** (8 distinct prompts) to **188.6 tok/s** (shared-routing / parallel choices).

### Mode C: Coexisting With Other GPU Workloads (`64 GB` Memory Cap)
```bash
bare serve thinkingmachines/Inkling-2-Mini \
  --drafter dflash2 \
  --fp8-dense \
  --max-mem-gb 64 \
  --ssd-cache-dir ~/.cache/bare/inkling-ssd
```
- `MemoryGuard` caps BARE to a 64 GiB envelope (retaining 1 L1 GPU slot, 2,048-token prefill chunks, and full NVMe SSD spill/restore).


### Network Exposure, Auth & CORS
All launches above bind **`127.0.0.1:8080`** (the default; `BARE_HOST` changes it). To serve other machines, set an API key with the host, otherwise `bare serve` warns that the endpoint is unauthenticated on the network:
```bash
export BARE_API_KEY="$(openssl rand -hex 32)"
bare serve thinkingmachines/Inkling-2-Mini --drafter dflash2 --fp8-dense --host 0.0.0.0 --port 8080
```
- Clients send `Authorization: Bearer $BARE_API_KEY` or `x-api-key: $BARE_API_KEY`; the key also protects `GET /metrics`, while `GET /health` stays open for probes.
- Browser clients need `--cors-origin http://localhost:3000` (or `BARE_CORS_ORIGIN`; `'*'` allows any origin). Without it no CORS headers are sent.

---

## 2. Connecting Coding Agents

### Claude Code (`/v1/messages`)
```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_API_KEY=bare-local \
claude --model thinkingmachines/Inkling-2-Mini
```
- `ANTHROPIC_API_KEY` can be any placeholder when `bare serve` runs without a key on loopback; when `--api-key`/`BARE_API_KEY` is set, use that value.
- Tip: Disable thinking (`thinking: {"type": "disabled"}` or OpenAI `"reasoning_effort": "none"`) when you want immediate code edits without reasoning latency — BARE prefills `<|content_text|>` directly so zero tokens are spent on `<|content_thinking|>`.

### OpenCode / Aider (`/v1/chat/completions`)
Point `base_url` to `http://127.0.0.1:8080/v1` with model `thinkingmachines/Inkling-2-Mini`.

---

## 3. Drafter & Precision Options

| Option | Behavior |
| :--- | :--- |
| `--drafter dflash2` *(Recommended)* | Uses `incoai/Inkling-2-Mini-DFlash2` (5-layer block drafter, CUDA-graphed + NVFP4 head + depth-1 runner-up trees) |
| `--drafter /path/to/custom-dflash2` | Uses a local/fine-tuned `DFlash2` checkpoint directory |
| `--drafter dspark` (or `--spec`) | Uses the checkpoint's bundled `mtp.safetensors` 3-layer recurrent DSpark drafter |
| Omit `--fp8-dense` | Runs dense attention projections and LM head in pure BF16 instead of E4M3 FP8 |
| `--exact-prefill` | Uses 8-token CUDA-core prefill tiles instead of Tensor-Core MMA prefill |
