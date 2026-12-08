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
| Omit `--fp8-dense` | Runs dense attention projections and LM head in pure BF16 instead of E4M3 FP8 (`--fp8-dense` enables E4M3 FP8) |
| `--exact-prefill` | Uses 8-token CUDA-core prefill tiles instead of Tensor-Core MMA prefill |
| `--shortlist-len <N>` | DFlash2 draft-head shortlist rows; **default `65536`** on `run`, `bench`, `chat`, `serve` |
| `--no-shortlist` | Disable the automatic DFlash2 shortlist (full-vocabulary draft head) |

---

## 4. Automatic Lossless 64K DFlash2 Draft Shortlist

With `--drafter dflash2` (or `--spec --drafter dflash2`), BARE automatically
narrows the *draft* head to the 65,536 most useful tokens whenever the target
checkpoint contains `tokenizer.json`. The target still verifies against the
full 200,058-token vocabulary, so generated text is unchanged:

```
DFlash2 shortlist active: 65536 / 200058 tokens
```

The shortlist is built from the target's ByteLevel BPE `model.vocab` plus the
15 non-`<|unused...>` `added_tokens` below `unpadded_vocab_size`, in this order:
all protocol/EOS tokens, single-byte pieces (all 256 byte tokens), 2-byte ASCII
or pure digit/punctuation/whitespace pieces, then remaining BPE IDs in ascending
order. IDs are deduplicated and strictly ascending before the draft head rows
are gathered onto the GPU.

The same two flags are accepted by all four commands:

```bash
bare run thinkingmachines/Inkling-2-Mini --prompt '...' --drafter dflash2 --fp8-dense
bare bench thinkingmachines/Inkling-2-Mini --tokens 64 --drafter dflash2 --fp8-dense \
  --shortlist-len 65536 --max-seq-len 8192
bare chat thinkingmachines/Inkling-2-Mini --drafter dflash2 --no-shortlist
bare serve thinkingmachines/Inkling-2-Mini --drafter dflash2 --fp8-dense --shortlist-len 65536
```

`--shortlist-len 0`, a value `>= unpadded_vocab_size`, or a missing
`tokenizer.json` leaves the full-vocabulary draft head in place;
`--no-shortlist` always disables it.

---

## 5. Reproducible A/B Benchmark & Lossless-Parity Check

`bare bench` now honours `--warmup <N>` and `--iters <N>` on Inkling (in
addition to Qwen4). Each timed iteration resets caches, reports prefill
`tok/s`, TTFT `ms`, decode `tok/s` (mean and best), `mean_k`, acceptance `%`,
and the greedy FNV-1a token hash in a machine-readable line:

```
BARE_BENCH_JSON {"output_hash":"...","decode_tok_s":51.8,"mean_k":4.79,"spec":true,...}
```

For apples-to-apples parity, the non-speculative baseline uses
`--verify-baseline`, which drives target-only greedy decoding through the same
block-verify kernel as speculative verification (`generate_greedy`'s CUDA-graphed
single-token path has slightly different last-bit logits).

The full automated harness runs representative Rust-code, prose, and reasoning
workloads across three modes — `plain`, `dflash2_no_shortlist`, and
`dflash2_shortlist_64k` — and asserts exact hash equality in all of them:

```bash
cargo build --release --locked -p bare-cli
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
HF_HUB_OFFLINE=1 flock /tmp/bare-gpu.lock \
  python3 -P scripts/bench_inkling.py --tokens 64 --warmup 1 --iters 2 \
  --max-seq-len 8192
```

All GPU subprocesses are serialised by `flock /tmp/bare-gpu.lock` (the harness
detects an inherited lock and does not nest it), and `HF_HUB_OFFLINE=1` keeps
the run fully offline using the local Inkling + DFlash2 cache. Results land in
`<out>/summary.json` and `<out>/summary.md` (default `/tmp/inkling-bench`);
every gate must report **PASS**, including `spec_equals_plain_greedy`.

Example run (`--tokens 64 --warmup 1 --iters 2 --max-seq-len 8192 --fp8-dense`,
`bare bench` after each variant's load):

| Workload | plain (tok/s) | DFlash2 no shortlist | DFlash2 64K shortlist | Greedy hash |
| :--- | ---: | ---: | ---: | :--- |
| Rust code generation | 43.2 | 47.4 (`mean_k 4.92`, 63.3%) | 51.7 (`mean_k 4.79`, 65.0%) | `0f445f062fb411e2` |
| Prose | 43.2 | 87.5 (`mean_k 6.38`, 90.9%) | 32.2 (`mean_k 4.09`, 32.3%) | `d35c7b8029d96001` |
| Reasoning | 43.1 | 76.5 (`mean_k 6.47`, 85.7%) | 31.7 (`mean_k 4.26`, 34.4%) | `43bf0a7e0d534e25` |

All three hashes are identical per workload: **lossless parity PASS**. The
shortlist changes which draft candidates are proposed (hence acceptance and
speed vary by workload), never the target's greedy output.
