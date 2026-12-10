# Recipe: `RadixArk/Qwen4-35B-A3B-NVFP4` on NVIDIA DGX Spark (BARE v0.5)

Qwen4-35B-A3B is a 35 B-parameter text MoE with ~3 B active parameters per token:
40 layers (30 Gated DeltaNet `linear_attention` + 10 QSA `full_attention` at layers
3, 7, …, 39), 4-stream hyper-connections, a 256-expert NVFP4 MoE (top-8), and a
parallel lookup embedding (PLE) at 1-indexed layer 2. A bundled DFlash2 drafter
(5 target taps, 8-token blocks) is available in `<model_dir>/Dflash2`. The
multimodal tower (`model.visual.*`) and MTP tensors are present in the checkpoint
but are **not loaded**: BARE runs text-only and rejects `--image` requests.

| Field | Value |
| :--- | :--- |
| Hugging Face repo | `RadixArk/Qwen4-35B-A3B-NVFP4` |
| `model_type` (config.json) | `qwen4_moe` / `qwen4_moe_text` |
| Quantization | NVFP4 group-16 experts + FP8 PLE n-gram shards + BF16 dense (optional rowwise FP8 dense) |
| Drafter | bundled `Dflash2/` (DFlash2, 5 taps) |
| Verified on | BARE `sm_121a` CUDA backend (`--fp8-dense --spec`), CUDA 13.0, 1× NVIDIA DGX Spark (128 GB GB10) |
| Context | default 262,144 tokens; hard cap 1,048,576 |

## Measured DGX Spark (1× GB10) performance

Measured end-to-end on the real 35B `RadixArk/Qwen4-35B-A3B-NVFP4` checkpoint (stock `top-8` routing, 248,320 vocabulary, `--fp8-dense --spec` with bundled `Dflash2/`, 64K FP8 draft shortlist, `Qwen4TapMode::AttnHcMixNext`, `temperature=0.0`, `809–812 MiB` host RSS). Every speculative run passed 0-ULP greedy token-hash equality against plain non-speculative target decoding (`spec_equals_plain_greedy: PASS` and `bssd_warm_equals_cold: PASS`).

| Decode workload | Throughput | `mean_k` | Acceptance | Speedup vs plain |
| :--- | ---: | ---: | ---: | ---: |
| Copy / Edit (`SuffixLookup` + `DFlash2`, 384 tok HTTP) | **211.8 – 213.2 tok/s** | 7.68 | 99.4% | 4.14× |
| Multi-turn `.bssd` warm prefix restore (128 tok HTTP) | **147.4 tok/s** | — | — | 2.88× |
| Rust code generation (`effort=off`, 256 tok CLI / HTTP) | **140.9 / 135.3 tok/s** | 4.57 / 4.41 | 84.7% / 83.1% | 2.75× / 2.64× |
| Strict JSON Schema (`DFA` + `DFlash2`, 220 tok HTTP) | **137.5 tok/s** | 4.68 | 86.4% | 2.69× |
| Math & proof reasoning (`effort=high`, 384 tok HTTP) | **131.7 tok/s** | 4.36 | 83.1% | 2.57× |
| Technical prose (`effort=off`, 256 tok HTTP) | **61.7 – 66.3 tok/s** | 1.72 – 1.91 | 44.7% – 46.2% | 1.21× – 1.29× |
| Plain target baseline (`top-8` W4A4 + FP8 dense, no drafter) | **51.2 tok/s** | 1.00 | — | 1.00× |

| Cold HTTP prefill (`0%` prefix reuse) | Prompt tokens | Prefill throughput | Cold TTFT |
| :--- | ---: | ---: | ---: |
| `2k` | 2,209 | **1,445.2 tok/s** | **1.53 s** |
| `8k` | 8,673 | **1,416.6 tok/s** | **6.12 s** |
| `32k` | 34,990 | **1,349.6 tok/s** | **25.93 s** |
| `128k` | 140,224 | **1,206.1 tok/s** | **116.26 s** |

High-DPI benchmark cards: `../benchmarks/bare-qwen4-decode-benchmark.png` and `../benchmarks/bare-qwen4-prefill-benchmark.png`.

---

## 1. DGX Spark (GB10) setup

```bash
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
git clone <bare-engine> && cd bare-engine
cargo build --release -p bare-cli --bin bare --locked

# Model + drafter (read-only after download)
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ~/Qwen4-35B-A3B
# <model_dir>/Dflash2/config.json + model.safetensors must exist for --spec
```

The loader uses 8 parallel `pread` workers with per-worker 64 MiB staging buffers,
fadvises each finished shard out of the page cache (`POSIX_FADV_DONTNEED`), and never
mmap-residents the 47 GB checkpoint. The token embedding stays BF16 even with
`--fp8-dense` (the drafter and 4-stream input repeat gather raw BF16 rows).
`bare run`, `bench`, `chat` and `serve` pin the calling thread to P-cores; set
`BARE_NO_PIN=1` to opt out.

## 2. Inspect the checkpoint (header-only, ~0.5 s)

```bash
flock /tmp/bare-gpu.lock target/release/bare inspect ~/Qwen4-35B-A3B \
  --drafter ~/Qwen4-35B-A3B/Dflash2 --fp8-dense
```

Expected identity (real checkpoint): 124,267 tensors across 11 shards,
46,861,194,748 B total payload; 122,880 NVFP4 expert tensors (16.875 GiB),
128 FP8 PLE shards (19.074 GiB), 333 skipped `model.visual.*` tensors
(893,142,496 B), 31 skipped `mtp.*` tensors (1,717,249,536 B), 41.212 GiB active
text weights. Drafter: 81 BF16 tensors / 790,317,568 B, `fc.weight=[2048,10240]`,
taps `[19,23,27,31,35]`, `block_size=8`, `mask_token_id=248077`.

## 3. Memory table

State layout: 64,613,392 B fixed per lane (60 MiB FP32 DeltaNet SSM + conv/PLE
histories + QSA tail) and 21,120 B per token per lane (20,480 KV + 640 indexer).
The OS reserve is 8 GiB at ≤72 GB and 12 GiB at 128 GB; 2.5 GiB slab/scratch
headroom is kept free. Values include the DFlash2 drafter (weights + shared NVFP4
head + 10 MiB ring) and are *state* totals, not GPU weight totals.

| Machine | Dense mode | Lanes | 262K state | 524K state | 1M state | Max context |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 128 GB | BF16 | 1 | 5.22 GiB | 10.37 GiB | 20.69 GiB | 1,048,576 |
| 128 GB | `--fp8-dense` | 1 | 5.22 GiB | 10.37 GiB | 20.69 GiB | 1,048,576 |
| 128 GB | BF16 | 8 | 41.73 GiB | — | — | 449,900 / lane |
| 128 GB | `--fp8-dense` | 8 | 41.73 GiB | — | — | 465,950 / lane |
| 64 GB | BF16 | 1 | 5.22 GiB | 10.37 GiB | — | 570,213 |
| 64 GB | `--fp8-dense` | 1 | 5.22 GiB | 10.37 GiB | — | 698,620 |
| 64 GB | `--fp8-dense` | 8 | — | — | — | 84,650 / lane |

Active text weights: 41.212 GiB (BF16) / 39.054 GiB (`--fp8-dense`, embed kept
BF16). Drafter: 1.012 GiB (BF16) / 0.644 GiB (`--fp8-dense`). Requesting more
context than the budget allows fails with the recommended maximum; use
`--max-seq-len` to choose a smaller tier or `--max-mem-gb` to cap total memory.

## 4. Streaming weight upload (synthetic fixture measurement)

```bash
python3 -P scripts/gen_qwen4_synth.py --out /tmp/qwen4-synth
flock /tmp/bare-gpu.lock cargo test -p bare-model --lib qwen4_weights --locked -- --nocapture
```

Release-build fixture numbers (0.813 GB read): BF16 1,303 tensors, 813,464,604 B
read, 813,464,632 GPU B in 176 ms (~4.6 GB/s); `--fp8-dense` the same payload
becomes 568,564,792 GPU B with 41 FP8 matrices in 524 ms (~1.55 GB/s, ~30% less
GPU memory; host RNE conversion dominates the extra time). Tests verify expert `(0,0)` and `(5,15)`
repacked bytes against raw safetensors, all-zero expert `(0,5)`, PLE `d_shard_ptrs`,
and rowwise-FP8 dequantisation cosine > 0.9995.

## 5. `bare run` / `bare bench` / `bare chat`

```bash
# Single prompt (text only; --image is rejected with MULTIMODAL_REJECT_MESSAGE)
target/release/bare run ~/Qwen4-35B-A3B --prompt "Explain NVFP4 in one paragraph" \
  --max-tokens 256 --max-seq-len 262144 --fp8-dense --spec \
  --system "You are a concise systems engineer" --reasoning-effort high \
  --shortlist-len 65536

# Raw (no chat template) and constrained JSON output
target/release/bare run ~/Qwen4-35B-A3B --raw --prompt "The capital of France is" \
  --json-schema '{"type":"object","required":["answer"],"properties":{"answer":{"type":"string"}}}'

# Throughput bench: plain vs speculative greedy output hashes are printed directly
target/release/bare bench ~/Qwen4-35B-A3B --tokens 256 --max-seq-len 262144 \
  --fp8-dense --warmup 1 --iters 3
target/release/bare bench ~/Qwen4-35B-A3B --tokens 256 --max-seq-len 262144 \
  --fp8-dense --spec --warmup 1 --iters 3

# Local direct chat (no HTTP server)
target/release/bare chat ~/Qwen4-35B-A3B --max-tokens 256 --reasoning-effort low
```

`--spec` resolves `<model_dir>/Dflash2` automatically; `--drafter <path>` overrides
it. When tokenizer files are present the 64K draft shortlist is attached
automatically; `--shortlist-len <N>` changes its size and `--no-shortlist` disables
it (synthetic checkpoints without `tiktoken.model` / `tokenizer.json` skip it
gracefully). `--reasoning-effort` accepts `off|low|high|xhigh` and numeric values
mapped identically to `GenerateParams::qwen4_reasoning_effort`. Streamed `<think>`
reasoning is dim/tagged, content is clean, and XML tool calls are printed as
`[tool <index> <id> <name>] <arguments>`. Every run prints cold load, TTFT,
post-TTFT decode tok/s, acceptance / `mean_k` with `--spec`, and peak RSS/GPU MiB.

## 6. `bare serve` (OpenAI + Anthropic)

```bash
target/release/bare serve ~/Qwen4-35B-A3B --host 127.0.0.1 --port 8080 \
  --fp8-dense --spec --max-seq-len 262144 --shortlist-len 65536 \
  --ssd-cache-dir ~/.cache/bare/qwen4-ssd --ssd-cache-gb 32
```

OpenAI-compatible:

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hi"}],"max_tokens":128}'
```

Anthropic-compatible (`/v1/messages`), including `reasoning_effort` and JSON schema:

```bash
curl http://127.0.0.1:8080/v1/messages -H 'Content-Type: application/json' \
  -H 'x-api-key: $BARE_API_KEY' -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"qwen4-35b-a3b","max_tokens":128,"reasoning_effort":"high","messages":[{"role":"user","content":"hi"}]}'
```

Supported `reasoning_effort`: `off`, `low`, `high`, `xhigh` (also accepted by the
Qwen4 chat encoder as `enable_thinking`/`reasoning_effort`). Tool calls use the
Qwen4 XML protocol (`<|tool_call>` / `<|tool_call_end|>`) and are streamed as
incremental tool-call deltas. Structured output accepts `response_format` with
`json_schema`.

Claude Code:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_AUTH_TOKEN="$BARE_API_KEY"   # or any token when auth is disabled
export ANTHROPIC_MODEL=qwen4-35b-a3b
claude
```

## 7. Prefix cache: `bare cache status` / `prune`

```bash
BARE_SSD_CACHE_DIR=~/.cache/bare/qwen4-ssd target/release/bare cache status
# Each line groups entries by a 32-hex fingerprint (model + state geometry + mode).
target/release/bare cache prune --dir ~/.cache/bare/qwen4-ssd \
  --keep-fingerprint <32-hex-from-status>
```

`Qwen4ServeBackend` keeps a `Qwen4PrefixCache` L1 LRU; `--ssd-cache-dir` (or
`BARE_SSD_CACHE_DIR`) opens the `.bssd` L2 tier with the checkpoint fingerprint.
Multi-turn requests reuse the longest matching token prefix (`cached_tokens` in
the response), and a cold prefix is spilled for later warm restores. The cache
format captures six components: tokens/position/logits, 30 DeltaNet conv+SSM
states, 10 QSA KV + indexer block keys **and the 0–3 token raw tail**, PLE n-gram
history + dilated conv, the DFlash2 ring KV, and fingerprint/`fp8_dense`/
`w4a4_experts`/tap metadata. Mismatched fingerprints, dense mode, tap ids or tap
mode are rejected on restore. GPU round-trip tests cover `pos % 4 ∈ {0,1,2,3}`, L1 eviction → `.bssd` spill →
cold restore bit-identity, and `Qwen4ServeBackend` restores/spills all six
device-state components directly through `Qwen4Engine::state_view`.

## 8. Checkpoint compatibility

| Upstream | Routing | Notes |
| :--- | :--- | :--- |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | top-8 (`num_experts_per_tok=8`) | Reference checkpoint used above; 256 experts, `moe_intermediate_size=512`. |
| `piconv/Qwen4-35B-A3B-NVFP4-DGX-Spark` | top-4 (`num_experts_per_tok=4`) | Same tensor names/layout; `bare inspect` reports top-4 and the loader uses `num_experts_per_tok` from `config.json` for routing metadata. |

Both use untied `embed_tokens` / `lm_head`, `vocab_size=248320`, `hidden_size=2048`,
`max_position_embeddings=1048576` and NVFP4 group-16 experts. A fingerprint mismatch
between the model used to create a `.bssd` entry and the model being served causes
the entry to be ignored (or removed by `bare cache prune`), never silently restored.

## 9. Final benchmark & lossless verification (`scripts/bench_qwen4.py`)

stdlib-only Python 3; GPU subprocesses run under `flock /tmp/bare-gpu.lock`, or
use `--url` to drive a running `bare serve` without launching a GPU process.

```bash
# End-to-end smoke on the 0.8 GiB synthetic checkpoint (plain vs --spec hash gate)
python3 scripts/bench_qwen4.py --smoke-synth --bare target/release/bare \
  --out /tmp/qwen4-smoke --tokens 8

# Full DGX Spark sweep: cold load, 1K/4K/16K/64K/262K prefill, 5 workload
# categories, JSON + Markdown results in <out>/
python3 scripts/bench_qwen4.py --full --fp8-dense --out /tmp/qwen4-full

# HTTP path, including the warm .bssd prefix-restore gate
python3 scripts/bench_qwen4.py --url http://127.0.0.1:8080 --out /tmp/qwen4-http
```

`bare bench` emits a `BARE_BENCH_JSON {...}` line (cold load, TTFT, prefill tok/s,
decode tok/s, acceptance / `mean_k`, output hash, RSS/GPU MiB) that the harness
parses. Two automated zero-quality-loss gates fail the run (unless `--no-gate`):
`spec_equals_plain_greedy` (DFlash2 + 64K shortlist + SuffixLookup vs plain greedy,
0 token drift) and `bssd_warm_equals_cold` (HTTP warm restore vs cold prefill).
For the synthetic fixture the byte-level tokenizer shim yields empty decoded
content, so HTTP response hashes are equal but not meaningful; run the full gate
against the real checkpoint with tokenizer files for a substantive comparison.

## 10. Multi-LoRA Serving (Wave 2, multi-lane)

`--lora` is repeatable and accepts `[name=]path_or_hf_repo`. Names cannot contain
whitespace and `"base"` is reserved; without `name=` the adapter name is derived
from the directory basename or the HF repo name. HF repos are looked up in
`~/.cache/bare/loras/<org>--<repo>` and
`~/.cache/huggingface/hub/models--<org>--<repo>/snapshots/*`, then downloaded via
`curl` (set `HF_HUB_OFFLINE=1` to force cached-only resolution).

```bash
# Inspect adapter headers (r, alpha, rslora, scale, modules, GPU MiB, 32-hex fp)
target/release/bare inspect ~/Qwen4-35B-A3B \
  --lora code=~/loras/code --lora math=~/loras/math --lora-scale 0.8

# run / bench / direct chat default to the first --lora adapter
target/release/bare run ~/Qwen4-35B-A3B --lora code=~/loras/code \
  --prompt "Write a Rust parser" --max-tokens 256
target/release/bare bench ~/Qwen4-35B-A3B --lora code=~/loras/code --spec --tokens 128

# serve: base id routes to unadapted base unless --default-lora is set
target/release/bare serve ~/Qwen4-35B-A3B --port 8080 \
  --lora code=~/loras/code --lora math=~/loras/math --default-lora code
```

Per-request routing uses the `"model"` field: `code`, `<base_id>:code`, `math`,
`base` or `<base_id>:base` (unadapted) are accepted; unknown names return
`model_not_found:` (HTTP 404 once the server wires the resolver). Interactively,
`bare chat` supports `/model [id]` to switch mid-session. `--lora-merge` requires
exactly one adapter and disables the unadapted base route. `BARE_BENCH_JSON`
includes `lora`, `lora_merge`, and `lora_scale`.

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"code","messages":[{"role":"user","content":"write a parser"}],"max_tokens":128}'
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_MODEL=math
```

Wave 2 removes the single-lane clamp: `--batch-lanes 4` serves concurrent
requests for `coder`, `writer`, `base` and `a` in one batch, each with its own
LoRA slot / fingerprint. `bare inspect` flags routed-expert LoRAs as
`experts=routed+dense` by inspecting tensor names (PEFT 2D
`...mlp.experts.<id>.{lora_A,lora_B}.weight`, Tinker 3D fused expert tensors,
and PEFT 0.22 `target_parameters` / Unsloth fused expert LoRAs are recognised by
their `experts` module names; Wave 1 loaders still reject routed-expert tensors,
so inspect-and-flag is the supported path until the CUDA pool lands).

Real HF adapters work directly:

```bash
target/release/bare serve ~/Qwen4-35B-A3B --port 8080 --batch-lanes 4 --fp8-dense \
  --lora concise=dymoo/Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA \
  --lora anti=Sypher760/Qwen4-35B-A3B-AntiSlop-LoRA
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"concise","messages":[{"role":"user","content":"be brief"}],"max_tokens":128}'
```

Automated gates: `python3 -P scripts/bench_lora.py --smoke-synth --include-experts
--out /tmp/lora-wave2-smoke`. The harness writes synthetic PEFT adapters with pure
`struct`/`json`, verifies `inspect_lora_ok`, `routed_expert_inspect`,
`lora_spec_equals_plain_greedy`, HTTP model routing/404, and a 4-client concurrent
heterogeneous gate (`a -> b -> base -> a`) on port `18091`. The paged CUDA
multi-lane Qwen4 loader is an interface contract on this branch; when it is not
yet wired the server falls back to the single-lane Qwen4 backend with a note, and
the smoke gates still run.
