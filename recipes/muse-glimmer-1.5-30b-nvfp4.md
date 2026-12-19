# Muse Glimmer 1.5 30B NVFP4 on DGX Spark

BARE runs the text decoder from
[`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
directly from the ModelOpt checkpoint. The loader selects the four shards
containing text tensors. The fifth, vision-only shard is optional.

## Run locally

Build the binary from this checkout. `MODEL` can also point to a local
snapshot directory. Set `HF_TOKEN` if the Hub requires authentication.

```bash
cargo build --release --locked -p bare-cli
export PATH="$PWD/target/release:$PATH"
MODEL=meta-models/Muse-Glimmer-1.5-30B-NVFP4
bare inspect "$MODEL" --max-mem-gb 64
bare run "$MODEL" --max-mem-gb 64 --reasoning-effort low \
  --prompt 'What is the capital of France? Answer in one word.' --max-tokens 96
bare chat "$MODEL" --max-mem-gb 64 --reasoning-effort low
```

`run` uses the chat template by default. To continue literal text without
the template or an added BOS token, use `--raw`:

```bash
bare run "$MODEL" --raw --prompt 'The capital of France is' --max-tokens 1
# Token IDs  : [13796]
# Output     :  Paris
```

## Faster greedy decoding

The optimized NVFP4 kernels run by default. For speculative decoding, download
the [matching DFlash-2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
and pass its **local directory** to `chat`, `run`, `bench` or `serve`:

```bash
ASSISTANT="$PWD/models/glimmer-assistant"
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 --local-dir "$ASSISTANT"
bare chat "$MODEL" --drafter "$ASSISTANT" --temperature 0 \
  --max-mem-gb 64 --reasoning-effort low
bare bench "$MODEL" --drafter "$ASSISTANT" --max-mem-gb 64 \
  --prompt 'The capital of France is' --tokens 32 --warmup 0 --iters 1
```

`--draft-steps auto` (default) checks up to three proposals and, when the
selector scores are close, an alternate branch. Use `--draft-steps 4` to
check a single chain of four proposals instead (range: 1–7). Only tokens
verified by the target are emitted. Sampling uses the target distribution.
The assistant adds about 1.8 GiB including its KV cache and workspace.
`inspect` reports the target alone.

## Serve one sequence at a time

```bash
bare serve "$MODEL" --max-mem-gb 64 --port 8080
```

From another terminal, run `bare chat` or send a text request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"meta-models/Muse-Glimmer-1.5-30B-NVFP4",
       "messages":[{"role":"user","content":"What is the capital of France? Answer in one word."}],
       "reasoning_effort":"low","temperature":0,"max_tokens":96,"stream":true}'
```

Use the model ID from `/v1/models` when serving a local directory.
`/v1/completions` takes raw prompts. `/v1/chat/completions` and
`/v1/messages` expose only the assistant's `to=user` text. Internal messages
count toward the token budget, so a short chat completion may end before
any visible text. Increase `max_tokens` or select a lower effort.

To benchmark the running server, use its advertised chat effort or pass
`--reasoning-effort low` for a shorter response:

```bash
bare bench --url http://127.0.0.1:8080 --tokens 96 --warmup 0 --iters 1 \
  --prompt 'What is the capital of France? Answer in one word.'
```

## Options and limits

- Chat efforts: `low`, `medium`, `high`, `xhigh` (default). The template
  requires reasoning; `off` and `none` are unsupported. `--system` sets
  additional instructions for `run` and standalone `chat`.
- The default context is 32,768 tokens. Use `--max-seq-len` with `inspect`
  to check the budget before changing it. The checkpoint declares 1,048,576
  positions; that length has not been tested end to end.
- The 52 layers use packed W4A16_NVFP4 attention and calibrated NVFP4 MLP
  activations. Every fourth layer keeps the full BF16 KV history. The
  other layers attend to the last 2,048 tokens with RoPE. Prefill processes
  up to 32 tokens per tile. Decode and speculative verification use one to
  eight rows. The engine can reuse a resident prefix when the next prompt
  extends it exactly.
- Text only. Images, video, tools, structured output, LoRA,
  FP8 conversion, alternate prefill modes, SSD prefix caching
  and multiple serving lanes are unsupported.

## Verification

On NVIDIA GB10, the optimized target, linear DFlash-2 (`--draft-steps 4`)
and automatic tree mode all reproduced the original 32-token hash
`3e6fceddff6aade1` for the raw benchmark above. On a 2,048-token technical
prose chat prompt with low reasoning effort and no prefix reuse, automatic
tree mode decoded at 25.4 tokens/s in one run, compared with 10.6 tokens/s
before optimization (`ac07da3`). Both runs produced the same hash across
all 256 output tokens, including internal messages. Decode rates exclude
prompt processing and model load.

### Uncached 2,048-token prefill

On GB10 with CUDA 13.0.88, the 32-row kernel processed the prompt in
11.9 seconds target-only and 12.2 seconds with DFlash-2. The baseline is the
eight-row kernel at `19bd825`, with the same decode optimizations.

| Mode | Prompt | Baseline tok/s | 32-row tok/s | Gain | Decode tok/s |
|---|---|---:|---:|---:|---:|
| Target | Prose | 90.15 | 172.06 | +90.86% | 11.9 |
| Target | Rust | 90.08 | 171.97 | +90.91% | 11.9 |
| DFlash-2 auto | Prose | 88.89 | 167.47 | +88.40% | 25.4 |
| DFlash-2 auto | Rust | 88.86 | 167.53 | +88.53% | 34.1 |

These are medians from three alternating pairs of fresh `bare chat`
processes per case, with `--max-seq-len 33024 --max-mem-gb 64`,
`--reasoning-effort low --temperature 0 --max-tokens 256` and no prefix
reuse. The input count includes the template. Prefill time is displayed
TTFT minus queued time; visible TTFT also includes internal generation.
Separate token captures matched all 256 greedy IDs per case, including
internal messages. Decode rates were unchanged to the precision shown.

The MLP uses integer Tensor Cores for each 16-value NVFP4 scale group,
then applies the scales and sums in the original FP32 order. This keeps
the checkpoint's packed weights. Wider buffers and local KV rings add
5.16 MiB to the target arena, or 9.73 MiB total with the assistant.

### Original target-only baseline

Measured on NVIDIA GB10 with CUDA 13.0.88 and driver 580.178.04, using
BARE 0.9.2 (working tree based on `2858afb`) and checkpoint revision
`10be8b0abc62ea899ac715f7d9ad29517b203604`. With `--max-mem-gb 64`,
`inspect` reported a 15.079 GiB arena at the default context and a
56.000 GiB memory ceiling. The default 128 GB profile reported a 104.465 GiB
ceiling on the same machine. Offline Hub discovery and `inspect` also
succeeded with only the four text shards and required JSON files.

```bash
flock /tmp/bare-gpu.lock bare bench "$MODEL" --max-mem-gb 64 \
  --prompt 'The capital of France is' --tokens 32 --warmup 1 --iters 3
flock /tmp/bare-gpu.lock bare bench "$MODEL" --max-mem-gb 64 \
  --prompt 'The capital of France is' --tokens 512 --warmup 1 --iters 2
```

The five-token raw prompt took about 102 ms to the first token. Each
measured iteration at a given output length produced the same hash.

| Output tokens | Runs | Output hash | Cold load | Prefill tok/s | Decode tok/s |
| ---: | ---: | :--- | ---: | ---: | ---: |
| 32 | 3 | `3e6fceddff6aade1` | 1.82 s | 49.22 | 12.37 |
| 512 | 2 | `b564c84f2ab56665` | 1.87 s | 49.11 | 12.08 |

An independent PyTorch forward pass unpacked the official weights, applied
the calibrated MLP scales and used causal scaled dot-product attention.
For raw IDs `[954, 7963, 323, 11698, 373]`, both implementations predicted
`[220, 323, 290, 373, 13796]` at the five successive positions. The logits
were not identical across implementations: over all 202,048 final logits,
mean absolute error was 0.435 and maximum absolute error was 2.351.
The winning logit for ` Paris` was 17.919 in BARE and 17.995 in PyTorch.
Within BARE, batched and sequential execution produced bit-identical final logits for
five and sixteen tokens. The CUDA tests also exercise both KV heads across
multiple wraps of the local ring.

Release HTTP checks returned 200 for `/health` and `Paris` for the
one-word question above, both streaming and non-streaming on the OpenAI
and Anthropic chat routes. Tools, images and disabled thinking returned 400.
The live HTTP benchmark above processed 164 uncached prompt tokens in
2.69 s. With the server's default `xhigh` effort it generated 66 tokens at
12.16 tokens/s. Adding `--reasoning-effort low` reduced that to 34 tokens
at 12.13 tokens/s. Both counts include internal messages.

To run the checkpoint-backed tests, set `MUSE_GLIMMER_DIR` to the local
target directory containing `config.json` and use the assistant from above:

```bash
export MUSE_GLIMMER_ASSISTANT="$ASSISTANT"
flock /tmp/bare-gpu.lock cargo test --locked -p bare-model -p bare-cuda -p bare-cli \
  muse_glimmer -- --include-ignored --test-threads=1
```
