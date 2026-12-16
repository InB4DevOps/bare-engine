# Unsloth Qwen3.8-27B NVFP4 on DGX Spark

Run the dense text decoder in [`unsloth/Qwen3.8-27B-NVFP4`](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4/tree/f0b7c9e722f5565102fff8481c99e4d86ae099c7) with one sequence on a GB10. The checkpoint name says “3.8”; its config selects `qwen3_5` / `qwen3_5_text`. BARE reads the indexed text tensors and untied LM head directly. Native MTP is opt-in. Visual weights are not used.

## Run and serve

From the repository root, in Bash:

```bash
REV=f0b7c9e722f5565102fff8481c99e4d86ae099c7
export BARE_QWEN35_MODEL="$(hf download unsloth/Qwen3.8-27B-NVFP4 --revision "$REV" --quiet)"
M="$BARE_QWEN35_MODEL"
cargo build --locked --release -p bare-cli
B="${CARGO_TARGET_DIR:-target}/release/bare"
"$B" inspect "$M" --max-seq-len 131328 --max-mem-gb 64
flock /tmp/bare-gpu.lock "$B" run "$M" --prompt 'Name one planet in the solar system.' \
    --reasoning-effort none --max-tokens 8
flock /tmp/bare-gpu.lock "$B" serve "$M" --max-seq-len 33024 --max-mem-gb 64 --port 8080
```

`run` uses the shipped chat template with thinking enabled; `--reasoning-effort none` disables it. `run --raw` skips chat formatting. On the loopback listener, `/v1/completions` accepts plain text or one flat array of token IDs. Supplying `[198,198]` rather than its decoded text preserves both input positions. The adapter streams text and reasoning separately; `248046` and `248044` both stop generation and count as a completion token without emitting text. Images, structured output and multi-lane inference are outside this backend.

### Prefix reuse

`serve` and local `chat` reuse matching token IDs from the last successful
request. A continuation can skip the prompt and the part of the reply already
fed back to the model. An exact repeat can start from saved logits without
prefill. Edited histories and tool calls can resume at the last matching saved
boundary. The monitor's **Reused** column counts only tokens actually skipped;
the same count appears in OpenAI `usage.prompt_tokens_details.cached_tokens`
and Anthropic `usage.cache_read_input_tokens`.

`serve --prefix-slots auto` (default) keeps up to four checkpoints within the
memory budget. Each costs about 148 MiB, plus up to 40 MiB for DFlash2's
context ring. Use `--prefix-slots N` for an explicit count or `--prefix-slots 0`
to disable reuse. Slots hold prefill chunk ends (up to 2,048 tokens per chunk)
and prompt ends along **one** sequence. With at least two slots, thinking
chat also saves a boundary before the trailing newline so clients can omit
the previous reasoning and still reuse the prompt. Rewinding drops later checkpoints;
unrelated requests start cold. Returning from sampling to greedy MTP or
DFlash2 also starts cold to rebuild draft history. `bench` always starts
each iteration with empty caches.

On GB10, a target-only release build serving `/v1/completions` took 797 ms
to first token for a cold 2,051-token prompt and 3.4 ms on exact replay.
Appending one token reused 2,051 tokens and took 93 ms. Changing the suffix
after token 2,048 reused 2,048 tokens and took 92 ms. These are single-request
measurements with three slots, a 4,352-token context and five output tokens.

```bash
curl -fsS localhost:8080/health
curl -fsS localhost:8080/v1/completions -H 'Content-Type: application/json' \
    -d '{"prompt":[42],"max_tokens":8,"temperature":0}'
curl -fsS localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Name one planet in the solar system."}],"chat_template_kwargs":{"enable_thinking":false},"max_tokens":8,"stream":true}'
curl -fsS localhost:8080/v1/messages -H 'Content-Type: application/json' \
    -d '{"model":"unsloth/Qwen3.8-27B-NVFP4","messages":[{"role":"user","content":"Name one planet in the solar system."}],"thinking":{"type":"disabled"},"temperature":0,"max_tokens":8}'
```

On the pinned model, raw `[42]` returned `ıbrıs Türk Elektrik Kurumu` (1 input, 8 output, zero cached). Chat and Anthropic JSON/SSE with thinking disabled returned `Mars` (20 input, 3 output including EOS); the Anthropic stream ended with `message_stop`. On a decode disconnect the server generated 2 of 1,024 budgeted tokens; replay after both decode and prefill disconnects matched the original response and usage.

## Function tools

Both chat APIs support streaming and buffered calls with the checkpoint's
`chat_template.jinja`. The client (for example, OpenCode) executes each
function and sends back its text result. Use `temperature: 0` with SoloSpec.

```bash
curl -fsS localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"unsloth/Qwen3.8-27B-NVFP4",
  "messages":[{"role":"user","content":"Call lookup for record number 42."}],
  "tools":[{"type":"function","function":{"name":"lookup",
    "description":"Look up a record by number.",
    "parameters":{"type":"object","properties":{"number":{"type":"integer"}},"required":["number"]}}}],
  "temperature":0,"enable_thinking":false,"max_tokens":256
}'
```

For OpenAI, append the returned assistant message with `tool_calls`, followed
by one `{"role":"tool","tool_call_id":"<id>","content":"..."}` per call.
For Anthropic `/v1/messages`, declare `name` and `input_schema`, keep the
assistant's `tool_use` blocks, then return `tool_result` blocks with matching
`tool_use_id` values in a user turn. `/v1/messages/count_tokens` includes tools.

The default choice is `auto`. Use `none` to hide tools for one turn, or
`required` (Anthropic `any`) or a named function to request a call. Required
choices prompt the model and report an error if no matching call completes;
decoding is not schema-constrained. Return to `auto` for a final text answer.
Each complete call is streamed as a unit. Reasoning stays separate.

## SoloSpec greedy decode

The native [two-pass SoloSpec implementation](https://github.com/NVlabs/SoloSpec/tree/f8fde52a36ac362b4ccab41fe8e07f3feba1e1de)
uses the target above for both passes. Download NVIDIA's matched rank-128
LoRA adapter and LiteTree head once:

```bash
SOLO_REV=2e1c77c5e46b2553cb15bafde6ea8a33852eb879
export BARE_QWEN35_SOLOSPEC="$(hf download nvidia/Qwen3.8-27B-SoloSpec --revision "$SOLO_REV" \
    adapter_config.json adapter_model.safetensors litetree/config.json litetree/head.safetensors --quiet)"
```

**Standalone chat** loads both checkpoints in one process. Run this in one
terminal, with no server:

```bash
./target/release/bare chat unsloth/Qwen3.8-27B-NVFP4 \
    --drafter solospec --max-seq-len 131072 --temperature 0 --show-thinking
```

`--show-thinking` displays reasoning when generated. Interactive chat starts
with reasoning off; use `/effort high` to enable it. `/temp 0.7` switches to
target sampling and `/temp 0` restores greedy decoding. `/exit` releases the GPU.

**Local benchmark, single prompt and server** (run separately):

```bash
prompt=$'fn sum_squares(xs: &[i32]) -> i32 {\n    xs.iter()'
flock /tmp/bare-gpu.lock "$B" bench "$M" --drafter solospec --prompt "$prompt" --tokens 64 \
    --max-seq-len 384 --warmup 1 --iters 2 --json
flock /tmp/bare-gpu.lock "$B" run "$M" --drafter solospec --raw --prompt "$prompt" --max-tokens 64
flock /tmp/bare-gpu.lock "$B" serve "$M" --drafter solospec --max-seq-len 4352 --port 8080
```

While serving, press `m` to toggle the embedded monitor, or use these
clients in another terminal:

```bash
./target/release/bare monitor --url http://127.0.0.1:8080
./target/release/bare chat --url http://127.0.0.1:8080 --temperature 0
./target/release/bare bench --url http://127.0.0.1:8080 --prompt 'Count to 100.' \
    --tokens 64 --warmup 1 --iters 2 --json
```

Both monitors show the first visible request. `SoloSpec loaded` indicates
configuration; `target only (sampled)` and `no proposals` distinguish sampling
from a short greedy turn. `55/217 nodes · 7 trees` means the target accepted
55 of 217 proposed nodes. The denominator includes sibling alternatives
across all seven trees. The same counts appear
in OpenAI `usage.solospec` (request `stream_options.include_usage` for SSE)
and `/telemetry/v1` under `recent_requests[].solospec`. Bench totals exclude warmup.

`--drafter solospec` looks in the Hugging Face cache at the pinned revision.
For a local copy, pass `--drafter "solospec:$BARE_QWEN35_SOLOSPEC"` pointing to
the directory containing `adapter_config.json` and `litetree/`. The loader
checks SHA-256 for all four files and the target embedding. The Unsloth
compressed-tensors target shares that embedding with NVIDIA's ModelOpt base;
the greedy reference here is **BARE running Unsloth**.

The adapter drafts 31 positions alongside the last emitted token. The first
draft uses all masks. After a completed adapter tree, up to 16 overlapping
positions start with the previous draft's top prediction. Where the last
tree covered that position, the highest-ranked parent's target prediction
takes precedence. These hints affect only the next draft. A lookup, an
interrupted path or a forced token resets them.
LiteTree scores the top 20 candidates per position and selects 31 nodes.

If the last 16 token IDs occur earlier in the sequence, SoloSpec skips
the adapter and proposes a single chain from the most recent match.
Otherwise, after an uninterrupted greedy path, SoloSpec can propose a
branching tree from recent verifier predictions and matching sequences in
the consumed text. It tries this when accepted paths across all trees in
the request average at most five tokens including the root.
Both methods count as lookup hits. If the branching proposal cannot fill
all 31 nodes, the adapter drafts instead. Predictions from rejected branches
can suggest tokens, but their KV and recurrent state are discarded.
The unadapted target verifies every proposal in one batch, following matching
greedy predictions and committing only the consumed path. `bench` counts
all 31 non-root nodes per tree as proposals, including sibling alternatives.

On long prompts the verifier groups queries by their attention split
boundaries. When a tree crosses a multiple of 256, each node uses the
boundaries for its own depth, even when siblings and deeper descendants
are interleaved. The verifier still reads the complete prefix and only
the node's ancestors and itself in the tree. This saves repeated prefix
scans without changing the order of the reductions. Both passes fetch the
next complete 32-token prefix stripe into shared memory while computing
attention on the current stripe. Partial stripes stay on the per-node path.

Only the adapter skips middle KV rows. After position 32,768 it reads
the first 1,024 keys and the most recent 16,384 keys in complete stripes,
plus the partial stripe and all current draft rows. At position 196,608
the recent window grows to 32,768. RoPE uses the original positions. Both
paths use the same full KV allocation (8 GiB at 262,144 tokens) without
copying a second cache. The automatic policy changes proposals, so speed
depends on how often the adapter needs distant context.

Set `--max-seq-len` to the prompt length plus the generation budget.
SoloSpec budgets four bytes per token for lookup history, 416 KiB for
up to 4,096 verifier rows per request, and up to 31 extra temporary KV
rows (992 KiB) so verification can run near that limit.
The rows never extend the requested output budget. Trees that would exceed
the model's positional limit fall back to ordinary target decoding. Use
`temperature: 0` for greedy HTTP requests. Sampled requests use target
sampling. Select one of SoloSpec, DFlash2 or MTP at a time.

To check exact logits, non-contiguous paths, interrupted generation, reset,
prefix reuse, token limits and EOS with the pinned files:

```bash
flock /tmp/bare-gpu.lock cargo test --locked --release -p bare-model --lib \
    -- --ignored --test-threads=1 solo_tree_logits_commit_reset_and_budget \
    fp8_prefill_partial_tiles_match_row_major
flock /tmp/bare-gpu.lock cargo test --locked --release -p bare-cuda --test kbench \
    qwen35_delta_tail_matches_decode -- --ignored --exact
```

### 2K prose on GB10

Branching lookup raised median greedy decode from **17.26 to 20.72 tokens/s**
on a 2,048-token passage of *Pride and Prejudice*. All three runs exceeded
20 tokens/s (20.71–20.73, versus 17.26–17.27 at `3c74bcd`). The two
held-out passages together improved from 15.96 to 19.35 tokens/s (+21.2%),
pooling by total decode time within each pair.

| Prompt | `3c74bcd` (tokens/s) | Branching lookup (tokens/s) | Change | Trees | Adapter calls |
|---|---:|---:|---:|---:|---:|
| 2K prose, ending at token 32,773 | 17.26 | 20.72 | +20.1% | 76 → 127 | 76 → 1 |
| 2K held out, ending at 65,536 | 15.72 | 18.81 | +19.6% | 84 → 139 | 84 → 2 |
| 2K held out, ending at 98,304 | 16.21 | 19.93 | +23.0% | 81 → 131 | 81 → 1 |
| 16K prose, ending at 32,773 | 15.52 | 18.02 | +16.1% | 81 → 138 | 81 → 2 |
| 16K coding, new implementation | 46.85 | 46.80 | −0.1% | 27 → 27 | 27 → 27 |

On the first passage the target accepted fewer proposed nodes (178 → 128).
Timed tokens per tree fell from 3.36 to 2.01, but skipping 75 adapter calls
cut average time per tree from 194.40 to 96.89 ms. The coding turn kept
its longer adapter paths.

These are medians from three alternating pairs of release builds (AB/BA/AB).
Each build warmed up on each prompt, then restored the prompt checkpoint
and generated 256 tokens. Timing covers the 255 tokens after the first
prediction. All 30 warmups and 30 timed generations matched the greedy
target's token IDs and stop reasons.

### 16K coding turns on GB10

Greedy SoloSpec decode improved from **61.02 to 68.43 tokens/s** across
the four coding turns. The three paired runs ranged from 61.00–61.03
before and 68.40–68.48 after. Every warmup and replay matched the
target-only prompt hashes, output IDs and stop reasons.

| Turn | `3fd342e` | Staged KV + draft hints | Change | Trees per run | Adapter calls per run |
|---|---:|---:|---:|---:|---:|
| New implementation | 38.98 | 46.12 | +18.3% | 30 → 27 | 30 → 27 |
| Function edit | 232.78 | 248.07 | +6.6% | 9 → 9 | 1 → 1 |
| Compiler diagnosis and tool call | 39.28 | 41.77 | +6.3% | 18 → 18 | 18 → 18 |
| Held-out documentation edit | 72.85 | 80.08 | +9.9% | 16 → 16 | 16 → 15 |
| **Pooled** | **61.02** | **68.43** | **+12.2%** | **73 → 70** | **65 → 61** |

Rates are medians in tokens/s; changes compare unrounded medians.
The function edit copies enough text to skip eight adapter calls. Without
that turn, pooled throughput rose from 47.55 to 53.53 tokens/s (+12.6%).
The new implementation and compiler turns alone went from 39.09 to 44.36
tokens/s (+13.5%). These are decode timings for these prompts, excluding
prefill, cache restore and tool execution.

For the 16,384-token comparison, use the [alternating-pair commands below](#long-coding-turns-on-gb10)
with `BASE` built at `3fd342e`, `n=16384` and the current release example
as `TRIAL`. Run on an idle GB10: CPU jobs share memory bandwidth with the
GPU. Each process warms up on each prompt, then decodes once from its
checkpoint. The tool turn ends at EOS after 155 IDs; the other three hit
the 256-ID limit. Excluding the first prediction leaves 919 timed tokens
per four-turn run.

On the baseline, Nsight Systems with CUDA graph node tracing showed about
109 ms for a draft and 106 ms for verification. FP8 and NVFP4 projections
accounted for about 84 ms **per pass**. Staging KV reduced an isolated
`solo_prefix` launch at 16K from 761 to 340 µs. The other gain comes from
reusing draft predictions to reduce the number of passes. Skipping draft
layers and shortening the draft window did not give consistent wins.

In the separate `controls` run (one warmup and three replays per build),
short Rust went from 44.88 to 52.40 tokens/s with seven trees reduced to
six. The 32K repeated prompt went from 266.03 to 297.24 tokens/s with
eight lookup trees in both builds. That case bypasses the adapter entirely.

### Long coding turns on GB10

The `qwen35_agentic` example generates fixed tool conversations from Rust
sources at `d02e2d3` (the Git object must be available locally). Each ends
with a new implementation, a function edit, a compiler diagnosis and shell
call, or a held-out documentation edit in a different file. The shell
calls are text only. The benchmark measures generation, not whether the
generated code compiles. In particular, a 256-token reply can stop partway
through copying the function, before reaching the requested change.

Use the checkpoint exports above. Save the example binary from `064cd9d`
(the `d02e2d3` engine with the benchmark and counters) as `$BASE` and
build the candidate in the current checkout. For a quick comparison use
three checkpoint replays per build:

```bash
set -eo pipefail
cargo build --locked --release -p bare-model --example qwen35_agentic
TRIAL="${CARGO_TARGET_DIR:-target}/release/examples/qwen35_agentic"
for n in controls 32768 65536 131072 196608 261856; do
    flock /tmp/bare-gpu.lock "$BASE" target "$n" 0 > "target-$n.jsonl"
    flock /tmp/bare-gpu.lock "$BASE" solospec "$n" 3 > "base-$n.jsonl"
    flock /tmp/bare-gpu.lock "$TRIAL" solospec "$n" 3 > "trial-$n.jsonl"
    python3 scripts/compare_qwen35_agentic.py \
        "target-$n.jsonl" "base-$n.jsonl" "trial-$n.jsonl"
done
```

For alternating pairs with separate binaries, replace the two `solospec`
commands inside the loop with the following. This repeats the long prefill
for each process. Keep the first warmup and number the measured rows by pair.

```bash
pair_member() {
    flock /tmp/bare-gpu.lock "$1" solospec "$n" 1 |
        python3 -c '
import json, sys
pair = int(sys.argv[1])
for row in map(json.loads, sys.stdin):
    if not row["warmup"]:
        row["run"] = pair
    elif pair != 1:
        continue
    print(json.dumps(row))' "$3" >> "$2-$n.jsonl"
}
: > "base-$n.jsonl"
: > "trial-$n.jsonl"
pair_member "$BASE" base 1
pair_member "$TRIAL" trial 1
pair_member "$TRIAL" trial 2
pair_member "$BASE" base 2
pair_member "$BASE" base 3
pair_member "$TRIAL" trial 3
```

Each row contains SHA-256 of little-endian prompt IDs, output IDs, stop
reason, timings and proposal counts. The comparator requires all four turns
at each coding length and both controls when comparing controls. It checks
every output against the target, excludes run zero, and pools timed tokens (all but the
first of each turn) over summed decode seconds before taking the median.
Controls are the short Rust prompt (64-token budget) and the old synthetic
32K repeat. All other budgets are 256, including EOS. At 261,856 prompt
tokens this leaves 32 spare rows within 262,144. The example uses a 64 GiB
guard and two checkpoints: one for a shared 2,048-aligned history and one
for the exact prompt. Loading, prefill and checkpoint restore are untimed.

The fixture test pins the full prompt manifest. SHA-256 of the concatenated
lowercase hashes in table order, without separators, is
`2b7d56ef9c0e5ef9d194f3e06f328b7dea38488da6f17e2125624aec6a3f0fc8`.
Prompt SHA-256 prefixes:

| Input IDs | New | Edit | Tool | Held-out |
|---:|---|---|---|---|
| 32,768 | `b3b6e2f0257e` | `a34881b1483a` | `14437309f9c2` | `fb5f293bb1e9` |
| 65,536 | `a88c25fd3806` | `01f8a51a8819` | `defa239a5af5` | `4c55b54576a2` |
| 131,072 | `a07794dbdb49` | `a091ebd768f5` | `7f8130ac5671` | `2ce8f8e1e3e9` |
| 196,608 | `71885f6dff0e` | `4bec37aae1d1` | `abadabc33a14` | `dd4dd19dfa16` |
| 261,856 | `379f7c22b105` | `31a293835fd7` | `6af41e17d892` | `94262e9be5ee` |

The Rust and repeat controls start with `2b4899915851` and `f9b4add45b4a`.

#### Measurement protocol

GB10, driver 580.178.04, CUDA 13.0.88, Rust 1.100.1, release builds.
To amortize prefill, the measurements used a single experimental executable
with selectable variants. For each prompt it ran greedy target decoding
with speculation disabled, warmed each variant, then alternated forward,
reverse and forward order over the same prompt checkpoint. Each restore
checked prefix length, logits and cleared counters. The kernel machine code
(`.text` sections in `qwen35.cubin`) matched the separate baseline build
for all 67 kernels and the optimized build for all 68. The variant switches
were only used for measurement. The separate-binary commands above let you
compare the same paths without the experimental harness.

Across the 22 prompts, target-only greedy decoding emitted 4,746 IDs.
Every measured variant matched the target IDs and stop reasons on every
replay, including warmups. The 32K coding turns cross the sparse threshold
during generation. The repeat control uses only lookup trees and the Rust
control stays below the threshold, so both reuse the grouped measurements.
The tool replies stopped on EOS after 62, 159, 202, 62 and 102 tokens in
order of increasing context. The short Rust control stopped on EOS at 63.
All other replies reached 256 tokens. The prompts are length-matched, but
the replies differ across lengths: for example, the longest two tool
replies by context size went straight to the shell call. Compare builds
at the same length rather than interpreting the table as a scaling law.

#### Paired results

Above 32K, pooling all 16 coding turns (3,581 timed tokens per run)
gave **25.07 → 34.01 tokens/s (+35.7%)**. Grouping alone reached 28.37
(+13.2%); limiting the adapter's reads added 19.9% relative to grouping.
The three runs ranged from 25.067–25.088, 28.362–28.387 and 34.009–34.018
tokens/s respectively. These are decode rates, excluding prefill.

Each row pools the four coding turns at one length. Values are median
tokens/s (min–max), and the change compares the optimized and baseline
medians. The grouped column retains full-history drafting.

| Input IDs | Baseline | Grouped | Grouped + sparse draft | Change |
|---:|---:|---:|---:|---:|
| 32,768 | 47.29 (47.19–47.48) | 48.69 (48.68–48.75) | 51.48 (51.39–51.51) | +8.8% |
| 65,536 | 40.59 (40.57–40.68) | 42.81 (42.74–42.85) | 48.65 (48.62–48.68) | +19.9% |
| 131,072 | 29.25 (29.24–29.26) | 31.01 (31.01–31.08) | 36.29 (36.28–36.33) | +24.1% |
| 196,608 | 23.04 (23.03–23.04) | 25.38 (25.38–25.39) | 31.94 (31.92–31.95) | +38.7% |
| 261,856 | 16.91 (16.91–16.92) | 21.13 (21.12–21.15) | 25.59 (25.59–25.60) | +51.3% |

The 16K window beat the 32K window on the full four-turn mix at 65,536
(48.65 vs 46.18 tokens/s) and 131,072 (36.29 vs 35.09). Shortening the
window can still cost more in missed proposals than it saves in attention.
On the 131,072-token held-out edit, grouping alone gave 31.50 tokens/s.
With a 16K window, accepted nodes/tree fell from 11.14 to 8.11 and
throughput to 29.72 tokens/s, still above the original 28.72. Even the
32K window reached only 29.77. On the compiler turn at the same length,
the 16K window saved two adapter passes and reached 31.79 tokens/s.

At 196,608 and 261,856 the **development** turns favored the 32K window
(37.30 vs 36.80 and 32.54 vs 31.34 tokens/s). At 196,608 the compiler
turn took four adapter calls instead of six. At 261,856 the held-out edit
favored 16K, making the four-turn totals close (25.59 with 32K vs 25.66
with 16K). The cutoff follows the development turns. These are measurements
of one set of repository histories, not a universal optimum.

<details>
<summary>Per-turn medians and ranges, acceptance and lookup counts</summary>

Rates are tokens/s over three warmed runs, with min–max in parentheses.
Counts are per run, baseline → optimized. Hits bypass the adapter; hits
plus adapter calls give the number of verified trees.

| Input IDs | Turn | Baseline | Optimized | Change in median | Accepted/tree | Hits/calls |
|---:|---|---:|---:|---:|---:|---:|
| 21 | rust | 44.94 (44.92–44.96) | 44.94 (44.94–44.95) | 0.0% | 7.86 → 7.86 | 0/7 → 0/7 |
| 32768 | repeat | 266.36 (265.94–266.46) | 266.12 (265.99–266.21) | −0.1% | 30.88 → 30.88 | 8/0 → 8/0 |
| 32768 | edit | 194.54 (194.08–194.80) | 208.54 (208.49–208.80) | +7.2% | 27.33 → 27.33 | 8/1 → 8/1 |
| 32768 | heldout | 39.44 (39.39–39.46) | 42.40 (42.34–42.47) | +7.5% | 8.81 → 8.81 | 0/26 → 0/26 |
| 32768 | new | 29.21 (29.13–29.45) | 32.33 (32.30–32.41) | +10.7% | 6.29 → 6.50 | 0/35 → 0/34 |
| 32768 | tool | 63.27 (63.27–63.41) | 65.50 (65.33–65.63) | +3.5% | 14.25 → 14.25 | 0/4 → 0/4 |
| 65536 | edit | 154.39 (154.35–154.48) | 175.49 (175.30–175.60) | +13.7% | 27.33 → 27.33 | 8/1 → 8/1 |
| 65536 | heldout | 38.58 (38.45–38.65) | 48.34 (48.28–48.39) | +25.3% | 10.59 → 11.14 | 1/21 → 1/20 |
| 65536 | new | 27.49 (27.49–27.54) | 34.44 (34.34–34.46) | +25.3% | 7.50 → 7.79 | 0/30 → 0/29 |
| 65536 | tool | 30.42 (30.37–30.49) | 32.68 (32.62–32.78) | +7.4% | 7.78 → 7.32 | 0/18 → 0/19 |
| 131072 | edit | 109.13 (109.04–109.36) | 133.97 (133.57–134.31) | +22.8% | 27.33 → 27.33 | 8/1 → 8/1 |
| 131072 | heldout | 28.72 (28.71–28.74) | 29.72 (29.71–29.72) | +3.5% | 11.14 → 8.11 | 0/21 → 1/27 |
| 131072 | new | 19.52 (19.51–19.52) | 26.00 (25.99–26.04) | +33.2% | 6.97 → 6.97 | 0/32 → 0/32 |
| 131072 | tool | 22.97 (22.95–23.00) | 31.79 (31.76–31.83) | +38.4% | 7.74 → 8.57 | 0/23 → 0/21 |
| 196608 | edit | 120.32 (119.30–120.44) | 126.60 (126.59–126.72) | +5.2% | 30.88 → 30.88 | 7/1 → 7/1 |
| 196608 | heldout | 17.51 (17.50–17.51) | 24.17 (24.16–24.18) | +38.1% | 8.11 → 7.79 | 0/28 → 0/29 |
| 196608 | new | 15.18 (15.18–15.19) | 21.93 (21.90–21.96) | +44.5% | 7.23 → 6.97 | 2/29 → 2/30 |
| 196608 | tool | 25.75 (25.68–25.75) | 36.48 (36.46–36.59) | +41.6% | 11.20 → 11.20 | 0/5 → 1/4 |
| 261856 | edit | 75.57 (75.29–75.66) | 100.39 (100.06–100.52) | +32.8% | 30.88 → 30.88 | 7/1 → 7/1 |
| 261856 | heldout | 11.19 (11.19–11.20) | 16.92 (16.92–16.93) | +51.2% | 6.73 → 5.89 | 0/33 → 0/37 |
| 261856 | new | 15.93 (15.91–15.93) | 23.09 (23.06–23.09) | +45.0% | 9.62 → 8.44 | 0/24 → 0/27 |
| 261856 | tool | 11.18 (11.18–11.20) | 19.49 (19.48–19.50) | +74.4% | 9.10 → 7.42 | 0/10 → 0/12 |

</details>

#### Profiling and rejected variants

Separate profiling on an early 65,536-token fixture (before putting the
source directly in the edit requests) showed **16.05 ms** per `solo_long`
attention launch at split crossings, versus **2.88 ms** for `solo_prefix`
and **0.021 ms** for `solo_tail` (Nsight Systems, CUDA graph node tracing).
Host probes on 51 adapter trees averaged 0.085 ms for history lookup,
148.7 ms for drafting and 155.1 ms for verification including synchronization.

The 64-query tile trial used 255 registers and 24 stack bytes per thread
versus 255 and zero for the original 32-query kernel. Compared with grouping
only the split crossings, wider tiles cut pooled throughput from 42.79 to
41.94 tokens/s at 65,536 and from 31.08 to 30.34 at 131,072. The same
trees were accepted in all three dense variants.

Ranking up to 16 suffix matches by up to 64 IDs
of preceding context gave the same proposals as the most recent 16-ID
match at every output position at 64K and 128K. Allowing 12-ID matches
with two independent eight-ID continuations in agreement changed no
development turn's tree or adapter counts. It saved one adapter call on
the 64K held-out turn only. Neither policy demonstrated a consistent win.

For the adapter, the three development tasks gave these **single screening
runs** in pooled tokens/s. The window counts recent keys in addition to
the initial 1,024 and a partial stripe. At 65,536 tokens the 65,536-key
window just uses dense attention. The 16,384-key window was fastest on both
development sets and went forward for paired and held-out comparisons.

| Prompt | Dense grouped | 65,536 recent | 32,768 recent | 16,384 recent |
|---:|---:|---:|---:|---:|
| 65,536 | 43.60 | 43.52 | 46.14 | 48.77 |
| 131,072 | 30.90 | 33.13 | 37.52 | 39.49 |

For kernel and consumed-path parity tests, including the last 31 available
KV rows, run:

```bash
flock /tmp/bare-gpu.lock cargo test --locked --release -p bare-cuda --lib \
    qwen35_kernels::solo:: -- --include-ignored --test-threads=1
flock /tmp/bare-gpu.lock cargo test --locked --release -p bare-model --lib \
    qwen35::engine::solo:: -- --include-ignored --test-threads=1
flock /tmp/bare-gpu.lock cargo test --locked --release -p bare-model \
    --example qwen35_agentic -- --include-ignored --test-threads=1
```

### SoloSpec kernel tuning on GB10

The verifier now visits smaller subtrees first, keeping at most five live
recurrent states per value row in registers. The draft spreads the rank-128
LoRA down projection across 32 warps. Large FP8 projections reuse weights
across both 16-row tiles of the 31- or 32-row batch.

Median greedy decode (tokens/s), excluding load and prefill:

| Prompt | `7f1222a` | `66efb3f` | Gain | Accepted / trees per run |
|---|---:|---:|---:|---:|
| Rust | 40.31 | 44.70 | 10.9% | 55 / 7 |
| Python | 41.05 | 45.48 | 10.8% | 113 / 14 |
| Prose | 19.17 | 21.26 | 10.9% | 48 / 15 |

Every measured run matched the target-only token hash. Accepted token and
tree counts were identical across builds.

On the Rust prompt, Nsight Systems measured **221 → 199 ms per tree**
averaged over the six rounds after the first. The verifier's recurrent update
fell from 19.7 to 4.7 ms and the LoRA down projection from 8.7 to 3.5 ms.
FP8 and NVFP4 projections still took about 170 ms combined.

To reproduce, build the release CLI at `7f1222a` and `66efb3f`.
Run each build separately on an idle GPU. Compare the median `decode_tok_s`
in `samples` from `BARE_BENCH_JSON`; omit `--drafter solospec` to check the
target-only token hash.

```bash
solo_bench() {
    flock /tmp/bare-gpu.lock "$B" bench "$M" --drafter solospec --prompt "$1" \
        --tokens "$2" --max-seq-len 384 --warmup 1 --iters "$3" --json
}
solo_bench $'fn sum_squares(xs: &[i32]) -> i32 {\n    xs.iter()' 64 5
solo_bench $'def merge_sorted(a: list[int], b: list[int]) -> list[int]:\n    """Merge two sorted lists in linear time."""\n    ' 128 3
solo_bench 'After the rain, the little garden behind the library' 64 5
```

### Repeated code and tight contexts

The second pass adds suffix lookup, reserves temporary verification rows
and reuses gate weights across pairs of rows in 32-row batches. For the
repeated prompts, the target can verify a whole continuation without
running the adapter. If the continuation changes, the first disagreement
ends that path. Repeated inputs are a favorable case for lookup.

Median greedy decode on GB10 (tokens/s, one warmup, excluding prefill):

| Prompt | Context limit | Runs | `66efb3f` | Second pass | Gain |
|---|---:|---:|---:|---:|---:|
| Rust, tight context | 85 | 3 | 27.08 | 45.01 | 66.2% |
| Repeated Rust helper | 384 | 5 | 96.42 | 133.67 | 38.6% |
| Repeated prose and Rust (16,895 IDs) | 18,432 | 3 | 133.93 | 257.76 | 92.5% |
| Rust | 384 | 5 | 44.70 | 44.92 | 0.5% |
| Python | 384 | 3 | 45.48 | 45.34 | −0.3% |
| Prose | 384 | 5 | 21.26 | 21.36 | 0.4% |

The first three rows use the rerun after preallocating lookup history.
All 24 measured runs matched the target-only output hashes. With an 85-token
context, Rust now uses the same seven trees as with 384 tokens. The longer
repeated input still accepted 123 tokens in four trees. On the three short
prompts with room to spare, the differences were below 1%.

In a separate [warmed sweep](#warmed-decode-including-long-contexts), the
second pass matched all 895 target-only token IDs across five prompts.
The synthetic 16K, 32K and 128K repeats reached 291.27, 264.78 and 167.13
tokens/s respectively (one run each, 247 accepted tokens in eight trees).
At 128K, prefill took 79.43 seconds and decode took 1.53 seconds.

Use the three short prompts above and these additional cases with `66efb3f`
and the current build. Bash command substitution strips trailing newlines;
the helper below adds the final newline explicitly.

````bash
rust=$'fn sum_squares(xs: &[i32]) -> i32 {\n    xs.iter()'
flock /tmp/bare-gpu.lock "$B" bench "$M" --drafter solospec --prompt "$rust" \
    --tokens 64 --max-seq-len 85 --warmup 1 --iters 3 --json
helper=$(cat <<'RUST'
// Reproduce this Rust helper exactly, including its body.
```rust
pub fn split_at_first<T: PartialEq>(xs: &[T], needle: &T) -> Option<(&[T], &[T])> {
    let i = xs.iter().position(|x| x == needle)?;
    Some((&xs[..i], &xs[i + 1..]))
}
```
// Here is the same helper again:
```rust
pub fn split_at_first<T: PartialEq>(xs: &[T], needle: &T) -> Option<(&[T], &[T])> {
RUST
)
solo_bench "$helper"$'\n' 40 5
long=$(for i in {1..512}; do
    printf 'After the rain, the little garden behind the library\n%s\n' "$rust"
done)
flock /tmp/bare-gpu.lock "$B" bench "$M" --drafter solospec --prompt "$long" \
    --tokens 128 --max-seq-len 18432 --warmup 1 --iters 3 --json
````

## DFlash2 vs SoloSpec on DGX Spark

### Warmed decode, including long contexts

**DFlash2 led on Rust. SoloSpec led on prose and all three repeated inputs.**
At 128K, sharing the cached prefix across tree queries helped bring SoloSpec
from 16.37 to 47.88 tok/s. That cut decode from 15.57 to 5.33 seconds for
256 outputs; prefill still took about 119 seconds.

![Warmed GB10 decode throughput before and after SoloSpec tuning](../assets/qwen3.8-drafters-warm.svg)

| Input | Target only | DFlash2 | SoloSpec before | SoloSpec after | After / before |
|---|---:|---:|---:|---:|---:|
| Rust | 11.61 | **49.58** | 38.28 | 40.20 | 1.05× |
| Prose | 11.61 | 12.26 | 18.36 | **19.19** | 1.05× |
| 16K repeated | 10.31 | 65.62 | 79.05 | **113.77** | 1.44× |
| 32K repeated | 9.83 | 63.41 | 57.35 | **102.09** | 1.78× |
| 128K repeated | 7.31 | 38.78 | 16.37 | **47.88** | 2.92× |

These are decode tokens/s from **one warmed run per cell**. Target, DFlash2
and SoloSpec before tuning used `cbdee10`; SoloSpec after tuning used
`2690ad4`. Every emitted ID matched target-only. SoloSpec accepted the same
number of tokens in the same number of trees before and after tuning.
See the [20 measurements, counters and output hashes](qwen3.8-drafters-warm.csv).

The short inputs are the raw Rust and prose prompts below. For 16K, 32K and
128K, the benchmark cycles the 10 prose IDs followed by the 21 Rust IDs,
truncating at the requested length. These synthetic prompts produce highly
predictable continuations. They measure the cost of reading a long KV cache
and are a poor predictor of acceptance on new code or documents.

Each mode loads once, warms up with a 40-token Rust request and resets the
cache before each measured request. Capacity is 131,360 in every mode so even
at 128K there is room for 256 outputs and a full 32-node tree. Decode rate is
the number of emitted tokens after the first divided by decode time. It
excludes loading and prefill.

On Rust, SoloSpec needed seven trees for 62 timed tokens both before and
after tuning. Keeping the draft's recurrent state in registers reduced
average time per tree from 231 to 220 ms. Reaching 50 tok/s with the same
acceptance would require **177 ms per tree**. In the original Nsight Systems
trace, the six rounds after the first spent 98 ms per round on FP8 projections
and 74 ms on NVFP4 MLP projections. The gap between scoring and verification
averaged 0.14 ms.

For comparison, [NVIDIA's Table 6](https://nvlabs.github.io/SoloSpec/downloads/SoloSpec.pdf#page=22)
reports coding speedups of 4.83× for DFlash2, 4.49× for two-pass SoloSpec
and 5.51× for an earlier one-pass checkpoint on GB10. Those results cover
71 prompts at temperature 1. This sweep uses greedy decoding and the released
two-pass adapter, so the single Rust result cannot reproduce that average.
This earlier sweep started each adapter draft with fresh masks. The paper
describes carrying forward a weighted mix of the previous verifier's top
predictions, which increased accepted length by 2–4% in their experiments.
The current implementation uses single-token predictions from the draft.

To run the [sweep](../crates/bare-model/examples/qwen35_drafter_sweep.rs),
set the target and SoloSpec variables above, then run the commands below.
For the before-tuning comparison, copy the example to the same path in a
checkout of `cbdee10` and run it there as well.

```bash
export BARE_QWEN35_DFLASH2="$(hf download z-lab/Qwen3.8-27B-DFlash2 config.json model.safetensors \
    --revision 50307d4c4cde6860d4eee73e2547cd786fe8e8a4 --quiet)"
cargo build --locked --release -p bare-model --example qwen35_drafter_sweep
for mode in target dflash2 solospec; do
    flock /tmp/bare-gpu.lock "${CARGO_TARGET_DIR:-target}/release/examples/qwen35_drafter_sweep" \
        "$mode" > "$mode.jsonl"
done
python3 - <<'PY'
import json
reference = {}
for mode in ("target", "dflash2", "solospec"):
    rows = [json.loads(line) for line in open(mode + ".jsonl")]
    assert [r["prompt"] for r in rows] == [21, 10, 16384, 32768, 131072]
    for r in rows:
        n, ids = r["prompt"], r["output_ids"]
        assert r["mode"] == mode and len(ids) == {21: 63, 10: 64}.get(n, 256)
        assert reference.setdefault(n, ids) == ids, (mode, n)
        print(mode, n, round(r["decode_tok_s"], 2), "tok/s")
PY
```

### Original short-prompt comparison before tuning

On the initial implementation, DFlash2 was 31.5% faster than SoloSpec on
Rust and SoloSpec was 47.6% faster than DFlash2 on prose. The winner was
the same in all three trials for each prompt.

![Median greedy decode speed by prompt and drafter, in tokens per second](../assets/qwen3.8-drafters.svg)

| Raw prompt | Target only | DFlash2 | SoloSpec | Output hash |
|---|---:|---:|---:|---|
| Rust (21 input, 63 emitted including EOS) | 11.64 | **49.69** | 37.80 | `5ad927f6d758b503` |
| Prose (10 input, 64 emitted) | 11.65 | 12.31 | **18.17** | `67e5f6ef6b883167` |

These are median decode tokens/s on GB10, release build `5e93498`, with
three fresh processes per mode and prompt. All [18 trials](qwen3.8-drafters.csv)
matched their prompt's target-only hash. Timing excludes loading, prefill
and the first token, and includes decode graph capture.

DFlash2 accepted 53 of 62 proposals on Rust but only 36 of 178 on prose.
SoloSpec accepted 55 tokens across 7 trees on Rust and 48 across 15 trees
on prose. SoloSpec counts sibling alternatives as proposals, so comparing
acceptance percentages directly would penalize the tree.

To reproduce the original timings, build `5e93498` and download both pinned drafters.
Rotate the order so each mode runs first, second and third once per prompt:

```bash
modes=(target dflash2 solospec)
for trial in 0 1 2; do
    for text in $'fn sum_squares(xs: &[i32]) -> i32 {\n    xs.iter()' \
                'After the rain, the little garden behind the library'; do
        for offset in 0 1 2; do
            mode=${modes[(trial + offset) % 3]}
            flags=()
            if [[ $mode != target ]]; then flags=(--drafter "$mode"); fi
            flock /tmp/bare-gpu.lock "$B" bench "$M" --prompt "$text" \
                --tokens 64 --max-seq-len 384 "${flags[@]}"
        done
    done
done
```

## DFlash2 greedy decode

Download the native BF16 drafter once. `--drafter dflash2` resolves the pinned
snapshot in the Hugging Face cache; `--drafter /path/to/checkpoint` selects a
local directory containing `config.json` and `model.safetensors`.

```bash
hf download z-lab/Qwen3.8-27B-DFlash2 config.json model.safetensors \
    --revision 50307d4c4cde6860d4eee73e2547cd786fe8e8a4
flock /tmp/bare-gpu.lock "$B" run "$M" --drafter dflash2 --raw --prompt 'The capital of France is'
flock /tmp/bare-gpu.lock "$B" bench "$M" --drafter dflash2 --prompt 'The capital of France is' --tokens 128
flock /tmp/bare-gpu.lock "$B" serve "$M" --drafter dflash2 --max-seq-len 4352 --port 8080
```

The drafter consumes five target hidden layers and proposes seven continuation
IDs per block. The target verifies a bounded prefix. `bench` reports accepted
and proposed tokens; proposals beyond the remaining token budget are excluded.
Use `temperature: 0` for greedy HTTP requests. Sampled requests use ordinary
target sampling. Without a drafter or MTP, the engine allocates no speculative
weights or rollback buffers.

On GB10, the integrated CLI comparison after the sliding-window correction matched `d0daada`'s entire
greedy output in all 21 trials. The table gives median decode tokens/s from
three fresh runs per mode, alternating execution order, with identical prompt
IDs, a 256-token budget and MTP off. Loading, prefill and the first prediction
are excluded. The two-prediction warmup does not capture the DFlash2 graph;
its first capture is included in decode time. Counts are per trial.

| Prompt | Target only | DFlash2 | Speed ratio | Accepted / proposed |
|---|---:|---:|---:|---:|
| Rust (21 IDs) | 11.32 | 38.92 | 3.44× | 53 / 63 |
| Prose (10 IDs) | 11.25 | 10.15 | 0.90× | 103 / 497 |
| 128 IDs | 11.25 | 50.09 | 4.45× | 223 / 223 |
| 512 IDs | 11.29 | 50.04 | 4.43× | 223 / 223 |
| 1,024 IDs | 11.28 | 49.77 | 4.41× | 223 / 223 |
| 2,048 IDs | 11.22 | 49.29 | 4.39× | 223 / 223 |
| 4,096 IDs | 11.14 | 48.73 | 4.38× | 223 / 223 |

The five length-scaling prompts generate repetitive continuations: all 223
proposals were accepted for each. The prose prompt illustrates the cost of
rejections: only 20.7% were accepted, and decode was 9.7% slower.

### Compiled vLLM comparison at 8k and 16k

On GB10, BARE `49942e0` beat compiled vLLM 0.34.0 in both prefill and
decode on the 8k and 16k repeated prompts. Each BARE result is the median
(range) of three runs alternated with the previous build (`96d7d15`). The
vLLM reference is one matched timed request per length with compilation and
graphs enabled. Every candidate run cleared both thresholds for its length.

| Prompt IDs | BARE prefill | vLLM prefill | BARE decode, tok/s (range) | vLLM decode, tok/s |
|---:|---:|---:|---:|---:|
| 8,192 | 2.864 s (2.858–2.869) | 2.954 s | 67.94 (67.94–67.97) | 65.49 |
| 16,384 | 6.168 s (6.167–6.171) | 6.425 s | 65.13 (65.12–65.14) | 64.75 |

Both engines used the same target, BF16 drafter, seven draft candidates,
FP8 target KV, and no reusable prefix. All 256 emitted IDs matched at each
length. BARE reported 223/223 accepted/proposed; vLLM reported 224/224.
The benchmark times 255 tokens after the first. To reproduce the BARE side,
include `8192` and `16384` in the exact-ID generator under **Reproduce the
speed runs**, then use the pinned local drafter directory in `DFLASH`:

```bash
for n in 8192 16384; do
    flock /tmp/bare-gpu.lock "$BENCH" "$M" "$D/$n.json" "$n" \
        --max-mem-gb 64 --drafter "$DFLASH"
done
```

The final change uses tensor-map loads in the native NVFP4 gate/up and
down projections. It reduced median prefill from 3.229 to 2.864 s at 8k
and from 6.914 to 6.168 s at 16k relative to the sliding-window baseline.

### Fully warmed 32k comparison

On GB10, with the same batch-one DFlash2 setup, `8baf9df` reduced median
time to first token (TTFT) by 2.132 s and increased decode by 2.84 tok/s
against the preceding Bare runtime. Each engine first ran a complete,
untimed generation at 32,768 prompt IDs. Bare reset its caches; vLLM 0.34.0
had prefix caching disabled. No timed vLLM run logged a JIT build.

| 32,768 prompt IDs | TTFT, s (median and range) | Effective prefill, tok/s | Decode, tok/s (median and range) |
|---|---:|---:|---:|
| Bare before | 16.704 (16.623–16.719) | 1,962 | 59.79 (59.75–59.80) |
| Bare `8baf9df` | 14.572 (14.565–14.598) | 2,249 | 62.63 (62.60–62.64) |
| vLLM 0.34.0 | 14.964 (14.943–14.970) | 2,190 | 61.52 (61.50–61.54) |

TTFT starts at in-process submission of the pre-tokenized prompt and ends at
the first returned token. Effective prefill is prompt IDs divided by TTFT;
decode times the next 255 tokens. All runs reproduced the same 256 IDs;
accepted/proposed counts were 223/223 for Bare and 222/223 for vLLM.
At 16k, Bare-before → Bare-after medians were 6.201 → 6.278 s TTFT and
64.75 → 64.75 decode tok/s. Results are specific to this repeated prompt.

To reproduce the Bare run, use the command above with `n=32768` and add
`--full-warmup`. Use the same full-length warmup and three timed requests
on the vLLM side.

## Uncached prefill vs SGLang on GB10

Both engines ran **`unsloth/Qwen3.8-27B-NVFP4`** on the same DGX Spark.
At 128K, BARE `36325aa` returned the first token in **79.91 s**
versus **172.16 s** for SGLang `0.5.24.dev1+gcd1dc28`, a difference of
**92.25 s**. Times are medians with ranges at 16K and 32K; **128K is one
run per engine in this table**. The last column compares effective
prefill throughput.

| Prompt tokens | BARE TTFT, s | SGLang TTFT, s | BARE tok/s | SGLang tok/s | BARE / SGLang |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 5.881 (5.870–5.895) | 13.276 (13.243–13.311) | 2,786 | 1,234 | 2.26× |
| 32,768 | 12.896 (12.890–12.906) | 28.814 (28.743–28.945) | 2,541 | 1,137 | 2.23× |
| 131,072 | 79.908 | 172.156 | 1,640 | 761 | 2.15× |

Both used the same weights (revision `f0b7c9e722f5565102fff8481c99e4d86ae099c7`),
FP8 E4M3 KV, a 131,360-token context, batch size one and no drafter. Each
loaded once per sweep and ran alone on the GPU. After an 8,192-token
warmup, each ran three 16K/32K pairs and one 128K request. The prompts
repeat the 31 IDs from the
[drafter sweep](../crates/bare-model/examples/qwen35_drafter_sweep.rs)
(`PROSE` then `RUST`), truncated to length.

BARE used 2,048-token prefill chunks, subdividing full attention into
512-token tiles for the first 16K. SGLang's settings resolved to
8,192-token chunks, FlashInfer for full attention and Triton for linear
attention. SGLang ran with CUDA graphs disabled. These measurements apply
to this configuration and workload.

Time to first token (TTFT) runs from submitting the IDs to receiving one
greedy token. It includes native request handling and first-token selection.
Loading, input construction, tokenization, HTTP and subsequent decode are
excluded. Effective prefill throughput is prompt tokens divided by TTFT.
BARE reset its caches and checked for zero prefix reuse. SGLang reported
zero cached tokens and no retractions. The first token matched in all seven
pairs: `43112` at 16K and `279` at 32K and 128K. This checks only the first
prediction. See the [individual measurements](qwen3.8-prefill-sglang.csv).

### Sharing packed K/V across warps

We repeated the original BARE `66c1646` workload with staged attention,
using the same SGLang measurements for comparison. In the
[raw CSV](qwen3.8-prefill-sglang.csv), `BARE` is the original baseline and
`BARE-staged` is `252cabd`. At 128K the kernel change
saved **38.35 s** relative to the BARE baseline.

| Prompt tokens | Baseline TTFT, s | Staged TTFT, s | TTFT reduction | Throughput gain |
|---:|---:|---:|---:|---:|
| 16,384 | 6.162 | 5.906 | 4.2% | 1.04× |
| 32,768 | 14.489 | 12.975 | 10.5% | 1.12× |
| 131,072 | 119.511 | 81.163 | 32.1% | 1.47× |

**Where the baseline spent time.** A separate Nsight Systems trace of the 128K
request after the same 8K warmup took 119.47 s. Of 119.31 s of CUDA kernel
time, `qwen35_flash_packed_long` alone took **76.06 s (63.8%)**.
KV packing took 1.76 s and merging partials
took 1.03 s. The packed attention kernels took 0.97 s for the first 16K
tokens and 18.70 s for the last 16K. All other kernels combined took 5.14 s
and 5.48 s respectively. For the first 16K, FP8 projections and the
NVFP4 gate/up and down projections together accounted for 59% of kernel time.

At `252cabd`, each block copied a 32-token stripe into shared memory
once. Four warps each computed 16 queries, overlapping the value copy
with attention scores and the next key copy with softmax and value
accumulation. This removed duplicate score calculation in the old
long-context kernel.

### Bulk K/V copies for 128 queries

We measured BARE before (`a081b3c`) and after (`36325aa`) this change.
In the first sweep, a CPU build overlapped some of the new binary's
16K/32K requests. We repeated the comparison in reverse order with the
same binaries and no concurrent build. The SGLang comparison above uses
that repeat and the original matched SGLang trials. In the
[CSV](qwen3.8-prefill-sglang.csv), `BARE-a081b3c` and `BARE-stripe`
requests 1–7 are the first sweep and 8–14 are the repeat.

| Prompt tokens | First: before, s | First: after, s | Repeat: before, s | Repeat: after, s | Repeat TTFT change |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 5.881 | 6.056 | 5.905 | 5.881 | -0.40% |
| 32,768 | 12.939 | 13.118 | 12.980 | 12.896 | -0.65% |
| 131,072 | 81.216 | 79.305 | 83.108 | 79.908 | -3.85% |

At 128K, TTFT fell by 1.91 s (2.35%) in the first sweep and 3.20 s
(3.85%) in the repeat. With one 128K trial per build per sweep, the
size of the gain is uncertain. At 16K and 32K the direction changed
between sweeps.

The [packed kernel](../crates/bare-cuda/kernels/qwen35_flash.cuh) at
`36325aa` shares the same stripe across eight warps. One thread issues
alternating 16 KiB key and value copies. Each warp starts computing as
soon as its data arrives. Only the issuing warp waits for all readers
before reusing a buffer. The last block stops at the stripe containing
the last live key. When a tile crosses a stripe boundary, warps with
no visible keys in the last stripe finish synchronization and skip
that value accumulation. This preserves even the sign of underflowed
zeros. The FP8 KV cache, causal mask, four softmax splits and reduction
order stay the same.

We timed the packed kernel alone for one KV head using CUDA events,
alternating the two builds for 17 samples each per position. The sum
of the five medians fell **5.93%**. Each sample averages 30 launches
at the first two positions, three at 24,576 and two at the last two.
The raw FP32 partials matched byte for byte at these positions and on
14 additional edge cases, including unaligned appends and empty splits.
Output guards were intact.

| Prefix tokens | Appended tokens | `a081b3c`, ms | `36325aa`, ms |
|---:|---:|---:|---:|
| 4,096 | 512 | 0.245 | 0.242 |
| 15,360 | 512 | 0.656 | 0.626 |
| 24,576 | 2,048 | 3.996 | 3.864 |
| 65,536 | 2,048 | 9.948 | 9.398 |
| 129,024 | 2,048 | 19.227 | 17.922 |

After timing each 128K request, we continued greedy decoding in BARE to
256 tokens total. All 256 IDs matched the original BARE target-only
drafter sweep (SHA-256 of the little-endian `u32` IDs:
`2b440dc8483ee64bb909abed843f5ea081b15d0f83597d104d30a365727c9f7c`).
To check unaligned appends against unpacked attention and exercise
signed-zero underflow in the raw split output without model weights, run:

```bash
flock /tmp/bare-gpu.lock cargo test --locked -p bare-cuda --test kbench \
  qwen35_packed_attention_matches_unpacked_appends -- --ignored --exact
flock /tmp/bare-gpu.lock cargo test --locked -p bare-cuda --lib \
  packed_attention_preserves_underflow_across_stripe_boundary -- --ignored
```

<details>
<summary>Reproduce the offline timings</summary>

The CSV and tables identify the original measurement builds. To reproduce
the kernel changes on the branch rebased onto upstream `8054215`, use the
corresponding revisions below. The rebased builds include newer upstream
code and were not the binaries used for the recorded timings.

| BARE change | Measured | Rebased |
|---|---|---|
| Original prefill | `66c1646` | `ba5850e` |
| Staged attention | `252cabd` | `4a3a805` |
| Tiled projections | `306041b` | `78494f2` |
| Linear attention tails | `5d49be8` | `32cfb1a` |
| Before bulk copies | `a081b3c` | `e44bacc` |
| After bulk copies | `36325aa` | `1831a4d` |

For the original builds, the pre-rebase history ends at
`03e20017b735610d4fafe839d435639611602c48`. If your clone lacks those
objects, fetch that commit from the measurement fork:

```bash
git fetch https://github.com/InB4DevOps/bare-engine.git 03e20017b735610d4fafe839d435639611602c48
```

Set `BARE_QWEN35_MODEL` as above. Save this as
`crates/bare-model/examples/qwen35_prefill.rs` and run
`flock /tmp/bare-gpu.lock cargo run --locked --release -p bare-model --example qwen35_prefill`.
Both snippets print prompt length, seconds, tokens/s and first token ID.

```rust
use bare_cuda::{CudaContext, CudaDevice};
use bare_model::{generate_stream, qwen35::Qwen35Engine, BareModelEngine, SamplingParams};
use bare_runtime::mem_guard::MemoryGuard;
use sha2::{Digest, Sha256};
use std::{env, path::PathBuf, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = PathBuf::from(env::var("BARE_QWEN35_MODEL")?);
    let ctx = CudaContext::primary(&CudaDevice::get(0)?)?;
    let guard = MemoryGuard::new(Default::default());
    let mut engine = Qwen35Engine::load_with_mtp_depth(&model, ctx, &guard, 131360, 0)?;
    let seq = [
        5836, 279, 10849, 11, 279, 2545, 13159, 4661, 279, 6522, 8556, 2542, 625, 39507, 51532,
        25, 43112, 72, 18, 17, 2387, 1411, 585, 18, 17, 313, 198, 262, 11604, 18879, 363,
    ];
    let greedy = SamplingParams::default();
    for n in [8192, 16384, 32768, 16384, 32768, 16384, 32768, 131072] {
        let ids: Vec<_> = seq.iter().copied().cycle().take(n).collect();
        engine.reset_caches()?;
        assert_eq!(engine.pos(), 0);
        assert_eq!(engine.prefix_reuse_len(&ids), 0);
        let start = Instant::now();
        let out = generate_stream(&mut engine, &ids, 1, &greedy, &mut |_| true)?;
        let seconds = start.elapsed().as_secs_f64();
        assert_eq!(engine.pos(), n);
        assert_eq!(out.token_ids.len(), 1);
        if n != 8192 {
            println!("{n} {seconds} {} {}", n as f64 / seconds, out.token_ids[0]);
        }
        if n == 131072 {
            let mut ids = out.token_ids;
            while ids.len() < 256 {
                ids.push(engine.decode_step(*ids.last().unwrap())?);
            }
            let mut hash = Sha256::new();
            for id in ids {
                hash.update(id.to_le_bytes());
            }
            eprintln!("128K greedy SHA-256: {:x}", hash.finalize());
        }
    }
    Ok(())
}
```

Check the printed SHA-256 against the BARE digest above.

For SGLang `0.5.24.dev1+gcd1dc28` (PyTorch `2.14.1+cu130`), run the following
as a Python file in the ARM64 image
`docker.io/lmsysorg/sglang@sha256:a574b8c4d271459718a64f9dacd5ba373fcd4e75ee99770abeab4203557eccbd`.
Give the container GPU access, 4 GiB shared memory and the same model files
at `/weights` (resolve any symlinks into the Hugging Face cache).

```python
import time
import sglang as sgl

if __name__ == "__main__":
    seq = [5836, 279, 10849, 11, 279, 2545, 13159, 4661, 279, 6522,
           8556, 2542, 625, 39507, 51532, 25, 43112, 72, 18, 17, 2387,
           1411, 585, 18, 17, 313, 198, 262, 11604, 18879, 363]
    engine = sgl.Engine(
        model_path="/weights", language_only=True, skip_tokenizer_init=True,
        context_length=131360, max_total_tokens=139264, max_running_requests=1,
        disable_radix_cache=True, mem_fraction_static=0.65,
        kv_cache_dtype="fp8_e4m3", disable_cuda_graph=True,
    )
    try:
        for n in [8192, 16384, 32768, 16384, 32768, 16384, 32768, 131072]:
            ids = (seq * (n // len(seq) + 1))[:n]
            params = dict(temperature=0, max_new_tokens=1)
            start = time.perf_counter()
            out = engine.generate(input_ids=ids, sampling_params=params)
            seconds = time.perf_counter() - start
            meta = out["meta_info"]
            assert meta["cached_tokens"] == 0 and meta["prompt_tokens"] == n
            assert len(out["output_ids"]) == meta["completion_tokens"] == 1
            if n != 8192:
                print(n, seconds, n / seconds, out["output_ids"][0])
    finally:
        engine.shutdown()
```

</details>

### Prefill with a short final chunk

BARE divides each prompt into chunks of up to 2,048 tokens. In `252cabd`,
only chunks of exactly 512 or 2,048 rows used the tiled TMA projections.
For example, 4,095 tokens meant one fast chunk followed by 2,047 rows on
the slow path. The FP8 and NVFP4 kernels now handle 65–2,048 rows. They
load 128-row tiles using the actual input height, store only live rows
and put quantization scales immediately after the packed values. No
padding tokens enter attention or recurrent state.

The 48 linear-attention layers also used to switch the entire chunk to
slower kernels if its length was uneven. For chunks of at least 64 rows,
BARE now projects gates in groups of 16 rows and updates the recurrent
state in groups of eight. Only the remaining rows use the generic kernels.
The recurrence resumes on the same CUDA stream from the state left by
the last complete group. Calls that need intermediate state snapshots
still run the recurrence unsplit.

We timed the same Qwen3.8 weights and repeated raw IDs as above. The
[33 trials](qwen3.8-prefill-tails.csv) include two controls, 512 and
2,048 tokens, that already used the fast path. We report **median TTFT**
in seconds over three trials. The first SGLang trials at 128 and 257
tokens were slower (0.588 and 0.403 s) and are included. Speedups are
the other engine or revision's median TTFT divided by the new BARE median.

| Tokens | BARE `252cabd` | BARE `5d49be8` | SGLang | vs `252cabd` | vs SGLang |
|---:|---:|---:|---:|---:|---:|
| 128 | 0.241 | 0.110 | 0.117 | 2.18× | 1.06× |
| 257 | 0.493 | 0.151 | 0.146 | 3.27× | 0.97× |
| 511 | 0.948 | 0.195 | 0.197 | 4.85× | 1.01× |
| 512 | 0.191 | 0.194 | 0.198 | 0.98× | 1.02× |
| 1,000 | 1.796 | 0.345 | 0.380 | 5.21× | 1.10× |
| 1,024 | 1.818 | 0.347 | 0.384 | 5.23× | 1.11× |
| 1,537 | 2.878 | 0.536 | 0.584 | 5.37× | 1.09× |
| 2,047 | 3.939 | 0.690 | 0.814 | 5.71× | 1.18× |
| 2,048 | 0.680 | 0.688 | 0.816 | 0.99× | 1.19× |
| 3,072 | 2.483 | 1.017 | 1.343 | 2.44× | 1.32× |
| 4,095 | 4.629 | 1.372 | 2.038 | 3.37× | 1.49× |

At 2,047 tokens, tiled projections alone (`306041b`) brought TTFT down
to 0.863 s. Splitting the linear-attention work saved another 0.173 s,
bringing TTFT within 2 ms of the 2,048-token median. SGLang had the
lower median at 257 tokens by 5 ms. Both BARE controls were within 2%
of their previous medians.

BARE matched all eight greedy IDs from `252cabd` on every trial. The
first ID matched SGLang on all 33 requests, with no cached tokens or
retractions. Only the first token was timed.

For a long-context control, we repeated the 16K/32K/128K sweep at
`5d49be8` ([`BARE-tail` rows](qwen3.8-prefill-sglang.csv)). These lengths
use full 2,048-row chunks. TTFT was 5.920, 12.975 and 81.480 s respectively,
within 0.4% of `252cabd` at all three lengths. All 256 greedy IDs after the
single 128K request matched the digest above.

<details>
<summary>Short-prompt controls before and after bulk K/V copies</summary>

We repeated the 33 BARE requests at `a081b3c` and `36325aa`, using
the same SGLang trials. All 264 greedy IDs matched the BARE hashes,
and all 33 first IDs matched SGLang. Median TTFT stayed within 2% of
`a081b3c` at every length. BARE had lower medians than SGLang at nine
of 11 lengths. SGLang led by 4.8 ms at 257 tokens and 0.27 ms at 511.

| Tokens | `a081b3c`, s | `36325aa`, s | SGLang, s | vs SGLang |
|---:|---:|---:|---:|---:|
| 128 | 0.110456 | 0.110498 | 0.117483 | 1.06× |
| 257 | 0.147948 | 0.150834 | 0.146022 | 0.97× |
| 511 | 0.195047 | 0.197392 | 0.197124 | 1.00× |
| 512 | 0.192482 | 0.193145 | 0.197882 | 1.02× |
| 1,000 | 0.345936 | 0.344727 | 0.380068 | 1.10× |
| 1,024 | 0.344846 | 0.347472 | 0.384094 | 1.11× |
| 1,537 | 0.538514 | 0.536106 | 0.584394 | 1.09× |
| 2,047 | 0.689047 | 0.690173 | 0.814350 | 1.18× |
| 2,048 | 0.684353 | 0.684026 | 0.816108 | 1.19× |
| 3,072 | 1.012369 | 1.017320 | 1.343336 | 1.32× |
| 4,095 | 1.378951 | 1.371176 | 2.038411 | 1.49× |

</details>

To reproduce the short sweep with the offline snippets above, use
`252cabd`, `306041b` (projections only) and `5d49be8` for the first
table, or `a081b3c` and `36325aa` for the bulk-copy controls.
In both engines, run `8192` once as warmup, then repeat the table
lengths in order three times. In Rust, replace `if n == 131072`
with `if n != 8192`, change the decode limit
from `256` to `8` and replace `128K` in the hash label with `{n}`.
Compare the resulting hashes with `bare_8_ids_sha256` in the CSV.

To check the projections and recurrent state without model weights, run:

```bash
flock /tmp/bare-gpu.lock cargo test --locked --release -p bare-model --lib -- \
  --ignored --test-threads=1 fp8_prefill_partial_tiles nvfp4_mlp_tiles fused_gate_up_matches
flock /tmp/bare-gpu.lock cargo test --locked --release -p bare-cuda --test kbench \
  qwen35_delta_tail_matches_decode -- --ignored --exact
```

## Accuracy against the checkpoint

The independent reference is vLLM 0.29.0, PyTorch 2.13.0+cu130, FlashInfer 0.6.18, compressed-tensors 0.17.0, Transformers 5.16.1 and tokenizers 0.23.2. The reference loads the same compressed-tensors weights: group-16 NVFP4 W4A4 MLPs at layers 0–55; dynamic per-token activation / per-channel weight FP8 projections in attention, the final eight MLPs and the LM head. The 16 full-attention layers use static E4M3 KV with the checkpoint's per-layer K/V scales. The 48 gated delta-rule layers use FP32 recurrent state and BF16 convolution history.

From the repo root, print the [capture script](../scripts/qwen35_reference.py)'s Bash example with its line continuations rendered. This reads the docstring without importing the script or its GPU dependencies:

```bash
python3 -c 'import ast, pathlib; print(ast.get_docstring(ast.parse(pathlib.Path("scripts/qwen35_reference.py").read_text())))'
```

Run the printed block from `HUB=...` through `/out/new` on a GB10 host with NVIDIA CDI and the pinned image. Use a fresh `OUT` directory and the [shipped tuning JSONs](../scripts/qwen35-tuning); a fresh tuning search can select a different prefill reduction. The oracle uses eager execution, seed 123, no prefix cache, context 256, 2 GiB FP8 KV, and clears both recurrent state planes between independent trials. Verify the resulting `$OUT/new/manifest.json` SHA-256: `144a461e13d8541bbffed8f8a6e02780f9979506e8917d7f0159c0d8381d99e2`. It includes the source digests, rendered prompts, token IDs, per-case bounds and all array hashes. In particular:

| File | SHA-256 |
|---|---|
| `model.safetensors` | `c473512c70eace07e2256fe9fd76596ac03e3295bee7d54cfb72676416afcc05` |
| `tokenizer.json` | `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523` |
| `chat_template.jinja` | `12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce` |

Eight teacher-forced predictions per prompt, over all 248,320 logits (248,077 IDs are sampleable). `single` is vLLM prompt prefill followed by one-token decode. NLL is in nats, on the **same fixed next IDs**; mean absolute Δ is computed per position before averaging. A separate self-fed run takes eight predictions even across EOS to check the full trajectory.

| Prompt | Strict top-1 vs `single` | Mean NLL, `single` | Mean NLL, BARE | Mean absolute Δ |
|---|---:|---:|---:|---:|
| Rust (21 IDs) | 8/8 | 1.452402 | 1.484565 | 0.032492 |
| Prose (10 IDs) | 8/8 | 1.716433 | 1.736573 | 0.102530 |
| Raw `[42]` | 8/8 | 10.448479 | 10.448479 | 0 |
| Planet, thinking on (60 IDs) | 6/8 | 1.336178 | 1.482176 | 0.330368 |
| Planet, thinking off (20 IDs) | 8/8 | 1.191698 | 1.244541 | 0.189577 |

The two thinking-on disagreements were also observed in vLLM's serial run (all prompt tokens consumed one by one). Its self-fed path first differs from `single` on prediction 3. Across the 13 fixture/chunk combinations (1, 7, 64 where applicable), BARE's full teacher and self-fed logit hashes match the frozen serial arrays. The comparison still uses the original `single` reference, its observed alternate trajectories and independently frozen precision bounds. The long benchmarks below measure capacity and speed; there is no whole-model 32k–128k oracle comparison.

As a quick CLI check, `bare bench "$M" --prompt "$prompt" --tokens 8 --max-seq-len 128` produced FNV-1a `Output Hash` `0eb39a2976b58995` for Rust and `b0b5f1b4bceb2d21` for prose on two fresh runs each. With `--chat` and the planet prompt, default thinking emitted 8 (`6675b2295b6f0215`); `--reasoning-effort none` emitted 3 (`022af2cc3bf6ff51`). Both measured 5.84 decode tok/s in these short smoke runs.

For the 512-token determinism check, run the public `bare bench` twice on the same raw Rust prompt with room for all 512 predictions:

```bash
prompt=$'fn sum_squares(xs: &[i32]) -> i32 {\n    xs.iter()'
(
  flock -x 9 || exit 1
  for run in 1 2; do
    "$B" bench "$M" --prompt "$prompt" --tokens 512 --max-seq-len 533 || exit 1
  done
) 9>/tmp/bare-gpu.lock
```

Both runs reached EOS after **63 emitted tokens** (62 timed decode steps) from 21 prompt tokens. The CLI's FNV-1a `Output Hash` was `5ad927f6d758b503` on run 1 and `5ad927f6d758b503` on run 2.

## Capacity and phase timings

To reproduce the measurements, build at `b8d93a0`: it adds the measured exact-ID benchmark harness to engine base `4a6937f` without changing the engine. Measurements used a release build on NVIDIA GB10, driver 580.178.04, CUDA toolkit 13.0.88, Rust 1.100.1. Set `--max-seq-len` to **prompt + generation budget**; a context of 131,072 alone cannot fit the 131,072-ID prompt plus 256 predictions. For these runs the fixed prefill chunk is 64.

| Actual prompt IDs | Capacity | Planned bytes (`bare inspect`) |
|---:|---:|---:|
| 21 | 277 | 21,827,587,072 |
| 10 | 266 | 21,827,226,624 |
| 32,768 | 33,024 | 22,900,640,768 |
| 65,536 | 65,792 | 23,974,382,592 |
| 131,072 | 131,328 | 26,121,866,240 |

At capacity 131,328 the plan totals **26,121,866,240 bytes (24.328 GiB; 26.122 GB)**: 21,646,480,768 bytes of text weights, 4,303,355,904 KV, 150,994,944 recurrent state, 2,949,120 history, 15,990,784 scratch, two 993,280-byte logits buffers, and 108,160 alignment. Scratch is bounded; KV grows by 32,768 bytes per position. The 64 GiB profile reserves 8 GiB (60,129,542,144-byte ceiling here); the normal GB10 profile reserves 12 GiB and uses live available memory (85,982,441,472-byte ceiling at inspection). These are allocation plans. During the first 128k prefill `nvidia-smi` attributed 25,084 MiB to the benchmark process; that is a process sample, not a peak.

The [release benchmark](../crates/bare-model/examples/qwen35_bench_ids.rs) uses `Qwen35Engine::load` and the same `generate_stream` as `bare bench`. Each invocation reads a JSON ID file (the longest is over 700 KiB), checks its exact count and creates a fresh engine. Like `bare bench`, it warms up on at most 16 IDs for two predictions, then fully resets before timing. No tokenizer, model load, warmup, reset, HTTP or detokenization time is charged. Prefill wall time includes processing the **entire** prompt, final synchronization, logits readback and first greedy pick. Decode wall time includes subsequent synchronous steps and host bookkeeping; its numerator is **emitted − 1**, since prefill already generated the first prediction. EOS stays enabled.

### Measured target-only generation

Three fresh processes per shape: repeats 1 and 2 used `--max-mem-gb 64`, repeat 3 used the normal GB10 profile. All five shapes fit both profiles. The 131,072-ID prefill alone took about 38 minutes. Every long run generated the full 256-token budget; both short prompts stopped earlier, on the same EOS in each repeat. Counts include EOS, and hashes cover **all emitted IDs**.

| Prompt (IDs) | Emitted / timed | Stop | Prefill s, median (min–max) | Decode tok/s, median (min–max) |
|---|---:|---|---:|---:|
| Rust (21) | 63 / 62 | EOS 248044 | 0.181 (0.181–0.182) | 5.823 (5.816–5.823) |
| Prose (10) | 175 / 174 | EOS 248044 | 0.176 (0.175–0.177) | 5.822 (5.819–5.841) |
| 32,768 | 256 / 255 | Length | 189.559 (188.777–189.573) | 5.252 (5.249–5.261) |
| 65,536 | 256 / 255 | Length | 591.981 (591.534–592.432) | 4.796 (4.793–4.803) |
| 131,072 | 256 / 255 | Length | 2,285.033 (2,283.927–2,286.008) | 4.077 (4.072–4.088) |

| Prompt | Output SHA-256 (identical across all three runs) |
|---|---|
| Rust | `ec9b0a2df08d05b3ad4515370769ae5919f20d76348e674402dda1be93acb150` |
| Prose | `c45efff5f812569a083d2addac67ec9b04f107f4cef2b39e823b2530e861868f` |
| 32,768 | `1982761e5a0324e93133f52972baeee880eee68f673a44ac49f78ed731aef2ca` |
| 65,536 | `86c46aeca263f6d590e2e12854d902547fef0b52900279904b6a358386365a3b` |
| 131,072 | `2b440dc8483ee64bb909abed843f5ea081b15d0f83597d104d30a365727c9f7c` |

### Reproduce the speed runs

The short inputs are `fn sum_squares(xs: &[i32]) -> i32 {\n    xs.iter()` (one literal newline and four spaces) and `After the rain, the little garden behind the library`. Long inputs cycle the concatenated **prose then Rust IDs** and take the first *n* IDs. These repeated tokens exercise real model state, not language quality on long documents.

```bash
export D="$(mktemp -d)"
python3 - <<'PY'
import json, os
from pathlib import Path
d = Path(os.environ["D"])
rust = [8556,2542,625,39507,51532,25,43112,72,18,17,2387,1411,585,18,17,313,198,262,11604,18879,363]
prose = [5836,279,10849,11,279,2545,13159,4661,279,6522]
cycle = prose + rust
inputs = {"rust": rust, "prose": prose}
for n in (32768, 65536, 131072):
    inputs[str(n)] = (cycle * ((n + len(cycle) - 1) // len(cycle)))[:n]
for shape, ids in inputs.items():
    (d / (shape + ".json")).write_text(json.dumps(ids))
PY
cargo build --locked --release -p bare-model --example qwen35_bench_ids
BENCH="${CARGO_TARGET_DIR:-target}/release/examples/qwen35_bench_ids"
for repeat in 1 2 3; do
  mem=(--max-mem-gb 64); if [[ $repeat == 3 ]]; then mem=(); fi
  for shape in 131072 32768 65536 rust prose; do
    case $shape in rust) n=21;; prose) n=10;; *) n=$shape;; esac
    flock /tmp/bare-gpu.lock "$BENCH" "$M" "$D/$shape.json" "$n" "${mem[@]}" \
      > "$D/$shape-$repeat.out" || exit 1
  done
done
```

Each `.out` contains the exact emitted IDs. Hash their unsigned 32-bit little-endian representation, not the output text or the JSON serialization:

```python
import hashlib, json, os, statistics, struct
from pathlib import Path
d = Path(os.environ["D"])
for shape in ("rust", "prose", "32768", "65536", "131072"):
    runs = [json.loads((d / f"{shape}-{i}.out").read_text()) for i in (1, 2, 3)]
    ids = runs[0]["output_ids"]
    assert all(r["output_ids"] == ids for r in runs)
    print(shape, "emitted/timed", len(ids), len(ids)-1, "EOS", runs[0]["eos"],
          hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest())
    for metric in ("prefill_ms", "decode_tok_s"):
        values = [r[metric] for r in runs]
        print(metric, statistics.median(values), (min(values), max(values)))
```

### GB10 single-token greedy decode

With speculation disabled, a one-row step can fuse the NVFP4 gate and up
projections with SwiGLU when the matrices share an input divisor and meet
the alignment requirements. It rounds both projections to BF16 before
SwiGLU. The recurrent gates stage aligned BF16 inputs and weights in shared
memory before the ordered dot product. Full attention shares scores across
eight warps for a single row, including at short contexts.

On GB10, these changes saved **1.21 ms/token at 2K** and **4.61 ms/token
at 16K** on the same prose continuation. The table compares release builds
of `0b0b714` and `48bf599` with the pinned checkpoint above, MTP depth zero,
no drafter and a 64 GiB memory guard. Values are median tokens/s (min–max)
over three alternating pairs (AB/BA/AB) with exclusive GPU access.

| Prompt | Baseline tok/s | Optimized tok/s | Median ms/token | Gain | Wins |
|---|---:|---:|---:|---:|---:|
| 2K prose | 11.398 (11.384–11.451) | 11.558 (11.548–11.565) | 87.733 → 86.520 | +1.40% | 3/3 |
| 2K prose, two held-out passages pooled | 11.400 (11.385–11.427) | 11.553 (11.544–11.559) | 87.721 → 86.561 | +1.34% | 3/3 |
| 16K prose | 10.345 (10.126–10.353) | 10.864 (10.857–10.867) | 96.661 → 92.047 | +5.01% | 3/3 |
| 16K coding | 10.342 (10.337–10.348) | 10.863 (10.854–10.867) | 96.689 → 92.053 | +5.04% | 3/3 |

The prose prompts are 2,048 or 16,384 tokens of *Pride and Prejudice*
ending at offset 32,773, with held-out 2,048-token windows ending at
65,536 and 98,304 (exclusive). Coding uses the `qwen35_agentic` `new`
fixture. Each build warmed up on each prompt, restored its checkpoint and
checked the logits, then generated 256 tokens. Timing covers the 255 tokens
after the prefill prediction. Each pooled rate is 510 divided by the two
held-out decode times summed in seconds. All 30 timed generations and 30
warmups matched the frozen target-only token IDs and stop reasons exactly.

### GB10 decode: staged attention, joined Q/K/V and verifier argmax

The baseline here is `8c5fc68`, which already includes the target-only
changes above and SoloSpec branching lookup. Three changes reduce the work
per step:

- Starting at zero-based position 1,024, aligned single-row attention
  loads complete 32-token KV stripes asynchronously. The fourth split
  finishes the remaining prefix and the current token before the usual merge.
- For eligible one- and 32-row full-attention layers, one grid projects
  Q, K and V from a single quantized input. Each projection keeps its own
  weight scales and output stride. Cache-only chunks still skip Q.
- SoloSpec reduces 32 verifier rows in four groups of eight, reusing the
  existing two-stage argmax scratch. The verifier still searches the
  sampleable vocabulary independently of the draft top-k.

Each change was first built **alone** against the same baseline. Cells show
the change in median tokens/s and paired wins out of six. Both three-pair
runs had positive median gains in every cell.

| Prompt | Attention, plain | Q/K/V, plain | Q/K/V, SoloSpec | Argmax, SoloSpec |
|---|---:|---:|---:|---:|
| 2K prose | +0.37% (6) | +0.34% (6) | +0.58% (6) | +0.17% (6) |
| 2K held out, 65,536 | +0.38% (6) | +0.32% (5) | +0.59% (6) | +0.13% (5) |
| 2K held out, 98,304 | +0.37% (6) | +0.32% (5) | +0.59% (6) | +0.13% (5) |
| 16K prose | +3.43% (6) | +0.35% (6) | +0.59% (6) | +0.33% (4) |
| 16K coding | +3.44% (6) | +0.34% (6) | +0.52% (6) | +0.20% (4) |

**Together**, the changes (`1a26182`) saved 3.38–3.39 ms per plain
decode token at 16K. The combined build won all six pairs on each prompt
in both modes (60/60). Rates below are median tokens/s from fresh paired
runs against `8c5fc68`.

| Prompt | Plain, before → after | Gain | SoloSpec, before → after | Gain |
|---|---:|---:|---:|---:|
| 2K prose | 11.5299 → 11.6194 | +0.78% | 20.6687 → 20.8308 | +0.78% |
| 2K held out, 65,536 | 11.5313 → 11.6195 | +0.76% | 18.7635 → 18.9064 | +0.76% |
| 2K held out, 98,304 | 11.5281 → 11.6193 | +0.79% | 19.8974 → 20.0513 | +0.77% |
| 2K held out, pooled | 11.5292 → 11.6194 | +0.78% | 19.3134 → 19.4625 | +0.77% |
| 16K prose | 10.8388 → 11.2514 | +3.81% | 18.0071 → 18.1371 | +0.72% |
| 16K coding | 10.8401 → 11.2539 | +3.82% | 46.6501 → 46.9873 | +0.72% |

Both tables use release builds, the pinned target (plus the pinned adapter
for SoloSpec), a 64 GiB guard and the prompt and checkpoint protocol above.
Each comparison
ran on an exclusive GB10 in AB/BA/AB then BA/AB/BA order, timing 255
tokens per restored generation. Gains compare unrounded medians. Across
the individual and combined comparisons, all 360 timed generations and
360 warmups matched the frozen target's 256 token IDs and stop reason.
SoloSpec tree counts, proposals, acceptances, lookup hits and adapter calls
also matched the baseline on every run.

### GB10 decode: linear attention and SoloSpec adapter

For one-row decode and 32-row SoloSpec passes, a single grid computes
the four linear-attention inputs. The first blocks compute the A/B gates
from BF16 activations in the original reduction order. Other blocks
stream QKV and Z weights against a shared FP8 quantization. Each matrix
keeps its own row stride. Other batch sizes use separate projections.

For the 5,120 → 17,408 FP8 gate and up projections at 31 or 32 rows,
each block now uses one warp instead of four. In a 2K prose SoloSpec
trace, the median time per projection fell from 396 to 380 µs.

The SoloSpec draft also stages the rank-128 adapter's down projection in
shared memory. Eight warps fetch the next 512 inputs per row while one
warp processes the current tile in order. This helps most when the draft
adapter runs often: the 16K coding fixture uses it for all 27 trees,
whereas the first 2K prose fixture uses it for just one of 127 trees.

Median decode tokens/s against `8097d78` on an exclusive GB10, with
three alternating release pairs (AB/BA/AB) per mode. The builds used the
same pinned weights, 64 GiB guard, prompts and checkpoint protocol above.
Gains compare unrounded medians.

| Prompt | Plain, before → after | Gain | SoloSpec, before → after | Gain |
|---|---:|---:|---:|---:|
| 2K prose | 11.5956 → 11.6313 | +0.31% | 20.7845 → 21.0244 | +1.15% |
| 2K held out, 65,536 | 11.5962 → 11.6315 | +0.30% | 18.8642 → 19.0867 | +1.18% |
| 2K held out, 98,304 | 11.5951 → 11.6315 | +0.31% | 20.0143 → 20.2382 | +1.12% |
| 2K held out, pooled | 11.5958 → 11.6315 | +0.31% | 19.4198 → 19.6455 | +1.16% |
| 16K prose | 11.2332 → 11.2671 | +0.30% | 18.0938 → 18.2983 | +1.13% |
| 16K coding | 11.2333 → 11.2662 | +0.29% | 46.9127 → 47.6381 | +1.55% |

The optimized build was faster in all 30 pairs. Across 60 timed runs
and 60 warmups, all 256 token IDs and stop reasons matched the frozen
target. Restored logits matched the checkpoint, and SoloSpec tree counts,
proposals, acceptances, lookup hits and adapter calls matched the baseline.

### GB10 target-only decode cache

With MTP off and no drafter, the loader can build a second layout for
single-token projections. It trades **7.91 GiB** of spare memory for fewer
bytes read per token. `bare inspect` reports this as `Decode weight cache`.
At a context of 262,144, a 64 GiB cap allows the cache (39,396,363,776 total
planned bytes); a 40 GiB cap selects the compact scale fallback below
(30,904,159,232 required bytes plus 526,417,920 optional bytes). The
original weights remain available for multi-row projections. If the full
cache allocation fails, the loader also tries compact scales. The engine
selects a layout only at load time. If automatic or explicit prefix slots
later displace either cache, decode reverts to the original layout.

- For 5,120-wide FP8 matrices, each lane stores seven bits per weight and
  encodes the positions where bit 6 is clear. If any lane has more than
  three exceptions in 32 weights, the warp reads full masks for that stripe.
- For NVFP4 MLP block scales, groups of 128 bytes use five-bit differences
  from the group minimum. Groups spanning more than 31 use the original
  scales. Both kernels reconstruct the original bytes before the matrix
  multiply and preserve the reduction order and BF16 rounding.

On an exclusive GB10 the cache saved **2.64–2.75 ms per decode token**.
These are median tokens/s against `420fd1c` from two alternating release
pairs (AB/BA), using the pinned target, a 262,144-token capacity, a 64 GiB
guard and two prefix slots. The prompts and checkpoint protocol are the
same as above. Gains use unrounded rates.

| Prompt | Baseline tok/s | Cached tok/s | Gain |
|---|---:|---:|---:|
| 2K prose | 11.6542 | 12.0237 | +3.17% |
| 2K held out, 65,536 | 11.6489 | 12.0222 | +3.20% |
| 2K held out, 98,304 | 11.6411 | 12.0210 | +3.26% |
| 16K prose | 11.2711 | 11.6254 | +3.14% |
| 16K coding | 11.2700 | 11.6306 | +3.20% |

The cached build won all ten pairs. All 20 warmups and 20 timed generations
matched the frozen target's 256 token IDs and stop reason. Restored logits
matched each checkpoint and all speculation counters were zero. Timing
covered the 255 tokens after the first prediction. In a separate AB/BA
run, median wall time to start a fresh process, load the model and two
slots, and exit without generating rose from 16.24 to 16.63 seconds.

To compare cached projections with their original layouts on GB10, set
`BARE_QWEN35_MODEL` to the pinned snapshot and run:

```bash
flock /tmp/bare-gpu.lock cargo test --locked --release -p bare-cuda --lib -- \
    fp8_decode_cache_matches_original fp8_decode_matches_vector_bytes_and_scale \
    fp8_qkv_matches_separate linear_inputs_match_separate \
    --ignored --test-threads=1
flock /tmp/bare-gpu.lock cargo test --locked --release -p bare-model --lib -- \
    qwen35::weights:: qwen35::engine::prefix:: context_budget_and_guard_boundary logit_blocks \
    --include-ignored --test-threads=1
```

### GB10 target-only decode: compact NVFP4 scales and grouped replay

On `8097d78`, the NVFP4 gate/up and down projections took 35.8 ms per
decode token on 2K prose. When the full cache is unavailable, the target-only loader
packs each group of 16 scale bytes into a minimum and 16 four-bit offsets.
If the range exceeds 15, decode reads the original bytes instead. The
kernels reconstruct the exact scale codes before the same ordered MMA
operations.

The extra scale buffer uses **526,417,920 bytes (502 MiB)** across 56
layers. `bare inspect` lists it separately from the required total. If
the memory guard or allocation cannot accommodate it, or prefix slots need
the space, decode uses the native scales. Multi-row prefill uses the
original layout. A single-row prompt tail takes the same path as decode.
Engines with a drafter skip this allocation.

Target-only decode replays 17 CUDA graphs instead of 64. Each graph stops
before the next full-attention layer, which needs the current position.
Single-row FP8 quantization at widths 5,120 and 6,144 keeps the inputs in
registers while computing the row scale. Greedy selection screens 16 logits
at a time, scanning possible winners in order so the first maximum still wins.

These historical measurements compare the standalone compact-scale build
`ccb91b7` against `8097d78` before the full decode cache landed. They do
not measure an additional speedup over that cache. Rates are median tokens/s
from two alternating pairs (AB/BA) on an exclusive GB10, with gains
calculated before rounding.

| Prompt | `8097d78` | Optimized | Gain | Saved ms/token |
|---|---:|---:|---:|---:|
| 2K prose, 32,773 | 11.5619 | 11.8291 | +2.312% | 1.954 |
| 2K held out, 65,536 | 11.5642 | 11.8293 | +2.292% | 1.938 |
| 2K held out, 98,304 | 11.5643 | 11.8263 | +2.266% | 1.916 |
| 16K prose, 32,773 | 11.2063 | 11.4520 | +2.192% | 1.914 |
| 16K coding | 11.2054 | 11.4517 | +2.198% | 1.919 |

Both builds used the pinned checkpoint, a 262,144-token context, a 64 GiB
guard, two prefix slots and MTP depth zero. For each prose window and the
`qwen35_agentic` `new` fixture above, each build warmed up, restored the
prompt checkpoint and checked its logits. Timing covers the 255 decode
steps after the first prediction. All 20 warmups and 20 timed generations
matched the frozen target's 256 token IDs and stop reason. All drafter
counters were zero.

### GB10 target-only weight layout

The Qwen loader repacks FP8 and NVFP4 matrix bytes once at load time.
The base layout pairs words in 128-row tiles with 32-byte input stripes.
Eligible FP8 matrices use 512-row tiles with 64-byte stripes; the NVFP4
gate, up and down matrices use 512-row tiles with 128-byte stripes. At upload,
their block scales are grouped into matching 16-byte stripes, so each
projection can read four consecutive MMA scale words at once. All other
scale tensors remain in checkpoint order. This base layout uses the same
number of weight bytes as the checkpoint, before the optional decode cache.
`qwen35_bench_ids` reports
`load_ms` for engine construction separately from prefill and decode; it
excludes device/context creation.

At **8,192 prompt IDs with DFlash2**, switching the down projection to this
layout and specializing the NVFP4 kernels for full prompt chunks and verifier
blocks gave the following GB10 release results. These are medians (min–max)
of three alternating baseline/candidate pairs using the exact-ID harness,
`--max-mem-gb 64`, and the repeated prose/code prompt described above.

| Metric | Baseline `b990098` | NVFP4 update |
|---|---:|---:|
| Prefill through first token, s | 21.335 (21.289–21.353) | 19.756 (19.742–19.786) |
| Decode, tok/s | 47.44 (47.41–47.46) | 47.94 (47.84–47.97) |

Every run emitted the same 256 IDs and accepted all 223 proposals. Decode
times the 255 tokens after the first. The small decode gain was measured on
this high-acceptance workload; model loading is excluded from both phases.

Fusing NVFP4 gate/up with SwiGLU, then transposing the eight-row verifier
MMA to compute gate and up in one instruction, improved both phases further.
In nine alternating 8k pairs against `0544cd7`, prefill was **18.678 s**
(18.615–18.706) vs 19.760 s (19.728–19.776); decode was **48.32 tok/s**
(48.03–48.59) vs 47.91 (47.71–48.05). Every pair improved in both phases
and emitted the same IDs with 223/223 accepted. The initial untransposed
fusion improved prefill but won only four of nine paired decode runs.

With tiled NVFP4 gate/up block scales, a direct GB10 comparison gave the
following median decode rates in tok/s (three runs per engine and prompt,
rotating engine order, batch one, MTP off). Startup, prefill and the first
prediction are excluded.

| Prompt | BARE `17d938f` | BARE tiled scales | vLLM 0.34.0 eager |
|---|---:|---:|---:|
| Rust (21 tokens) | 11.014 | 11.264 | 10.985 |
| Prose (10 tokens) | 10.984 | 11.238 | 10.980 |
| 128 tokens | 10.981 | 11.228 | 10.976 |
| 512 tokens | 11.023 | 11.270 | 10.965 |
| 1,024 tokens | 10.998 | 11.249 | 10.960 |
| 2,048 tokens | 10.953 | 11.204 | 10.938 |
| 4,096 tokens | 10.862 | 11.114 | 10.912 |

All 21 tiled-scale runs preserved the preceding BARE build's exact output
IDs. Both engines emitted identical IDs except on prose, where their greedy
continuations already differed. At 4k, all 256 IDs matched on each repeat.

With decode graph replay, full-tile attention, vectorized quantization,
activation reuse, wider weight loads and vectorized hidden normalization,
the release build measured **10.876 tok/s at 4,096 tokens, 11.032 on Rust,
and 11.002 on prose**. Paired medians for the preceding `f5843ef` build
were 10.147, 10.374 and 10.363 tok/s, respectively. All nine pairs matched
output IDs exactly (three trials per prompt, batch one, MTP off).

The earlier paired-load release build measured **10.42 tok/s on Rust, 10.39 on prose
and 10.18 at 4,096 prompt tokens** (three-run medians; MTP off). Every emitted
ID matched the preceding BARE build. Separate vLLM 0.34.0 eager medians were
10.98, 10.98 and 10.91 tok/s, respectively; the prose continuations differ
between engines.

On the earlier eight-row weights-only prototype, three warmed batch-one target-only runs per
prompt gave these median decode rates. All six prototype runs matched stock
BARE's output IDs; the vLLM 0.34.0 eager Rust continuation also matched.

| Raw prompt | Stock BARE tok/s | Weights-only prototype tok/s | vLLM 0.34.0 eager tok/s |
|---|---:|---:|---:|
| Rust (21 IDs) | 5.88 | 9.90 | 11.07 |
| Prose (10 IDs) | 5.87 | 9.88 | 11.06 |

With the integrated layout, a fresh alternating-order comparison (three runs
per engine per prompt) measured **9.90 vs 5.88 tok/s** on Rust and **9.86 vs
5.86 tok/s** on prose (feature vs stock). All emitted IDs matched. Median
`load_ms` for feature vs stock was 5.52 vs 42.87 s on Rust and 5.05 vs
39.81 s on prose on this host; these are engine-construction times, not
process-start or cold-disk measurements.

For process-start latency at `6a8eab9`, time a fresh release `bare run "$M"
--raw --prompt "$prompt" --max-tokens 1 --temperature 0` until the host
reads the `Token IDs:` line from stdout. Acquire the GPU lock **before**
starting the timer. With a local checkpoint, default context, no cache
eviction and one prediction, three launches per prompt gave:

| Raw prompt | Startup to first printed token ID, median (min–max) | ID |
|---|---:|---:|
| Rust | 6.460 s (6.445–6.495) | 198 |
| Prose | 6.405 s (6.371–6.466) | 557 |

This includes spawning the process, tokenizer and model loading, CUDA setup,
prefill and CLI formatting. The one-token budget matters: `bare run` prints
the token IDs after generation returns.

Target-only prototype prefill through the first token, at fixed capacity
65,537 with no prefix reuse, three reset trials per length:

| Prompt IDs | Median seconds (min–max) | Prompt tok/s |
|---:|---:|---:|
| 128 | 0.295 (0.293–0.297) | 433 |
| 512 | 1.166 (1.165–1.168) | 439 |
| 1,024 | 2.358 (2.351–2.359) | 434 |
| 2,048 | 4.845 (4.844–4.851) | 423 |
| 4,096 | 10.302 (10.296–10.315) | 398 |
| 8,192 | 23.295 (23.263–23.320) | 352 |
| 16,384 | 56.669 (56.576–56.713) | 289 |
| 32,768 | 152.396 (152.293–152.412) | 215 |
| 65,536 | 516.954 (515.951–517.421) | 127 |

### Native MTP

Pass `-mtp N` or `--mtp N` to `inspect`, `run`, `bench` or `serve`, where `N` is 1, 2, or 3. Standalone `--mtp` retains depth one. At depth three, greedy generation applies the native head recursively to propose three tokens, verifies up to four causal positions together, and consumes only the matching draft prefix before a correction. Sampled requests on an MTP-enabled server use ordinary target sampling. Without this option the engine does not allocate the drafter. At capacity 131,328, depth one adds **1,274,965,248 bytes** to the plan.

```bash
"$B" inspect "$M" --mtp --max-seq-len 131328 --max-mem-gb 64
flock /tmp/bare-gpu.lock "$B" bench "$M" -mtp 3 --prompt "$prompt" --tokens 256 --max-seq-len 277
```

For paired measurements use the exact-ID inputs and `BENCH` from the preceding section. Alternate run order with the same memory cap for every pair:

```bash
for shape in rust prose 32768 65536 131072; do
  case $shape in rust) n=21;; prose) n=10;; *) n=$shape;; esac
  for repeat in 1 2 3; do
    order=(on off); if [[ $repeat == 2 ]]; then order=(off on); fi
    for mode in "${order[@]}"; do
      flags=(); if [[ $mode == on ]]; then flags=(--mtp); fi
      flock /tmp/bare-gpu.lock "$BENCH" "$M" "$D/$shape.json" "$n" --max-mem-gb 64 "${flags[@]}" \
        > "$D/$shape-$mode-$repeat.json" || exit 1
    done
  done
done
```

Each JSON includes `proposed`, `accepted`, full `output_ids`, and separate prefill and decode times. Decode tok/s counts emitted tokens after the first. Compare all six ID arrays with the published hashes before computing `100 × (median_on / median_off − 1)`. Acceptance is pooled accepted/proposed; an accepted draft does not by itself establish a speedup.

| Exact prompt | Median decode off / on (tok/s) | Change | Drafts accepted | Median prefill off / on (s) |
|---|---:|---:|---:|---:|
| Rust (21 IDs) | 5.877 / 10.081 | +71.5% | 93/93 | 0.180 / 0.180 |
| Prose (10 IDs) | 5.870 / 8.518 | +45.1% | 213/309 | 0.174 / 0.175 |
| 32,768 IDs | 5.267 / 9.051 | +71.9% | 381/381 | 189.607 / 190.231 |

These are depth-one results. That sweep stopped during 64k; only the rows above have three complete pairs. At higher depths `verified_by_position` in the exact-ID harness contains `[reached, accepted]` for each draft position. Drafts after a mismatch do not count as reached.

These six Rust runs emitted the same 63 IDs, including EOS. To reproduce the native head check in the pinned container, run `python3 scripts/qwen35_mtp_reference.py SNAPSHOT OUTPUT.json`; on the host set `BARE_QWEN35_MTP_REFERENCE` to that output. Run `cargo test --release -p bare-model --lib native_draft_matches_reference -- --ignored` under the GPU lock. It compares all eight conditioned proposals and the first 16 components of both the target and draft hidden rows against vLLM at the 1- and 65-token prompts.

### Reproduce the parity and integration checks

Point `BARE_QWEN35_REFERENCE` at the captured manifest (keep its `.f32` siblings). To reproduce the additional kernel fixtures, run the following scripts in the same pinned container as the oracle: `qwen35_projection_reference.py OUT --snapshot SNAPSHOT`, `qwen35_delta_reference.py SNAPSHOT MANIFEST OUT`, and `qwen35_attention_reference.py boundary.bin --boundary`. Export their respective output paths as `BARE_QWEN35_PROJECTIONS`, `BARE_QWEN35_DELTA`, and `BARE_QWEN35_ATTENTION_BOUNDARY`.

```bash
cargo clippy --workspace --all-targets --locked -- -D warnings
flock /tmp/bare-gpu.lock cargo test --workspace --locked -- --test-threads=1
cargo test --locked --release -p bare-model --lib pinned_text_binding -- --ignored
cargo test --locked -p bare-model --test qwen35_chat -- --include-ignored
flock /tmp/bare-gpu.lock cargo test --locked --release -p bare-cuda --test kbench \
    kbench_qwen35_ -- --ignored --nocapture --test-threads=1
flock /tmp/bare-gpu.lock cargo test --locked --release -p bare-model --test qwen35_parity \
    -- --ignored --nocapture --test-threads=1
```
