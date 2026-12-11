# Qwen4 concurrent serving: responsiveness and throughput

## Goal

On one GB10, make four simultaneous Qwen4 requests start streaming sooner and
finish sooner. Keep four serving lanes, preserve generation semantics, and
retain the current prefix cache and speculative decoding behavior.

The initial baseline is RadixArk Qwen4-35B-A3B-NVFP4 with FP8 dense projections,
DFlash2, four paged lanes, and no SSD cache. Four uncached prompts of about
12,100 tokens each, generating 256 completion tokens each, produced the first
visible output at 37.2 seconds and finished in 64.5 seconds (15.9 end-to-end
output tok/s). The same server with one request produced output at 12.4 seconds
and finished in 16.6 seconds. The four-request batch had processed more than
40,000 prompt tokens by the time the first request streamed. With short
prompts, aggregate decode rose from 64.4 to 81.5 tok/s under four-way load.
All requests had zero cached tokens in those tests. The median and slowest
first-token times for the four long requests were 45.2 and 53.5 seconds.

## Approaches

- **Limit the server to fewer lanes.** Useful as an experimental control, but
  loses decode concurrency and delays queued work. It does not meet the goal.
- **Coordinate existing lanes, then optimize the measured bottleneck.**
  Use the existing chunk boundaries to schedule prompt and decode work
  explicitly. Separately reduce avoidable work on the critical path. This is
  the recommended approach: it can improve responsiveness without waiting for
  new CUDA kernels, and it measures throughput across the entire batch.
- **Start with a shared Qwen4 GPU forward across lanes.** Potentially improves
  weight reuse and total throughput. Inkling provides a design reference, but
  Qwen4's recurrent state, sparse attention and speculative verification need
  their own implementation and parity checks. Pursue a measured prototype if
  profiling shows GPU forward work still dominates after smaller changes.

## Stage 1: Schedule prompt and decode work

The paged Qwen4 backend starts one worker per request and joins the workers
before the server admits another batch. Within that batch, add coordination
at existing prefill-chunk and decode/verify boundaries. Test limiting expensive
uncached prefill to one lane at a time; favor getting one prompt to its first
output rather than giving every cold prompt equal progress up front. Once
another lane can decode, give it bounded opportunities between heavy prefill
chunks. Keep prefill moving even when every available decode lane is busy.
A small or mostly cached request should not wait behind an entire long
uncached prompt. Choose chunk sizes and the prefill limit by measurement;
smaller chunks can reduce GPU efficiency.

Each lane keeps ownership of its state. Waiting for permission must never
hold the shared cache or KV pool lock. Check cancellation while waiting and
at step boundaries; release permission and lane resources on completion,
disconnect, error, and unwind. Keep existing API and telemetry semantics.
Moving new requests into a partially drained batch is separate from the
within-batch regression and is out of scope for this stage.

## Stage 2: Reduce time to finish the batch

Profile tokenization, GPU prefill and decode, and the shared prefix-cache
restore/store path separately under one and four requests. In particular,
the paged path currently saves a message-boundary snapshot under a shared
lock before completing prefill. Compare with cache storage disabled as a
diagnostic and with warm prefixes as a regression check. If snapshot work
contributes materially, reduce its critical-path cost while preserving exact
boundary state, memory limits, adapter isolation, and warm-cache reuse.
Do not defer snapshots by holding pointers into mutable lane state. Keep
published snapshots visible to other lanes in the same batch. If publication
timing changes, benchmark overlapping requests that can reuse a prefix as
well as a warm next batch; a cold-prompt speedup should not come from losing
useful cache hits.

If GPU prefill still dominates, prototype sharing GPU work across Qwen4
lanes. Target the dominant prefill operations independently of any shared
decode work: decode-only acceleration is unlikely to move the total much in
the cold 12K case. Use the existing Inkling batched path as a reference for
separating shared weight operations from sequence-local state; keep the
current Qwen4 path as the reference and fallback until a shared path shows
an end-to-end gain and matches its outputs.

## Validation and decisions

Run on the same GB10 with the same model, drafter, context, sampling, output
limits, and cache configuration as the baseline. Repeat after warming the
CUDA graphs, and verify that the cold workload still records zero cached
tokens. Cover one and four short prompts, one and four cold long prompts,
three long and one short request in the same batch, and repeated long
prompts with verified shared-prefix hits. Report per-request first-token
latency, streaming gaps after first output, time until all requests complete,
end-to-end throughput, and cache hits.

- Stage 1: materially improve time to the first answer and reduce mixed-load
  streaming stalls. Reject material regressions in the median or slowest
  first-token latency, time to finish the four-long-request batch, or the
  single-request baseline.
- Combined work: demonstrate both responsiveness gains and a repeatable
  reduction in the four-long-request batch finish time, relative to a
  freshly repeated baseline. Resolve thresholds using observed run-to-run
  variance before judging the candidate results.
- Require greedy token parity and exact sampled token parity for the same
  request and seed with speculation held fixed. Keep the existing path for
  cases a new path cannot reproduce. Require equivalent HTTP/SSE completion
  and usage, exact prefix-cache reuse, and disconnect isolation. Compare
  base-model and mixed-LoRA lanes, with speculation on and off, when changes
  touch shared GPU work.

Benchmark on an isolated loopback instance, with no competing GPU tasks.
Stop the benchmark instance when measurement finishes.

### Reproducing the baseline

The original release binary was built at
`cce1f3ccc80c2bae806db350ea7f4cfa800bde85` with
`cargo build --release -p bare-cli --bin bare --locked`. The target model
snapshot was `RadixArk/Qwen4-35B-A3B-NVFP4` at
`7d83fac3c8f038eebf69d6373e332853fb5001a7`, and the local drafter was
`$HOME/qwen4/Qwen4-35B-A3B-Dflash2`. The original invocation was:

```sh
target/release/bare serve "$model_snapshot" --host 127.0.0.1 --port 8080 \
  --batch-lanes 4 --max-seq-len 32768 --fp8-dense \
  --drafter "$HOME/qwen4/Qwen4-35B-A3B-Dflash2"
```

The benchmark sends one user message per request to `/v1/chat/completions`
with `temperature: 0`, `reasoning_effort: "none"`, `stream: true`, and
`stream_options: {"include_usage": true}`. Use `max_completion_tokens: 384`
for short prompts and `256` for long prompts. The user message starts with
`Run <unique 8-digit hex tag>. Ignore this benchmark label in your reply.`
and a newline. Long prompts insert
`Background notes for the catalog migration:` and a newline, then 480
newline-separated records numbered `0000` to `0479` in this format:
`Record 0000: shelf audit completed, title metadata checked, inventory checksum pending. No patron data retained.`
Follow the records with two newlines. Both workloads end with this instruction:

> Write an extensive, numbered operations guide for a small library migrating
> its catalog to a new database. Include at least 75 distinct concrete steps
> with detailed explanations. Keep writing until the output limit; do not conclude early.

Open the HTTP connections before releasing a common start barrier. Time the
first non-empty output and SSE `[DONE]`, and poll `/telemetry/v1` once a
second. Verify that the four-request wave reaches four active requests,
each completion reaches its token limit, and the total matches telemetry.
Use a fixed list of distinct tags for the repeated baseline and candidate
runs, resetting the server between variants to avoid cross-run cache hits.
The original harness and timings are in `/tmp/opencode/bare-monitor-four-lane-bench.py`
and `/tmp/opencode/bare-monitor-bench-{short1,short4,long1,long4}.json`.
