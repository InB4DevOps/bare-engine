# Qwen4 Concurrent Prefill Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reduce first-token latency and time to finish four concurrent Qwen4 requests on one GB10.

**Architecture:** Keep per-request lane state and the existing Qwen4 GPU paths. First establish a reproducible baseline and add in-batch coordination at the existing prefill and decode boundaries. Use a phase breakdown and isolated cache A/B to choose the highest-impact throughput change; do not make a new GPU implementation the default on the strength of a kernel benchmark alone.

**Tech Stack:** Rust 1.100.1, Rust threads and synchronization, CUDA 13 on NVIDIA GB10, Python 3 standard library for HTTP/SSE measurements.

**Spec:** `docs/superpowers/specs/2026-12-11-qwen4-concurrent-prefill-design.md`

## Global Constraints

- Keep four serving lanes, preserve generation semantics, and retain the current prefix cache and speculative decoding behavior.
- Require greedy token parity and exact sampled token parity for the same request and seed with speculation held fixed.
- Preserve HTTP/SSE completion and usage, exact prefix-cache reuse, and disconnect isolation. Keep existing API and telemetry semantics.
- Do not hold the shared cache or KV pool lock while waiting for scheduling permission, and do not defer snapshots by holding pointers into mutable lane state.
- Benchmark on isolated loopback with no competing GPU tasks. Reuse the same target, drafter, context, sampling, output limits, and cache configuration for comparisons. Stop benchmark instances at completion.
- Partial-batch refill is outside this plan. A stage that only improves the earliest response cannot be reported as meeting the combined goal.

## Review Focus

- A short or mostly cached request arrives in the same batch as several cold 12K prompts: it must get a turn between chunks.
- A waiting client disconnects while another lane is still on the GPU: its queued work must retire without launching another chunk or failing a peer.
- Long and decode-ready lanes remain runnable together: neither may starve under sustained work.
- A worker errors or unwinds while using a permit: the surviving lanes must continue, and the next batch must not inherit stale permits or state.
- A peer requests a shared prefix or another LoRA adapter: a published snapshot is visible within the same batch and must never cross adapter boundaries.

## Execution notes

- The unchanged reference is `cce1f3c`. The benchmark runs on loopback `18080`
  with the documented target and drafter, and takes the GPU lock while serving.
- In an alternating cache A/B with the same four cold 12,093-token requests,
  the default RAM cache finished in 64.06 s and 64.83 s; a zero RAM cache
  budget finished in 53.25 s and 53.38 s. All four requests remained cold in
  each trial. The earliest first token ranged from 33.86 s to 41.14 s with
  caching enabled, so a modest change to first-token latency is inconclusive.
- The candidate keeps the message-boundary checkpoint and the same prefill
  geometry. It coalesces physically adjacent KV checkpoint pages and captures
  host snapshot segments on the lane's CUDA stream. The scheduler has a
  reference-path switch, `BARE_QWEN4_PREFILL_SCHEDULE=0`, for isolated A/B.
- Three unchanged reference trials put the cold four-way batch at
  29.91–43.67 s to first output, 52.60–54.02 s to the slowest first output,
  and 63.03–64.58 s to finish. For acceptance, look for a median first output
  under 29 s, no increase of more than 2 s over the slowest or median
  reference TTFT ranges, and median completion under 62 s. For mixed load,
  the median of the longest streaming gaps must improve on the reference
  (6.36 s). Allow up to 5% regression for the single-request workloads.
- The scheduled, coalesced-copy trial improved median earliest/median/slowest
  TTFT from 40.98/45.49/53.89 s to 12.61/32.07/51.60 s, but the batch
  finish improved only from 64.44 s to 62.68 s. The direct RAM capture
  trial removes the device staging allocation and paged-to-contiguous copy
  for checkpoints that are not spilled to SSD.
- Direct RAM capture with one heavy lane measured 12.41/31.86/51.47 s
  earliest/median/slowest cold TTFT, 6.33 s cold max stream gap, and
  62.57 s to finish. Mixed max gap was 6.42 s versus 6.36 s. Single-request,
  short four-way, and warm four-way completion differed by less than 0.1 s
  at the median. Retain the acceptance thresholds and compare a two-heavy
  limit at the same chunk boundaries.
- With the same direct RAM capture binary and scheduling disabled, cold
  completion was 61.37 s (59.88–61.42 s across three runs), cold TTFT was
  38.00/43.35/49.75 s, and the mixed max gap was 5.82 s. All waves processed
  four cold requests and 1,024 completion tokens. Direct capture clears the
  finish-time target on its own; scheduling must deliver the earlier first
  answer without giving up that improvement.
- The reviewed binary passed 240 workspace tests (14 ignored) and Clippy.
  A native four-lane probe using the benchmark model and DFlash2 compared
  32 token IDs per lane for two greedy and two fixed-seed sampled requests.
  The one-heavy policy matched the independent-lane path exactly for cold
  and RAM-restored prompts longer than one prefill chunk.
  The same eight traces also matched a separate build of unchanged `cce1f3c`.
- A one-trial diagnostic with direct capture compiled in and the RAM cache
  disabled finished long/4 in 50.97 s (first output 9.72 s), and mixed/4 in
  41.43 s (longest gap 3.40 s). This leaves a material cache-path cost under
  scheduling. The next cache experiment uses a registered host buffer and a
  single synchronization on the lane stream, preserving the existing packed
  checkpoint contents and publication boundary.
- Two heavy lanes at the existing chunk boundaries produced first output in
  22.48 s and finished in 62.74 s. The longest mixed gap rose to 9.11 s.
  Drop the two-heavy limit: it did not reduce finish time and made streaming
  less regular.
- Wall-clock spans on the one-heavy, direct-page build found 38.93 s of
  prefill and 11.04 s of nonoverlapping checkpoint stores in the cold four-way
  run. Each store took 2.65–2.95 s, and prompt preparation and lane startup
  took about 0.05 s combined. The solo run took 9.70 s for prefill, 3.16 s to
  store, and 4.25 s to decode. Decode wall time overlaps other lanes' GPU
  work and includes waiting for permits, so it is not added to four-way
  prefill and store totals.
- The unchanged reference CUDA trace (`/tmp/opencode/qwen4-prefill-trace-reference-on/cold4.nsys-rep`)
  showed 80 pageable device-to-host copies of the 12,088-row K/V regions
  consuming 7.99 s of GPU copy time, and 120 pageable copies of 2 MiB SSM
  regions consuming 2.32 s. The complete device-to-device checkpoint staging
  spent only 0.019 s on the GPU. Target the pageable copies before changing
  the target forward pass.
- The registered-host prototype retained RAM caching and finished all four
  long requests in 51.22 s, with a 3.44 s longest gap in the mixed wave.
  The 316 MiB checkpoints took 0.17–0.18 s each, including buffer
  registration, the GPU gather, unpacking into the existing RAM snapshot,
  and buffer release. Keep a pageable fallback if registration cannot
  be established, and count the page-rounded scratch against the host
  memory budget. The registered gather preserves the packed bytes and
  publishes at the existing turn boundary.
- The integrated build before final review repeated the gain across all
  three runs. Cold four-way TTFT was 9.90/25.04/40.34 s and finish time was
  51.52 s (51.44–51.58 s). Mixed longest-gap median was 3.43 s and mixed
  completion was 41.57 s. Cold waves had no hits; each warm request reused
  12,088 tokens, matching the reference.
- Final review reproduced a cancellation race during permit handoff and
  found that failures could bypass CUDA completion before freeing transfer
  buffers or retrying a restore. Check cancellation after gaining a permit
  and the cache lock. Drain transfers on submission errors and unwinds,
  retain their staging if the drain fails, and block cold reset on a lane
  with unconfirmed restore uploads.
- The reviewed source passed 245 workspace tests (14 ignored) and Clippy.
  The new regression coverage forces a disconnect during permit handoff,
  failure after a CUDA copy was queued, a failed synchronization, an
  unwind during submission, and a partial restore failure.

### Benchmark repeat settings

The reference and final matrices use the launch flags from the design, with
loopback port `18080`, the default RAM cache budget, and no SSD tier. Run
`scripts/bench_qwen4_concurrency.py --url http://127.0.0.1:18080` with a
four-short warmup (`--first-trial 512 --repeats 1`), then three repeats per
row below. Use a fresh server for each binary. The warm workload primes each
prefix before measuring the simultaneous requests.

| `--workload` | `--concurrency` | `--first-trial` |
|---|---:|---:|
| `long` | 4 | 0 |
| `mixed` | 4 | 16 |
| `long` | 1 | 32 |
| `short` | 4 | 48 |
| `short` | 1 | 64 |
| `warm` | 4 | 80 |

### Reviewed benchmark results

Each cell is the median across three waves. TTFT is the earliest, median, and
slowest request within a wave; the gap is the longest between nonempty SSE
deltas in that wave. Throughput counts completion tokens from request start
through the last SSE `[DONE]`.

| Workload | TTFT, reference → reviewed (s) | Longest gap (s) | All done (s) | Output tok/s |
|---|---|---|---|---|
| Cold long, four | 40.98/45.49/53.89 → 9.89/25.02/40.32 | 6.50 → 3.44 | 64.44 → 51.52 | 15.89 → 19.88 |
| Mixed, four | 1.37/37.66/42.04 → 0.20/15.26/30.48 | 6.36 → 3.41 | 52.38 → 41.41 | 19.55 → 24.73 |
| Cold long, one | 12.36 → 9.84 | 0.09 → 0.09 | 16.41 → 13.93 | 15.60 → 18.38 |
| Cold short, four | 1.51/2.24/3.08 → 0.36/0.57/0.82 | 1.41 → 0.28 | 20.09 → 17.75 | 76.45 → 86.54 |
| Cold short, one | 0.77 → 0.21 | 0.08 → 0.09 | 6.60 → 6.13 | 58.22 → 62.64 |
| Warm long, four | 0.22/0.47/0.76 → 0.20/0.40/0.73 | 0.37 → 0.32 | 12.65 → 12.56 | 80.93 → 81.54 |

The cold four-way completion times were 51.52, 51.72, and 51.33 s. All
36 measured waves across the reference and reviewed suites matched the
expected prompt lengths, SSE completions and telemetry totals. All cold
requests had zero cached tokens and all warm requests reused 12,088 tokens.
The native DFlash2 probe matched all 256 generated token IDs from
`cce1f3c` for cold and warm runs with greedy and fixed-seed sampling.
Raw reports are in `/tmp/opencode/qwen4-prefill-baseline` and
`/tmp/opencode/qwen4-prefill-verified`.

The final source binds the CUDA context before checking the failed-restore
gate so cleanup still has a current context. A release smoke run reproduced
the cold four-way finish time (51.50 s) and the mixed gap (3.44 s), and its
native token trace matched the reference again. The loopback server was stopped
and ports `18080` and `8080` had no listeners.

---

### Task 1: Reproduce and partition the baseline

**Files:** `scripts/bench_qwen4_concurrency.py` (benchmark fixture); `crates/bare-model/src/qwen4_batch.rs` (temporary diagnostic spans only if required).

**Interfaces:** Provide `run_wave(base_url: str, workload: str, concurrency: int, trial: int) -> dict` and a CLI accepting `--url`, `--workload short|long|mixed|warm`, `--concurrency`, `--repeats`, and `--output`. The result records per-stream TTFT and the longest gap between non-empty deltas, prompt/cached/completion tokens, latest `[DONE]`, and the sampled telemetry delta timeline. The start barrier runs after all connections are open. Use the specified fixture from the design, with distinct repeatable tags for cold requests and a preceding prime turn with the same prefix for warm measurements.

- [x] Port the original temporary benchmark captured in the spec. Verify four simultaneous active requests, 1,024 completion tokens, exactly matching telemetry, all `[DONE]`, and zero cold cache hits. For a warm wave require at least one verified cache hit; exclude the prime turn from wave timings.
- [x] Use the unchanged `cce1f3c` release binary and launch settings in the spec with port `18080`. Warm the four lanes, then record three repeats of one and four short, one and four cold long, mixed, and warm workloads. Record baseline variance and acceptance tolerances.
- [x] Compare cold four-way runs with the default cache budget and with `--prefix-cache-ram-percent 0` and no SSD tier. Use separate instances; changing the RAM cache budget is a diagnostic only. Attribute time to prompt preparation, lane start/restore, prefill, snapshot capture/store, and decode using CUDA traces and local scoped wall-clock measurements as needed. Keep instrumentation outside production unless a later task explicitly needs it. Record time spent on the critical path and the cache-disabled delta, not the sum of overlapping per-lane timings.
- [x] Verify `scripts/bench_qwen4_concurrency.py --help` and archive the launch command, revision, timings, and tolerance decisions with the benchmark runs. Commit the harness separately.

### Task 2: Implement and integrate in-batch scheduling

**Files:** `crates/bare-model/src/qwen4_batch.rs` (coordinator and lane integration, with private `qwen4_batch/schedule.rs` if needed); `crates/bare-cli/src/qwen4_cli.rs` (cancellation wiring).

**Interfaces:** Preserve existing `serve_batch` and `serve_batch_with_completion` signatures. Add `serve_batch_with_cancellation<T: Send>(&mut self, jobs: Vec<Qwen4ServeJob<'_>>, is_cancelled: impl Fn(usize) -> bool + Sync, on_complete: impl Fn(usize, Result<Qwen4ServingStats, String>) -> T + Sync) -> Result<Vec<T>, String>`. Existing entry points can delegate with `|_| false`; the HTTP entry point uses `indices[index]` and the existing `BatchRequest::is_cancelled`. Inside the batch, use `LaneSchedule::new(lanes: usize)`, `acquire(&self, lane: usize, work: LaneWork, is_cancelled: &dyn Fn() -> bool) -> Option<LanePermit<'_>>`, and `finish_prefill(&self, lane: usize)`. `LaneWork` distinguishes `HeavyPrefill` from `Interactive` (short prefill or a single decode/verify step). The permit is scoped to the GPU work and returns its slot on drop.

- [x] Add scheduler tests for a bounded interactive round between heavy chunks, cancellation of a waiting lane, and a worker unwinding while holding a turn. Verify they fail before implementation and pass with the coordinator.
- [x] Implement the coordinator with one in-flight heavy chunk, FIFO among lanes awaiting the long-prefill turn, and an interactive round between heavy chunks when both classes have work. When no heavy work is pending, allow interactive lanes to run concurrently. Classify requests by uncached suffix length after restore; start with `> MAX_PREFILL_B` as heavy. Use bounded cancellation checks while blocked and guarantee that ending an owner lane clears its turn even before normal `finish_prefill`.
- [x] Acquire before each existing `MAX_PREFILL_B` chunk and once per decode/verify-and-commit iteration. Preserve the existing split at the message boundary and the existing within-slice chunk sizes. Do not retain permits across cache locks, and keep independently generated events and result ordering. Skip coordination for one actual job. Use the existing HTTP cancellation flag without changing `BatchRequest` or the wire events.
- [x] Add `qwen4_batch_cancel_waiting_lane_keeps_peers_running` with scripted lanes: assert the cancelled lane runs no deferred GPU-equivalent step, peers finish, and a subsequent batch can reuse the lanes. In `qwen4_batch_mixed_adapters_share_cache_without_contamination`, synchronize the readers after the writer publishes while the batch is still running, then assert that the same-adapter reader gets the expected cached-token count and a different-adapter reader gets zero. Extend lane parity coverage to compare greedy and fixed-seed sampled output on the scheduled and reference paths. Run the model and server tests in the GPU-locked workspace suite; require pass and no hang.

### Task 3: Verify responsiveness and select the throughput implementation

**Files:** Benchmark fixture from Task 1 and the Task 2 candidate.

- [x] On the same pinned fixture, measure the Task 2 candidate against the frozen baseline. Accept the scheduling change when it improves first response and mixed-load streaming gaps without materially worsening median or slowest TTFT, cold-batch finish time, or single-request performance. The pageable one-heavy and two-heavy policies both missed acceptance; select one-heavy with the measured registered transfer path.
- [x] Measure the remaining critical path with the same phase breakdown as Task 1. If cache work dominates, scope the throughput implementation to the exact-boundary capture/store path in `crates/bare-model/src/qwen4_batch.rs` and `crates/bare-model/src/qwen4_cache.rs`; retain a same-batch overlapping-prefix test that compares cache hits and tokens with the reference. If GPU prefill dominates, scope the throughput implementation to the most expensive shareable Qwen4 prefill operations in `crates/bare-model/src/qwen4_cuda_backend.rs` and their lane interface; use the existing paged path and Inkling reference to test state isolation and output parity. Write the throughput implementation plan against the measured operation and budget, rather than choosing an unprofiled optimization here.
- [x] After that throughput change, repeat the full matrix on GB10. Success requires a repeatable reduction in time to complete all four uncached requests at the full cache configuration as well as the responsiveness improvements. Run `flock /tmp/bare-gpu.lock cargo test --workspace --lib --bins --locked` and `cargo clippy --workspace --all-targets --locked -- -D warnings` with the pinned toolchain. Verify the benchmark listener is stopped afterward.
