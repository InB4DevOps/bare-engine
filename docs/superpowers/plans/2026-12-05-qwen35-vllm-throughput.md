# Match compiled vLLM throughput at 8k and 16k on GB10

The measured comparison is batch one, the pinned Qwen3.8-27B NVFP4 target and
BF16 DFlash2, seven draft candidates, pre-tokenized inputs, no reusable prefix,
256 emitted IDs, and 255 timed after the first. Keep the 64 GB cap for Bare.
Measure prefill through the first token; exclude model loading and warmup.
Use three alternating before/after pairs for the final candidate and compare
all IDs and Bare's accepted/proposed counters. Record every A/B optimization
in its own commit; revert rejected variants without deleting their results.

| Prompt | Compiled vLLM prefill | Compiled vLLM decode |
|---|---:|---:|
| 8,192 | 2.954 s | 65.49 tok/s |
| 16,384 | 6.425 s | 64.75 tok/s |

Same-checkpoint vLLM and prompt/output JSONs: `/tmp/opencode/qwen-review-bench/`.
Paired runner and results: `/tmp/opencode/nvfp4-8k-next.h0i2W6/`.

| Experiment | Observation | Decision |
|---|---|---|
| `08d1324`, shared gate/up activation | Prefill improved; decode won 4/9 pairs | Retain fusion, change verifier geometry |
| `7b3496b`, transposed verifier | 9/9 8k pairs faster in both phases; 16k 45.35 s and 45.72 tok/s vs 47.56 s and 45.32 | Retain |
| `11af561`, 512-token chunk | 8k 18.68 → 16.54 s, 16k 45.39 → 40.50 s | Retain |
| `421c76c`, MMA grouped attention | Same output IDs, 16k acceptance changed to 222/224 | Reverted (`4cdedce`) |
| `30c8d2a`, batch draft vocabulary projection | 8k 48.53 → 60.13 tok/s, 16k 45.65 → 56.34 | Retain |
| `1036bb3`, reuse verified winners/logits | 8k 60.01 → 61.24 tok/s, 16k 56.34 → 57.03 | Retain |
| `3aef0e9`, device argmax on unpadded vocabulary | 8k 61.20 → 62.20 tok/s, 16k 56.87 → 58.20 | Retain |
| `eaf847b`, double-buffered FP8 prefill | 8k FP8 kernel time 6.460 → 1.452 s | Retain |
| `062464e`, triple-buffered FP8 prefill | 8k FP8 kernel time 1.452 → 1.295 s; exact BF16/F32 probe across seven shapes | Retain |
| `b07709a`, 64-row NVFP4 tiles | 3 pairs: gate/up and down together 4.540 → 1.417 s at 8k; total prefill 16.550 → 13.480 s / 40.536 → 34.356 s | Retain |
| `d87c1d2`, graph replay for eight verifier rows | 62.30 → 63.03 tok/s at 8k, 58.32 → 58.99 at 16k | Retain |
| `9a91697`, eight-row BF16 draft projections | 2 pairs: 62.17 → 64.32 tok/s at 8k, 57.85 → 59.38 at 16k | Retain |
| `8961527`, `8ed9a19`, FP8 verifier loads and prefill stores | 3 pairs: 8k FP8 prefill 1.295 → 1.109 s; decode 59.77 → 60.31 / 56.19 → 56.80 tok/s | Retain |
| `5edc51a`, vector NVFP4 quantization | 2 pairs: 7.101 → 7.079 s at 8k, no repeatable 16k gain | Reverted (`598272c`) |
| `ca874c2`, fused post-attention norm and NVFP4 quantization | 2 pairs: 6.922 → 6.892 s / 19.341 → 19.275 s | Retain |
| `86211e6`, tiled long attention with FP32 softmax | 2 integrated pairs: 8k 6.882 → 4.391 s; 16k 19.249 → 9.623 s | Retain |
| `85d6c8a`, `2bba780`, GDN recurrence and gate projections | 1 pair: 7.146 → 6.552 s at 8k, 19.927 → 18.742 s at 16k. Mixed-chunk outputs and final FP32 state bit-identical | Retain |
| `9fbd6d4`, FP16 value MMA with FP32 softmax | 0.340 s / 1.240 s isolated attention; exact IDs, acceptance and pinned model parity | Integrate for matched measurement |

These rows compare each experiment with its own baseline; their gains cannot
be added. The target is a single integrated binary meeting all four thresholds.

### Integrated measurement: `19b54b2`

Three alternating pairs against `5406b42`. Every run emitted the same 256 IDs
as both references, with 255 timed and 223/223 draft acceptance.

| Prompt | Before prefill → after median (range), s | Before decode → after median (range), tok/s |
|---:|---|---|
| 8,192 | 4.394 → 3.649 (3.623–3.654) | 66.52 → 66.64 (66.51–67.15) |
| 16,384 | 9.657 → 8.005 (7.968–8.007) | 62.67 → 63.72 (63.53–63.72) |

8k decode cleared the vLLM reference in all three pairs. Prefill still needs
0.695 s at 8k and 1.580 s at 16k; 16k decode needs another 1.03 tok/s.
Raw results: `19b54b2-ab/` under the paired-runner directory above.

| Follow-up | A/B result (8k / 16k) | Decision |
|---|---|---|
| `29406aa`, increase chunk from 2,048 to 8,192 rows | Prefill 3.651 → 5.644 s / 7.961 → 11.879 s | Reverted (`cda084e`) |
| `41c2893`, decrease chunk from 2,048 to 1,024 rows | Prefill 3.668 → 3.689 s / 7.993 → 8.228 s | Reverted (`db30386`) |
| `9cc9f87`, distribute verifier attention values across four warps | On the 8,192-row chunk build, decode 67.22 → 68.00 / 63.72 → 64.80 tok/s | Retain; confirmation below |
| `6e0f376`, quantize SwiGLU in the NVFP4 gate/up epilogue | Prefill 3.677 → 3.541 s / 7.985 → 7.764 s; all packed values and scales matched the separate quantizer at 512 and 2,048 rows | Retain |

Each follow-up above used one paired end-to-end run per length, with 256
matching IDs and 223/223 draft acceptance.

With the retained 2,048-row chunk, three alternating pairs against `19b54b2`
confirmed both decode targets on `cda084e`:

| Prompt | Before → after median decode (candidate range), tok/s | Candidate median prefill, s |
|---:|---|---:|
| 8,192 | 67.36 → 68.06 (67.85–68.14) | 3.650 |
| 16,384 | 63.94 → 65.29 (65.28–65.35) | 7.970 |

Every candidate run exceeded the compiled vLLM decode reference and matched
all IDs and 223/223 acceptance. Neither prefill median reached vLLM.
Raw results: `verify-values-2048-ab/`.

### Subsequent prefill trials

| Candidate | Immediate baseline | 8k prefill, s | 16k prefill, s | Decision |
|---|---|---:|---:|---|
| `1e9840e`, quantize the normalized recurrent output | `f94fd3e` | 3.557 → 3.525 | 7.780 → 7.706 | Retain |
| `f9d52c8`, process full attention in 512-row tiles inside 2,048-row projection batches | `1e9840e` | 3.526 → 3.438 | 7.735 → 7.391 | Retain |
| `4fd74d2`, visit all recurrent gate channels before advancing the activation tile | `1e9840e` | 3.536 → 3.570 | 7.709 → 7.686 | Reverted (`1bb1224`) |
| `9613046`, pack KV once across the 512-row tiles | `0cafaba` (isolated attention tiles) | 3.489 → 3.588 | 7.538 → 8.114 | Reverted (`4966f34`) |
| `8f6df38`, normalize recurrent Q/K during causal convolution | `f9d52c8` | 3.433 → 3.427 | 7.378 → 7.422 | Reverted (`4e34e8a`) |
| `d110ddf`, fill final-layer KV for all rows, evaluate only the last needed output | `f9d52c8` | 3.440 → 3.369 | 7.330 → 7.217 | Retain (`4524319`) |
| `0cdc341`, reduce attention query tiles from 512 to 256 rows | `f9d52c8` | 3.451 → 3.482 | 7.343 → 7.494 | Reverted (`4205527`) |

One matched pair per length and candidate. The integrated `f9d52c8` binary
decoded at 67.83 and 65.05 tok/s. All runs preserved 256 IDs and 223/223
acceptance. Its remaining prefill gaps were 0.484 s and 0.966 s.

Final-layer pruning decoded at 68.02 / 65.11 tok/s, matching all IDs and
223/223 acceptance. A separate 2,176-token nonrepeating input exercised both
the cache-only and last-row paths: its entire prompt logits vector and the
logits after a continuation token matched the ordinary all-row path exactly
(`82d2662`). Raw timings: `final-prompt-row-ab/`.

On the earlier isolated `7b4af8c` baseline, staging FP8 activations with
a tensor map and weights with a contiguous bulk copy reduced three-pair
median prefill from 6.908 to 6.841 s at 8k and 19.337 to 19.245 s at 16k.
All six candidate runs matched 256 IDs and 223/223 draft acceptance.
The [FP8 measurement summary](/tmp/opencode/fp8-2048.J2Felb/summary.txt)
also breaks out GPU time across the seven projection shapes. The integrated
commits are `2f91f3b`, `ec7289c` and `47fab08`; the isolated times above do
not include the subsequent attention or final-layer improvements.

On the integrated final-row baseline, one pair at each length measured:

| Candidate | 8k prefill, s | 16k prefill, s | Candidate decode (8k / 16k), tok/s |
|---|---:|---:|---:|
| `47fab08`, FP8 tensor-map staging | 3.392 → 3.298 | 7.262 → 7.161 | 68.01 / 65.04 |
| `4944a80`, keep FP8 quantizer inputs in registers (independent of tensor-map staging) | 3.393 → 3.380 | 7.249 → 7.179 | 67.67 / 65.09 |

Both experiments matched all 256 IDs and 223/223 acceptance. `47fab08`
still needed 0.344 s / 0.736 s less prefill time to match vLLM. Raw pairs:
`integrated-47fab08-ab/` and `register-quant-ab/`.

Two further candidates preserved the reference IDs and acceptance but lost
at both lengths in one pair each:

| Candidate | Baseline | 8k prefill, s | 16k prefill, s | Revert |
|---|---|---:|---:|---|
| `6e8b786`, pair independent FP32 decay and update lanes | `f9d52c8` | 3.414 → 3.442 | 7.339 → 7.381 | `3500737` |
| `da74bef`, pack and attend two KV heads per launch | `47fab08` | 3.317 → 3.450 | 7.099 → 7.566 | `c0db92e` |

### Where the 16k prefill gap remains

The `47fab08` Nsight trace spans 7.150 s from the first prompt norm through
the vocabulary projection. At 16k, its 448 fused NVFP4 gate/up calls took
1.583 s including SwiGLU and output quantization, and its 448 NVFP4 down
calls took 0.975 s. In the corresponding compiled vLLM profile, the two
block-scaled GEMMs took 1.012 s and 0.541 s, and separate SwiGLU/FP4
quantization took 0.317 s. Comparing those groups gives **2.558 vs 1.870 s**
(0.687 s difference), close to the unprofiled end-to-end gap of 0.736 s.
This identifies the largest remaining opportunity; it is not an end-to-end
prediction. Sources: `profile-47fab08-16k.sqlite` and
`/tmp/opencode/qwen-review-bench/prefill-kernels-vllm-16384.json`.

### Embedding and gate projection trials

* `0ebcf74` gathers prompt embeddings in batches instead of issuing a device
  copy per ID. Against `871bc7e`, one pair measured 3.303 → 3.269 s at 8k and
  7.109 → 6.977 s at 16k; candidate decode was 68.01 / 65.14 tok/s.
* `a77f16e` pairs FP32 instructions across independent GDN gate channels.
  Three alternating pairs against `47fab08` measured median prefill
  3.312 → 3.294 s at 8k (3/3 faster) and 7.086 → 7.043 s at 16k (2/3 faster).
  Candidate median decode was 68.01 / 65.23 tok/s. All 196,608 BF16 gate
  outputs were bit-identical in the 2,048-row probe, which measured
  0.430 → 0.302 ms. Integrated after the embedding change as `cc55dae`.

Every paired run matched all IDs and 223/223 acceptance. Timings above use
different baselines. Raw evidence: `embedding-gather-ab/`,
`integrated-a77f16e-ab/`, and `gates-2048.log`.

The embedding probe compared every BF16 word with a host lookup for 64,
511, 512, 513 and 2,048 rows, including the first and last vocabulary IDs.
All rows matched. The `871bc7e` FP8 quantizer matched 23,068,672 activation
bytes and 4,096 FP32 scales across widths 5,120 and 6,144, including zeros,
subnormals, infinities and NaNs. Workspace Clippy and all six pinned
checkpoint parity tests passed on `871bc7e`.

The isolated quantizer timing did not fully carry over to `47fab08`: in
one pair, `871bc7e` measured 3.314 → 3.325 s at 8k and 7.097 → 7.082 s
at 16k. Raw results: `integrated-871bc7e-ab/`.

Three alternating pairs repeated that comparison with batched embeddings and
paired gate channels. The single-pass quantizer won 3/3 prefill pairs at 8k
but lost 2/3 at 16k, with a larger 16k median regression. Reverted as
`fbfcea7`; the retained crate sources match the measured `32c5809` binary.

| Prompt | Retained prefill median (range), s | Single-pass prefill median, s | Retained decode median (range), tok/s |
|---:|---|---:|---|
| 8,192 | 3.267 (3.263–3.269) | 3.257 | 68.19 (68.16–68.22) |
| 16,384 | 6.967 (6.955–7.024) | 7.011 | 65.20 (65.17–65.26) |

Both binaries matched 256 IDs and 223/223 counters on every run. The retained
medians are 0.313 s and 0.542 s above the prefill targets. `quant-recheck-ab/`
contains the retained build as `before` and `cc55dae` as `after`.

Pairing ordered FP32 dot fragments in recurrent prefill (`79794d3`) preserved
3,145,728 BF16 outputs and 786,432 FP32 state elements bit-for-bit across
mixed chunks. Against `cc55dae`, one pair measured 3.269 → 3.259 s at 8k but
6.977 → 7.045 s at 16k. Reverted in `cac8091`; raw results: `paired-dots-ab/`.

The FP8 MLP epilogue (`18dae1a`) writes SwiGLU products and row scales directly
to down-projection scratch. In one pair against `cc55dae`, prefill measured
3.274 → 3.259 s and 6.988 → 6.981 s; decode reached 67.98 / 65.24 tok/s
with all IDs and counters matched. All 35,651,584 FP8 bytes and 2,048 FP32
scales matched separate SwiGLU and quantization in a 2,048-row probe.
Raw evidence: `swiglu-fp8-ab/`, `swiglu-fp8-probe.cu`.

On `cc55dae`, workspace Clippy with warnings denied, all six DFlash tests
and all six pinned Qwen parity tests passed (`cc55dae-*.log`).

On the retained quantization baseline, three alternating pairs for `2f3cb15`
confirmed only the 8k prefill gain: 3.262 → 3.249 s (2/3 faster), versus
6.982 → 7.034 s at 16k (1/3 faster). All IDs and 223/223 counters matched.
Reverted in `b576abe`, restoring the `fbfcea7` crate sources.
Raw results: `integrated-2f3cb15-ab/`.

### Drafter window and prompt batch size

| Candidate | Baseline | 8k prefill, s | 16k prefill, s | Decision |
|---|---|---:|---:|---|
| `96d7d15`, skip draft KV projections for complete prompt chunks outside the sliding window | `fbfcea7` | 3.270 → 3.228 | 7.012 → 6.996 | Retain |
| `0f2e4ea`, also skip feature captures for those chunks | `96d7d15` | 3.223 → 3.220 | 6.911 → 6.922 | Reverted (`590191e`) |
| `b765a47`, 4,096-row projections with 512-row attention tiles | `96d7d15` | 3.219 → 3.594 | 6.970 → 7.621 | Reverted (`2e95b00`) |

One matched pair per length and variant; every run matched the 256 IDs and
223/223 counters. The `729dd44` regression compares a long append with
incremental appends starting at a nonzero position; the anchor, entire draft
path and candidate lists agree across an unaligned sliding-window boundary.
Raw results: `draft-ctx-window-ab/`, `visible-draft-taps-ab/`, `tiled-4096-ab/`.

Three alternating pairs confirmed `96d7d15` improved prefill in all six
comparisons against `fbfcea7`:

| Prompt | Before → after median prefill (candidate range), s | Candidate median decode (range), tok/s | Remaining prefill gap, s |
|---:|---|---|---:|
| 8,192 | 3.280 → 3.227 (3.209–3.231) | 67.86 (67.67–67.96) | 0.273 |
| 16,384 | 7.036 → 6.944 (6.902–6.953) | 65.13 (65.11–65.16) | 0.519 |

Both decode targets cleared on every candidate run. Both binaries matched
all IDs and 223/223 counters throughout. Raw results: `window-confirmation-ab/`.

Two attention variants were rejected against that baseline:

* `5ad47b4`, paired FP32 rescaling of the attention numerator: baseline and
  candidate release binaries were byte-identical. Directly compiling each
  CUDA source independently also produced identical cubins; no timing
  difference is attributable to this change. Reverted in `de64010`.
* `370ee8b`, skip per-query causal predicates for fully visible key stripes:
  prefill regressed 3.227 → 3.244 s and 6.905 → 7.030 s in one pair per length;
  16k decode fell from 64.99 to 64.55 tok/s. All IDs and counters matched.
  Reverted in `ee4c586`. Raw results: `causal-boundary-ab/`.

Reducing the recurrent loop unroll factor from eight to two (`8ff95f4`)
preserved all 3,145,728 recurrent outputs and 786,432 state elements across
mixed chunks. One pair against `96d7d15` measured 3.229 → 3.214 s at 8k
and 6.882 → 6.931 s at 16k. Reverted in `aacebc3`.

The retained sliding-window build with its regression test (`729dd44`)
passed workspace Clippy with warnings denied, all seven DFlash tests, and
all six pinned Qwen parity tests. Logs: `window-{clippy,flash,parity}.log`.

The retained 8k profile (`profile-96d7d15-8k.sqlite`) measured 0.791 s
in the fused NVFP4 gate/up projection and 0.484 s in the down projection.
Grouping four down-projection channel tiles together (`a916aa5`) appeared
to save 27/81 ms in an initial 8k/16k pair. Three alternating pairs did not
reproduce the gain: median prefill was 3.228 → 3.241 s and 6.882 → 6.881 s,
with only one faster candidate run per length. All IDs and counters matched.
Reverted in `18c1628`. Raw results: `down-group4-ab/`, `down-group4-confirm/`.

Four additional independent NVFP4 trials against `96d7d15` regressed prefill
in one pair at each length. All output IDs and 223/223 counters matched.

| Candidate | 8k prefill, s | 16k prefill, s | Revert |
|---|---:|---:|---|
| `93951c5`, visit gate/up tiles in 512-channel groups | 3.217 → 3.236 | 6.885 → 6.971 | `d01af69` |
| `5842f0c`, consume weight fragments across rows before advancing K | 3.225 → 3.271 | 7.083 → 7.105 | `e66531f` |
| `e392b98`, target four resident blocks per multiprocessor | 3.254 → 4.431 | 6.887 → 9.223 | `b857673` |
| `d0be54e`, use 32-byte loads for aligned NVFP4 weight stripes | 3.234 → 3.240 | 6.881 → 6.911 | `089bbd5` |

With the four-block launch bounds, the compiler used 128 registers and a
200-byte stack frame for each projection kernel, versus 164–167 registers
and no stack frame in the retained kernels.

`370963e` split the down-projection tile across two four-warp row groups,
reducing register use from 164 to 114 without a stack frame. Three-pair
prefill medians were 3.326 → 3.242 s and 6.914 → 6.902 s; two 8k baseline
runs also had depressed decode rates (65.64 and 66.72 tok/s). The direct
kernel check matched every BF16 word, but the improvement was shape-specific:
0.720 → 0.587 ms at 512 rows, **2.061 → 2.203 ms at the actual 2,048-row
prompt shape**. Did not integrate; reverted in `c215d50`. Raw results:
`down-row-warps-confirm/`, `down-rows-probe.cu`.

### Native NVFP4 tensor-map projections

On the `47fab08` baseline, `0f1e49e` changed how long prompt projections
load their inputs and reused the quantized SwiGLU epilogue. At 2,048 rows
the direct gate/up comparison was 3.487 → 2.632 ms; down was 2.090 → 1.426 ms.
Packed values and scales and BF16 down outputs matched byte-for-byte at both
512 and 2,048 rows (`/tmp/opencode/nvfp4-next.4hgUAe/quant-compare.log`).

In the matched 16k profile, 448 calls to each kernel took 1.181942 s for
gate/up and 0.658417 s for down (`integrated-16k-trace.sqlite` in the same
directory). Combined time fell from 2.558 to 1.840 s, compared with 1.870 s
for vLLM's corresponding GEMMs and SwiGLU/FP4. These are kernel intervals;
the full-generation comparison on the sliding-window baseline uses `49942e0`.

In one unprofiled release pair against `47fab08`, `0f1e49e` cut 8k prefill
from 3.327 to 2.967 s and 16k from 7.107 to 6.396 s. Candidate decode was
67.895 and 65.067 tok/s. All four outputs matched both 256-ID references
and had 223/223 counters. The candidate missed vLLM by 13 ms on 8k prefill
and beat it by 29 ms on 16k prefill. Evidence: `integrated-pairs.log` next
to the matched trace. This pair predates the sliding-window integration.

### Confirmed result on the integrated runtime

`49942e0` combines DFlash2 window pruning with the native NVFP4 tensor-map
projections. Three alternating pairs against `96d7d15` under the GPU lock
used one candidate executable (SHA-256 `2558265a0f96021ef8cf4f016cce7a732588f89a9ff6bbeafa6020cbb5781128`).

| Prompt | Before → after median prefill, s | vLLM prefill, s | Before → after median decode, tok/s | vLLM decode, tok/s |
|---:|---:|---:|---:|---:|
| 8,192 | 3.229326 → 2.863671 | 2.953719 | 67.9904 → 67.9433 | 65.4916 |
| 16,384 | 6.914445 → 6.167918 | 6.425034 | 65.1314 → 65.1303 | 64.7525 |

Every candidate run beat its matched vLLM reference on both metrics. All
twelve runs reproduced all 256 reference IDs and 223/223 accepted/proposed.
Raw generation results: `integrated-49942e0-ab/`.

The release workspace suite passed (147 passed, 56 ignored by default).
Workspace Clippy passed with warnings denied. The seven DFlash tests ran
separately with ignored tests enabled and all passed. `5e03ed5` extends
the projection comparisons through all 2,048 rows, including BF16 outputs
and packed SwiGLU scale bytes. All six projection tests passed on GB10,
and the release benchmark executable remained byte-identical.
All six pinned Qwen model-parity tests also passed with none ignored
(`tma-window-parity.log`).
