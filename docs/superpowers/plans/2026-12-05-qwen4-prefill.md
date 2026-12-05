# RadixArk GB10 parity and prefill

Use the pinned RadixArk snapshot and the existing single-request engine.

1. Compare all 40 layer boundaries on the 46 input IDs from case 1. Replay
   intermediate operators on their *own* captured inputs to distinguish a
   local discrepancy from differences propagated from earlier layers.
2. Compare 125 fixed positions (13 prompts) with no speculation or prefix
   reuse. Control recurrent state and check the actual arithmetic used for
   KV and expert projections, independently of the cache storage dtype.
3. Keep the tokenwise path for decode and comparison. Tile prefill across
   tokens, in causal order within each layer. Batch the routed gate/up and
   down projections across selected experts and tokens, keeping the
   quantized activations and SwiGLU intermediates on device. Compare every
   final logit to the tokenwise path across tile boundaries and after reset.
   Repeat the fixed 8192+128 benchmark, teacher forcing, and streaming.

## Layer trace

On the last prompt token BARE's logits for `4` and `**` were 22.625 and
22.5. In an eager SGLang BF16-cache run the five successive relative L2
errors (attention input/output, FFN input/output, block output) in layer 0
were 0.00250, 0.00578, 0.00781, **0.04263**, 0.03299. In layer 3 (first
QSA) they were 0.07874, 0.10682, 0.08452, 0.16374, 0.05638. Final
block-output error was 0.47887. These are accumulated trajectory differences,
not per-operator errors on identical inputs.

* SGLang resolved `auto` MoE to **Marlin**, with BF16 activations. BARE uses
  the checkpoint's static W4A4 recipe. On each engine's own layer-0 FFN
  input, an independent PyTorch W4A4 replay had 0.00327 relative error
  against BARE and 0.04362 against SGLang. W4A16 replay had errors 0.03584
  and 0.02464, respectively. Neither replay reproduces Marlin bit-for-bit.
* SGLang applies `_kv_fp4_round_trip` before its BF16 cache write. On
  SGLang's layer-3 input, including that operation reduced the attention
  replay error from 0.07472 to 0.00586. BARE's replay using its BF16 RoPE
  and unquantized KV had error 0.00068; adding FP4 raised it to 0.07591.
* In the **same running BF16-state server**, bypassing only that KV
  round-trip switched the math guess from `**` (ahead of `4` by 1.875
  logits) to `4` (ahead by 0.125). The latter matches BARE's ranking and
  margin. This is a causal control for this prompt, not general token parity.
  Keep the checkpoint's unquantized KV and W4A4 rather than imitating a
  GB10-specific reference backend.

## Broader quality check

`crates/bare-model/tests/fixtures/qwen4/sglang-gb10-broad.json` contains the
input IDs, forced continuations and reference predictions. It includes the
three short original prompts and ten additional prompts spanning prose,
arithmetic, code, SQL, German and Japanese. Each scored prediction is from
the last-token logits at a fresh prefix. In a preliminary run SGLang's
unscored request and scored request disagreed; `--record-independent`
keeps both IDs instead of dropping the case. They agreed on the first token
of all 13 cases in the saved run.

Against this eager BF16-state SGLang capture, the tokenwise path matched
113/125 greedy predictions. Mean forced-token NLL was 1.796646 (BARE) and
1.810590 (SGLang), delta −0.01394 nats/token. Resampling whole prompts
with replacement (5,000 samples, seed 44) gave a 95% percentile interval
[−0.0951, +0.0537] for the paired delta. This describes sampling uncertainty
on the small set; it is not an equivalence margin or exact greedy parity.

With the state pool set to FP32, SGLang still predicted token 332 (`**`), and again
switched to `4` when only KV fake quantization was bypassed within that
server. FlashInfer decode rejects FP32 state on GB10, so this control used
Triton decode and the same FlashInfer prefill; all 125 reference predictions
were single-token generations from fresh prefixes. The GB10 FlashInfer
prefill kernel requests FP32 initial states even with a BF16 pool. The
layer-0 attention outputs of the two state settings matched exactly on the
last prompt token.

| SGLang reference | Greedy matches with BARE | SGLang mean NLL |
|---|---:|---:|
| BF16 state, FP4 round-trip | 113/125 | 1.810590 |
| FP32 state, FP4 round-trip | 114/125 | 1.802803 |
| FP32 state, plain KV (diagnostic) | 112/125 | 1.820400 |

The two unmodified arithmetic settings agreed with each other at 118/125
positions. BARE's mean NLL differed from the FP32-state reference by
−0.00616 nats/token, compared with +0.00779 between the reference settings.
Plain KV explains the math case but did not improve overall greedy agreement.
The broad fixture includes the two additional controls' per-position outputs.

To reproduce the native comparison, set `BARE_QWEN4_DIR` to the snapshot and
`BARE_QWEN4_TRACE` to the absolute path of the broad JSON, then run:

```sh
flock /tmp/bare-gpu.lock cargo test --release --locked -p bare-model --test qwen4 \
  qwen4_teacher_forced_parity -- --ignored --nocapture
```

The strict greedy assertion is expected to fail after printing all positions.
For raw native layer outputs, set `Q4_TRACE` to an empty directory and run
the ignored `q4_diagnostic_math` lib test under the same lock. Files are
little-endian FP32 rows in token order, width 2048 except `residual` (8192).

## Prefill implementation

Prefill processes tiles of up to 16 tokens, maintaining causal order inside
each layer. Each tile batches the eight routed expert MLPs per token.
Gate/up projection, SwiGLU, down projection and router-weighted reduction
stay on the GPU. The scalar projection and reduction order is preserved;
the SwiGLU kernel uses a 256 KiB table of scalar SiLU evaluated at every
BF16 input. Single-token decode still uses the original projections.
Attention, PLE, shared experts and residual connections retain their
existing implementations. No checkpoint conversion or persistent prefix
state was introduced.

An Nsight Systems capture of the baseline on the five-token France prompt
counted 4,800 expert dot kernels and 4,800 activation quantization kernels,
together taking 28.7% of GPU kernel time (41.1 ms). The 3,213 dense
projections took 70.0% (100.1 ms). These fractions exclude transfers, host
orchestration and waits; they are not percentages of end-to-end prefill time.

On the same five tokens the tiled path launched 80 expert and 80 quantization
kernels, plus 40 SwiGLU and 40 reduction kernels. Prefill under the profiler
fell from 373.6 to 219.9 ms with identical hash `8000fe9bf84adcd9`. Dense
projections still launched 3,213 times and took 84.5% of tiled GPU kernel
time (93.8 ms), making them the next batching candidate on this workload.

## GB10 results

Same synthetic prompt, 8,192 input tokens, 128 generated tokens, one request,
non-speculative, context 8,848. Each row is one timing, not an average.

| Memory budget | Tokenwise prefill | Tiled prefill | Speedup | Tiled decode |
|---|---:|---:|---:|---:|
| 64 GiB | 515.515 s | 326.769 s (25.07 tok/s) | 1.58× | 14.48 tok/s |
| 128 GiB | 508.591 s | 327.680 s (25.00 tok/s) | 1.55× | 14.45 tok/s |

Both runs retained the scalar output hash `fcc25c5cc2b5c325`. Prefill times
exclude the cold loads (58.2 and 61.5 s respectively). The five-token and
46-token reset/chunk tests passed. On the latter, all 248,320 logits matched
the tokenwise path both at the prompt boundary and after the next forced
token. Greedy IDs and reported forced-token log probabilities matched the
tokenwise baseline at every position of the original, sparse, and broad
traces (12, 14 and 125 positions respectively); the SGLang strict-greedy
assertions remain red. Raw completion, local multi-turn chat, streamed OpenAI
and Anthropic responses, and a new completion after disconnect passed.
