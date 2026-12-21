# Faster visible Glimmer prose on GB10

The goal is at least 10% more visible prose tokens per second **in each of
EXACT and FAST** over upstream `d3e6b51`. Generating different text, hiding
reasoning time in the answer metric or changing the numeric contract is a
failure. The three experiments below were selected together. Test each on
its own first; combine only measured wins. Smaller repeatable wins are worth
reporting separately if we miss the goal.

## Approaches

1. **Condition a second DFlash-2 pass on its first choice.** On historical
   primary prompts, 241/266 proposals with first-choice probability at least
   0.8 got token one right, but 124 then missed at token two or three.
   My initial gate is `rows >= 2 && prob[1] >= 0.8` on automatic trees only.
   Re-embed the anchor and that first choice followed by masks. Reuse the
   same speculative assistant slots, preserving committed KV. Retain the
   first edge, then grow descendants from row one using the second pass at
   their original depths. Keep the 16-row cap, ancestry and target checks.
   This sacrifices alternative first tokens and may put the assistant
   outside its training distribution. Charge the confidence read, second
   graph and any extra synchronization to decode. Reject if fewer steps
   cannot cover the cost; do not infer a speedup from acceptance alone.
2. **Lossless scale packing.** The 52 target MLPs read 11.66 GB of weights
   and scales per verification step. Try per-matrix 31-entry E4M3 byte
   dictionaries with five-bit indices and an escape to exact bytes. Measure
   metadata, exceptions and decode work against an optimistic 2.5–2.7%
   overall gain. Check all 156 scale tensors byte for byte, including
   outliers. Reject if a cheaper optimistic reader already loses, or if
   exact recovery, bounded memory or end-to-end gains fail.
3. **MLP layout.** Test grouping adjacent output rows by input stripe so a
   warp or TMA tile reads adjacent sectors. Permute bytes at load, never the
   order of dot products, reduction, scaling or rounding. Compare original
   and striped reads at both real projection shapes, then measure any wins
   with packing separately. Measure load time and peak memory too. Layout
   and encoding details are the builder's call; the two modes need not use
   the same implementation.

## Boundaries and checks

Use the existing Rust/CUDA graph path, official assistant and unchanged
16-row target tile. No training, changes to checkpoints, precision, KV
format, template, sampling, stopping or explicit linear drafts. Preserve
lookup, adapter, prefill, mode changes, shortlist invalidation, partial
tiles and ring wrap. No per-token allocation. Account for all additional
storage under the memory guard; prefer in-place repacking or small bounded
scratch and keep the original path for unsupported layouts. Maintain the
canonical prefill view, including when switching modes. Require bitwise
projection checks and same-mode token parity, not cross-mode equality.

Use isolated, source-labelled Cargo exports and targets, verify transitive
headers, architecture and flags, independently recompile every module and
check the executable's embedded bytes before GPU work. Time one workload
at a time on GB10. Use the existing frozen five primary and four held-out
prompts, no adapter, greedy low effort, 2026-12-19 template date, 384-token
cap, 33,024 context and 64 GiB limit. Time from answer marker to last
visible token, excluding stop tokens, prefill and reasoning. Prompts without
visible text count for parity only. Compare full input and generated IDs
against the same-mode control. Track steps, accepted tokens, draft calls
and elapsed time. Use pooled tokens / pooled seconds and individual prompt
results. Screen cheaply before balanced AB/BA repeats; confirm gains across
both orders and reject repeatable prompt regressions. Apply the 10% goal to
each mode's primary pool. Require a positive held-out result per mode for
confirmation and report its magnitude independently. Run workspace and
checkpoint tests plus separate adapter parity for retained changes. Discard
experimental paths that lose.

## Evidence from fixed-mode prototypes

| Mode | Prompt pool | Visible tokens per build | Stock tok/s | Prototype tok/s | Gain |
|---|---|---:|---:|---:|---:|
| EXACT | Primary | 2,438 | 26.96 | 29.74 | +10.32% |
| EXACT | Held-out | 1,982 | 28.47 | 31.50 | +10.64% |
| FAST | Primary | 2,354 | 30.23 | 33.40 | +10.49% |
| FAST | Held-out | 1,352 | 31.09 | 34.40 | +10.67% |

Across 72 processes, all 13,370 generated IDs, 13,992 input IDs and
verification counters matched the corresponding same-mode control. All
34 timed pairs improved. On the held-out radio story, FAST used all 384
tokens for reasoning in both orders and builds, so those two pairs count
only for parity. The 10% target applies to the pooled rate, not every
prompt. On the primary pool, time per verification step fell from 99.83
to 90.48 ms in EXACT and 95.21 to 86.17 ms in FAST at unchanged yield.

The conditional pass made both modes about 6.3% slower: it added twelve
verification steps in each primary screen. Keep the existing draft policy.
Reordering MLP reads alone improved EXACT by 3.60% and FAST by 8.76%.
Adding lossless scale packing to that layout brought FAST over the goal.
EXACT reached 7.98% with the shared layout, packing and masked products;
the final EXACT prototype also used asynchronous scale staging, direct
BF16 extraction and the 16-row attention change below.

## Proposed design after the experiments

Use the same physical layout in both modes, with different readers to
preserve each mode's arithmetic. The integrated engine must pass the same
benchmarks again.

### One physical layout for both modes

After uploading the target, reorder only its gate, up and down matrices.
Group 64 gate/up or 128 down output rows, then iterate 256-input stripes,
then rows within the group. Each row fragment has 128 bytes of weights and
16 original E4M3 scale bytes. Keep weights and scales separate. Reuse
`scratch[10]` before any graph capture, in group-aligned chunks of at most
33,226,752 bytes. Write back to the original allocations. Synchronize before
publishing the engine; fail the load on a CUDA error. Mode changes keep
the current cache and graph invalidation, with no second copy or repack.

Check actual scale bytes once at load. For codes 64 through 126, store the
low six bits of each byte in three four-byte planes per row fragment:
the high two bits of each stored byte hold successive pairs of bits from
the fourth plane. Restore the implicit `01` on read. Use the same encoding
for both members of a fused pair. If either fails the range check, keep
both in striped byte form; check down independently. This packs 151/156
matrices on the pinned model and saves 313,577,472 bytes read per full
verification step. The five-bit dictionary saves more bytes but needs an
exception reader. Prefer the measured six-bit path.

Use explicit layout metadata, never layer numbers or command-line mode
detection. Before permuting a layer, check shapes, alignment, scratch
capacity and equal gate/up input factors. If a check fails, keep the
entire layer's MLP in its original layout. This differs from an outlying
scale byte, which only disables compression for that pair or down matrix.
Keep the canonical CUDA entry points available to existing callers. Never
send striped storage to a canonical reader.

### Readers

* **FAST:** retain the current arithmetic. Use striped tensor maps for
  narrow and wide tiles. For packed wide tiles the aligned stage stride is
  36,864 bytes, of which only 36,352 enter the transfer barrier count.
  Assert the stride: misaligning an odd stage changed the first token.
* **EXACT:** for striped narrow MLPs, write the normalized BF16 activation
  and call `pack_nvfp4` instead of emitting the integer kernel's packed
  input. Use the wide kernel's single-block Tensor Core product in the
  narrow MLP. Mask all but one 16-element block at a time: its scaled sum
  fits in 20 significant bits. Keep the 32 independent FP32 chains and
  combine at distances 16, 8, 4, 2, 1, with the original quantization,
  BF16 rounding and SwiGLU order. Remap wide reads and stage the scale
  planes asynchronously. Cover the last single-row prediction as well as
  partial tiles. In BF16-input projections extract both FP32 bit patterns
  by shift and mask, leaving the multiply-add order intact.
* **Attention:** include the 16-row split grouped-query change from
  `9fb615b` used by the EXACT prototype. Share KV across eight queries per
  warp and unroll the eight-way merge without changing key or sum order.
  Preserve the smaller-width path. Recheck both KV formats and both modes
  since narrow attention is shared and the FAST probe predates this change.

### Integration checks and costs

Compare packed and byte readers to canonical projections for both modes,
widths 1–16 and wide prefill boundaries, including mixed eligibility and
unequal gate/up factors. Check the packed stream against original bytes
for every matrix. Exercise EXACT→FAST→EXACT on one engine against fresh
same-mode controls, including graph replay and adapter parity. Verify
Cargo invalidation for transitive CUDA header edits and recheck all embedded
modules against independent builds.

Separate `story` profiles showed the same peak live device allocations
(18,693,625,872 bytes) for stock and both prototypes. MLP time per visible
step fell from 59.28 to 51.65 ms in EXACT and 60.00 to 50.98 ms in FAST.
Exclude these profiled runs from throughput.

Packing took about 215 ms once per load in the probes, excluding the new
eligibility check. On the 2,048-token essay, EXACT prefill increased by
170 ms on average, while visible decode saved 1,002 ms. Report load and
prefill separately again on the integrated engine. The probes' small
margins over 10% make retesting the actual combined binary essential.
