# Automatic Qwen4 CUDA prefill

The GB10 experiment improved 16K–32K prefill by about 5% but a fixed 4096-row setting regressed prompts just short of a full pass. Use the largest fitting power-of-two pass, preserving the exact remainder below 512. Keep the 4096-token outer scheduler, chat splits, prefix format and decode semantics.

## Approaches

The approved approach selects a single capacity for every lane at startup. Independent per-lane selection could spend later lanes' memory on earlier lanes and give requests different performance. A fixed wider default costs an extra 736 MiB per lane on the benchmark model even for short contexts.

## Requirements

Bound 4096 → 2048 → 1024 → 512 by context (minimum allocation 512) and the existing validated override. Budget backend scratch and state, shared weights, paged KV, taps, DFlash2, shortlist and configured adapters against live headroom and the configured memory ceiling after OS reserve. Reject a budget below the minimum, propagate non-budget errors, and expose requested and active capacity. Select once before allocating lane scratch; avoid runtime resizing.

Verify exact tier boundaries, short contexts, restored prefixes, GPU state and output parity, and four-lane GB10 serving against upstream master.
