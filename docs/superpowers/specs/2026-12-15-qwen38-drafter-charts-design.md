# Qwen3.8-27B drafter comparison on GB10

Compare warmed greedy decode at 16,384 and 32,768 input tokens on the
same GB10 using the current NVFP4 target, MTP depth one, DFlash2 and
SoloSpec. Show how each compares with target-only decode.

## Approaches

Agentic coding measures realistic repository turns. Synthetic repetition
measures predictable continuation throughput and can overstate coding
performance. The selected approach is both, in separate matching grouped
bar charts with rates and speedup multipliers.

## Measurement and deliverables

Reuse the four coding turns and the cycling prose/Rust token sequence.
Allow 256 output tokens and natural EOS. Check identical prompts, output
IDs and stop reasons against the target. Exclude warmup, prefill and the
first prediction. Pool timed tokens over summed decode seconds per run
and report the median of three runs. Deliver SVG and high-resolution PNG
charts with a CSV of measurements. Use a common axis for both lengths
within each chart. This comparison requires no inference changes.
