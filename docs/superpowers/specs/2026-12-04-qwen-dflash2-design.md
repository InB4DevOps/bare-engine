# DFlash2 for Qwen3.8-27B NVFP4 on GB10

Expose the Qwen DFlash2 checkpoint through `--drafter dflash2` (or an explicit checkpoint directory). First deliver `bare run` and `bare bench`; measure lossless greedy decode against target-only `d0daada` on the existing seven prompts. Then enable `bare serve` using the same tested path. Keep target-only the default and MTP off in all DFlash2 runs.

## Approaches

Use the native CUDA drafter operations with Qwen-specific target embeddings, output head, hidden features and verification. The current Inkling integration assumes four hidden features and Inkling embedding normalization; selecting a different checkpoint alone is insufficient. A separate reference runtime can validate proposed IDs but would not exercise BARE's decode path.

The Qwen drafter proposes a path; only the target decides what is emitted. Collect the five configured target layers for every committed input token, including prefill. Keep draft history and target recurrent state consistent across rejection, generation limits, reset and cancellation. The first release accelerates greedy requests; sampled requests continue to use target sampling. Report acceptance and throughput separately so identical IDs with an inactive drafter cannot count as success.
