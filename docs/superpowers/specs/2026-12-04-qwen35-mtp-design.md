# One-token native MTP for Qwen3.8-27B

On `feature/qwen3.8_27B`, make the pinned checkpoint's own BF16 multi-token prediction head available for opt-in single-sequence greedy text generation. The goal is faster GB10 decode with the same emitted IDs as target-only generation. The measured result can be a slowdown.

## Approaches

Use the native head to propose one token after the last emitted token. Verify the last emitted token and its draft in one causal two-row target pass. Serial verification is useful as a test oracle but still reads the target weights once per token. Longer draft chains add rejection and rollback work; the first comparison is depth one. DFlash2 and speculative sampling are separate work.

## Behavior and evidence

Load `model_mtp.safetensors` on opt-in, sharing the target embedding and LM head. Condition the drafter on the same hidden representation, shifted tokens, positions and committed history as the pinned reference. If a draft is rejected, retain only the first target row's state and emit the target correction. If accepted, emit the draft and, when allowed, the second row's target prediction. Honor both EOS IDs, budget, cancellation and context limits before emitting another token. Preserve ordinary target-only and sampled generation.

Compare fresh release runs with MTP on and off on the same GB10: existing Rust and prose prompts and exact 32,768-, 65,536- and 131,072-ID prompts. Use the same input IDs, warmup, capacity and 256-token limit. Check all output IDs before comparing median decode tok/s; report change, draft acceptance, and prefill time separately.
