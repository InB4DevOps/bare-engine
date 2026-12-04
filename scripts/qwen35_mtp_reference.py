"""Capture one-token MTP predictions from the pinned in-process vLLM 0.29 runner.

Run in the same container as qwen35_reference.py with SNAPSHOT OUTPUT.json.
Uses independent prefills to force the conditioning token, regardless of
whether the preceding draft would have been accepted by the target.
"""
import json
import os
import sys
from pathlib import Path

import torch


@torch.inference_mode()
def main(snapshot, output):
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_USE_V2_MODEL_RUNNER="0",
                      VLLM_USE_FLASHINFER_SAMPLER="0")
    from vllm import LLM, SamplingParams
    llm = LLM(model=snapshot, skip_tokenizer_init=True, enforce_eager=True,
              max_model_len=128, max_num_seqs=1, max_num_batched_tokens=128,
              gpu_memory_utilization=0.45, enable_prefix_caching=False,
              kv_cache_memory_bytes=2 << 30, kv_cache_dtype="fp8",
              limit_mm_per_prompt={"image": 0, "video": 0}, seed=123,
              speculative_config={"method": "mtp", "num_speculative_tokens": 1})
    runner = llm.llm_engine.model_executor.driver_worker.model_runner
    target, draft = runner.model, runner.drafter.model
    compute = target.compute_logits
    cases = []
    for prompt in ([42], ([42, 314, 26] * 22)[:65]):
        prefix = list(prompt)
        case = {"prompt": list(prompt), "steps": [], "rows": []}
        for token in [198, 12, 42, 314]:
            captured = []

            def condition(h, *args, **kwargs):
                scores = torch.full_like(compute(h, *args, **kwargs), -float("inf"))
                scores[:, token] = 0
                return scores

            sample = runner.drafter._sample_draft_tokens

            def capture(result, metadata):
                ids, probabilities = sample(result, metadata)
                if not captured:
                    row = len(prefix) - 1
                    positions = runner.drafter._get_positions(row + 1)
                    pos = positions.reshape(-1, positions.shape[-1])[0]
                    assert pos[row].item() == row
                    hidden = runner.drafter.hidden_states[row]
                    captured.append((int(ids[0]), hidden[:16].float().tolist(),
                                     result[0, :16].float().tolist()))
                return ids, probabilities

            target.compute_logits = condition
            runner.drafter._sample_draft_tokens = capture
            for layer in target.language_model.model.layers:
                if layer.layer_type == "linear_attention":
                    for plane in layer.linear_attn.kv_cache:
                        plane.zero_()
            try:
                llm.generate([{"prompt_token_ids": prefix}], SamplingParams(
                    temperature=0, max_tokens=2, ignore_eos=True, detokenize=False),
                    use_tqdm=False)
            finally:
                target.compute_logits = compute
                runner.drafter._sample_draft_tokens = sample
            winner, h, out = captured[0]
            case["steps"].append([token, winner])
            case["rows"].append({"position": len(prefix)-1, "input_hidden": h,
                                 "draft_hidden": out})
            prefix.append(token)
        cases.append(case)
    Path(output).write_text(json.dumps(cases, indent=2) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
