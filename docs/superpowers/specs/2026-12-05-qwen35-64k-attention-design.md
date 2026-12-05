# 64k attention on GB10

Target warmed, batch-one 65,536-ID generation on `feature/qwen3.8_27B`, keeping the pinned model, seven DFlash2 candidates, and native FP8 KV storage. Compare TTFT, effective prefill throughput, and 255 timed decode tokens with vLLM 0.34.0. Preserve all 256 reference IDs and Bare's 223/223 counters.

Start with attention rather than changing the model or speculation settings: long packed attention took 16.624 s in the baseline prefill and long verifier attention took 0.937 s in decode. Test the two paths separately. First try distributing verifier value channels over independent blocks while retaining the four partials and their reduction order. For prefill, test larger groups of queries sharing packed KV loads. Retain changes on end-to-end evidence, check 32k for regressions, and commit every A/B optimization separately.
