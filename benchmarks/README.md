# BARE v0.1 vs. vLLM Benchmark Guide (DGX Spark / GB10)

`scripts/bench_compare.py` benchmarks any OpenAI-compatible `/v1/chat/completions` server using only Python 3's standard library on the exact same 2,103-token technical prose prompt, measuring:
- **Cold Boot Time (s)** until `GET /health` returns 200
- **Peak Unified Memory Delta (GiB)** via `/proc/meminfo`
- **Cold TTFT (ms)** & **2nd-Turn Prefix-Cached TTFT (ms)**
- **Decode Speed (tok/s, Mean TPOT, Median TPOT)** over 128 and 512 tokens at both `temperature=0.0` (greedy) and `temperature=0.7` (sampled)
- **Greedy Output Parity** (exact text + SHA256 comparison)

## 1. Run BARE (Spark #1)
```bash
python3 scripts/bench_compare.py \
  --name "BARE v0.1 (K=5)" \
  --url http://127.0.0.1:18082 \
  --spawn-cmd "target/release/bare serve thinkingmachines/Inkling-2-Mini --spec --port 18082" \
  --save-json benchmarks/bare-v0.1-dgx-spark.json \
  --output-md benchmarks/v0.1-dgx-spark.md
```

## 2. Run vLLM Side-by-Side (Spark #2)
Start the vLLM OpenAI server container on Spark #2 (with weights already cached in `~/.cache/huggingface`):
```bash
docker run --gpus all --ipc=host --rm -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:inkling-2-mini \
  --model thinkingmachines/Inkling-2-Mini \
  --gpu-memory-utilization 0.5 \
  --reasoning-parser inkling \
  --enable-auto-tool-choice \
  --tool-call-parser inkling
```

Once `GET http://127.0.0.1:8000/health` returns 200 (note the container cold boot time), run the comparison script against Spark #2 and pass `--compare-json benchmarks/bare-v0.1-dgx-spark.json`:
```bash
python3 scripts/bench_compare.py \
  --name "vLLM (inkling-2-mini)" \
  --url http://127.0.0.1:8000 \
  --cold-boot-s <OBSERVED_BOOT_SECONDS> \
  --compare-json benchmarks/bare-v0.1-dgx-spark.json \
  --save-json benchmarks/vllm-dgx-spark.json \
  --output-md benchmarks/v0.1-vs-vllm-dgx-spark.md
```
