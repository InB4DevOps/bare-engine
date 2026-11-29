#!/usr/bin/env python3
"""Apples-to-apples OpenAI-compatible benchmark harness for BARE vs. vLLM (pure Python stdlib)."""

import argparse
import hashlib
import json
import os
import signal
import statistics
import subprocess
import threading
import time
import urllib.request

PROSE_PARAGRAPH = (
    "Modern GPU inference engines for sparse mixture-of-experts language models face a fundamentally different "
    "hardware bottleneck than dense prefill workloads. During autoregressive speculative decoding, each verification "
    "step processes a small batch of candidate draft tokens—typically four to eight tokens—across dozens of "
    "transformer layers, routing each token independently to a subset of routed experts. On unified-memory "
    "systems such as NVIDIA DGX Spark with GB10, the compute units can easily outpace the 237 GB/s LPDDR5x "
    "device-memory bus whenever kernels fail to coalesce weight reads, spill registers to local memory, or "
    "underutilize streaming multiprocessors across short sequence dimensions. Sliding-window local attention "
    "layers bound KV-cache capacity to a fixed ring buffer, whereas global attention layers accumulate context "
    "across the full prompt and generation horizon. Consequently, attention latency scales linearly with context "
    "length unless Split-K FlashDecoding partitions the KV sequence across thread blocks and shares each KV head "
    "across grouped query heads in on-chip shared memory. Meanwhile, block-scaled FP4 and FP8 expert weights "
    "demand 128-bit vectorized loads and hardware format-conversion intrinsics so that memory bandwidth, rather "
    "than scalar dequantization arithmetic, determines end-to-end token throughput.\n\n"
)
PROSE_2K_PROMPT = (
    PROSE_PARAGRAPH * 8
    + "Continue writing a detailed technical analysis of unified-memory MoE inference, "
    "addressing KV-cache bandwidth, speculative acceptance rates, and CUDA graph capture."
)

CODE_SNIPPET = '''
```rust
pub struct RingKvCache {
    pub cap: usize,
    pub head_dim: usize,
    pub num_kv_heads: usize,
    pub k_buf: Vec<u16>,
    pub v_buf: Vec<u16>,
    pub len: usize,
}

impl RingKvCache {
    pub fn new(cap: usize, num_kv_heads: usize, head_dim: usize) -> Self {
        let stride = cap * num_kv_heads * head_dim;
        Self { cap, head_dim, num_kv_heads, k_buf: vec![0; stride], v_buf: vec![0; stride], len: 0 }
    }

    pub fn push_token(&mut self, pos: usize, k: &[u16], v: &[u16]) {
        let slot = pos % self.cap;
        let row_elems = self.num_kv_heads * self.head_dim;
        let off = slot * row_elems;
        self.k_buf[off..off + row_elems].copy_from_slice(k);
        self.v_buf[off..off + row_elems].copy_from_slice(v);
        self.len = self.len.max(pos + 1);
    }
}
```
```python
class SpeculativeVerifier:
    def __init__(self, vocab_size: int, temperature: float = 0.0, top_p: float = 1.0):
        self.vocab_size = vocab_size
        self.temperature = temperature
        self.top_p = top_p

    def verify_step(self, draft_ids: list[int], draft_probs: list[list[float]], target_logits: list[list[float]]) -> list[int]:
        accepted = []
        for idx, tok in enumerate(draft_ids[1:]):
            if self.temperature <= 0.0:
                best = max(range(len(target_logits[idx])), key=lambda i: target_logits[idx][i])
                accepted.append(best)
                if best != tok:
                    break
            else:
                accepted.append(tok)
        return accepted
```
'''
CODE_2K_PROMPT = (
    "Refactor and extend the following Rust + Python inference components into a clean, "
    "zero-allocation speculative KV-cache manager with exact rejection sampling and unit tests.\n\n"
    + CODE_SNIPPET * 4
    + "\nProvide the complete refactored implementation and unit tests:"
)


def read_mem_used_gib() -> float:
    total_kb, avail_kb = 0, 0
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
    return (total_kb - avail_kb) / (1024.0 * 1024.0)


class MemMonitor:
    def __init__(self) -> None:
        self.baseline_gib = read_mem_used_gib()
        self.peak_gib = self.baseline_gib
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            cur = read_mem_used_gib()
            if cur > self.peak_gib:
                self.peak_gib = cur
            time.sleep(0.05)

    def stop(self) -> float:
        self._stop.set()
        self._thread.join(timeout=1.0)
        return max(0.0, self.peak_gib - self.baseline_gib)


def wait_for_health(base_url: str, timeout_s: float = 600.0) -> float:
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url.rstrip('/')}/health", timeout=2.0) as r:
                if r.status == 200:
                    return time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"Timed out waiting for {base_url}/health after {timeout_s}s")


def run_chat_stream(
    base_url: str,
    model: str,
    api_key: str | None,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    top_p: float = 0.9,
    seed: int = 42,
) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p if temperature > 0.0 else 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "none",
    }
    if temperature > 0.0:
        body["seed"] = seed

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t_start = time.perf_counter()
    t_first = None
    events: list[tuple[float, int]] = []
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    usage_completion = 0
    usage_prompt = 0

    with urllib.request.urlopen(req, timeout=600.0) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if "usage" in obj and obj["usage"]:
                usage_completion = obj["usage"].get("completion_tokens", usage_completion)
                usage_prompt = obj["usage"].get("prompt_tokens", usage_prompt)
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content") or ""
            ct = delta.get("content") or ""
            if rc or ct:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                else:
                    events.append((now, len(rc) + len(ct)))
                if rc:
                    reasoning_parts.append(rc)
                if ct:
                    content_parts.append(ct)

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end

    full_reasoning = "".join(reasoning_parts)
    full_content = "".join(content_parts)
    total_chars = len(full_reasoning) + len(full_content)
    comp_tokens = usage_completion if usage_completion > 0 else max(1, round(total_chars / 4.0))

    ttft_ms = (t_first - t_start) * 1000.0
    decode_s = max(1e-6, t_end - t_first)
    decode_toks = max(1, comp_tokens - 1)
    tok_s = decode_toks / decode_s
    mean_tpot_ms = (decode_s * 1000.0) / decode_toks

    # Coalesce SSE chunks arriving <2 ms apart into speculative decode steps for realistic median TPOT
    tpot_samples: list[float] = []
    if events and total_chars > 0:
        steps: list[tuple[float, int]] = []
        prev_t = t_first
        cur_chars = 0
        for ts, clen in events:
            if (ts - prev_t) * 1000.0 < 2.0 and steps:
                last_dt, last_chars = steps[-1]
                steps[-1] = (last_dt + (ts - prev_t) * 1000.0, last_chars + clen)
            else:
                steps.append(((ts - prev_t) * 1000.0, clen))
            prev_t = ts
            cur_chars += clen
        for dt_ms, schars in steps:
            est_toks = max(1, round(decode_toks * (schars / max(1, cur_chars))))
            per_tok = dt_ms / est_toks
            tpot_samples.extend([per_tok] * est_toks)
    median_tpot_ms = statistics.median(tpot_samples) if tpot_samples else mean_tpot_ms

    return {
        "prompt_tokens": usage_prompt,
        "completion_tokens": comp_tokens,
        "ttft_ms": round(ttft_ms, 2),
        "tok_s": round(tok_s, 2),
        "mean_tpot_ms": round(mean_tpot_ms, 2),
        "median_tpot_ms": round(median_tpot_ms, 2),
        "content": full_content,
        "reasoning": full_reasoning,
        "sha256": hashlib.sha256((full_reasoning + "\n" + full_content).encode("utf-8")).hexdigest()[:16],
    }


def bench_workload(
    url: str,
    model: str,
    api_key: str | None,
    prompt: str,
    follow_up: str,
) -> dict:
    turn1_msgs = [{"role": "user", "content": prompt}]
    g128 = run_chat_stream(url, model, api_key, turn1_msgs, 128, 0.0)

    asst_msg = {"role": "assistant", "content": g128["content"]}
    if g128["reasoning"]:
        asst_msg["reasoning_content"] = g128["reasoning"]
    turn2_msgs = turn1_msgs + [asst_msg, {"role": "user", "content": follow_up}]
    turn2 = run_chat_stream(url, model, api_key, turn2_msgs, 64, 0.0)

    g512 = run_chat_stream(url, model, api_key, turn1_msgs, 512, 0.0)
    s128 = run_chat_stream(url, model, api_key, turn1_msgs, 128, 0.7)
    s512 = run_chat_stream(url, model, api_key, turn1_msgs, 512, 0.7)

    return {
        "prompt_tokens": g128["prompt_tokens"],
        "prefix_ttft_ms": turn2["ttft_ms"],
        "greedy_128": g128,
        "greedy_512": g512,
        "sampled_128": s128,
        "sampled_512": s512,
    }


def fmt_dec(d: dict) -> str:
    return f"**{d['tok_s']:.2f} tok/s** (mean {d['mean_tpot_ms']:.2f} ms, median {d['median_tpot_ms']:.2f} ms)"


def render_workload_rows(lines: list[str], label: str, a: dict, b: dict | None) -> None:
    wa, wb = a[label], (b[label] if b else None)
    title = "Prose" if label == "prose" else "Code"
    ptoks = wa.get("prompt_tokens") or ("~2,100" if label == "prose" else "~1,800")
    if wb is None:
        lines.append(f"| **{title} Cold TTFT** ({ptoks} tok) | {wa['greedy_128']['ttft_ms']:.1f} ms |")
        lines.append(f"| **{title} 2nd-Turn Prefix TTFT** | {wa['prefix_ttft_ms']:.1f} ms |")
        lines.append(f"| **{title} Decode 128 tok (`temp=0.0`)** | {fmt_dec(wa['greedy_128'])} |")
        lines.append(f"| **{title} Decode 512 tok (`temp=0.0`)** | {fmt_dec(wa['greedy_512'])} |")
        lines.append(f"| **{title} Decode 128 tok (`temp=0.7`)** | {fmt_dec(wa['sampled_128'])} |")
        lines.append(f"| **{title} Decode 512 tok (`temp=0.7`)** | {fmt_dec(wa['sampled_512'])} |")
        lines.append(f"| **{title} Greedy 128-tok Hash** | `{wa['greedy_128']['sha256']}` |")
    else:
        parity = (
            "MATCH (exact)"
            if wa["greedy_128"]["content"] == wb["greedy_128"]["content"]
            else f"DIFF (prefix {len(os.path.commonprefix([wa['greedy_128']['content'], wb['greedy_128']['content']]))} chars)"
        )
        lines.append(f"| **{title} Cold TTFT** ({ptoks} tok) | {wa['greedy_128']['ttft_ms']:.1f} ms | {wb['greedy_128']['ttft_ms']:.1f} ms |")
        lines.append(f"| **{title} 2nd-Turn Prefix TTFT** | {wa['prefix_ttft_ms']:.1f} ms | {wb['prefix_ttft_ms']:.1f} ms |")
        lines.append(f"| **{title} Decode 128 tok (`temp=0.0`)** | {fmt_dec(wa['greedy_128'])} | {fmt_dec(wb['greedy_128'])} |")
        lines.append(f"| **{title} Decode 512 tok (`temp=0.0`)** | {fmt_dec(wa['greedy_512'])} | {fmt_dec(wb['greedy_512'])} |")
        lines.append(f"| **{title} Decode 128 tok (`temp=0.7`)** | {fmt_dec(wa['sampled_128'])} | {fmt_dec(wb['sampled_128'])} |")
        lines.append(f"| **{title} Decode 512 tok (`temp=0.7`)** | {fmt_dec(wa['sampled_512'])} | {fmt_dec(wb['sampled_512'])} |")
        lines.append(f"| **{title} Greedy Parity** | `{parity}` | |")


def render_markdown(primary: dict, secondary: dict | None = None) -> str:
    lines = ["# BARE v0.1 vs. vLLM Benchmark (DGX Spark / GB10)\n"]
    lines.append(f"- **Model:** `{primary['model']}`")
    lines.append("- **Workloads:** 2K Technical Prose + Multi-Function Rust/Python Code (`/v1/chat/completions`, streaming)\n")

    if secondary is None:
        lines.append(f"## {primary['name']} HTTP Streaming Results\n")
        lines.append("| Metric | Value |")
        lines.append("| :--- | :--- |")
        lines.append(f"| Cold Boot Time | {primary['cold_boot_s']:.2f} s |")
        lines.append(f"| Peak Unified Memory Delta | {primary['peak_mem_gib']:.2f} GiB |")
        render_workload_rows(lines, "prose", primary, None)
        render_workload_rows(lines, "code", primary, None)
    else:
        lines.append(f"| Metric | {primary['name']} | {secondary['name']} |")
        lines.append("| :--- | :--- | :--- |")
        lines.append(f"| Cold Boot Time | {primary['cold_boot_s']:.2f} s | {secondary['cold_boot_s']:.2f} s |")
        lines.append(f"| Peak Unified Memory Delta | {primary['peak_mem_gib']:.2f} GiB | {secondary['peak_mem_gib']:.2f} GiB |")
        render_workload_rows(lines, "prose", primary, secondary)
        render_workload_rows(lines, "code", primary, secondary)

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark an OpenAI-compatible server on 2K Prose + Code workloads.")
    ap.add_argument("--name", default="BARE v0.1")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--spawn-cmd", default=None, help="Optional shell command to start the server")
    ap.add_argument("--cold-boot-s", type=float, default=None)
    ap.add_argument("--save-json", default=None)
    ap.add_argument("--compare-json", default=None, help="Second engine JSON to compare side-by-side")
    ap.add_argument("--output-md", default=None)
    args = ap.parse_args()

    mem_mon = MemMonitor()
    mem_mon.start()
    proc = None
    try:
        if args.spawn_cmd:
            proc = subprocess.Popen(
                args.spawn_cmd,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                preexec_fn=os.setsid,
            )
            cold_boot_s = wait_for_health(args.url)
        else:
            cold_boot_s = args.cold_boot_s if args.cold_boot_s is not None else 0.0
            wait_for_health(args.url, timeout_s=30.0)

        prose_res = bench_workload(
            args.url,
            args.model,
            args.api_key,
            PROSE_2K_PROMPT,
            "Summarize the key bottleneck in one sentence.",
        )
        code_res = bench_workload(
            args.url,
            args.model,
            args.api_key,
            CODE_2K_PROMPT,
            "Explain the time complexity of `verify_step` in one sentence.",
        )
    finally:
        peak_mem_gib = mem_mon.stop()
        if proc is not None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass

    results = {
        "name": args.name,
        "model": args.model,
        "cold_boot_s": round(cold_boot_s, 2),
        "peak_mem_gib": round(peak_mem_gib, 2),
        "prose": prose_res,
        "code": code_res,
    }

    if args.save_json:
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        with open(args.save_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    other = None
    if args.compare_json:
        with open(args.compare_json, "r", encoding="utf-8") as f:
            other = json.load(f)

    md = render_markdown(other if other else results, results if other else None)
    print(md)
    if args.output_md:
        os.makedirs(os.path.dirname(args.output_md) or ".", exist_ok=True)
        with open(args.output_md, "w", encoding="utf-8") as f:
            f.write(md)


if __name__ == "__main__":
    main()
