#!/usr/bin/env python3
"""Measure streaming Qwen4 latency on an otherwise idle BARE server."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
import http.client
import json
from pathlib import Path
import statistics
import threading
import time
from urllib.parse import urlsplit


TASK = (
    "Write an extensive, numbered operations guide for a small library migrating "
    "its catalog to a new database. Include at least 75 distinct concrete steps "
    "with detailed explanations. Keep writing until the output limit; do not conclude early."
)
BACKGROUND = "\n".join(
    f"Record {i:04d}: shelf audit completed, title metadata checked, "
    "inventory checksum pending. No patron data retained."
    for i in range(480)
)


def stream(url, gate, model, tag, long_prompt, limit):
    prompt = f"Run {tag:08x}. Ignore this benchmark label in your reply.\n"
    if long_prompt:
        prompt += f"Background notes for the catalog migration:\n{BACKGROUND}\n\n"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt + TASK}],
        "max_completion_tokens": limit,
        "temperature": 0,
        "reasoning_effort": "none",
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    with http_connection(url, timeout=180) as conn:
        conn.connect()
        gate.wait(timeout=10)
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read(1024)!r}")
        output_times = []
        done = False
        usage = finish = None
        for raw in response:
            if not raw.startswith(b"data: "):
                continue
            payload = raw[6:].strip()
            if payload == b"[DONE]":
                done = True
                break
            data = json.loads(payload)
            if "error" in data:
                raise RuntimeError(data["error"])
            usage = data.get("usage") or usage
            for item in data.get("choices", []):
                finish = item.get("finish_reason") or finish
                delta = item.get("delta", {})
                if any(delta.get(key) for key in ("content", "reasoning_content", "tool_calls")):
                    output_times.append(time.monotonic())
        if not (done and usage and output_times and finish == "length"
                and usage["completion_tokens"] == limit):
            raise RuntimeError(f"Incomplete stream: {done=}, {finish=}, {usage=}")
        return {
            "ttft_s": output_times[0] - gate.started,
            "max_gap_s": max((b - a for a, b in zip(output_times, output_times[1:])), default=0),
            "done_s": time.monotonic() - gate.started,
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
        }


def http_connection(url, timeout):
    return closing(http.client.HTTPConnection(url.hostname, url.port, timeout=timeout))


def telemetry(url):
    with http_connection(url, timeout=5) as conn:
        conn.request("GET", "/telemetry/v1")
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Telemetry HTTP {response.status}")
        return json.load(response)


def measure(url, requests, limit):
    before = telemetry(url)
    if before["active_requests"] or before["queued_requests"]:
        raise RuntimeError("Benchmark requires an idle server")
    samples = [before]
    count = len(requests)

    def mark_start():
        gate.started = time.monotonic()

    gate = threading.Barrier(count + 1, action=mark_start)
    with ThreadPoolExecutor(max_workers=count) as pool:
        futures = [
            pool.submit(stream, url, gate, before["model"], tag, long_prompt, limit)
            for tag, long_prompt in requests
        ]
        gate.wait(timeout=10)
        pending = set(futures)
        _, pending = wait(pending, timeout=0.1)
        while pending:
            samples.append(telemetry(url))
            _, pending = wait(pending, timeout=1)
        clients = [future.result() for future in futures]
    after = telemetry(url)
    samples.append(after)
    rows = after["recent_requests"][:count]
    older = after["recent_requests"][count:]
    if (older != before["recent_requests"][:len(older)] or len(rows) != count
            or any(row["status"] != "done" or row["output_tokens"] != limit for row in rows)
            or after["output_tokens_total"] - before["output_tokens_total"] != count * limit):
        raise RuntimeError("Telemetry does not match the benchmark wave")
    peak = max(sample["active_requests"] for sample in samples)
    if peak != count:
        raise RuntimeError(f"Only {peak} simultaneous active requests; expected {count}")
    timeline = [{
        "time_s": (b["sample_ms"] - before["sample_ms"]) / 1000,
        "active": b["active_requests"],
        "queued": b["queued_requests"],
        "output_delta": b["output_tokens_total"] - a["output_tokens_total"],
        "prefill_delta": (b["prefill_tokens_total"] or 0) - (a["prefill_tokens_total"] or 0),
    } for a, b in zip(samples, samples[1:])]
    done = max(client["done_s"] for client in clients)
    return {
        "peak_active": peak,
        "done_s": done,
        "output_tok_s": count * limit / done,
        "clients": clients,
        "rows": rows,
        "timeline": timeline,
    }


def run_wave(base_url: str, workload: str, concurrency: int, trial: int) -> dict:
    url = urlsplit(base_url)
    base = 0x15eed001 + 32 * trial
    requests = [
        (base + index, workload in ("long", "warm") or (workload == "mixed" and index > 0))
        for index in range(concurrency)
    ]
    if workload == "warm":
        for request in requests:
            measure(url, [request], limit=64)
    result = measure(url, requests, limit=384 if workload == "short" else 256)
    hits = [row["cached_tokens"] for row in result["rows"]]
    if bool(any(hits)) != (workload == "warm"):
        raise RuntimeError(f"Unexpected cache hits for {workload}: {hits}")
    ttft = [client["ttft_s"] for client in result["clients"]]
    print(
        f"{workload}/{concurrency} trial {trial}: TTFT "
        f"{min(ttft):.2f}/{statistics.median(ttft):.2f}/{max(ttft):.2f}s (min/median/max), "
        f"max gap {max(client['max_gap_s'] for client in result['clients']):.2f}s, "
        f"all done {result['done_s']:.2f}s, {result['output_tok_s']:.2f} tok/s",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--workload", choices=("short", "long", "mixed", "warm"), required=True)
    parser.add_argument("--concurrency", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--first-trial", type=int, default=0, help="Offset tags to prevent cache hits")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    url = urlsplit(args.url)
    if url.scheme != "http" or not url.hostname or url.path not in ("", "/"):
        parser.error("--url must be an HTTP server origin")
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    results = [
        run_wave(args.url, args.workload, args.concurrency, trial)
        for trial in range(args.first_trial, args.first_trial + args.repeats)
    ]
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
