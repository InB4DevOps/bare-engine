#!/usr/bin/env python3
"""Compare two bare binaries' single-stream decode rates on the same workload."""

import argparse
import contextlib
import json
import re
import socket
import statistics
import subprocess
import sys
import time
import urllib.request

from bench_compare import run_chat_stream


@contextlib.contextmanager
def serve(binary, args):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [binary, "serve", args.model, "--host", "127.0.0.1", "--port", str(port),
         "--drafter", args.drafter, "--fp8-dense", "--max-seq-len", "65536",
         "--prefix-slots", "0"], stdout=sys.stderr,
    )
    try:
        deadline = time.monotonic() + 180
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(url + "/health", timeout=1) as resp:
                    if resp.status == 200:
                        break
            except OSError:
                pass
            time.sleep(0.1)
        else:
            raise RuntimeError(f"{binary} failed to become ready (status={proc.poll()})")
        yield url
    finally:
        proc.terminate()
        proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("model")
    parser.add_argument("--drafter", default="dflash2")
    parser.add_argument("--workload", choices=["copy", "bounded-json"], default="copy")
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--pairs", type=int, default=4)
    args = parser.parse_args()
    if args.tokens is None:
        args.tokens = 128 if args.workload == "bounded-json" else 16384
    if not 2 <= args.tokens <= 24000 or args.pairs < 2:
        parser.error("use 2..24000 tokens and at least two pairs")
    temperature = 0
    response_format = None
    if args.workload == "bounded-json":
        if args.tokens < 16:
            parser.error("bounded-json requires at least 16 tokens to reach the description")
        prompt = "Write a detailed field guide to the plants of the Pacific Northwest in the description field."
        temperature = 0.7
        # Keep a length-capped run inside the value string (rather than at EOS).
        schema = {"type": "object", "required": ["description"], "additionalProperties": False,
                  "properties": {"description": {"type": "string", "minLength": 16 * args.tokens,
                                                 "maxLength": 32 * args.tokens}}}
        response_format = {"type": "json_schema", "json_schema": {"name": "guide", "strict": True,
                                                                  "schema": schema}}
    else:
        prompt = ("Copy the following text verbatim, in its entirety, with no commentary:\n\n"
                  + "The quick brown fox jumps over the lazy dog.\n" * (args.tokens // 8 + 16))
    messages = [{"role": "user", "content": prompt}]
    reference = None
    deltas = []
    for pair in range(args.pairs):
        order = [("A", args.baseline), ("B", args.candidate)]
        if pair % 2:
            order.reverse()
        rates = {}
        for arm, binary in order:
            with serve(binary, args) as url:
                options = dict(require_full_length=True, response_format=response_format)
                warmup = 16 if args.workload == "bounded-json" else 128
                run_chat_stream(url, "bare", None, messages, warmup, temperature, **options)
                run = run_chat_stream(url, "bare", None, messages, args.tokens, temperature, **options)
            content = run.pop("content")
            if args.workload == "bounded-json" and not re.match(r'\s*\{\s*"description"\s*:\s*"[^"]', content):
                raise ValueError(f"{arm} did not stream a nonempty description")
            run.pop("reasoning")
            print(json.dumps(dict(pair=pair + 1, arm=arm, **run)), flush=True)
            if run["completion_tokens"] != args.tokens:
                raise ValueError(f"{arm} stopped early")
            if reference is None:
                reference = run["sha256"]
            if reference != run["sha256"]:
                raise ValueError(f"{arm} output differs")
            rates[arm] = run["tok_s"]
        deltas.append(100 * (rates["B"] / rates["A"] - 1))
    gain = statistics.median(deltas)
    print(f"Median paired throughput change: {gain:+.2f}% "
          f"(range {min(deltas):+.2f}% to {max(deltas):+.2f}%)", file=sys.stderr)
    return 0 if gain >= 3 else 1


if __name__ == "__main__":
    sys.exit(main())
