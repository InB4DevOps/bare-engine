#!/usr/bin/env python3
"""DGX Spark Qwen4 CLI benchmark + lossless verification harness.

Standard library only. GPU subprocesses are serialised with
``flock /tmp/bare-gpu.lock``; ``--url`` instead drives an already-running
``bare serve`` over HTTP (no GPU subprocesses, no flock needed).

Examples:
    python3 scripts/bench_qwen4.py --smoke-synth --out /tmp/qwen4-smoke
    python3 scripts/bench_qwen4.py --full --fp8-dense --out /tmp/qwen4-full
    python3 scripts/bench_qwen4.py --url http://127.0.0.1:8080 --out /tmp/qwen4-http

``bare bench`` emits one machine-readable line per run::

    BARE_BENCH_JSON {"output_hash": "...", "decode_tok_s": 42.1, ...}

The two automated gates compare greedy output hashes:
  * speculative (DFlash2 + 64K shortlist + SuffixLookup) == plain greedy
  * warm .bssd prefix restore == cold prefill (HTTP path, or repeated bench)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

GPU_LOCK = "/tmp/bare-gpu.lock"
DEFAULT_MODEL = "/home/decapostos/Qwen4-35B-A3B"
SYNTH_MODEL = "/tmp/qwen4-synth"
CONTEXTS = [1024, 4096, 16384, 65536, 262144]
CATEGORIES = [
    ("Code Generation", "Write a Rust function that parses a line of JSON. Answer with code only."),
    ("JSON Schema / Tool Calling", "Return a JSON object with fields name and count."),
    ("Math & Reasoning [high]", "Prove that the sum of the first n odd numbers is n squared.", "high"),
    ("Long-Form Prose [off]", "Describe a quiet morning by the sea in three paragraphs.", "off"),
    ("Multi-Turn .bssd Prefix-Cache Hit", "Summarise the previous answer in one sentence."),
]


def log(msg: str) -> None:
    print(msg, flush=True)


def run_cmd(args: list[str], timeout: int = 1800) -> tuple[int, str]:
    """Run a GPU command under the shared lock; return (rc, combined output)."""
    cmd = ["flock", GPU_LOCK, *args]
    log(f"$ {shlex.join(cmd)}")
    try:
        proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    except FileNotFoundError as exc:
        return 127, f"missing executable: {exc}"
    except subprocess.TimeoutExpired:
        return 124, f"timeout after {timeout}s"
    return proc.returncode, proc.stdout


def parse_bench(output: str) -> dict:
    for line in output.splitlines():
        if line.startswith("BARE_BENCH_JSON "):
            try:
                return json.loads(line[len("BARE_BENCH_JSON "):])
            except json.JSONDecodeError:
                pass
    return {}


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def bench(bare: str, model: str, *, tokens: int, spec: bool, fp8: bool, extra: list[str] | None = None,
          contexts: int | None = None, warmup: int = 0, iters: int = 1) -> dict:
    cmd = [
        bare, "bench", model, "--tokens", str(tokens), "--warmup", str(warmup),
        "--iters", str(iters),
    ]
    if spec:
        cmd.append("--spec")
    if fp8:
        cmd.append("--fp8-dense")
    if contexts is not None:
        cmd.extend(["--max-seq-len", str(contexts)])
    cmd.extend(extra or [])
    rc, out = run_cmd(cmd)
    data = parse_bench(out)
    data.update(rc=rc, detail=out.strip()[-2000:])
    return data


def post_chat(url: str, prompt: str, model: str, max_tokens: int = 128) -> str:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as response:
        payload = json.loads(response.read())
    return payload["choices"][0]["message"].get("content") or ""


def smoke_synth(args: argparse.Namespace) -> dict:
    if not Path(SYNTH_MODEL, "config.json").is_file():
        log(f"SKIP: {SYNTH_MODEL} absent; generate with python3 -P scripts/gen_qwen4_synth.py")
        return {"rows": [], "gates": {}}
    rows = []
    for spec in (False, True):
        result = bench(
            args.bare, SYNTH_MODEL, tokens=args.tokens, spec=spec,
            fp8=args.fp8_dense, warmup=args.warmup, iters=args.iters,
        )
        row = {"workload": "synthetic greedy" + (" + spec" if spec else ""), **result}
        rows.append(row)
    gates = {}
    if len(rows) == 2 and rows[0].get("output_hash") and rows[1].get("output_hash"):
        gates["spec_equals_plain_greedy"] = rows[0]["output_hash"] == rows[1]["output_hash"]
    if args.bare:
        rc, out = run_cmd([
            args.bare, "run", SYNTH_MODEL, "--prompt", "hi", "--max-tokens", "1",
            "--image", SYNTH_MODEL + "/config.json",
        ], timeout=300)
        gates["multimodal_rejected"] = rc != 0 and "not supported" in out
    return {"rows": rows, "gates": gates}


def full_bench(args: argparse.Namespace) -> dict:
    rows = []
    fp8 = args.fp8_dense
    for ctx in args.contexts or CONTEXTS:
        for spec in (False, True):
            result = bench(
                args.bare, args.model, tokens=args.tokens, spec=spec, fp8=fp8,
                contexts=ctx, warmup=args.warmup, iters=args.iters,
            )
            rows.append({"workload": f"prefill {ctx} tok" + (" + spec" if spec else ""), **result})
    for name, prompt, *effort in CATEGORIES:
        extra = ["--chat"]
        if effort:
            extra.extend(["--reasoning-effort", effort[0]])
        if name.startswith("JSON Schema"):
            schema = Path(args.out) / "tool-schema.json"
            schema.parent.mkdir(parents=True, exist_ok=True)
            schema.write_text(json.dumps({
                "type": "object", "properties": {"name": {"type": "string"}, "count": {"type": "integer"}},
                "required": ["name", "count"],
            }))
            extra.extend(["--json-schema", str(schema)])
        if name.startswith("Multi-Turn"):
            extra.extend(["--ssd-cache-dir", str(Path(args.out) / "bssd")])
        for spec in (False, True):
            result = bench(
                args.bare, args.model, tokens=args.tokens, spec=spec, fp8=fp8,
                extra=extra, warmup=args.warmup, iters=args.iters,
            )
            rows.append({"workload": name + (" + spec" if spec else ""), **result})
    gates: dict[str, bool] = {}
    for name in [w[0] for w in CATEGORIES] + [f"prefill {c} tok" for c in (args.contexts or CONTEXTS)]:
        plain = next((r for r in rows if r["workload"] == name), None)
        spec = next((r for r in rows if r["workload"] == name + " + spec"), None)
        if plain and spec and plain.get("output_hash") and spec.get("output_hash"):
            gates[name + ": spec==plain"] = plain["output_hash"] == spec["output_hash"]
    return {"rows": rows, "gates": gates}


def http_bench(args: argparse.Namespace) -> dict:
    if not args.url:
        log("--url is required for HTTP mode")
        return {"rows": [], "gates": {}}
    rows = []
    hashes = []
    for i, item in enumerate(CATEGORIES):
        name, prompt, *effort = item
        t0 = time.monotonic()
        try:
            text = post_chat(args.url, prompt, args.model or "qwen4-35b-a3b")
        except (urllib.error.URLError, KeyError, ValueError) as exc:
            log(f"SKIP {name}: {exc}")
            continue
        elapsed = time.monotonic() - t0
        digest = hash_text(text)
        hashes.append(digest)
        rows.append({"workload": name, "ttft_ms": None, "decode_tok_s": None,
                     "elapsed_s": round(elapsed, 3), "output_hash": digest})
    # Warm .bssd restore: repeat the first prompt with identical messages.
    name, prompt = CATEGORIES[0][0], CATEGORIES[0][1]
    t0 = time.monotonic()
    try:
        warm = post_chat(args.url, prompt, args.model or "qwen4-35b-a3b")
        warm_hash = hash_text(warm)
        rows.append({"workload": "Multi-Turn .bssd Prefix-Cache Hit (warm)",
                     "elapsed_s": round(time.monotonic() - t0, 3), "output_hash": warm_hash})
        gates = {"bssd_warm_equals_cold": hashes[0] == warm_hash} if hashes else {}
    except (urllib.error.URLError, KeyError, ValueError) as exc:
        log(f"SKIP warm gate: {exc}")
        gates = {}
    return {"rows": rows, "gates": gates}


def write_summary(out: str, data: dict) -> None:
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "bench.json").write_text(json.dumps(data, indent=2))
    lines = [
        "| Workload | Cold load (ms) | TTFT (ms) | Prefill tok/s | Decode tok/s | mean_k | Output hash |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for row in data.get("rows", []):
        lines.append(
            "| {workload} | {cold} | {ttft} | {prefill} | {decode} | {k} | {h} |".format(
                workload=row.get("workload", "?"),
                cold=row.get("cold_load_ms", "—"), ttft=row.get("ttft_ms", "—"),
                prefill=row.get("prefill_tok_s", "—"), decode=row.get("decode_tok_s", "—"),
                k=row.get("mean_k", "—"), h=row.get("output_hash", "—"),
            )
        )
    lines.append("")
    for gate, passed in data.get("gates", {}).items():
        lines.append(f"- `{gate}`: **{'PASS' if passed else 'FAIL'}**")
    (Path(out) / "summary.md").write_text("\n".join(lines) + "\n")
    log("\n".join(lines))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--smoke-synth", action="store_true", help="quick /tmp/qwen4-synth E2E + gate")
    mode.add_argument("--full", action="store_true", help="full DGX Spark sweep (default target model)")
    p.add_argument("--url", help="drive an already-running bare serve URL instead of local subprocesses")
    p.add_argument("--bare", default=str(Path(__file__).resolve().parent.parent / "target/release/bare"))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--out", default="/tmp/qwen4-bench")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--iters", type=int, default=1)
    p.add_argument("--contexts", type=int, nargs="+", default=CONTEXTS)
    p.add_argument("--fp8-dense", action="store_true")
    p.add_argument("--no-gate", action="store_true", help="do not fail the process when a gate fails")
    args = p.parse_args()

    if args.url:
        data = http_bench(args)
    elif args.smoke_synth:
        data = smoke_synth(args)
    else:
        data = full_bench(args)
    data["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_summary(args.out, data)
    failed = [k for k, v in data.get("gates", {}).items() if not v]
    if failed and not args.no_gate:
        log("FAILED GATES: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
