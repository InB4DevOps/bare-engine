#!/usr/bin/env python3
"""DGX Spark Qwen4 CLI benchmark + lossless verification harness.

Standard library only. GPU subprocesses are serialised with
``flock /tmp/bare-gpu.lock``; ``--url`` instead drives an already-running
``bare serve`` over HTTP (no GPU subprocesses, no flock needed).

Examples:
    python3 scripts/bench_qwen4.py --smoke-synth --out /tmp/qwen4-smoke
    python3 scripts/bench_qwen4.py --full --fp8-dense --out /tmp/qwen4-full
    python3 scripts/bench_qwen4.py --url http://127.0.0.1:8080 --out /tmp/qwen4-http

``bare bench --json`` emits one machine-readable line per run::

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
        bare, "bench", model, "--json", "--tokens", str(tokens), "--warmup", str(warmup),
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


def post_chat(
    url: str,
    messages: list[dict],
    model: str,
    max_tokens: int = 128,
    reasoning_effort: str | None = None,
) -> tuple[str, dict]:
    req_obj: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    if reasoning_effort:
        req_obj["reasoning_effort"] = reasoning_effort
    body = json.dumps(req_obj).encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as response:
        payload = json.loads(response.read())
    msg = payload["choices"][0]["message"]
    reasoning = msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    tools = json.dumps(msg.get("tool_calls") or [], separators=(",", ":"))
    combined = f"R:{reasoning}|C:{content}|T:{tools}"
    return combined, payload.get("usage") or {}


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
        extra = ["--chat", "--prompt", prompt]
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
    first_reply = ""
    for item in CATEGORIES:
        name, prompt, *effort = item
        eff = effort[0] if effort else None
        t0 = time.monotonic()
        try:
            text, usage = post_chat(
                args.url,
                [{"role": "user", "content": prompt}],
                args.model or "qwen4-35b-a3b",
                max_tokens=args.tokens,
                reasoning_effort=eff,
            )
        except (urllib.error.URLError, KeyError, ValueError) as exc:
            log(f"SKIP {name}: {exc}")
            continue
        if not first_reply:
            first_reply = text
        elapsed = time.monotonic() - t0
        digest = hash_text(text)
        rows.append({
            "workload": name,
            "ttft_ms": usage.get("ttft_ms"),
            "decode_tok_s": usage.get("decode_tok_s"),
            "mean_k": usage.get("mean_k"),
            "elapsed_s": round(elapsed, 3),
            "output_hash": digest,
        })
    # Multi-turn warm .bssd restore: turn 1 populates cache, turn 2 extends turn 1,
    # then a second turn-2 request after another prompt evicts live state so `.bssd` / L1
    # prefix restore is exercised and must produce the exact same hash.
    gates = {}
    try:
        base_msgs = [
            {"role": "user", "content": CATEGORIES[0][1]},
            {"role": "assistant", "content": "fn parse_line(s: &str) {}"},
            {"role": "user", "content": "Now add error handling."},
        ]
        cold_turn, _ = post_chat(
            args.url, base_msgs, args.model or "qwen4-35b-a3b",
            max_tokens=args.tokens, reasoning_effort="off",
        )
        # Interleave an unrelated request to force prefix restore on the follow-up.
        _ = post_chat(
            args.url, [{"role": "user", "content": CATEGORIES[3][1]}],
            args.model or "qwen4-35b-a3b", max_tokens=4, reasoning_effort="off",
        )
        t0 = time.monotonic()
        warm_turn, warm_usage = post_chat(
            args.url, base_msgs, args.model or "qwen4-35b-a3b",
            max_tokens=args.tokens, reasoning_effort="off",
        )
        cold_hash = hash_text(cold_turn)
        warm_hash = hash_text(warm_turn)
        rows.append({
            "workload": "Multi-Turn .bssd Prefix-Cache Hit (warm)",
            "ttft_ms": warm_usage.get("ttft_ms"),
            "decode_tok_s": warm_usage.get("decode_tok_s"),
            "elapsed_s": round(time.monotonic() - t0, 3),
            "output_hash": warm_hash,
        })
        gates["bssd_warm_equals_cold"] = (cold_hash == warm_hash) and (cold_turn != "R:|C:|T:[]")
    except (urllib.error.URLError, KeyError, ValueError) as exc:
        log(f"SKIP warm gate: {exc}")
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
