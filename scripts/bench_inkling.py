#!/usr/bin/env python3
"""Inkling-2-Mini DFlash2 shortlist A/B benchmark + lossless-parity harness.

Standard library only. Every GPU subprocess is serialised with
``flock /tmp/bare-gpu.lock`` unless this script is already running under that
lock (nested `flock` would deadlock). ``HF_HUB_OFFLINE=1`` is always exported so
no network bandwidth is used.

For each representative workload three ``bare bench`` runs are compared:

* ``plain``                     -- no speculative drafter
* ``dflash2_no_shortlist``      -- full-vocabulary DFlash2 draft head
* ``dflash2_shortlist_64k``     -- DFlash2 with the automatic 64K lossless shortlist

The plain run uses ``bare bench --verify-baseline`` so its target-only greedy
decode goes through the same block-verify kernel as speculative verification.
All three must emit the same greedy FNV-1a token hash. ``bare bench --json`` emits one
machine-readable line per run::

    BARE_BENCH_JSON {"output_hash": "...", "decode_tok_s": 42.1, ...}

Examples:
    python3 -P scripts/bench_inkling.py --tokens 64 --warmup 1 --iters 2 \
        --max-seq-len 8192
    python3 -P scripts/bench_inkling.py --fp8-dense --out /tmp/inkling-ab
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

GPU_LOCK = "/tmp/bare-gpu.lock"
INKLING_SNAPSHOT = (
    "/home/decapostos/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/"
    "snapshots/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
)
DFASH2_SNAPSHOT = (
    "/home/decapostos/.cache/huggingface/hub/models--incoai--Inkling-2-Mini-DFlash2/"
    "snapshots/4f9088ea66c21f2b99ed657d1941c306b03e84d2"
)
DEFAULT_BARE = str(Path(__file__).resolve().parent.parent / "target/release/bare")
DEFAULT_SHORTLIST_LEN = 131_072

# (label, prompt, use_chat_template)
WORKLOADS = [
    (
        "Rust code generation",
        "Write a Rust function that parses a line of JSON into a struct. Answer with code only.",
        True,
    ),
    (
        "Prose",
        "Describe a quiet morning by the sea in three paragraphs.",
        True,
    ),
    (
        "Reasoning",
        "Prove that the sum of the first n odd numbers is n squared. Show the argument step by step.",
        True,
    ),
]

MODES = ("plain", "dflash2_no_shortlist", "dflash2_shortlist")


def log(msg: str) -> None:
    print(msg, flush=True)


def already_locked() -> bool:
    """True when an ancestor already holds the GPU lock (avoid nesting)."""
    try:
        fd = os.open(GPU_LOCK, os.O_CREAT | os.O_RDWR, 0o666)
    except OSError:
        return True
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


NESTED_LOCK = already_locked()


def run_cmd(args: list[str], timeout: int = 1800) -> tuple[int, str]:
    """Run a GPU command under the shared lock; return (rc, combined output)."""
    cmd = args if NESTED_LOCK else ["flock", GPU_LOCK, *args]
    log(f"$ {shlex.join(cmd)}")
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["PATH"] = os.pathsep.join(
        [str(Path.home() / ".cargo/bin"), "/usr/local/cuda/bin", env.get("PATH", "")]
    )
    try:
        proc = subprocess.run(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        return 127, f"missing executable: {exc}"
    except subprocess.TimeoutExpired:
        return 124, f"timeout after {timeout}s"
    return proc.returncode, proc.stdout


def parse_bench(output: str) -> dict:
    for line in reversed(output.splitlines()):
        if line.startswith("BARE_BENCH_JSON "):
            try:
                return json.loads(line[len("BARE_BENCH_JSON ") :])
            except json.JSONDecodeError:
                pass
    return {}


def bench(args: argparse.Namespace, mode: str, prompt: str, use_chat: bool) -> dict:
    cmd = [
        args.bare,
        "bench",
        args.model,
        "--json",
        "--tokens",
        str(args.tokens),
        "--warmup",
        str(args.warmup),
        "--iters",
        str(args.iters),
        "--max-seq-len",
        str(args.max_seq_len),
        "--prompt",
        prompt,
    ]
    if use_chat:
        cmd.append("--chat")
    if mode == "plain":
        # Same target block-verify kernel as speculative verification, so the
        # greedy hash comparison is apples-to-apples (bare bench default uses
        # the faster single-token graphed path with slightly different logits).
        cmd.append("--verify-baseline")
    if args.fp8_dense:
        cmd.append("--fp8-dense")
    if mode != "plain":
        cmd.extend(["--spec", "--drafter", args.drafter])
        if mode == "dflash2_no_shortlist":
            cmd.append("--no-shortlist")
        else:
            cmd.extend(["--shortlist-len", str(args.shortlist_len)])
    rc, out = run_cmd(cmd)
    data = parse_bench(out)
    data.update(rc=rc, mode=mode, detail=out.strip()[-1600:])
    return data


def fmt(value: object, spec: str = ".1f") -> str:
    if isinstance(value, (int, float)):
        return format(value, spec)
    return "—" if value is None else str(value)


def write_summary(args: argparse.Namespace, rows: list[dict], gates: dict[str, bool]) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": args.model,
        "drafter": args.drafter,
        "dflash2_checkpoint": DFASH2_SNAPSHOT,
        "config": {
            "bare": args.bare,
            "tokens": args.tokens,
            "warmup": args.warmup,
            "iters": args.iters,
            "max_seq_len": args.max_seq_len,
            "fp8_dense": args.fp8_dense,
            "shortlist_len": args.shortlist_len,
        },
        "rows": rows,
        "gates": gates,
    }
    (out / "summary.json").write_text(json.dumps(data, indent=2) + "\n")

    lines = [
        "# Inkling-2-Mini DFlash2 shortlist A/B",
        "",
        f"- Model: `{args.model}`",
        f"- DFlash2: `{args.drafter}` (cached at `{DFASH2_SNAPSHOT}` when `dflash2`)",
        f"- Config: tokens={args.tokens}, warmup={args.warmup}, iters={args.iters}, "
        f"max_seq_len={args.max_seq_len}, fp8_dense={args.fp8_dense}, shortlist={args.shortlist_len}",
        "",
        "| Workload | Mode | Prefill tok/s | TTFT (ms) | Decode tok/s | Best tok/s | mean_k | Accept % | Hash |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for row in rows:
        lines.append(
            "| {workload} | {mode} | {prefill} | {ttft} | {decode} | {best} | {k} | {accept} | `{h}` |".format(
                workload=row.get("workload", "?"),
                mode=row.get("mode", "?"),
                prefill=fmt(row.get("prefill_tok_s")),
                ttft=fmt(row.get("ttft_ms")),
                decode=fmt(row.get("decode_tok_s")),
                best=fmt(row.get("decode_tok_s_best")),
                k=fmt(row.get("mean_k"), ".2f"),
                accept=fmt(row.get("accept_rate_pct")),
                h=row.get("output_hash", "—"),
            )
        )
    lines.append("")
    lines.append("## Lossless parity gates")
    lines.append("")
    for gate, passed in gates.items():
        lines.append(f"- `{gate}`: **{'PASS' if passed else 'FAIL'}**")
    summary = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(summary)
    log(summary)
    return data


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bare", default=DEFAULT_BARE, help="path to the release bare binary")
    p.add_argument(
        "--model",
        default=INKLING_SNAPSHOT,
        help="Inkling-2-Mini checkpoint directory or HF repo (defaults to the local offline snapshot)",
    )
    p.add_argument("--drafter", default="dflash2", help="'dflash2' or a DFlash2 checkpoint path")
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--fp8-dense", action=argparse.BooleanOptionalAction, default=True,
                   help="FP8 dense projections / LM head (default: enabled)")
    p.add_argument("--shortlist-len", type=int, default=DEFAULT_SHORTLIST_LEN,
                   help="DFlash2 shortlist rows (default: 131072)")
    p.add_argument("--out", default="/tmp/inkling-bench")
    p.add_argument("--no-gate", action="store_true", help="do not fail the process when a gate fails")
    args = p.parse_args()

    if not Path(args.bare).is_file():
        log(f"missing bare binary: {args.bare} (build with cargo build --release -p bare-cli)")
        return 2
    log(f"DFlash2 cache: {DFASH2_SNAPSHOT}")
    log(f"GPU lock: {'inherited' if NESTED_LOCK else GPU_LOCK} | HF_HUB_OFFLINE=1")

    rows: list[dict] = []
    for label, prompt, use_chat in WORKLOADS:
        for mode in MODES:
            row = bench(args, mode, prompt, use_chat)
            row["workload"] = label
            rows.append(row)
            log(
                f"{label} / {mode}: rc={row['rc']} hash={row.get('output_hash', '—')} "
                f"decode={fmt(row.get('decode_tok_s'))} tok/s mean_k={fmt(row.get('mean_k'), '.2f')}"
            )

    gates: dict[str, bool] = {}
    for label, _, _ in WORKLOADS:
        by_mode = {r["mode"]: r for r in rows if r["workload"] == label}
        plain = by_mode["plain"].get("output_hash")
        no_sl = by_mode["dflash2_no_shortlist"].get("output_hash")
        sl = by_mode["dflash2_shortlist"].get("output_hash")
        gates[f"{label}: spec_equals_plain_greedy"] = bool(plain and no_sl and plain == no_sl)
        gates[f"{label}: shortlist_equals_no_shortlist"] = bool(no_sl and sl and no_sl == sl)
        gates[f"{label}: deterministic"] = all(
            r.get("deterministic") is True for r in by_mode.values()
        )
    gates["all_runs_ok"] = all(r["rc"] == 0 for r in rows)
    gates["spec_equals_plain_greedy"] = all(
        v for k, v in gates.items() if k.endswith("spec_equals_plain_greedy")
    )
    gates["lossless_parity"] = all(gates.values())

    write_summary(args, rows, gates)
    failed = [name for name, passed in gates.items() if not passed]
    if failed and not args.no_gate:
        log("FAILED GATES: " + ", ".join(failed))
        return 1
    log("spec_equals_plain_greedy: PASS" if not failed else "spec_equals_plain_greedy: FAIL")
    return 0


if __name__ == "__main__":
    sys.exit(main())
