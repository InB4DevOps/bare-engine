#!/usr/bin/env python3
"""Muse Glimmer 1.5 GB10 benchmark, lossless-parity and A/B harness.

Modelled on ``scripts/bench_inkling.py`` and ``scripts/bare_reference.py``.
Every GPU subprocess runs under ``flock /tmp/bare-gpu.lock``; with
``--auto-pause-qwen4-service`` the production ``bare-qwen4.service`` is stopped
inside that lock and restarted by an EXIT trap that waits for HTTP 200 on
``http://127.0.0.1:8080/health``. ``HF_HUB_OFFLINE=1`` is always exported.

Suites
------
pins    Raw ``The capital of France is`` with 32 / 512 output tokens. The FNV-1a
        hashes must equal the pinned 98ca674 values and plain == dflash2.
prefill Deterministic 2K / 8K / 32K token prompts (tokenised exactly through
        ``muse_oracle.py tokenize``), plain and dflash2.
decode  128--256 token decodes over Prose, Rust code, Math reasoning and
        Code copy/edit, plain and dflash2, asserting identical greedy IDs.
ab      Interleaved A B B A comparison of two binaries. The default arms are
        the same binary with BARE_MUSE_PREFILL_CHUNK=32 (the old chunks(32)
        outer loop) and =1024 (the fix); identical output is required. Prefill
        cases use `bare run` because `bare bench` bypasses the chunk loop.

Example:
    python3 -P scripts/bench_muse.py --auto-pause-qwen4-service \
        --baseline target/release/bare --candidate target/release/bare \
        --pairs 2 --iters 1 --out /tmp/muse-bench
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

GPU_LOCK = "/tmp/bare-gpu.lock"
MODEL = "/home/decapostos/models/Muse-Glimmer-1.5-30B-NVFP4"
ASSISTANT = MODEL + "-assistant"
ORACLE_PY = "/home/decapostos/.local/opt/tensorfold-studio/venv/bin/python"
ORACLE = str(Path(__file__).resolve().with_name("muse_oracle.py"))
DEFAULT_BARE = str(Path(__file__).resolve().parent.parent / "target/release/bare")
PINS = {32: "3e6fceddff6aade1", 512: "b564c84f2ab56665"}

# (label, prompt, use_chat_template, output tokens)
WORKLOADS = [
    ("Prose", "Describe a quiet morning by the sea in three paragraphs.", True, 128),
    (
        "Rust code",
        "Write a Rust function that parses a line of JSON into a struct. Answer with code only.",
        True,
        128,
    ),
    (
        "Math reasoning",
        "Prove that the sum of the first n odd numbers is n squared. Show the argument step by step.",
        True,
        256,
    ),
    (
        "Code copy/edit",
        "Copy this Rust function exactly, then change only the error type to anyhow::Error:\n"
        "fn read(path: &str) -> std::io::Result<String> {\n"
        "    std::fs::read_to_string(path)\n}\n",
        True,
        256,
    ),
]

PREFILL_SIZES = (2048, 8192, 32768)
MODES = ("plain", "dflash2")
SEED_PARAGRAPH = (
    "The quick brown fox jumps over the lazy dog while the measured signal "
    "moves through a narrow channel. "
)
# 32K tokens of SEED_PARAGRAPH decode to ~176 KB, above Linux's 128 KiB
# MAX_ARG_STRLEN cap for `bare bench --prompt`; this denser text stays under it.
COMPACT_SEED_PARAGRAPH = "a cat sat on a mat. "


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

PAUSE_SCRIPT = r'''
set +e
was_active=0
if systemctl --user is-active --quiet bare-qwen4.service; then
  was_active=1
  trap 'systemctl --user start bare-qwen4.service; for i in $(seq 1 60); do curl -fsS http://127.0.0.1:8080/health >/dev/null 2>&1 && break; sleep 1; done' EXIT
  systemctl --user stop bare-qwen4.service || exit 1
fi
"$@"
rc=$?
exit $rc
'''


def run_cmd(
    args: list[str],
    timeout: int = 3600,
    extra_env: dict[str, str] | None = None,
    pause_service: bool = False,
) -> tuple[int, str]:
    """Run a GPU command under the shared lock, optionally pausing qwen4."""
    if pause_service:
        inner = ["/bin/bash", "-c", PAUSE_SCRIPT, "_", *args]
        cmd = inner if NESTED_LOCK else ["flock", GPU_LOCK, *inner]
    else:
        cmd = args if NESTED_LOCK else ["flock", GPU_LOCK, *args]
    rendered = shlex.join(cmd)
    log(f"$ {rendered[:400]}{' …' if len(rendered) > 400 else ''}")
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["PATH"] = os.pathsep.join(
        [str(Path.home() / ".cargo/bin"), "/usr/local/cuda/bin", env.get("PATH", "")]
    )
    if extra_env:
        env.update(extra_env)
    try:
        proc = subprocess.run(
            cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env=env, timeout=timeout,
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


TOKENIZE_FILE_HELPER = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import muse_oracle as oracle
tokens = int(sys.argv[4])
tokenizer = oracle.load_tokenizer(sys.argv[2])
ids = tokenizer(open(sys.argv[3]).read(), add_special_tokens=False)["input_ids"][:tokens]
text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
with open(sys.argv[5], "w") as out:
    json.dump({"token_ids": ids, "token_count": len(ids), "text": text,
               "fnv1a": oracle.fnv1a_tokens(ids)}, out, ensure_ascii=False)
    out.write("\n")
"""


def exact_prompt(tokens: int, args: argparse.Namespace, out_dir: Path) -> str:
    """Deterministic prompt tokenised to exactly `tokens` IDs by the oracle."""
    dst = out_dir / f"prompt-{tokens}.json"
    seed = COMPACT_SEED_PARAGRAPH if tokens >= 32768 else SEED_PARAGRAPH
    reps = tokens // 12 + 32
    for _ in range(6):
        long_text = seed * reps
        if len(long_text) > 100_000:
            # Linux caps a single argv string near 128 KiB; 32K-token prompts
            # exceed it, so hand the long text to the oracle helper via a file.
            text_file = out_dir / f"oracle-text-{tokens}.txt"
            text_file.write_text(long_text)
            cmd = [
                args.oracle_python, "-c", TOKENIZE_FILE_HELPER,
                str(Path(args.oracle).resolve().parent), args.model,
                str(text_file), str(tokens), str(dst),
            ]
        else:
            cmd = [
                args.oracle_python, args.oracle, "tokenize",
                "--model-dir", args.model, "--text", long_text,
                "--tokens", str(tokens), "--out", str(dst),
            ]
        proc = subprocess.run(cmd, text=True, capture_output=True)
        if len(long_text) > 100_000:
            (out_dir / f"oracle-text-{tokens}.txt").unlink(missing_ok=True)
        if proc.returncode != 0:
            raise SystemExit(f"oracle tokenize failed: {proc.stderr[-1000:]}")
        data = json.loads(dst.read_text())
        if data["token_count"] == tokens:
            log(f"oracle built a {tokens}-token prompt from {reps} repetitions")
            return data["text"]
        reps = reps * 2
    raise SystemExit(f"oracle could not build a {tokens}-token prompt")


def bench(
    args: argparse.Namespace,
    binary: str,
    prompt: str,
    tokens: int,
    mode: str,
    use_chat: bool,
    chunk: int | None = None,
    max_seq_len: int | None = None,
) -> dict:
    cmd = [
        binary, "bench", args.model, "--json",
        "--prompt", prompt,
        "--tokens", str(tokens),
        "--warmup", str(args.warmup),
        "--iters", str(args.iters),
        "--max-mem-gb", str(args.max_mem_gb),
        "--max-seq-len", str(max_seq_len or args.max_seq_len),
        "--mode", args.mode,
    ]
    if use_chat:
        cmd.append("--chat")
    if mode == "dflash2":
        cmd.extend(["--drafter", args.drafter])
    env = {}
    if chunk is not None:
        env["BARE_MUSE_PREFILL_CHUNK"] = str(chunk)
    rc, out = run_cmd(cmd, extra_env=env, pause_service=args.auto_pause_qwen4_service)
    data = parse_bench(out)
    data.update(
        rc=rc, mode=mode, binary=binary, chunk=chunk,
        token_ids=None, detail=out.strip()[-1200:],
    )
    return data


def fmt(value: object, spec: str = ".1f") -> str:
    if isinstance(value, (int, float)):
        return format(value, spec)
    return "—" if value is None else str(value)


def run_engine(
    args: argparse.Namespace,
    binary: str,
    prompt: str,
    chunk: int | None,
) -> dict:
    """Measure the cancellable prefill path with ``bare run``.

    ``bare bench`` shares Qwen3.5's ``generate_stream`` and prefills the whole
    prompt in one call, so BARE_MUSE_PREFILL_CHUNK cannot affect it. Only
    ``bare run`` / chat / serve go through ``Backend::generate`` where the
    outer chunk loop lives; this is the correct A/B path for the chunk fix.
    """
    cmd = [
        binary, "run", args.model,
        "--prompt", prompt,
        "--max-tokens", "1",
        "--max-mem-gb", str(args.max_mem_gb),
        "--max-seq-len", str(args.max_seq_len),
        "--mode", args.mode,
    ]
    env = {"BARE_MUSE_PREFILL_CHUNK": str(chunk)} if chunk is not None else {}
    rc, out = run_cmd(cmd, extra_env=env, pause_service=args.auto_pause_qwen4_service)
    prefill_ms = None
    output = None
    for line in out.splitlines():
        if line.strip().startswith("Prefill"):
            tail = line.rsplit(":", 1)[-1].strip()
            try:
                prefill_ms = float(tail.split()[0])
            except (ValueError, IndexError):
                pass
        if line.startswith("Output     : "):
            output = line[len("Output     : "):]
    return {
        "rc": rc, "prefill_ms": prefill_ms, "output": output,
        "chunk": chunk, "detail": out[-800:],
    }


def hash_of(row: dict) -> str | None:
    return row.get("output_hash") if isinstance(row.get("output_hash"), str) else None


def write_summary(args: argparse.Namespace, rows: list[dict], gates: dict[str, bool], ab: list[dict]) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "base_commit": "98ca674",
        "model": args.model,
        "drafter": args.drafter,
        "assistant": ASSISTANT,
        "config": {
            "bare": args.bare, "warmup": args.warmup, "iters": args.iters,
            "max_mem_gb": args.max_mem_gb, "max_seq_len": args.max_seq_len,
            "mode": args.mode, "pins": PINS,
        },
        "rows": rows,
        "gates": gates,
        "ab": ab,
    }
    (out / "summary.json").write_text(json.dumps(data, indent=2) + "\n")

    lines = [
        "# Muse Glimmer 1.5 30B NVFP4 benchmark",
        "",
        f"- Model: `{args.model}`; DFlash-2: `{args.drafter}`",
        f"- Commit: `98ca674` (baseline); execution mode `{args.mode}`; GPU lock `{GPU_LOCK}`",
        "- Lossless gate: `plain` output hash must equal `dflash2` on every workload.",
        "",
        "| Suite | Case | Mode | Prompt tok | Output tok | Prefill tok/s | TTFT ms | Decode tok/s | Output hash |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for row in rows:
        lines.append(
            "| {suite} | {case} | {mode} | {pt} | {ot} | {pf} | {ttft} | {dec} | `{h}` |".format(
                suite=row.get("suite", "?"), case=row.get("case", "?"),
                mode=row.get("mode", "?"),
                pt=fmt(row.get("prompt_tokens"), ".0f"),
                ot=fmt(row.get("completion_tokens"), ".0f"),
                pf=fmt(row.get("prefill_tok_s")), ttft=fmt(row.get("ttft_ms")),
                dec=fmt(row.get("decode_tok_s")), h=hash_of(row) or "—",
            )
        )
    lines += ["", "## Lossless parity and pin gates", ""]
    for gate, passed in gates.items():
        lines.append(f"- `{gate}`: **{'PASS' if passed else 'FAIL'}**")
    lines += [
        "", "## A/B: chunks(32) baseline vs 1024-chunk candidate", "",
        "Prefill cases use `bare run` (the cancellable `Backend::generate` path);",
        "`bare bench` bypasses the chunk loop and is used only for pins/decode A/B.",
        "A negative prefill-ms delta means the candidate is faster.", "",
        "| Case | Prefill ms A→B | Prefill tok/s A→B | TTFT ms A→B | Decode tok/s A→B | Identical output |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for case in ab:
        lines.append(
            "| {case} | {pms} | {pf} | {ttft} | {dec} | {same} |".format(
                case=case["case"], pms=case.get("delta_prefill_ms", "—"),
                pf=case.get("delta_prefill_tok_s", "—"),
                ttft=case.get("delta_ttft_ms", "—"),
                dec=case.get("delta_decode_tok_s", "—"),
                same="yes" if case.get("identical") else "NO",
            )
        )
    summary = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(summary)
    log(summary)
    return data


def run_suites(args: argparse.Namespace, rows: list[dict], gates: dict[str, bool]) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    suites = {"pins", "prefill", "decode"} if args.suite == "all" else {args.suite}

    if "pins" in suites:
        for tokens, pin in PINS.items():
            pair = {}
            for mode in MODES:
                row = bench(args, args.bare, "The capital of France is", tokens, mode, False)
                row.update(suite="pins", case=f"raw/{tokens}", expected_hash=pin)
                rows.append(row)
                pair[mode] = row
            h = hash_of(pair["plain"])
            gates[f"pins/{tokens}:hash"] = h == pin
            gates[f"pins/{tokens}:plain_equals_dflash2"] = bool(
                h and h == hash_of(pair["dflash2"])
            )

    if "prefill" in suites:
        for size in args.prefill_sizes:
            prompt = exact_prompt(size, args, out_dir)
            pair = {}
            for mode in MODES:
                row = bench(args, args.bare, prompt, 16, mode, False)
                row.update(suite="prefill", case=f"{size}tok")
                rows.append(row)
                pair[mode] = row
            gates[f"prefill/{size}:plain_equals_dflash2"] = bool(
                hash_of(pair["plain"]) and hash_of(pair["plain"]) == hash_of(pair["dflash2"])
            )

    if "decode" in suites:
        for label, prompt, use_chat, tokens in WORKLOADS:
            pair = {}
            for mode in MODES:
                row = bench(args, args.bare, prompt, tokens, mode, use_chat)
                row.update(suite="decode", case=label)
                rows.append(row)
                pair[mode] = row
            gates[f"decode/{label}:plain_equals_dflash2"] = bool(
                hash_of(pair["plain"]) and hash_of(pair["plain"]) == hash_of(pair["dflash2"])
            )


def run_ab(args: argparse.Namespace, ab: list[dict]) -> None:
    cases = []
    if args.suite in {"all", "prefill"}:
        cases += [(f"prefill/{n}tok/plain", n, 16, False, "plain") for n in args.prefill_sizes]
    if args.suite in {"all", "decode"}:
        cases += [(f"decode/{label}/plain", 0, tokens, use_chat, "plain")
                  for label, _, use_chat, tokens in WORKLOADS]
    if args.suite in {"all", "pins"}:
        cases += [(f"pins/{n}/plain", 0, n, False, "plain") for n in PINS]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for label, prefill, tokens, use_chat, mode in cases:
        prompt = exact_prompt(prefill, args, out_dir) if prefill else (
            "The capital of France is" if label.startswith("pins/") else
            next(p for l, p, _, _ in WORKLOADS if label.split("/")[1] == l)
        )
        engine_ab = label.startswith("prefill/")
        deltas = {"prefill_ms": []} if engine_ab else {
            "prefill_tok_s": [], "ttft_ms": [], "decode_tok_s": []
        }
        reference = None
        identical = True
        for pair in range(args.pairs):
            order = [
                ("A", args.baseline, args.chunk_baseline),
                ("B", args.candidate, args.chunk_candidate),
            ]
            if pair % 2:
                order.reverse()  # A B B A across consecutive pairs
            rates = {}
            for arm, binary, chunk in order:
                if engine_ab:
                    row = run_engine(args, binary, prompt, chunk)
                    observed = row.get("output")
                    log(f"  {label} pair {pair + 1} {arm}: chunk={chunk} "
                        f"prefill_ms={fmt(row.get('prefill_ms'), '.0f')}")
                else:
                    row = bench(args, binary, prompt, tokens, mode, use_chat, chunk=chunk)
                    observed = hash_of(row)
                    log(f"  {label} pair {pair + 1} {arm}: hash={observed} "
                        f"ttft={fmt(row.get('ttft_ms'))} prefill={fmt(row.get('prefill_tok_s'))}")
                reference = reference if reference is not None else observed
                identical &= bool(observed) and observed == reference
                rates[arm] = row
            for key in deltas:
                a, b = rates["A"].get(key) or 0, rates["B"].get(key) or 0
                if a > 0:
                    deltas[key].append(100 * (b / a - 1))
        case = {"case": label, "identical": identical, "pairs": args.pairs}
        for key, values in deltas.items():
            if values:
                case[f"delta_{key}"] = (
                    f"{statistics.median(values):+.2f}% "
                    f"[{min(values):+.2f}%..{max(values):+.2f}%]"
                )
        ab.append(case)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bare", default=DEFAULT_BARE)
    p.add_argument("--baseline", help="A binary (default: --bare with BARE_MUSE_PREFILL_CHUNK=32)")
    p.add_argument("--candidate", help="B binary (default: --bare with BARE_MUSE_PREFILL_CHUNK=1024)")
    p.add_argument("--chunk-baseline", type=int, default=32)
    p.add_argument("--chunk-candidate", type=int, default=1024)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--drafter", default="dflash2")
    p.add_argument("--mode", default="exact", choices=["exact", "fast"])
    p.add_argument("--max-mem-gb", type=int, default=64)
    p.add_argument("--max-seq-len", type=int, default=40960)
    p.add_argument("--tokens", type=int, default=128, help="unused by fixed suites; reserved")
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--iters", type=int, default=1)
    p.add_argument("--pairs", type=int, default=2)
    p.add_argument("--suite", default="all", choices=["all", "pins", "prefill", "decode"])
    p.add_argument("--prefill-sizes", default=",".join(str(n) for n in PREFILL_SIZES),
                   help="comma-separated prefill token counts (default: 2048,8192,32768)")
    p.add_argument("--out", default="/tmp/muse-bench")
    p.add_argument("--oracle", default=ORACLE)
    p.add_argument("--oracle-python", default=ORACLE_PY)
    p.add_argument("--auto-pause-qwen4-service", action="store_true")
    p.add_argument("--ab-only", action="store_true")
    p.add_argument("--no-gate", action="store_true")
    args = p.parse_args()

    for binary in [args.bare, args.baseline, args.candidate]:
        if binary and not Path(binary).is_file():
            log(f"missing bare binary: {binary} (build with cargo build --release -p bare-cli)")
            return 2
    args.baseline = args.baseline or args.bare
    args.candidate = args.candidate or args.bare
    args.prefill_sizes = tuple(int(s) for s in args.prefill_sizes.split(",") if s)
    log(f"GPU lock: {'inherited' if NESTED_LOCK else GPU_LOCK} | HF_HUB_OFFLINE=1")
    log(f"Assistant auto-discovery: sibling of {args.model} -> {ASSISTANT}")

    rows: list[dict] = []
    gates: dict[str, bool] = {}
    ab: list[dict] = []
    if not args.ab_only:
        run_suites(args, rows, gates)
        gates["all_runs_ok"] = all(r["rc"] == 0 for r in rows)
        gates["lossless_parity"] = all(
            v for k, v in gates.items() if k.endswith("plain_equals_dflash2")
        )
    run_ab(args, ab)
    gates["ab_identical_output"] = all(case["identical"] for case in ab)
    write_summary(args, rows, gates, ab)
    failed = [name for name, passed in gates.items() if not passed]
    if failed and not args.no_gate:
        log("FAILED GATES: " + ", ".join(failed))
        return 1
    log("all gates PASS" if not failed else "gates reported above")
    return 0


if __name__ == "__main__":
    sys.exit(main())
