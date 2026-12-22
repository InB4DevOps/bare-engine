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
v010    Multi-context (2K / 8K / 32K) A/B/B/A comparison of two binaries for
        realistic Prose, Rust code, Copy/Edit and Multi-turn Agentic prompts.
        Covers BF16 and ``--nvfp4-kv`` KV, EXACT and FAST execution, greedy
        and production sampling (0.2 / 0.8 / 8 / 0.0 / 1.0), plain and
        DFlash-2, with output-hash parity gates (plain == dflash2 and A == B).
        The default ``reference`` profile covers every factor and every
        context/workload pair with a compact set of cells; ``--v010-full``
        expands to the complete Cartesian product. Optional passthrough flags
        (``--verify-width``, ``--workspace-index``, ``--no-codrafter``,
        ``--codrafter-calib``) are forwarded only when given so a v0.9.5
        binary can be compared with a v0.10.0 binary without unknown-flag
        errors.

Example:
    python3 -P scripts/bench_muse.py --auto-pause-qwen4-service \
        --baseline target/release/bare --candidate target/release/bare \
        --pairs 2 --iters 1 --out /tmp/muse-bench
    python3 -P scripts/bench_muse.py --suite v010 --out /tmp/muse-v010 \
        --baseline /tmp/bare-v095-ref/target/release/bare \
        --candidate target/release/bare
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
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

V010_CONTEXTS = (2048, 8192, 32768)
V010_DECODE_TOKENS = {2048: 64, 8192: 64, 32768: 32}
V010_EXEC_MODES = ("exact", "fast")
V010_KV_FORMATS = ("bf16", "nvfp4")
V010_SAMPLINGS = ("greedy", "prod")
V010_DRAFTERS = ("plain", "dflash2")
PRODUCTION_SAMPLING = {
    "temperature": 0.2,
    "top_p": 0.8,
    "top_k": 8,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
    "seed": 42,
}
COMPACT_V010_FILLER = "a cat sat on a mat. "

# (label, realistic task suffix, realistic context filler). Prompts are built
# to an exact token count with the oracle: repeated filler followed by the task.
V010_WORKLOADS = [
    (
        "Prose",
        "Write three polished paragraphs about a quiet morning by the sea. Cover "
        "the light on the water, the harbor waking up, and one small human detail. "
        "Keep the prose concrete, calm, and free of cliches.",
        "the sea was calm and the sky was blue. the boat went out at dawn and the "
        "sun came up over the bay. a small bird sat on the rail and the tide moved "
        "in. ",
    ),
    (
        "Rust code",
        "Write a Rust function that parses a line of JSON into a struct. Answer "
        "with code only.",
        "pub fn read(path: &str) -> std::io::Result<String> {\n"
        "    std::fs::read_to_string(path)\n}\n"
        "pub fn parse_line(line: &str) -> Result<Row, Error> {\n"
        "    let mut out = Row::default();\n"
        "    for field in line.split(',') { out.apply(field)?; }\n"
        "    Ok(out)\n}\n",
    ),
    (
        "Copy/Edit",
        "You are editing a Rust workspace. Copy this Rust function exactly, then "
        "change only the error type to anyhow::Error:\n"
        "fn read(path: &str) -> std::io::Result<String> {\n"
        "    std::fs::read_to_string(path)\n}\n",
        "fn read(path: &str) -> std::io::Result<String> {\n"
        "    std::fs::read_to_string(path)\n}\n"
        "fn write(path: &str, text: &str) -> std::io::Result<()> {\n"
        "    std::fs::write(path, text)\n}\n"
        "fn load(path: &str) -> std::io::Result<Row> {\n"
        "    let text = read(path)?;\n"
        "    parse_line(&text)\n}\n",
    ),
    (
        "Multi-turn Agentic",
        "User: The Muse Glimmer decode test fails when a 32K prompt wraps the local ring.\n"
        "Assistant: I will inspect the cache restore path and the ring wrap assertions.\n"
        "Tool read_file crates/bare-model/tests/muse_glimmer_torture.rs: returned lines "
        "1 to 80 with exit code 0.\n"
        "Tool run_test muse_glimmer_torture: FAILED at pos 2176 in wrap-B.\n"
        "User: Continue debugging. Propose the next concrete edit and the exact "
        "verification command to run.",
        "tool read_file returned lines 1 to 40 of crates/bare-cli/src/main.rs with "
        "exit code 0. tool grep found fn attend in crates/bare-model/src/muse_glimmer/"
        "prefill.rs at line 202. tool cargo test reported 12 passed and 0 failed. "
        "tool git status showed a clean worktree on the feature branch. ",
    ),
]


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


def fnv1a_tokens(ids: list[int]) -> str:
    """Match ``fnv1a_tokens`` in crates/bare-cli/src/main.rs (u64 hex)."""
    h = 0xCBF29CE484222325
    for value in ids:
        for byte in int(value).to_bytes(4, "little", signed=False):
            h ^= byte
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def passthrough_args(args: argparse.Namespace) -> list[str]:
    """Only forward optional newer-binary flags when the user specified them."""
    flags: list[str] = []
    if getattr(args, "verify_width", None) is not None:
        flags.extend(["--verify-width", str(args.verify_width)])
    for path in getattr(args, "workspace_index", None) or []:
        flags.extend(["--workspace-index", path])
    if getattr(args, "no_codrafter", False):
        flags.append("--no-codrafter")
    if getattr(args, "codrafter_calib", False):
        flags.append("--codrafter-calib")
    return flags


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


TOKENIZE_V010_HELPER = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import muse_oracle as oracle
tokenizer = oracle.load_tokenizer(sys.argv[2])
target = int(sys.argv[3])
base_text = open(sys.argv[4]).read()
filler_text = open(sys.argv[5]).read()
base_ids = tokenizer(base_text, add_special_tokens=False)["input_ids"]
piece = tokenizer(filler_text, add_special_tokens=False)["input_ids"]
if not piece:
    raise SystemExit("empty filler")
reps = (target * 2) // len(piece) + 16
full_text = filler_text * reps + base_text
full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
if len(full_ids) < target:
    raise SystemExit(f"filler too short: {len(full_ids)} < {target}")
offset = 0
text = None
re_ids = None
for attempt in range(32):
    start = max(0, len(full_ids) - (target + offset))
    ids = full_ids[start:]
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    re_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    diff = len(re_ids) - target
    if diff == 0:
        break
    offset -= diff
    if target + offset <= 1 or target + offset > len(full_ids):
        raise SystemExit(f"token count adjustment left range at attempt {attempt}: offset={offset}")
else:
    raise SystemExit(f"could not stabilise token count target={target} got={len(re_ids)}")
with open(sys.argv[6], "w") as out:
    json.dump({
        "token_ids": re_ids, "token_count": len(re_ids), "text": text,
        "text_bytes": len(text.encode()), "base_tokens": len(base_ids),
        "filler_tokens": len(ids) - len(base_ids),
        "fnv1a": oracle.fnv1a_tokens(re_ids),
    }, out, ensure_ascii=False)
    out.write("\n")
"""


def v010_prompt(
    args: argparse.Namespace,
    label: str,
    context: int,
    base: str,
    filler: str,
    out_dir: Path,
) -> str:
    """Exact-token realistic v010 prompt: context filler followed by the task."""
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")
    dst = out_dir / f"v010-prompt-{slug}-{context}.json"
    if dst.is_file():
        cached = json.loads(dst.read_text())
        if cached.get("token_count") == context:
            log(
                f"reusing {context}-token prompt for {label} "
                f"({cached.get('text_bytes', len(cached.get('text', '')))} bytes)"
            )
            return cached["text"]
    base_file = out_dir / f"v010-base-{slug}-{context}.txt"
    filler_file = out_dir / f"v010-filler-{slug}-{context}.txt"
    base_file.write_text(base)
    try:
        for use_filler, kind in ((filler, "context"), (COMPACT_V010_FILLER, "compact")):
            filler_file.write_text(use_filler)
            proc = subprocess.run(
                [
                    args.oracle_python, "-c", TOKENIZE_V010_HELPER,
                    str(Path(args.oracle).resolve().parent), args.model,
                    str(context), str(base_file), str(filler_file), str(dst),
                ],
                text=True, capture_output=True,
            )
            if proc.returncode != 0:
                raise SystemExit(f"oracle v010 tokenize failed: {proc.stderr[-1000:]}")
            data = json.loads(dst.read_text())
            if data["token_count"] != context:
                continue
            if data["text_bytes"] > 120_000 and kind != "compact":
                log(f"  {label} {context}: prompt is {data['text_bytes']} bytes; retrying compact filler")
                continue
            data["filler_kind"] = kind
            dst.write_text(json.dumps(data, ensure_ascii=False) + "\n")
            log(
                f"oracle built v010 {context}-token {label} prompt "
                f"({data['text_bytes']} bytes, filler={kind}, fnv1a={data['fnv1a']})"
            )
            return data["text"]
    finally:
        base_file.unlink(missing_ok=True)
        filler_file.unlink(missing_ok=True)
    raise SystemExit(f"oracle could not build a {context}-token v010 prompt for {label}")


def bench(
    args: argparse.Namespace,
    binary: str,
    prompt: str,
    tokens: int,
    mode: str,
    use_chat: bool,
    chunk: int | None = None,
    max_seq_len: int | None = None,
    extra_args: list[str] | None = None,
    exec_mode: str | None = None,
    nvfp4_kv: bool = False,
) -> dict:
    cmd = [
        binary, "bench", args.model, "--json",
        "--prompt", prompt,
        "--tokens", str(tokens),
        "--warmup", str(args.warmup),
        "--iters", str(args.iters),
        "--max-mem-gb", str(args.max_mem_gb),
        "--max-seq-len", str(max_seq_len or args.max_seq_len),
        "--mode", exec_mode or args.mode,
    ]
    if use_chat:
        cmd.append("--chat")
    if mode == "dflash2":
        cmd.extend(["--drafter", args.drafter])
    if nvfp4_kv:
        cmd.append("--nvfp4-kv")
    cmd.extend(extra_args or [])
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


def parse_run_output(output: str) -> dict:
    """Parse the human-readable Muse ``bare run`` output for sampled runs."""
    row: dict = {}
    ids: list[int] | None = None
    for line in output.splitlines():
        stripped = line.strip()
        match = re.match(r"Prompt Toks:\s*(\d+)\s*\((\d+)\s+cached\)", stripped)
        if match:
            row["prompt_tokens"] = int(match.group(1))
            row["cached_tokens"] = int(match.group(2))
            continue
        match = re.match(r"Prefill\s*:\s*([0-9.]+)\s*ms", stripped)
        if match:
            row["ttft_ms"] = float(match.group(1))
            continue
        match = re.match(
            r"Decode\s*:\s*(\d+)\s+tokens in\s*([0-9.]+)\s*ms\s*\(([0-9.]+)\s*tok/s\)",
            stripped,
        )
        if match:
            row["completion_tokens"] = int(match.group(1))
            row["decode_ms"] = float(match.group(2))
            row["decode_tok_s"] = float(match.group(3))
            continue
        match = re.match(
            r"DFlash-2\s*:\s*([0-9.]+)% of drafts accepted,\s*([0-9.]+) per round",
            stripped,
        )
        if match:
            row["accept_rate_pct"] = float(match.group(1))
            row["mean_k"] = float(match.group(2))
            continue
        match = re.match(r"Cold Load\s*:\s*([0-9.]+)\s*ms", stripped)
        if match:
            row["cold_load_ms"] = float(match.group(1))
            continue
        if stripped.startswith("Token IDs  :"):
            raw = stripped.split(":", 1)[1].strip()
            try:
                ids = [int(v) for v in json.loads(raw)]
            except (json.JSONDecodeError, ValueError, TypeError):
                ids = None
    if ids is not None:
        row["token_ids"] = ids
        row["completion_tokens"] = len(ids)
        row["output_hash"] = fnv1a_tokens(ids)
    ttft = row.get("ttft_ms")
    prompt_tokens = row.get("prompt_tokens")
    if isinstance(ttft, (int, float)) and ttft > 0 and isinstance(prompt_tokens, int):
        row["prefill_tok_s"] = prompt_tokens * 1000.0 / ttft
    row.setdefault("accept_rate_pct", 0.0)
    row.setdefault("mean_k", 0.0)
    return row


def run_sample(
    args: argparse.Namespace,
    binary: str,
    prompt: str,
    tokens: int,
    drafter: str,
    exec_mode: str,
    nvfp4_kv: bool,
    sampling: dict,
    extra_args: list[str] | None = None,
) -> dict:
    """Sampled decode through ``bare run`` (``bare bench`` is greedy only)."""
    cmd = [
        binary, "run", args.model, "--raw",
        "--prompt", prompt,
        "--max-tokens", str(tokens),
        "--max-mem-gb", str(args.max_mem_gb),
        "--max-seq-len", str(args.max_seq_len),
        "--mode", exec_mode,
        "--temperature", str(sampling["temperature"]),
        "--top-p", str(sampling["top_p"]),
        "--top-k", str(sampling["top_k"]),
        "--presence-penalty", str(sampling["presence_penalty"]),
        "--repetition-penalty", str(sampling["repetition_penalty"]),
        "--seed", str(sampling["seed"]),
    ]
    if drafter == "dflash2":
        cmd.extend(["--drafter", args.drafter])
    if nvfp4_kv:
        cmd.append("--nvfp4-kv")
    cmd.extend(extra_args or [])
    rc, out = run_cmd(cmd, pause_service=args.auto_pause_qwen4_service)
    data = parse_run_output(out)
    data.update(rc=rc, mode=drafter, binary=binary, chunk=None, detail=out.strip()[-1200:])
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


def v010_slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")


def v010_case_label(cell: dict) -> str:
    return (
        f"{cell['workload']}/{cell['context']}/{cell['exec_mode']}/"
        f"{cell['kv']}/{cell['sampling']}/{cell['drafter']}"
    )


def v010_cells(args: argparse.Namespace) -> list[dict]:
    contexts = args.v010_contexts
    workloads = args.v010_workloads
    modes = args.v010_modes
    kvs = args.v010_kvs
    samplings = args.v010_samplings
    cells: list[dict] = []
    seen: set[tuple] = set()

    def add(workload, context, mode, kv, sampling, drafter, pairs):
        key = (workload, context, mode, kv, sampling, drafter)
        if key in seen:
            return
        seen.add(key)
        cells.append({
            "workload": workload,
            "context": context,
            "exec_mode": mode,
            "kv": kv,
            "sampling": sampling,
            "drafter": drafter,
            "pairs": pairs,
        })

    full_axes = (
        set(modes) == set(V010_EXEC_MODES)
        and set(kvs) == set(V010_KV_FORMATS)
        and set(samplings) == set(V010_SAMPLINGS)
    )
    if args.v010_full or not full_axes:
        for workload in workloads:
            for context in contexts:
                for mode in modes:
                    for kv in kvs:
                        for sampling in samplings:
                            for drafter in V010_DRAFTERS:
                                add(workload, context, mode, kv, sampling, drafter, args.pairs)
        return cells

    # Reference profile: every context x workload prompt once, rotating through
    # the EXACT/FAST, BF16/NVFP4 and greedy/production dimensions so the compact
    # slice still covers every required axis and prompt/context pair.
    schedule = [
        ("Prose", 2048, "exact", "bf16", "greedy"),
        ("Rust code", 2048, "fast", "nvfp4", "greedy"),
        ("Copy/Edit", 2048, "exact", "nvfp4", "prod"),
        ("Multi-turn Agentic", 2048, "fast", "bf16", "prod"),
        ("Prose", 8192, "fast", "bf16", "prod"),
        ("Rust code", 8192, "exact", "bf16", "greedy"),
        ("Copy/Edit", 8192, "fast", "nvfp4", "prod"),
        ("Multi-turn Agentic", 8192, "exact", "nvfp4", "greedy"),
        ("Prose", 32768, "fast", "nvfp4", "greedy"),
        ("Rust code", 32768, "exact", "bf16", "greedy"),
        ("Copy/Edit", 32768, "fast", "bf16", "prod"),
        ("Multi-turn Agentic", 32768, "fast", "nvfp4", "prod"),
    ]
    for workload, context, mode, kv, sampling in schedule:
        if (
            workload not in workloads
            or context not in contexts
            or mode not in modes
            or kv not in kvs
            or sampling not in samplings
        ):
            continue
        timing_pairs = 1 if (context >= 32768 and mode == "exact") else args.pairs
        add(workload, context, mode, kv, sampling, "dflash2", timing_pairs)
        add(workload, context, mode, kv, sampling, "plain", 1)
    return cells


def v010_prompts(args: argparse.Namespace, out_dir: Path) -> dict[tuple[str, int], str]:
    prompts: dict[tuple[str, int], str] = {}
    for label, base, filler in V010_WORKLOADS:
        if label not in args.v010_workloads:
            continue
        for context in args.v010_contexts:
            prompts[(label, context)] = v010_prompt(args, label, context, base, filler, out_dir)
    return prompts


def median_metric(rows: list[dict], key: str) -> float | None:
    values = [
        float(row[key])
        for row in rows
        if isinstance(row.get(key), (int, float)) and row.get(key) == row.get(key)
    ]
    return statistics.median(values) if values else None


def arm_summary(rows: list[dict]) -> dict:
    summary = {
        key: median_metric(rows, key)
        for key in (
            "decode_tok_s",
            "ttft_ms",
            "prefill_tok_s",
            "accept_rate_pct",
            "mean_k",
            "completion_tokens",
            "prompt_tokens",
        )
    }
    summary["accept_rate"] = summary["accept_rate_pct"]
    summary["n"] = len(rows)
    return summary


def run_v010(args: argparse.Namespace, rows: list[dict], gates: dict[str, bool]) -> dict:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = v010_prompts(args, out_dir)
    extra = passthrough_args(args)
    cells = v010_cells(args)
    log(
        f"v010 {'full' if args.v010_full else 'reference'} matrix: {len(cells)} cells "
        f"x {args.pairs} pair(s) max, passthrough={extra or 'none'}"
    )
    cell_rows: dict[str, list[dict]] = {}
    for cell in cells:
        label = v010_case_label(cell)
        prompt = prompts[(cell["workload"], cell["context"])]
        tokens = V010_DECODE_TOKENS.get(cell["context"], 64)
        sampling = cell["sampling"]
        recorded: list[dict] = []
        for pair in range(cell["pairs"]):
            order = [
                ("A", args.baseline),
                ("B", args.candidate),
            ]
            if pair % 2:
                order.reverse()  # A B B A across consecutive pairs
            for arm, binary in order:
                if sampling == "greedy":
                    row = bench(
                        args, binary, prompt, tokens, cell["drafter"], False,
                        extra_args=extra, exec_mode=cell["exec_mode"],
                        nvfp4_kv=(cell["kv"] == "nvfp4"),
                    )
                else:
                    row = run_sample(
                        args, binary, prompt, tokens, cell["drafter"],
                        cell["exec_mode"], cell["kv"] == "nvfp4",
                        PRODUCTION_SAMPLING, extra_args=extra,
                    )
                row.update(
                    suite="v010",
                    case=label,
                    workload=cell["workload"],
                    context=cell["context"],
                    exec_mode=cell["exec_mode"],
                    kv=cell["kv"],
                    sampling=sampling,
                    drafter=cell["drafter"],
                    arm=arm,
                    pair=pair,
                    binary=binary,
                )
                rows.append(row)
                recorded.append(row)
                log(
                    f"  v010 {label} pair {pair + 1} {arm}: rc={row.get('rc')} "
                    f"hash={hash_of(row)} ttft={fmt(row.get('ttft_ms'))} "
                    f"decode={fmt(row.get('decode_tok_s'))} "
                    f"accept={fmt(row.get('accept_rate_pct'))}"
                )
        cell_rows[label] = recorded

    records: list[dict] = []
    parity_groups: dict[tuple, dict] = {}
    for cell in cells:
        label = v010_case_label(cell)
        recorded = cell_rows[label]
        arm_rows = {
            arm: [r for r in recorded if r["arm"] == arm] for arm in ("A", "B")
        }
        arm_hashes: dict[str, list[str | None]] = {}
        stable_by_arm: dict[str, bool] = {}
        for arm in ("A", "B"):
            hashes = [r.get("output_hash") for r in arm_rows[arm]]
            observed = [h for h in hashes if h]
            stable = bool(
                observed
                and len(observed) == len(arm_rows[arm])
                and len(set(observed)) == 1
            )
            stable_by_arm[arm] = stable
            arm_hashes[arm] = observed[0] if stable else None
            gates[f"v010/{label}:{arm}_output_stable"] = stable
        identical = bool(
            arm_hashes["A"] and arm_hashes["A"] == arm_hashes["B"]
        )
        a_sum = arm_summary(arm_rows["A"])
        b_sum = arm_summary(arm_rows["B"])
        delta = {}
        for key in ("decode_tok_s", "ttft_ms", "prefill_tok_s"):
            a_val, b_val = a_sum.get(key), b_sum.get(key)
            if isinstance(a_val, (int, float)) and a_val and isinstance(b_val, (int, float)):
                delta[key] = 100.0 * (b_val / a_val - 1.0)
        record = {
            "cell": label,
            "workload": cell["workload"],
            "context": cell["context"],
            "exec_mode": cell["exec_mode"],
            "kv": cell["kv"],
            "sampling": cell["sampling"],
            "drafter": cell["drafter"],
            "pairs": cell["pairs"],
            "A": a_sum,
            "B": b_sum,
            "delta_pct": delta,
            "output_hash_A": arm_hashes["A"],
            "output_hash_B": arm_hashes["B"],
            "output_hashes": {"A": arm_hashes["A"], "B": arm_hashes["B"]},
            "identical": identical,
            "arm_stable": stable_by_arm,
            "all_ok": all(r.get("rc") == 0 for r in recorded),
        }
        records.append(record)
        key = (
            cell["workload"], cell["context"], cell["exec_mode"],
            cell["kv"], cell["sampling"],
        )
        group = parity_groups.setdefault(key, {"hashes": {}, "ok": True})
        for row in recorded:
            observed = hash_of(row)
            group["ok"] &= bool(observed)
            group["hashes"].setdefault(f"{row['arm']}/{row['drafter']}", set()).add(observed)
            group["ok"] &= row.get("rc") == 0

    parity: list[dict] = []
    for key, group in parity_groups.items():
        workload, context, mode, kv, sampling = key
        per_label: dict[str, list[str | None]] = {}
        for label, values in group["hashes"].items():
            cleaned = {v for v in values if v}
            per_label[label] = sorted(cleaned)
        hashes_by_arm: dict[str, dict[str, str | None]] = {"A": {}, "B": {}}
        per_arm_ok = True
        for arm in ("A", "B"):
            plain_vals = per_label.get(f"{arm}/plain", [])
            dflash_vals = per_label.get(f"{arm}/dflash2", [])
            stable = (
                len(plain_vals) == 1
                and len(dflash_vals) == 1
                and bool(plain_vals[0])
                and bool(dflash_vals[0])
            )
            arm_ok = stable and plain_vals[0] == dflash_vals[0]
            per_arm_ok &= arm_ok
            hashes_by_arm[arm] = {
                "plain": plain_vals[0] if len(plain_vals) == 1 else None,
                "dflash2": dflash_vals[0] if len(dflash_vals) == 1 else None,
                "plain_equals_dflash2": arm_ok,
            }
        passed = bool(group["ok"] and per_arm_ok)
        parity_label = f"{workload}/{context}/{mode}/{kv}/{sampling}"
        parity.append({
            "group": parity_label,
            "workload": workload,
            "context": context,
            "exec_mode": mode,
            "kv": kv,
            "sampling": sampling,
            "hashes": per_label,
            "by_arm": hashes_by_arm,
            "binary_identical": bool(
                hashes_by_arm["A"].get("plain")
                and hashes_by_arm["A"]["plain"] == hashes_by_arm["B"].get("plain")
            ),
            "pass": passed,
        })
        gates[f"v010/{parity_label}:plain_equals_dflash2"] = passed

    prompt_exact: dict[tuple[str, int], bool] = {}
    for row in rows:
        if row.get("suite") != "v010":
            continue
        key = (row.get("workload"), row.get("context"))
        expected = row.get("context")
        observed = row.get("prompt_tokens")
        prompt_exact[key] = prompt_exact.get(key, True) and observed == expected
    for (workload, context), passed in sorted(prompt_exact.items(), key=str):
        gates[f"v010/{workload}/{context}:prompt_tokens_exact"] = passed

    gates["all_runs_ok"] = all(r.get("rc") == 0 for r in rows)
    gates["lossless_parity"] = all(v for k, v in gates.items() if k.endswith("plain_equals_dflash2"))
    gates["v010_arm_output_stable"] = all(
        all(rec["arm_stable"].values()) for rec in records
    )
    return {
        "profile": "full" if args.v010_full else "reference",
        "contexts": list(args.v010_contexts),
        "workloads": list(args.v010_workloads),
        "exec_modes": list(args.v010_modes),
        "kv_formats": list(args.v010_kvs),
        "samplings": list(args.v010_samplings),
        "decode_tokens": {str(k): v for k, v in V010_DECODE_TOKENS.items()},
        "production_sampling": PRODUCTION_SAMPLING,
        "passthrough": extra,
        "cells": records,
        "parity": parity,
    }


def label_commit(value: str | None) -> str:
    return f" (commit `{value}`)" if value else ""


def render_v010_markdown(args: argparse.Namespace, data: dict) -> list[str]:
    v010 = data["v010"]
    parity_lookup = {item["group"]: item for item in v010["parity"]}
    lines = [
        "# Muse Glimmer 1.5 30B NVFP4 — v0.10.0 multi-context A/B/B/A (v010)",
        "",
        f"- Generated: `{data['generated_at']}`; profile `{v010['profile']}`",
        f"- Model: `{args.model}`; DFlash-2: `{args.drafter}`",
        f"- A (baseline): `{args.baseline}`{label_commit(args.baseline_commit)}",
        f"- B (candidate): `{args.candidate}`{label_commit(args.candidate_commit)}",
        f"- Contexts: {v010['contexts']}; workloads: {', '.join(v010['workloads'])}",
        f"- Decode token caps: {v010['decode_tokens']}; production sampling: "
        f"`{v010['production_sampling']}`",
        f"- Execution modes: {v010['exec_modes']}; KV: {v010['kv_formats']}; "
        f"samplings: {v010['samplings']}; passthrough: `{v010['passthrough'] or []}`",
        "- A/B/B/A = two pairs, alternating A B then B A. TTFT is cold prefill latency; "
        "decode tok/s excludes prefill. Plain parity rows use one run per binary; "
        "dflash2 timing rows use the full interleaved pairs (the reference profile uses "
        "one pair for a 32K EXACT cell; --v010-full uses every pair for every cell).",
        "- `bare bench` reports `mean_k = 0.0` for the Muse B=16 tree path (existing CLI "
        "behavior; acceptance is the operative greedy spec metric), while sampled "
        "`bare run` rows report the DFlash-2 rounds mean_k from the runtime stats.",
        "",
        "| Workload | Ctx | Mode | KV | Sampling | Drafter | A tok/s | B tok/s | Δ tok/s | A TTFT ms | B TTFT ms | Δ TTFT | Accept A/B % | mean_k A/B | Output hash A/B | A=B? | plain==dflash2 |",
        "| :--- | ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :--- | :---: | :---: |",
    ]
    for cell in v010["cells"]:
        group = (
            f"{cell['workload']}/{cell['context']}/{cell['exec_mode']}/"
            f"{cell['kv']}/{cell['sampling']}"
        )
        parity_ok = parity_lookup.get(group, {}).get("pass", False)
        delta = cell.get("delta_pct", {})
        hash_a = cell.get("output_hash_A") or "—"
        hash_b = cell.get("output_hash_B") or "—"
        shown_hash = hash_a if hash_a == hash_b else f"{hash_a} / {hash_b}"
        lines.append(
            "| {workload} | {ctx} | {mode} | {kv} | {sampling} | {drafter} | {a_dec} | {b_dec} | {d_dec} | {a_ttft} | {b_ttft} | {d_ttft} | {a_acc}/{b_acc} | {a_k}/{b_k} | `{h}` | {same} | {parity} |".format(
                workload=cell["workload"],
                ctx=cell["context"],
                mode=cell["exec_mode"].upper(),
                kv=cell["kv"],
                sampling=cell["sampling"],
                drafter=cell["drafter"],
                a_dec=fmt(cell["A"].get("decode_tok_s"), ".2f"),
                b_dec=fmt(cell["B"].get("decode_tok_s"), ".2f"),
                d_dec=fmt(delta.get("decode_tok_s"), "+.2f"),
                a_ttft=fmt(cell["A"].get("ttft_ms"), ".1f"),
                b_ttft=fmt(cell["B"].get("ttft_ms"), ".1f"),
                d_ttft=fmt(delta.get("ttft_ms"), "+.2f"),
                a_acc=fmt(cell["A"].get("accept_rate_pct"), ".1f"),
                b_acc=fmt(cell["B"].get("accept_rate_pct"), ".1f"),
                a_k=fmt(cell["A"].get("mean_k"), ".2f"),
                b_k=fmt(cell["B"].get("mean_k"), ".2f"),
                h=shown_hash,
                same="yes" if cell["identical"] else "diff",
                parity="PASS" if parity_ok else "FAIL",
            )
        )
    lines += ["", "## Parity gates", ""]
    for gate, passed in data["gates"].items():
        lines.append(f"- `{gate}`: **{'PASS' if passed else 'FAIL'}**")
    return lines


def write_summary(
    args: argparse.Namespace,
    rows: list[dict],
    gates: dict[str, bool],
    ab: list[dict],
    v010: dict | None = None,
) -> dict:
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
    if v010 is not None:
        data["v010"] = v010
        data["config"]["baseline_binary"] = args.baseline
        data["config"]["candidate_binary"] = args.candidate
        data["config"]["baseline_commit"] = args.baseline_commit
        data["config"]["candidate_commit"] = args.candidate_commit
    (out / "summary.json").write_text(json.dumps(data, indent=2) + "\n")

    if v010 is not None:
        lines = render_v010_markdown(args, data)
    else:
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
    for flag, target in (
        ("json_summary", args.json_summary),
        ("markdown_summary", args.markdown_summary),
    ):
        if target:
            Path(target).parent.mkdir(parents=True, exist_ok=True)
            src = out / ("summary.json" if flag == "json_summary" else "summary.md")
            Path(target).write_text(src.read_text())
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
    p.add_argument("--baseline-commit", default=None, help="optional A commit label for the summary")
    p.add_argument("--candidate-commit", default=None, help="optional B commit label for the summary")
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
    p.add_argument("--suite", default="all", choices=["all", "pins", "prefill", "decode", "v010"])
    p.add_argument("--prefill-sizes", default=",".join(str(n) for n in PREFILL_SIZES),
                   help="comma-separated prefill token counts (default: 2048,8192,32768)")
    p.add_argument("--out", default="/tmp/muse-bench")
    p.add_argument("--oracle", default=ORACLE)
    p.add_argument("--oracle-python", default=ORACLE_PY)
    p.add_argument("--auto-pause-qwen4-service", action="store_true")
    p.add_argument("--ab-only", action="store_true")
    p.add_argument("--no-gate", action="store_true")
    p.add_argument("--json-summary", default=None,
                   help="optional path to copy the structured summary JSON")
    p.add_argument("--markdown-summary", default=None,
                   help="optional path to copy the Markdown summary")
    # Optional newer-binary passthrough flags, forwarded only when specified.
    p.add_argument("--verify-width", default=None,
                   help="forwarded as --verify-width when set (newer binaries only)")
    p.add_argument("--workspace-index", action="append", default=None, metavar="PATH",
                   help="forwarded as --workspace-index PATH (repeatable; newer binaries only)")
    p.add_argument("--no-codrafter", action="store_true",
                   help="forward --no-codrafter (newer binaries only)")
    p.add_argument("--codrafter-calib", action="store_true",
                   help="forward --codrafter-calib (newer binaries only)")
    # v010 suite selectors.
    p.add_argument("--v010-contexts", default=",".join(str(n) for n in V010_CONTEXTS))
    p.add_argument("--v010-workloads", default=",".join(w[0] for w in V010_WORKLOADS))
    p.add_argument("--v010-modes", default=",".join(V010_EXEC_MODES))
    p.add_argument("--v010-kvs", default=",".join(V010_KV_FORMATS))
    p.add_argument("--v010-samplings", default=",".join(V010_SAMPLINGS))
    p.add_argument("--v010-full", action="store_true",
                   help="run the full Cartesian product instead of the reference profile")
    p.add_argument("--v010-prepare-only", action="store_true",
                   help="only build/cache the v010 prompts (CPU-only, no GPU work)")
    args = p.parse_args()

    args.baseline = args.baseline or args.bare
    args.candidate = args.candidate or args.bare
    args.prefill_sizes = tuple(int(s) for s in args.prefill_sizes.split(",") if s)
    args.v010_contexts = tuple(int(s) for s in args.v010_contexts.split(",") if s)
    labels = [w[0] for w in V010_WORKLOADS]
    by_slug = {v010_slug(label): label for label in labels}
    requested_workloads = [
        s.strip() for s in args.v010_workloads.split(",") if s.strip()
    ]
    args.v010_workloads = tuple(
        by_slug.get(v010_slug(item), item) for item in requested_workloads
    )
    for workload in args.v010_workloads:
        if workload not in labels:
            log(f"unknown v010 workload {workload!r}; choose from {labels}")
            return 2
    args.v010_modes = tuple(s.strip() for s in args.v010_modes.split(",") if s.strip())
    args.v010_kvs = tuple(s.strip() for s in args.v010_kvs.split(",") if s.strip())
    args.v010_samplings = tuple(s.strip() for s in args.v010_samplings.split(",") if s.strip())
    for value in args.v010_modes:
        if value not in V010_EXEC_MODES:
            log(f"unknown v010 mode {value!r}; choose from {V010_EXEC_MODES}")
            return 2
    for value in args.v010_kvs:
        if value not in V010_KV_FORMATS:
            log(f"unknown v010 kv {value!r}; choose from {V010_KV_FORMATS}")
            return 2
    for value in args.v010_samplings:
        if value not in V010_SAMPLINGS:
            log(f"unknown v010 sampling {value!r}; choose from {V010_SAMPLINGS}")
            return 2
    if args.v010_prepare_only and args.suite != "v010":
        log("--v010-prepare-only requires --suite v010")
        return 2
    if not args.v010_prepare_only:
        for binary in [args.bare, args.baseline, args.candidate]:
            if binary and not Path(binary).is_file():
                log(f"missing bare binary: {binary} (build with cargo build --release -p bare-cli)")
                return 2
    log(f"GPU lock: {'inherited' if NESTED_LOCK else GPU_LOCK} | HF_HUB_OFFLINE=1")
    log(f"Assistant auto-discovery: sibling of {args.model} -> {ASSISTANT}")

    rows: list[dict] = []
    gates: dict[str, bool] = {}
    ab: list[dict] = []
    if args.suite == "v010":
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.v010_prepare_only:
            v010_prompts(args, out_dir)
            log("v010 prompts prepared")
            return 0
        v010 = run_v010(args, rows, gates)
        write_summary(args, rows, gates, ab, v010)
    else:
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
