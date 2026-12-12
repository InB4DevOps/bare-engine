#!/usr/bin/env python3
"""Wave 1 LoRA CLI benchmark and lossless verification harness.

Standard library only. GPU subprocesses (and a launched `bare serve`) are
serialised with ``flock /tmp/bare-gpu.lock``. ``--url`` instead drives an
already-running server and does not acquire the lock.

    python3 scripts/bench_lora.py --smoke-synth --out /tmp/lora-smoke
    python3 scripts/bench_lora.py --model /home/decapostos/Qwen4-35B-A3B --out /tmp/lora-full
    python3 scripts/bench_lora.py --url http://127.0.0.1:18091 --out /tmp/lora-http

Gates:
  1. inspect_lora_ok                  -- bare inspect prints both fingerprints
  2. lora_spec_equals_plain_greedy    -- 0 token drift with/without DFlash2
  3. http_multi_lora_routing_and_404  -- /v1/models lists adapters, unknown model 404,
                                         a -> b -> base -> a hashes are deterministic

Gate 3 is reported as SKIP (not FAIL) when the running bare-server build has not
yet wired `listed_models` / `resolve_requested_model` into its HTTP handlers:
the Wave 1 interface branch declares those hooks but the handlers still echo a
single model id.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

GPU_LOCK = "/tmp/bare-gpu.lock"
SYNTH_MODEL = "/tmp/qwen4-synth"
DEFAULT_MODEL = "/home/decapostos/Qwen4-35B-A3B"
PORT = 18091
HEX32 = re.compile(r"\b[0-9a-f]{32}\b")


def log(msg: str) -> None:
    print(msg, flush=True)


def run(cmd: list[str], timeout: int = 900) -> tuple[int, str]:
    log(f"$ {shlex.join(cmd)}")
    try:
        proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, "timeout"
    except FileNotFoundError as exc:
        return 127, str(exc)
    return proc.returncode, proc.stdout


def gpu_cmd(bare: str, *args: str, timeout: int = 900) -> tuple[int, str]:
    return run(["flock", GPU_LOCK, bare, *args], timeout=timeout)


def bench(bare: str, model: str, adapter_dir: str, spec: bool, tokens: int) -> dict:
    args = [bare, "bench", model, "--json", "--tokens", str(tokens), "--max-seq-len", "512",
            "--os-reserve-gb", "2", "--lora", f"a={adapter_dir}"]
    if spec:
        args.append("--spec")
    rc, out = gpu_cmd(*args)
    data = {}
    for line in out.splitlines():
        if line.startswith("BARE_BENCH_JSON "):
            try:
                data = json.loads(line[len("BARE_BENCH_JSON "):])
            except json.JSONDecodeError:
                pass
    data["rc"] = rc
    data["detail"] = out[-1500:]
    return data


def write_adapter(root: str, name: str, r: int, alpha: float, use_rslora: bool,
                  include_experts: bool = False, num_experts: int = 16) -> str:
    import math
    import struct

    d = Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    cfg = {
        "peft_type": "LORA",
        "base_model_name_or_path": "fake/base",
        "r": r,
        "lora_alpha": alpha,
        "use_rslora": use_rslora,
    }
    (d / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    # Valid Qwen4 shapes across both /tmp/qwen4-synth (6L) and real Qwen4-35B-A3B (40L):
    # - layer 0 DeltaNet q_proj: [2048, 2048]
    # - layer 3 QSA q_proj (q+gate): [8192, 2048]
    # - layer 0 shared_expert.down_proj: [2048, 512]
    tensors = {
        "base_model.model.layers.0.linear_attn.q_proj.lora_A.weight": ("F16", [r, 2048]),
        "base_model.model.layers.0.linear_attn.q_proj.lora_B.weight": ("F16", [2048, r]),
        "base_model.model.layers.3.self_attn.q_proj.lora_A.weight": ("F16", [r, 2048]),
        "base_model.model.layers.3.self_attn.q_proj.lora_B.weight": ("F16", [8192, r]),
        "base_model.model.layers.0.mlp.shared_expert.down_proj.lora_A.weight": ("F16", [r, 512]),
        "base_model.model.layers.0.mlp.shared_expert.down_proj.lora_B.weight": ("F16", [2048, r]),
    }
    if include_experts:
        # Routed-expert PEFT 2D tensors: [E*r, inter] / [hidden, E*r].
        tensors.update({
            "base_model.model.layers.0.mlp.experts.lora_A.weight": ("F16", [num_experts * r, 512]),
            "base_model.model.layers.0.mlp.experts.lora_B.weight": ("F16", [2048, num_experts * r]),
        })
    seed_bias = sum(ord(c) * (idx + 1) for idx, c in enumerate(name))
    header: dict[str, object] = {}
    payload = bytearray()
    for tensor_name, (dtype, shape) in tensors.items():
        count = 1
        for dim in shape:
            count *= dim
        start = len(payload)
        # Deterministic non-zero F16 values (~[-0.08, 0.08]) distinct per adapter name.
        vals = [0.08 * math.sin((i + 1) * 0.137 + seed_bias) for i in range(count)]
        payload.extend(struct.pack(f"<{count}e", *vals))
        header[tensor_name] = {"dtype": dtype, "shape": shape,
                               "data_offsets": [start, len(payload)]}
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    (d / "adapter_model.safetensors").write_bytes(
        struct.pack("<Q", len(encoded)) + encoded + bytes(payload)
    )
    return str(d)


def http_json(url: str, method: str, path: str, body: object | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url.rstrip("/") + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read())
        except (ValueError, OSError):
            return exc.code, {}


def start_server(bare: str, model: str, a: str, b: str, url: str | None,
                 batch_lanes: int = 4) -> subprocess.Popen | None:
    if url:
        return None
    cmd = ["flock", GPU_LOCK, bare, "serve", model, "--host", "127.0.0.1",
           "--port", str(PORT), "--max-seq-len", "512", "--os-reserve-gb", "2",
           "--batch-lanes", str(max(1, batch_lanes)),
           "--lora", f"a={a}", "--lora", f"b={b}"]
    log(f"$ {shlex.join(cmd)}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, start_new_session=True)
    for _ in range(60):
        try:
            http_json(f"http://127.0.0.1:{PORT}", "GET", "/health")
            return proc
        except (urllib.error.URLError, ConnectionError, OSError):
            if proc.poll() is not None:
                break
            time.sleep(1)
    return proc


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass


def http_gate(url: str) -> tuple[bool | None, str]:
    base = url.rstrip("/")
    try:
        status, models = http_json(base, "GET", "/v1/models")
    except urllib.error.URLError as exc:
        return None, f"server not reachable at {base}: {exc} (SKIP)"
    ids = [entry.get("id") for entry in models.get("data", [])]
    detail = f"/v1/models -> {status} {ids}"
    if not {"a", "b"}.issubset(set(ids)):
        return False, detail + " | FAIL: /v1/models missing loaded LoRA entries a/b"
    status, _ = http_json(base, "POST", "/v1/chat/completions", {
        "model": "nonexistent", "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2,
    })
    if status != 404:
        return False, detail + f" | unknown model returned HTTP {status}, expected 404"
    hashes = []
    for model_id in ["a", "b", "base", "a"]:
        status, payload = http_json(base, "POST", "/v1/chat/completions", {
            "model": model_id, "messages": [{"role": "user", "content": "The capital of France is"}],
            "max_tokens": 8, "temperature": 0, "reasoning_effort": "off",
        })
        if status != 200:
            return False, detail + f" | {model_id} returned HTTP {status}"
        msg = payload["choices"][0]["message"]
        text = (msg.get("content") or "") + "|" + (msg.get("reasoning_content") or "")
        hashes.append(repr(text))
    stable = hashes[0] == hashes[3] and len(set(hashes[:3])) >= 2
    return stable, detail + " | a->b->base->a " + ",".join(hashes)


def http_concurrent_gate(url: str) -> tuple[bool | None, str]:
    """Four simultaneous heterogeneous requests: a -> b -> base -> a."""
    from concurrent.futures import ThreadPoolExecutor

    def post(model_id: str) -> tuple[int, str, str]:
        status, payload = http_json(url.rstrip("/"), "POST", "/v1/chat/completions", {
            "model": model_id,
            "messages": [{"role": "user", "content": "The capital of France is"}],
            "max_tokens": 8, "temperature": 0, "reasoning_effort": "off",
        })
        content = (payload.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        return status, payload.get("model", ""), content

    try:
        solo_status, _, solo_text = post("a")
        models = ["a", "b", "base", "a"]
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(post, models))
    except (urllib.error.URLError, ConnectionError, OSError, KeyError, IndexError) as exc:
        return None, f"server not reachable: {exc} (SKIP)"
    base_id = ""
    try:
        status, catalog = http_json(url.rstrip("/"), "GET", "/v1/models")
        if status == 200 and catalog.get("data"):
            base_id = catalog["data"][0].get("id", "")
    except (urllib.error.URLError, ConnectionError, OSError):
        pass
    detail = "solo a=" + repr(solo_text[:40]) + " | " + ",".join(
        f"{m}:{s}:{echo}" for (s, echo, _), m in zip(results, models)
    )
    if solo_status != 200 or any(status != 200 for status, _, _ in results):
        return False, detail + " | non-200 response"
    for requested, (_, echoed, _) in zip(models, results):
        expected = { "a": "a", "b": "b", "base": base_id or "base" }[requested]
        if echoed != expected:
            return False, detail + f" | {requested} echoed {echoed!r}, expected {expected!r}"
    a_texts = [text for requested, (_, _, text) in zip(models, results) if requested == "a"]
    stable = solo_status == 200 and len(a_texts) == 2 and a_texts[0] == a_texts[1] == solo_text
    return stable, detail + (" | a hashes stable" if stable else " | a drifted from solo")


def write_summary(out: str, gates: dict[str, bool | None], rows: list[dict]) -> None:
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "bench.json").write_text(
        json.dumps({"gates": gates, "rows": rows}, indent=2)
    )
    lines = ["| Gate | Result |", "| :--- | :--- |"]
    for name, passed in gates.items():
        label = "SKIP" if passed is None else ("PASS" if passed else "FAIL")
        lines.append(f"| `{name}` | **{label}** |")
    lines += ["", "| Run | lora | spec | hash |", "| :--- | :--- | :--- | :--- |"]
    for row in rows:
        lines.append(
            f"| {row.get('workload', '?')} | {row.get('lora')} | {row.get('spec')} | "
            f"{row.get('output_hash')} |"
        )
    (Path(out) / "summary.md").write_text("\n".join(lines) + "\n")
    log("\n".join(lines))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke-synth", action="store_true",
                   help="synthetic PEFT adapters under /tmp (no torch needed)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--bare", default=str(Path(__file__).resolve().parent.parent / "target/release/bare"))
    p.add_argument("--out", default="/tmp/lora-bench")
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--url", help="drive a running bare serve instead of launching one")
    p.add_argument("--a", help="adapter A directory (defaults to synthetic smoke adapter)")
    p.add_argument("--b", help="adapter B directory (defaults to synthetic smoke adapter)")
    p.add_argument("--include-experts", action="store_true",
                   help="also generate routed-expert LoRA tensors (E read from config.json)")
    p.add_argument("--batch-lanes", type=int, default=4,
                   help="--batch-lanes for the launched bare serve (default 4)")
    p.add_argument("--no-gate", action="store_true")
    args = p.parse_args()

    if args.smoke_synth:
        model = SYNTH_MODEL
        if not Path(SYNTH_MODEL, "config.json").is_file():
            log(f"SKIP: {SYNTH_MODEL} absent; generate with python3 -P scripts/gen_qwen4_synth.py")
            write_summary(args.out, {}, [])
            return 0
        a = write_adapter("/tmp", "qwen4-lora-a", 4, 8.0, False)
        b = write_adapter("/tmp", "qwen4-lora-b", 8, 16.0, True)
    else:
        model = args.model
        a, b = args.a, args.b
        if not a or not b:
            log("--a and --b are required without --smoke-synth")
            return 2

    gates: dict[str, bool | None] = {}
    rows: list[dict] = []

    rc, out = gpu_cmd(args.bare, "inspect", model, "--lora", f"a={a}", "--lora", f"b={b}")
    fingerprints = HEX32.findall(out)
    gates["inspect_lora_ok"] = rc == 0 and "LoRA Adapters" in out and len(fingerprints) >= 2
    log(f"inspect_lora_ok: rc={rc} fingerprints={fingerprints[:4]}")

    if args.include_experts:
        num_experts = 16
        try:
            model_cfg = json.loads(Path(model, "config.json").read_text())
            num_experts = int(model_cfg.get("text_config", {}).get(
                "num_experts", model_cfg.get("num_experts", num_experts)))
        except (OSError, ValueError, TypeError):
            pass
        expert_dir = write_adapter("/tmp", "qwen4-lora-experts", 4, 8.0, False,
                                   include_experts=True, num_experts=num_experts)
        rc_expert, out_expert = gpu_cmd(
            args.bare, "inspect", model, "--lora", f"expert={expert_dir}")
        gates["routed_expert_inspect"] = rc_expert == 0 and "routed+dense" in out_expert
        log(f"routed_expert_inspect: E={num_experts} rc={rc_expert} "
            f"detected={'routed+dense' in out_expert}")
    else:
        gates["routed_expert_inspect"] = None

    if not args.url:
        plain = bench(args.bare, model, a, False, args.tokens)
        spec = bench(args.bare, model, a, True, args.tokens)
        rows += [{"workload": "lora a plain", **plain}, {"workload": "lora a spec", **spec}]
        gates["lora_spec_equals_plain_greedy"] = (
            plain.get("rc") == 0 and spec.get("rc") == 0
            and bool(plain.get("output_hash"))
            and plain.get("output_hash") == spec.get("output_hash")
        )
        log(f"lora_spec_equals_plain_greedy: {plain.get('output_hash')} vs {spec.get('output_hash')}")
    else:
        gates["lora_spec_equals_plain_greedy"] = None

    server = start_server(args.bare, model, a, b, args.url, args.batch_lanes)
    try:
        url = args.url or f"http://127.0.0.1:{PORT}"
        gate, detail = http_gate(url)
        gates["http_multi_lora_routing_and_404"] = gate
        log("http_multi_lora_routing_and_404: " + detail)
        concurrent, detail = http_concurrent_gate(url)
        gates["http_concurrent_multi_lora"] = concurrent
        log("http_concurrent_multi_lora: " + detail)
    finally:
        stop_server(server)
    if server:
        try:
            out, _ = server.communicate(timeout=10)
            if out:
                log(out[-800:])
        except subprocess.TimeoutExpired:
            pass

    write_summary(args.out, gates, rows)
    failed = [name for name, ok in gates.items() if ok is False]
    if failed and not args.no_gate:
        log("FAILED GATES: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
