#!/usr/bin/env python3
"""Muse Glimmer 1.5 official-reference oracle (offline, standard library + torch).

Run with the pinned reference environment:

    /home/decapostos/.local/opt/tensorfold-studio/venv/bin/python \
        scripts/muse_oracle.py render --model-dir /home/decapostos/models/Muse-Glimmer-1.5-30B-NVFP4

Subcommands
-----------
render  Render the official ``chat_template.jinja`` to exact text and token
        IDs (JSON), with the FNV-1a hash BARE uses for greedy-parity checks.
        The rendered prompt is the same text ``render_muse_glimmer_chat``
        builds in ``crates/bare-model/src/muse_glimmer.rs`` for text-only
        chats, so the token IDs can be diffed against ``bare run --raw``.
weights Unpack an NVFP4 tensor (``fp4_e2m1 * fp8_e4m3 scale * weight_scale_2``)
        and print/serialise the dequantised FP32 matrix.
check   Feed the unpacked layer-0 MLP weights into the official
        ``transformers.models.muse_glimmer.modular_muse_glimmer`` MLP and
        compare its forward against a hand-written reference op by op.

No downloads and no GPU are used; ``HF_HUB_OFFLINE=1`` is set by default.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

DEFAULT_MODEL = "/home/decapostos/models/Muse-Glimmer-1.5-30B-NVFP4"
DEFAULT_LAYER = "model.language_model.layers.0.mlp.gate_proj"

# NVIDIA E2M1: sign in bit 3, magnitude code 0..7 in bits 0..2.
FP4_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def fnv1a_tokens(ids: list[int]) -> str:
    """Match ``fnv1a_tokens`` in crates/bare-cli/src/main.rs (u64 hex)."""
    h = 0xCBF29CE484222325
    for value in ids:
        for byte in struct.pack("<I", value):
            h ^= byte
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def load_tokenizer(model_dir: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)


def cmd_tokenize(args: argparse.Namespace) -> int:
    """Tokenize raw text and optionally truncate to exactly N tokens."""
    tokenizer = load_tokenizer(args.model_dir)
    ids = tokenizer(args.text, add_special_tokens=False)["input_ids"]
    if args.tokens is not None:
        ids = ids[: args.tokens]
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    result = {
        "token_ids": ids,
        "token_count": len(ids),
        "text": text,
        "fnv1a": fnv1a_tokens(ids),
    }
    out = json.dumps(result, ensure_ascii=False) + "\n"
    if args.out:
        Path(args.out).write_text(out)
        log(f"wrote {args.out} ({len(ids)} tokens)")
    else:
        print(out, end="")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    tokenizer = load_tokenizer(args.model_dir)
    messages = json.loads(Path(args.messages).read_text()) if args.messages else [
        {"role": "user", "content": args.prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=args.effort,
        current_date=args.date,
    )
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    result = {
        "model_dir": args.model_dir,
        "effort": args.effort,
        "current_date": args.date,
        "messages": messages,
        "text": text,
        "token_ids": ids,
        "token_count": len(ids),
        "fnv1a": fnv1a_tokens(ids),
        "first_token": ids[0] if ids else None,
        "last_token": ids[-1] if ids else None,
    }
    out = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        Path(args.out).write_text(out)
        log(f"wrote {args.out} ({len(ids)} tokens, fnv1a={result['fnv1a']})")
    else:
        print(out, end="")
    return 0


def index_for(model_dir: str) -> tuple[dict, Path]:
    path = Path(model_dir) / "model.safetensors.index.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    return json.loads(path.read_text())["weight_map"], Path(model_dir)


def read_tensor(model_dir: str, name: str):
    """Read one tensor as (dtype, shape, raw bytes) from its shard."""
    import numpy as np

    weight_map, root = index_for(model_dir)
    shard = weight_map.get(name)
    if shard is None:
        raise SystemExit(f"tensor {name} not in model.safetensors.index.json")
    with (root / shard).open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(header_len))
        meta = header[name]
        start, end = meta["data_offsets"]
        fh.seek(8 + header_len + start)
        raw = fh.read(end - start)
    if len(raw) != end - start:
        raise SystemExit(f"short read for {name}")
    return meta["dtype"], tuple(meta["shape"]), raw


def e4m3_to_float(codes) -> "np.ndarray":
    """Decode FP8 E4M3 (sign 1 / exp 3 / mantissa 4, bias 7) with numpy."""
    import numpy as np

    c = np.asarray(codes, dtype=np.uint8)
    sign = np.where(c & 0x80 != 0, -1.0, 1.0)
    exp = (c >> 3) & 0x0F
    mant = c & 0x07
    value = np.where(
        exp == 0,
        mant / 8.0,  # subnormals: mantissa / 2^3, no implicit 1
        np.where(
            exp == 15,
            np.where(mant == 0, np.inf, np.nan),
            (1.0 + mant / 8.0) * np.exp2(exp.astype(np.float32) - 7.0),
        ),
    )
    return sign * value


def unpack_nvfp4(weight_name: str, model_dir: str, rows: int | None = None):
    """Return dequantised FP32 rows for an NVFP4 weight tensor."""
    import numpy as np

    dtype, shape, raw = read_tensor(model_dir, weight_name)
    if dtype != "U8":
        raise SystemExit(f"{weight_name}: expected packed U8 weights, got {dtype}")
    scale_name = weight_name + "_scale"
    scale_dtype, scale_shape, scale_raw = read_tensor(model_dir, scale_name)
    if scale_dtype != "F8_E4M3":
        raise SystemExit(f"{scale_name}: expected F8_E4M3, got {scale_dtype}")
    _, _, s2_raw = read_tensor(model_dir, weight_name + "_scale_2")
    global_scale = struct.unpack("<f", s2_raw)[0]

    out_features, packed_cols = shape
    logical_cols = packed_cols * 2
    group = logical_cols // scale_shape[1]
    if group != 16:
        raise SystemExit(f"unexpected NVFP4 group size {group} in {weight_name}")
    take = out_features if rows is None else min(rows, out_features)
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(out_features, packed_cols)[:take]
    codes = np.stack([packed & 0x0F, packed >> 4], axis=-1).reshape(take, logical_cols)
    magnitudes = np.asarray(FP4_E2M1, dtype=np.float32)[codes & 0x07]
    values = np.where(codes & 0x08 != 0, -magnitudes, magnitudes)
    scales = e4m3_to_float(np.frombuffer(scale_raw, dtype=np.uint8))
    scales = scales.reshape(scale_shape)[:take]
    scales = np.repeat(scales, group, axis=1)
    return (values * scales * np.float32(global_scale)).astype(np.float32)


def cmd_weights(args: argparse.Namespace) -> int:
    import numpy as np

    name = args.tensor if args.tensor.endswith(".weight") else args.tensor + ".weight"
    deq = unpack_nvfp4(name, args.model_dir, args.rows)
    digest = hashlib.sha256(np.ascontiguousarray(deq[:64]).tobytes()).hexdigest()[:16]
    result = {
        "tensor": name,
        "shape": list(deq.shape),
        "dtype": "F32 (dequantised)",
        "formula": "fp4_e2m1_code * fp8_e4m3_block_scale * weight_scale_2",
        "min": float(deq.min()),
        "max": float(deq.max()),
        "mean": float(deq.mean()),
        "sha256_first_64_rows": digest,
    }
    if args.out:
        np.save(args.out, deq)
        log(f"wrote {args.out} {deq.shape}")
    print(json.dumps(result, indent=2))
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """Compare unpacked weights against the official modular MLP forward."""
    import numpy as np
    import torch
    from transformers.models.muse_glimmer.modular_muse_glimmer import (
        MuseGlimmerTextConfig,
        MuseGlimmerTextMLP,
    )

    hidden, intermediate = 64, 128
    prefixes = {
        "gate_proj": DEFAULT_LAYER,
        "up_proj": DEFAULT_LAYER.replace("gate_proj", "up_proj"),
        "down_proj": DEFAULT_LAYER.replace("gate_proj", "down_proj"),
    }
    matrices = {}
    for key, prefix in prefixes.items():
        try:
            matrices[key] = unpack_nvfp4(prefix + ".weight", args.model_dir, rows=intermediate)
        except SystemExit as exc:
            raise SystemExit(f"{key}: {exc}")

    def slice_(name: str, rows: int, cols: int) -> torch.Tensor:
        w = matrices[name][:rows, :cols]
        return torch.from_numpy(np.ascontiguousarray(w)).float()

    cfg = MuseGlimmerTextConfig(hidden_size=hidden, intermediate_size=intermediate)
    mlp = MuseGlimmerTextMLP(cfg).eval()
    with torch.no_grad():
        mlp.gate_proj.weight.copy_(slice_("gate_proj", intermediate, hidden))
        mlp.up_proj.weight.copy_(slice_("up_proj", intermediate, hidden))
        mlp.down_proj.weight.copy_(slice_("down_proj", hidden, intermediate))
    torch.manual_seed(args.seed)
    x = torch.randn(4, hidden)
    with torch.no_grad():
        got = mlp(x)
        gate = x @ mlp.gate_proj.weight.T
        up = x @ mlp.up_proj.weight.T
        want = (torch.nn.functional.silu(gate) * up) @ mlp.down_proj.weight.T
    diff = float((got - want).abs().max())
    result = {
        "module": "MuseGlimmerTextMLP (modular_muse_glimmer.py)",
        "layer": DEFAULT_LAYER,
        "hidden": hidden,
        "intermediate": intermediate,
        "max_abs_diff": diff,
        "pass": diff <= 1e-6,
    }
    print(json.dumps(result, indent=2))
    return 0 if result["pass"] else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("tokenize", help="tokenize raw text, optionally to an exact token count")
    t.add_argument("--model-dir", default=DEFAULT_MODEL)
    t.add_argument("--text", required=True)
    t.add_argument("--tokens", type=int)
    t.add_argument("--out")
    t.set_defaults(fn=cmd_tokenize)

    r = sub.add_parser("render", help="render the official chat template to text + token IDs")
    r.add_argument("--model-dir", default=DEFAULT_MODEL)
    r.add_argument("--messages", help="JSON file with an OpenAI-style message list")
    r.add_argument("--prompt", default="The capital of France is")
    r.add_argument("--effort", default="xhigh", choices=["low", "medium", "high", "xhigh"])
    r.add_argument("--date", default="2026-12-20")
    r.add_argument("--out")
    r.set_defaults(fn=cmd_render)

    w = sub.add_parser("weights", help="unpack one NVFP4 tensor")
    w.add_argument("--model-dir", default=DEFAULT_MODEL)
    w.add_argument("--tensor", default=DEFAULT_LAYER)
    w.add_argument("--rows", type=int)
    w.add_argument("--out", help="optional .npy file for the dequantised matrix")
    w.set_defaults(fn=cmd_weights)

    c = sub.add_parser("check", help="compare unpacked weights with the modular PyTorch MLP")
    c.add_argument("--model-dir", default=DEFAULT_MODEL)
    c.add_argument("--seed", type=int, default=1234)
    c.set_defaults(fn=cmd_check)

    args = p.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
