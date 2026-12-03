"""Operator fixtures for kbench_qwen35_projection; run in the pinned qwen35_reference.py image.

python3 qwen35_projection_reference.py OUT [--snapshot PINNED_SNAPSHOT]
Without a snapshot writes the two small redistributable synthetic fixtures.
With a snapshot, uses 64 physical output channels and the complete reduction
dimension of three real projections. No full model or weight conversion.
"""
import argparse
import struct
from pathlib import Path

import torch
from safetensors import safe_open
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.nvfp4_utils import swizzle_blockscale
from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm


def raw(t):
    return t.cpu().contiguous().view(torch.uint8).numpy().tobytes()


def capture(path, packed, weight, scales, input_global=3.0, weight_global=7.25):
    n, cols = weight.shape
    k = cols * (2 if packed else 1)
    m = 19  # crosses the m16 tile boundary
    g = torch.Generator().manual_seed(971)
    x = torch.randn(m, k, generator=g).bfloat16()
    # Distinct signed nibbles, exact halfway cases, saturating scales,
    # nonzero row below the minimum FP8 token scale, and an all-zero row.
    x[0, :16] = torch.tensor([2, -3, .25, -.75, 1.25, -1.75, 2.5, -3.5,
                              5, -6, .5, 1, -2, 4, .75, 6])
    x[1].zero_()
    x[2] *= 2 ** -16
    x[3] *= 1024
    x[4, :16].zero_()
    x = x.cuda()
    weight, scales = weight.cuda(), scales.cuda()
    gi = torch.tensor([input_global], device="cuda", dtype=torch.float32)
    gw = torch.tensor([weight_global], device="cuda", dtype=torch.float32)

    def run(a):
        if packed:
            q, s = ops.scaled_fp4_quant(a, gi, False, backend="flashinfer-cutlass")
            qs, ss = ops.scaled_fp4_quant(a, gi, True, backend="flashinfer-cutlass")
            assert torch.equal(q, qs)
            y = flashinfer_scaled_fp4_mm(
                qs, weight, ss, swizzle_blockscale(scales), gi.reciprocal() * gw.reciprocal(),
                torch.bfloat16, backend="cutlass")
        else:
            q, s = ops.scaled_fp8_quant(a, use_per_token_if_dynamic=True)
            y = ops.cutlass_scaled_mm(q, weight.T, scale_a=s, scale_b=scales.float(),
                                      out_dtype=torch.bfloat16)
        return q, s, y

    q, s, y = run(x)
    single = run(x[:1])
    assert raw(q[:1]) == raw(single[0]) and raw(s[:1]) == raw(single[1])
    assert raw(run(x)[2]) == raw(y)
    assert torch.isfinite(y).all() and (y[1] == 0).all()
    print(path.name, "m,n,k", m, n, k, "globals", input_global, weight_global,
          "single/batch first row max abs", (single[2] - y[:1]).abs().max().item(),
          "scales on zero row", s[1].float().unique().tolist(), flush=True)
    with path.open("wb") as f:
        f.write(struct.pack("<IIIff", m, n, k, input_global, weight_global))
        for t in (x, weight, scales, q, s, y, single[2]):
            f.write(raw(t))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    f8 = torch.float8_e4m3fn
    if args.snapshot:
        with safe_open(args.snapshot / "model.safetensors", framework="pt") as f:
            for name, prefix, packed in (
                ("lower-mlp", "model.language_model.layers.55.mlp.gate_proj", True),
                ("upper-mlp", "model.language_model.layers.56.mlp.down_proj", False),
                ("lm-head", "lm_head", False),
            ):
                suffix = ".weight_packed" if packed else ".weight"
                w = f.get_slice(prefix + suffix)[:64]
                s = f.get_slice(prefix + ".weight_scale")[:64]
                globals_ = [f.get_tensor(prefix + "." + role + "_global_scale").item()
                            for role in ("input", "weight")] if packed else []
                capture(args.out / (name + ".bin"), packed, w, s, *globals_)
    else:
        g = torch.Generator().manual_seed(107)
        n, k = 32, 128
        w4 = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, generator=g)
        ws = torch.randint(1, 126, (n, k // 16), dtype=torch.uint8, generator=g).view(f8)
        capture(args.out / "nvfp4.bin", True, w4, ws)
        w8 = (torch.randn(n, k, generator=g) * 51).to(f8)
        channels = (torch.arange(1, n + 1) / 37).bfloat16().view(-1, 1)
        capture(args.out / "fp8.bin", False, w8, channels)


if __name__ == "__main__":
    main()
