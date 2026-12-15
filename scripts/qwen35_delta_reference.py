"""Layer-0 GDN fixture; run in the pinned qwen35_reference.py image.

python3 qwen35_delta_reference.py SNAPSHOT REFERENCE_MANIFEST OUT
Stores raw little-endian arrays outside the repository. Uses the first four
Rust prompt tokens to prime both caches, then 65 prose/chat tokens for replay.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from vllm import _custom_ops as ops
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode,
)
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import layer_norm_fwd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("snapshot", "manifest", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    manifest = args.manifest.read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == "144a461e13d8541bbffed8f8a6e02780f9979506e8917d7f0159c0d8381d99e2"
    ref = json.loads(manifest)
    assert args.snapshot.name == ref["revision"]
    args.out.mkdir(exist_ok=True, parents=True)

    def save(name, value):
        assert value.float().isfinite().all()
        data = value.cpu().contiguous().view(torch.uint8).numpy().tobytes()
        (args.out / name).write_bytes(data)

    def project(x, weight, scale):
        q, s = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        return ops.cutlass_scaled_mm(q, weight.T, scale_a=s, scale_b=scale.float(),
                                     out_dtype=torch.bfloat16)

    priming = ref["cases"]["rust"]["input_ids"][:4]
    prompt = (ref["cases"]["prose"]["input_ids"] + ref["cases"]["thinking_on"]["input_ids"])[:65]
    assert len(prompt) == 65
    print("priming / prompt:", priming, prompt, flush=True)
    with safe_open(args.snapshot / "model.safetensors", framework="pt") as f:
        p = "model.language_model.layers.0."
        def w(name):
            return f.get_tensor(p + "linear_attn." + name).cuda()

        embed = f.get_slice("model.language_model.embed_tokens.weight")
        x = torch.stack([embed[i] for i in priming + prompt]).cuda().float()
        x = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
             * (1 + f.get_tensor(p + "input_layernorm.weight").cuda().float())).bfloat16()
        qkv, z = [project(x, w(name + ".weight"), w(name + ".weight_scale"))
                  for name in ("in_proj_qkv", "in_proj_z")]
        a, b = [torch.nn.functional.linear(x, w("in_proj_" + name + ".weight"))
                for name in ("a", "b")]
        conv, alog, bias, norm = [w(name) for name in
                                  ("conv1d.weight", "A_log", "dt_bias", "norm.weight")]
        out_w, out_scale = w("out_proj.weight"), w("out_proj.weight_scale")

    for name, value in (("conv", conv), ("alog", alog), ("bias", bias), ("norm", norm),
                        ("out_w", out_w), ("out_scale", out_scale)):
        save(name, value)
    for name, value in (("qkv", qkv), ("z", z), ("a", a), ("b", b)):
        save(name, value[len(priming):])

    # Slot zero is vLLM's null block. Cache storage is token-major for the
    # convolution; the Triton update accepts its channel-major strided view.
    history = torch.zeros(2, 3, 10240, device="cuda", dtype=torch.bfloat16)
    state = torch.zeros(2, 48, 128, 128, device="cuda", dtype=torch.float32)
    slot = torch.tensor([1], device="cuda", dtype=torch.int32)
    outputs = []
    for row in range(len(priming) + len(prompt)):
        conv_out = causal_conv1d_update(qkv[row:row+1].clone(), history.transpose(1, 2),
                                        conv.view(-1, 4), activation="silu", conv_state_indices=slot)
        core = z.new_empty(1, 1, 48, 128)
        fused_recurrent_gated_delta_rule_packed_decode(
            conv_out, a[row:row+1], b[row:row+1], alog.float(), bias, 128**-0.5,
            state, core, slot, use_qk_l2norm_in_kernel=True)
        gated, _, _ = layer_norm_fwd(core.view(48, 128), norm, None, 1e-6,
                                     z=z[row].view(48, 128), is_rms_norm=True, activation="silu")
        length = row + 1 - len(priming)
        if length in (0, 1, 3, 4, 5, 9, 65):
            save(f"history.{length}", history[1])
            save(f"state.{length}", state[1])
        if length > 0:
            outputs.append(gated.flatten())
    gated = torch.stack(outputs)
    save("gated", gated)
    save("projected", project(gated, out_w, out_scale))


if __name__ == "__main__":
    main()
