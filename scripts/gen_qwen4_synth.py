#!/usr/bin/env python3
"""Deterministic synthetic Qwen4-35B-A3B (text) + DFlash2 checkpoint for kernel / engine tests.

The real checkpoint is ~47 GB; this one is ~0.8 GiB and keeps every per-op dimension
and storage format of the real model, so each kernel sees real shapes:

  * hidden 2048, 4 hyper-connection streams (8192 wide), hc_lowrank 256, group-2048 (1+w) RMSNorm
  * GatedDeltaNet: 16 QK heads + 32 V heads, head_dim 128, conv1d k=4, sigmoid-gated plain-w RMSNormGated
  * PLE on 1-indexed layer 2 (= layers.1): 16 hashed n-gram heads x 128 (8 bigram + 8 trigram),
    FP8-E4M3 table split into `split_ngram_parts` shards + scalar weight_scale, dilated conv k=4 d=3
  * QSA attention: 16 q heads with interleaved [256 q | 256 gate] q_proj rows, 2 KV heads, head_dim 256,
    NeoX partial RoPE on dims 0..64, theta 1e7; indexer 4 heads x 128 + 1 key head, 4:1 block mean,
    ReLU scores, top-K blocks + 0..3 token tail
  * MoE: top-8 routing with normalized probabilities, NVFP4 experts (packed e2m1, ue4m3 group-16
    weight_scale, fp32 weight_scale_2, static fp32 input_scale), sigmoid-gated shared expert
  * final hyper_connection_mixer (no combine), untied lm_head
  * multi-file safetensors + model.safetensors.index.json, modelopt-style quantization_config
  * DFlash2 drafter (Dflash2/): 5 target taps, fc [2048, 5*2048], dynamic convs, 16/2 GQA heads x 128,
    candidate selector rank 256

Reduced (documented in docs/qwen4-spec.md, "Synthetic checkpoint"):
  num_hidden_layers 40 -> 6, layer_types [lin, lin+PLE, lin, QSA, lin, QSA]
  num_experts 256 -> 16 (top-8 kept), vocab 248320 -> 8192 (eos 248044 -> 8188, DFlash2 mask 248077 -> 8189)
  ngram_vocab_size_base 1e7 -> 1000, split_ngram_parts 128 -> 4
  indexer_budget 2048 -> 64 tokens (16 blocks) so short prompts exercise top-K block dropping
  drafter: 5 -> 2 layers, intermediate 6144 -> 1024, sliding_window 2048 -> 64

Usage:
  python3 -P scripts/gen_qwen4_synth.py --out /tmp/qwen4-synth [--seed 20261208]
  python3 -P scripts/gen_qwen4_synth.py --aeon4 [--out /tmp/aeon4-synth]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
PREFIX = "model.language_model."

VOCAB = 8192
EOS = 8188
MASK = 8189
LAYER_TYPES = ["linear_attention", "linear_attention", "linear_attention", "full_attention",
               "linear_attention", "full_attention"]
NUM_EXPERTS = 16
ZERO_EXPERT = (0, 5)  # (layer, expert) stored as all-zero NVFP4, like several real layer-0 experts
TAP_LAYERS = [1, 2, 3, 4, 5]


def text_config() -> dict:
    return {
        "attention_bias": False, "attention_dropout": 0.0,
        "bos_token_id": EOS, "eos_token_id": EOS, "pad_token_id": None,
        "dtype": "bfloat16", "full_attention_interval": 4,
        "hc_count": 4, "hc_lowrank": 256,
        "head_dim": 256, "heads_per_ngram": 8, "hidden_act": "silu", "hidden_size": 2048,
        "indexer_budget": 64, "indexer_compress_ratio": 4, "indexer_head_dim": 128,
        "indexer_kv_heads": 1, "indexer_n_heads": 4,
        "initializer_range": 0.02,
        "layer_types": LAYER_TYPES,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
        "linear_num_value_heads": 32, "linear_value_head_dim": 128,
        "make_ngram_vocab_size_divisible_by": 512, "max_position_embeddings": 1048576,
        "model_type": "qwen4_moe_text",
        "moe_intermediate_size": 512, "ngram_size": 3, "ngram_vocab_size_base": 1000,
        "norm_topk_prob": True,
        "num_attention_heads": 16, "num_experts": NUM_EXPERTS, "num_experts_per_tok": 8,
        "num_hidden_layers": len(LAYER_TYPES), "num_key_value_heads": 2,
        "output_gate_type": "sigmoid", "output_router_logits": False,
        "partial_rotary_factor": 0.25,
        "ple_conv_kernel_size": 4, "ple_embed_dim": 2048, "ple_layer_ids": [2],
        "rms_norm_eps": 1e-06,
        "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10],
                            "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
        "router_aux_loss_coef": 0.001, "seed": 1234,
        "shared_expert_intermediate_size": 512, "split_ngram_parts": 4,
        "tie_word_embeddings": False, "use_cache": True, "vocab_size": VOCAB,
    }


def drafter_config() -> dict:
    return {
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3",
        "hidden_size": 2048, "vocab_size": VOCAB, "draft_vocab_size": VOCAB,
        "num_hidden_layers": 2, "intermediate_size": 1024, "hidden_act": "silu",
        "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128,
        "rms_norm_eps": 1e-06, "use_gemma_norm": False, "attention_bias": False,
        "layer_types": ["sliding_attention"] * 2, "sliding_window": 64, "use_sliding_window": True,
        "max_window_layers": 2, "max_position_embeddings": 1048576,
        "rope_theta": 10000000, "partial_rotary_factor": 1.0,
        "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 1.0, "rope_type": "default"},
        "rope_is_neox_style": True, "is_neox_style": True,
        "tie_word_embeddings": False, "has_embed_tokens": False, "block_size": 8,
        "dflash_config": {
            "block_size": 8, "target_layer_ids": TAP_LAYERS, "num_target_layers": None,
            "mask_token_id": MASK, "mask_token": "<|MASK|>", "attention_mode": "gqa",
            "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
            "output_multiplier": 1.0, "final_logit_softcapping": None, "projector_type": None,
            "attention_sink_bias": False, "attention_value_scale": None,
        },
        "torch_dtype": "bfloat16", "dtype": "bfloat16",
    }


# ----------------------------------------------------------------------------- PLE hash constants
# Same derivation as transformers 4d3c8dcf modeling_qwen4_exp.py (_build_layer_multipliers / primes).
_MASK64 = (1 << 64) - 1


def _splitmix64(v: int) -> int:
    v = (v + 0x9E3779B97F4A7C15) & _MASK64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def layer_multipliers(vocab, ngram_size, ple_index, seed):
    half = max(1, (((1 << 63) - 1) // max(vocab, 1)) // 2)
    base = seed + 10007 * ple_index
    return [2 * (_splitmix64((base + 0x9E3779B97F4A7C15 * (i + 1)) & _MASK64) % half) + 1 for i in range(ngram_size)]


def _is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def head_vocab(base, n_heads, ple_index):
    sizes, offs, total = [], [], 0
    for h in range(n_heads):
        p, count = base - 1, ple_index * n_heads + h + 1
        for _ in range(count):
            p += 1
            while not _is_prime(p):
                p += 1
        sizes.append(p)
        offs.append(total)
        total += p
    return sizes, offs, total


# ----------------------------------------------------------------------------- NVFP4
def quant_e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    """Nearest e2m1 code (sign bit 3), ties to the even code (cvt.rn)."""
    a = x.abs().clamp(max=6.0)
    mids = (E2M1[1:] + E2M1[:-1]) / 2
    idx = torch.bucketize(a, mids)
    tie = (idx < 7) & (a == mids[idx.clamp(max=6)]) & (idx % 2 == 1)
    idx = idx + tie.long()
    return idx | ((x < 0) & (idx > 0)).long() << 3


def nvfp4_quantize(w: torch.Tensor):
    """f32 [N, K] -> (packed u8 [N, K/2] low nibble = even column, ue4m3 [N, K/16], f32 scalar)."""
    n, k = w.shape
    amax = w.abs().max().clamp_min(1e-12)
    s2 = (amax / (6.0 * 448.0)).float()
    blocks = w.reshape(n, k // 16, 16)
    bs = (blocks.abs().amax(-1) / 6.0 / s2).clamp(max=448.0).to(torch.float8_e4m3fn)
    denom = bs.float() * s2
    q = torch.where(denom[..., None] > 0, blocks / torch.where(denom > 0, denom, 1.0)[..., None], 0.0)
    codes = quant_e2m1_codes(q).reshape(n, k).to(torch.uint8)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed.contiguous(), bs.contiguous(), s2.reshape(())


# ----------------------------------------------------------------------------- generation
class Gen:
    def __init__(self, seed: int):
        self.g = torch.Generator().manual_seed(seed)

    def n(self, *shape, std=1.0):
        return torch.randn(*shape, generator=self.g) * std

    def u(self, *shape, lo=0.0, hi=1.0):
        return torch.rand(*shape, generator=self.g) * (hi - lo) + lo

    def lin(self, out, inp, gain=1.0):
        return (self.n(out, inp) * (gain / math.sqrt(inp))).to(torch.bfloat16)

    def norm1p(self, n, std=0.1):  # (1 + w) RMSNorm weight: centred at 0
        return self.n(n, std=std).to(torch.bfloat16)

    def normw(self, n, std=0.1):  # plain-w RMSNorm weight: centred at 1
        return (1.0 + self.n(n, std=std)).to(torch.bfloat16)


def gated_residual(g: Gen, t: dict, p: str, h=2048, hc=4, r=256, combine=True):
    t[f"{p}.hc_norm.weight"] = g.norm1p(hc * h)
    t[f"{p}.input_mix_weight_down.weight"] = g.lin(r, hc * h, gain=2.0)
    t[f"{p}.input_mix_weight_up.weight"] = g.lin(hc * h, r, gain=2.0)
    if combine:
        t[f"{p}.block_inject_weight.weight"] = g.lin(hc, hc * h, gain=2.0)


def build_target(g: Gen, cfg: dict) -> dict[str, torch.Tensor]:
    h, hc = cfg["hidden_size"], cfg["hc_count"]
    t: dict[str, torch.Tensor] = {}
    t["lm_head.weight"] = g.lin(VOCAB, h, gain=6.0)
    t[PREFIX + "embed_tokens.weight"] = g.n(VOCAB, h, std=0.5).to(torch.bfloat16)
    gated_residual(g, t, PREFIX + "hyper_connection_mixer", combine=False)
    kd, vd = cfg["linear_num_key_heads"] * 128, cfg["linear_num_value_heads"] * 128
    nv = cfg["linear_num_value_heads"]
    for i, lt in enumerate(cfg["layer_types"]):
        p = f"{PREFIX}layers.{i}"
        gated_residual(g, t, f"{p}.attn_hyper_connection")
        gated_residual(g, t, f"{p}.mlp_hyper_connection")
        if lt == "linear_attention":
            a = f"{p}.linear_attn"
            t[f"{a}.in_proj_qkv.weight"] = g.lin(2 * kd + vd, h)
            t[f"{a}.in_proj_z.weight"] = g.lin(vd, h)
            t[f"{a}.in_proj_a.weight"] = g.lin(nv, h)
            t[f"{a}.in_proj_b.weight"] = g.lin(nv, h)
            t[f"{a}.conv1d.weight"] = g.n(2 * kd + vd, 1, 4, std=0.4).to(torch.bfloat16)
            t[f"{a}.A_log"] = g.u(nv, lo=1.0, hi=16.0).log().to(torch.bfloat16)
            t[f"{a}.dt_bias"] = g.n(nv, std=1.0).to(torch.bfloat16)
            t[f"{a}.norm.weight"] = g.normw(128)
            t[f"{a}.out_proj.weight"] = g.lin(h, vd)
        else:
            a = f"{p}.self_attn"
            t[f"{a}.q_proj.weight"] = g.lin(16 * 256 * 2, h)
            t[f"{a}.k_proj.weight"] = g.lin(2 * 256, h)
            t[f"{a}.v_proj.weight"] = g.lin(2 * 256, h)
            t[f"{a}.o_proj.weight"] = g.lin(h, 16 * 256)
            t[f"{a}.q_norm.weight"] = g.norm1p(256)
            t[f"{a}.k_norm.weight"] = g.norm1p(256)
            t[f"{a}.indexer.index_qk_proj.weight"] = g.lin(5 * 128, h, gain=2.0)
            t[f"{a}.indexer.q_layernorm.weight"] = g.norm1p(128)
            t[f"{a}.indexer.k_layernorm.weight"] = g.norm1p(128)
        m = f"{p}.mlp"
        t[f"{m}.gate.weight"] = g.lin(NUM_EXPERTS, h, gain=4.0)
        t[f"{m}.shared_expert.gate_proj.weight"] = g.lin(512, h)
        t[f"{m}.shared_expert.up_proj.weight"] = g.lin(512, h)
        t[f"{m}.shared_expert.down_proj.weight"] = g.lin(h, 512)
        t[f"{m}.shared_expert_gate.weight"] = g.lin(1, h)
        for e in range(NUM_EXPERTS):
            for name, (o, k) in {"gate_proj": (512, h), "up_proj": (512, h), "down_proj": (h, 512)}.items():
                w = g.n(o, k, std=1.0 / math.sqrt(k)) * g.u(o, 1, lo=0.5, hi=1.5)  # row-varying scales
                if (i, e) == ZERO_EXPERT:
                    w = torch.zeros(o, k)
                packed, bs, s2 = nvfp4_quantize(w)
                q = f"{m}.experts.{e}.{name}"
                t[f"{q}.weight"], t[f"{q}.weight_scale"], t[f"{q}.weight_scale_2"] = packed, bs, s2
                # static per-tensor activation scale: amax / (6 * 448), calibrated for unit-RMS inputs
                amax = 4.0 if name != "down_proj" else 1.0
                t[f"{q}.input_scale"] = torch.tensor(amax / (6.0 * 448.0), dtype=torch.float32)
        if i + 1 in cfg["ple_layer_ids"]:
            ple_index = cfg["ple_layer_ids"].index(i + 1)
            q = f"{p}.ple"
            n_heads = (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"]
            sizes, offs, total = head_vocab(cfg["ngram_vocab_size_base"], n_heads, ple_index)
            div = cfg["make_ngram_vocab_size_divisible_by"]
            padded = math.ceil(total / div) * div
            parts = cfg["split_ngram_parts"]
            assert padded % parts == 0
            hd = cfg["ple_embed_dim"] // n_heads
            table = g.n(padded, hd, std=60.0).clamp(-448, 448).to(torch.float8_e4m3fn)
            for s, chunk in enumerate(table.chunk(parts)):
                t[f"{q}.ple_embedding.ngram_embedding.shard_{s}.weight"] = chunk.contiguous()
            t[f"{q}.ple_embedding.ngram_embedding.weight_scale"] = torch.tensor(1.0 / 60.0, dtype=torch.float32)
            t[f"{q}.ple_embedding.layer_multipliers"] = torch.tensor(
                layer_multipliers(VOCAB, cfg["ngram_size"], ple_index, cfg["seed"]), dtype=torch.long)
            t[f"{q}.ple_embedding.ngram_heads_vocab_sizes"] = torch.tensor(sizes, dtype=torch.long)
            t[f"{q}.ple_embedding.ngram_heads_offsets"] = torch.tensor(offs, dtype=torch.long)
            t[f"{q}.key_proj.weight"] = g.lin(hc * h, cfg["ple_embed_dim"])
            t[f"{q}.value_proj.weight"] = g.lin(h, cfg["ple_embed_dim"])
            t[f"{q}.norm_key.weight"] = g.norm1p(hc * h)
            t[f"{q}.norm_query.weight"] = g.norm1p(hc * h)
            t[f"{q}.norm_conv.weight"] = g.norm1p(hc * h)
            t[f"{q}.conv1d.weight"] = g.n(hc * h, 1, 4, std=0.4).to(torch.bfloat16)
    return t


def build_drafter(g: Gen, dc: dict) -> dict[str, torch.Tensor]:
    h, inter = dc["hidden_size"], dc["intermediate_size"]
    taps = len(dc["dflash_config"]["target_layer_ids"])
    G = h // dc["dflash_config"]["conv_group_size"]
    t: dict[str, torch.Tensor] = {
        "fc.weight": g.lin(h, taps * h),
        "hidden_norm.weight": g.normw(h),
        "norm.weight": g.normw(h),
        "candidate_selector.hidden_projection.weight": g.lin(256, h),
        "candidate_selector.predecessor_codebook": g.n(VOCAB, 256, std=0.3).to(torch.bfloat16),
        "candidate_selector.successor_codebook": g.n(VOCAB, 256, std=0.3).to(torch.bfloat16),
    }
    for i in range(dc["num_hidden_layers"]):
        p = f"layers.{i}"
        t[f"{p}.input_layernorm.weight"] = g.normw(h)
        t[f"{p}.post_attention_layernorm.weight"] = g.normw(h)
        for c in ("attention_conv", "mlp_conv"):
            base = torch.zeros(2, 2, h)
            base[:, 0] = 1.0  # identity-ish current tap, small previous tap
            t[f"{p}.{c}.base_kernel"] = (base + g.n(2, 2, h, std=0.2)).to(torch.bfloat16)
            t[f"{p}.{c}.kernel_projection.weight"] = g.lin(4 * G, h, gain=0.3)
        a = f"{p}.self_attn"
        t[f"{a}.q_proj.weight"] = g.lin(16 * 128, h)
        t[f"{a}.k_proj.weight"] = g.lin(2 * 128, h)
        t[f"{a}.v_proj.weight"] = g.lin(2 * 128, h)
        t[f"{a}.o_proj.weight"] = g.lin(h, 16 * 128)
        t[f"{a}.q_norm.weight"] = g.normw(128)
        t[f"{a}.k_norm.weight"] = g.normw(128)
        t[f"{p}.mlp.gate_proj.weight"] = g.lin(inter, h)
        t[f"{p}.mlp.up_proj.weight"] = g.lin(inter, h)
        t[f"{p}.mlp.down_proj.weight"] = g.lin(h, inter)
    return t


def shard_of(name: str) -> int:
    """3 files; layers 0-2 -> 1, layers 3-5 -> 2, globals -> 3; PLE table split across files 1 and 3."""
    if ".ngram_embedding.shard_" in name:
        return 1 if int(name.split("shard_")[1].split(".")[0]) % 2 == 0 else 3
    if ".layers." in name:
        return 1 if int(name.split(".layers.")[1].split(".")[0]) < 3 else 2
    return 3


def aeon4_layout(tensors: dict[str, torch.Tensor], quantized: dict):
    """ModelOpt per-output-channel E4M3 projections and unscaled BF16 PLE."""
    for name, w in list(tensors.items()):
        if ".ngram_embedding.shard_" in name:
            tensors[name] = (w.float() / 60).to(torch.bfloat16)
        elif ".ngram_embedding.weight_scale" in name:
            del tensors[name]
        elif name.endswith(".weight") and w.ndim == 2 and any(
            part in name for part in (".linear_attn.", ".self_attn.", ".mlp.shared_expert.")
        ):
            scale = w.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 448
            tensors[name] = (w.float() / scale).to(torch.float8_e4m3fn)
            tensors[name + "_scale"] = scale
            quantized[name.removesuffix(".weight")] = {"quant_algo": "FP8_PER_CHANNEL_PER_TOKEN"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, help="defaults to /tmp/qwen4-synth or /tmp/aeon4-synth")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--aeon4", action="store_true", help="generate native FP8 projections and BF16 PLE")
    args = ap.parse_args()
    from safetensors.torch import save_file

    out = args.out or Path("/tmp/aeon4-synth" if args.aeon4 else "/tmp/qwen4-synth")
    (out / "Dflash2").mkdir(parents=True, exist_ok=True)
    cfg = text_config()
    g = Gen(args.seed)
    tensors = build_target(g, cfg)
    quantized = {f"{PREFIX}layers.{i}.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}
                 for i in range(cfg["num_hidden_layers"])}
    if args.aeon4:
        aeon4_layout(tensors, quantized)
    else:
        quantized[f"{PREFIX}layers.1.ple.ple_embedding.ngram_embedding"] = {"quant_algo": "FP8"}
    n_files = 3
    files = {k: f"model-{shard_of(k):05d}-of-{n_files:05d}.safetensors" for k in tensors}
    total = 0
    for i in range(1, n_files + 1):
        fname = f"model-{i:05d}-of-{n_files:05d}.safetensors"
        part = {k: v.contiguous() for k, v in tensors.items() if files[k] == fname}
        total += sum(v.numel() * v.element_size() for v in part.values())
        save_file(part, str(out / fname), metadata={"format": "pt"})
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": dict(sorted(files.items()))}, indent=2))
    top = {
        "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
        "language_model_only": True, "tie_word_embeddings": False,
        "text_config": cfg,
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
                                "producer": {"name": "gen_qwen4_synth.py", "seed": args.seed},
                                "quantized_layers": quantized},
        "synthetic": {"generator": "scripts/gen_qwen4_synth.py", "seed": args.seed},
    }
    (out / "config.json").write_text(json.dumps(top, indent=2))
    (out / "generation_config.json").write_text(json.dumps({"eos_token_id": [EOS], "do_sample": False}, indent=2))

    dc = drafter_config()
    dg = Gen(args.seed + 1)
    dt = build_drafter(dg, dc)
    save_file({k: v.contiguous() for k, v in dt.items()}, str(out / "Dflash2" / "model.safetensors"),
              metadata={"format": "pt"})
    (out / "Dflash2" / "config.json").write_text(json.dumps(dc, indent=2))
    d_total = sum(v.numel() * v.element_size() for v in dt.values())

    digest = hashlib.sha256()
    for f in sorted(out.rglob("*.safetensors")):
        digest.update(f.read_bytes())
    print(json.dumps({"out": str(out), "target_bytes": total, "drafter_bytes": d_total,
                      "target_tensors": len(tensors), "drafter_tensors": len(dt),
                      "sha256_all_safetensors": digest.hexdigest()}, indent=1))


if __name__ == "__main__":
    main()
