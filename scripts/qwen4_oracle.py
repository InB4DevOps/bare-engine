#!/usr/bin/env python3
"""Layer-streaming GPU reference ("oracle") for Qwen4-35B-A3B (text path) + its DFlash2 drafter.

Re-implements the pinned Hugging Face reference
(transformers 4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0,
 src/transformers/models/qwen4_exp/modeling_qwen4_exp.py, Apache-2.0)
op for op in BF16. Every dimension is read from the checkpoint config, so the same code runs the
real 35B checkpoint and the synthetic one from scripts/gen_qwen4_synth.py. Engineering changes
that do not alter the math:

* weights are read from the safetensors shards on demand; routed experts are dequantized from
  NVFP4 on the GPU per layer (prefill) or only for the routed experts (decode);
* PLE n-gram rows are gathered straight out of the memory-mapped FP8 table shards;
* incremental decode keeps HF-equivalent state (DeltaNet conv/recurrent state, KV + QSA
  compressed block keys, PLE token/conv history).

Expert numerics (both run on every prompt):
  bf16 : y = x_bf16 @ bf16(e2m1 * ue4m3_block * weight_scale_2)^T            (W4A16, = HF)
  w4a4 : x quantized with the checkpoint's static `input_scale` and group-16
         e2m1 / ue4m3 block scales, fp32 accumulate                         (W4A4)

DFlash2 target taps (`--tap-mode`, default attn_hc_mix_input, see docs/qwen4-spec.md):
  attn_hc_mix_input  layer L's attn_hyper_connection.mix output [T, 2048] (after PLE on PLE layers)
  attn_hc_mix_next   layer L+1's attn mix output (hyper_connection_mixer output for the last layer)
  stream_mean        mean of the 4 residual streams after layer L
  stream0            residual stream 0 after layer L
Tap layers default to the drafter's dflash_config.target_layer_ids.

Modes (GPU work must hold the shared lock):
  fixtures   flock /tmp/bare-gpu.lock python3 -P scripts/qwen4_oracle.py \
                 --model /home/decapostos/Qwen4-35B-A3B --out fixtures/qwen4
             flock /tmp/bare-gpu.lock python3 -P scripts/qwen4_oracle.py \
                 --model /tmp/qwen4-synth --out fixtures/qwen4_synth
  parity     flock /tmp/bare-gpu.lock python3 -P scripts/qwen4_oracle.py --model /tmp/qwen4-synth \
                 --hf-parity --hf-src <dir containing the pinned `transformers` package> \
                 --out fixtures/qwen4_synth
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BF16 = torch.bfloat16
DEV = torch.device("cuda")
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
TAP_MODES = ("attn_hc_mix_input", "attn_hc_mix_next", "stream_mean", "stream0")
REAL_SAMPLE_LAYERS = [0, 1, 2, 3, 19, 23, 27, 31, 35, 39]


# ----------------------------------------------------------------------------- weights
class Checkpoint:
    def __init__(self, model_dir: Path):
        from safetensors import safe_open

        self.dir = model_dir
        top = json.loads((model_dir / "config.json").read_text())
        self.top = top
        self.cfg = top.get("text_config", top)
        self.synthetic = "synthetic" in top
        self.index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self._open = safe_open
        self._handles: dict[str, object] = {}
        self._headers: dict[str, tuple[int, dict]] = {}
        self._mmaps: dict[str, np.memmap] = {}
        self.prefix = "model.language_model."
        gen = model_dir / "generation_config.json"
        eos = json.loads(gen.read_text()).get("eos_token_id") if gen.exists() else None
        eos = eos if eos is not None else self.cfg["eos_token_id"]
        self.eos_ids = eos if isinstance(eos, list) else [eos]

    def _h(self, file):
        if file not in self._handles:
            self._handles[file] = self._open(str(self.dir / file), "pt")
        return self._handles[file]

    def get(self, name: str, dev=DEV) -> torch.Tensor:
        return self._h(self.index[name]).get_tensor(name).to(dev)

    def t(self, short: str, dev=DEV) -> torch.Tensor:
        return self.get(self.prefix + short, dev)

    def raw_rows(self, name: str) -> tuple[np.memmap, int, list[int]]:
        """(file memmap, data byte offset, shape) of a tensor for row gathers."""
        file = self.index[name]
        if file not in self._headers:
            with open(self.dir / file, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                self._headers[file] = (8 + n, json.loads(fh.read(n)))
            self._mmaps[file] = np.memmap(self.dir / file, dtype=np.uint8, mode="r")
        start, hdr = self._headers[file]
        meta = hdr[name]
        return self._mmaps[file], start + meta["data_offsets"][0], meta["shape"]


def fp8_e4m3_to_f32(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.float8_e4m3fn).float()


def dequant_nvfp4(packed: torch.Tensor, scale: torch.Tensor, scale2: torch.Tensor) -> torch.Tensor:
    """[N, K/2] u8 (low nibble = even column) x [N, K/16] e4m3 x scalar f32 -> f32 [N, K]."""
    lut = E2M1.to(packed.device)
    lo, hi = packed & 0x7, (packed >> 4) & 0x7
    slo = torch.where((packed & 0x8) != 0, -1.0, 1.0)
    shi = torch.where((packed & 0x80) != 0, -1.0, 1.0)
    vals = torch.stack([lut[lo.long()] * slo, lut[hi.long()] * shi], dim=-1).flatten(-2)
    blocks = fp8_e4m3_to_f32(scale).repeat_interleave(16, dim=1)
    return vals * blocks * scale2.float()


def quant_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round |x| <= 6 to the nearest e2m1 value, ties to the even code (cvt.rn)."""
    grid = E2M1.to(x.device)
    a = x.abs().clamp(max=6.0)
    mids = (grid[1:] + grid[:-1]) / 2
    idx = torch.bucketize(a, mids)  # a == mid -> lower bucket
    tie = (idx < 7) & (a == mids[idx.clamp(max=6)]) & (idx % 2 == 1)
    return grid[idx + tie.long()] * torch.sign(x)


def fake_quant_nvfp4_act(x: torch.Tensor, input_scale: torch.Tensor) -> torch.Tensor:
    """Static-global NVFP4 activation quantization (modelopt): f32 dequantized copy."""
    s = input_scale.float()
    xf = x.float().reshape(*x.shape[:-1], -1, 16)
    amax = xf.abs().amax(-1, keepdim=True)
    bs = (amax / (6.0 * s)).clamp(max=448.0).to(torch.float8_e4m3fn).float()
    denom = bs * s
    q = torch.where(denom > 0, quant_e2m1(xf / torch.where(denom > 0, denom, 1.0)), 0.0)
    return (q * denom).reshape(x.shape)


# ----------------------------------------------------------------------------- ops
def rms_1p(x, w, eps, group=None):
    """Qwen4ExpTextRMSNorm: fp32, optional group-wise, scale (1 + w), cast back."""
    xf = x.float()
    if group is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, group)
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if group is not None:
        out = out.flatten(-2)
    return (out * (1.0 + w.float())).type_as(x)


def rms_plain(x, w, eps):
    """Qwen3 / DFlash2 RMSNorm (plain w, cast before scaling)."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(x.dtype)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rope(x, cos, sin):
    """Partial NeoX RoPE on the first cos.shape[-1] dims; x [S, H, D], cos [S, R]."""
    r = cos.shape[-1]
    c, s = cos[:, None, :], sin[:, None, :]
    xr, xp = x[..., :r], x[..., r:]
    return torch.cat([xr * c + rotate_half(xr) * s, xp], dim=-1)


_INV_FREQ: dict = {}


def rope_cos_sin(positions: torch.Tensor, rot_dim: int, theta):
    """HF default rope: inv_freq built in fp32 on the CPU (as at module init), freqs on device."""
    key = (rot_dim, theta)
    if key not in _INV_FREQ:
        _INV_FREQ[key] = (1.0 / (theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float) / rot_dim))).to(DEV)
    freqs = positions.float()[:, None] * _INV_FREQ[key][None, :]
    emb = torch.cat([freqs, freqs], dim=-1)  # text-only M-RoPE: all three axes equal
    return emb.cos().to(BF16), emb.sin().to(BF16)


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=64, initial_state=None):
    """Same math and op order as HF torch_chunk_gated_delta_rule (use_qk_l2norm_in_kernel=True)."""
    initial_dtype = q.dtype
    b, s, hk, dk = k.shape
    hv, dv = v.shape[-2:]
    if hk != hv:
        q = q.repeat_interleave(hv // hk, dim=2)
        k = k.repeat_interleave(hv // hk, dim=2)
    q, k, v, beta, g = [x.transpose(1, 2).to(torch.float32).contiguous() for x in (q, k, v, beta, g)]
    q, k = l2norm(q), l2norm(k)
    q = q * (q.shape[-1] ** -0.5)
    pad = (chunk_size - s % chunk_size) % chunk_size
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = (F.pad(x, (0, pad)) for x in (beta, g))
    n = (s + pad) // chunk_size
    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = [x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (q, k, k_beta, v_beta)]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    cum = g.cumsum(dim=3)
    pair = (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    ut = (k_beta @ k.transpose(-1, -2)) * pair
    intra = (q @ k.transpose(-1, -2)) * pair
    dkb = k_beta * cum.exp().unsqueeze(-1)
    new_v = torch.linalg.solve_triangular(ut, v_beta, upper=False, unitriangular=True)
    k_cum = torch.linalg.solve_triangular(ut, dkb, upper=False, unitriangular=True)
    state = (torch.zeros(b, hv, dk, dv, dtype=torch.float32, device=q.device)
             if initial_state is None else initial_state.to(new_v))
    out = torch.zeros_like(new_v)
    q = q * cum.exp().unsqueeze(-1)
    k = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]
    for i in range(n):
        vn = new_v[:, :, i] - k_cum[:, :, i] @ state
        out[:, :, i] = q[:, :, i] @ state + intra[:, :, i] @ vn
        state = state * chunk_decay[:, :, i] + k[:, :, i].transpose(-1, -2) @ vn
    out = out.reshape(b, hv, -1, dv)[:, :, :s].transpose(1, 2).to(initial_dtype).contiguous()
    return out, state


def recurrent_gated_delta_rule(q, k, v, g, beta, state):
    """HF torch_recurrent_gated_delta_rule."""
    initial_dtype = q.dtype
    hk, hv = k.shape[2], v.shape[2]
    if hk != hv:
        q = q.repeat_interleave(hv // hk, dim=2)
        k = k.repeat_interleave(hv // hk, dim=2)
    q, k, v, beta, g = [x.transpose(1, 2).to(torch.float32).contiguous() for x in (q, k, v, beta, g)]
    q, k = l2norm(q), l2norm(k)
    q = q / (q.shape[-1] ** 0.5)
    state = state.to(v)
    out = torch.zeros_like(v)
    for i in range(q.shape[2]):
        state = state * g[:, :, i].exp()[..., None, None]
        kv_mem = (state * k[:, :, i].unsqueeze(-1)).sum(-2)
        delta = (v[:, :, i] - kv_mem) * beta[:, :, i].unsqueeze(-1)
        state = state + k[:, :, i].unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, i] = (state * q[:, :, i].unsqueeze(-1)).sum(-2)
    return out.transpose(1, 2).contiguous().to(initial_dtype), state


def sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


# ----------------------------------------------------------------------------- model
class Qwen4Oracle:
    def __init__(self, ckpt: Checkpoint, w4a4: bool = False, tap_layers=()):
        self.ck = ckpt
        c = self.c = ckpt.cfg
        self.w4a4 = w4a4
        self.h = c["hidden_size"]
        self.hc = c["hc_count"]
        self.eps = c["rms_norm_eps"]
        self.layer_types = c["layer_types"]
        self.n_layers = c["num_hidden_layers"]
        eos = c["eos_token_id"]
        self.eos = eos[0] if isinstance(eos, list) else eos
        rp = c["rope_parameters"]
        self.rot = int(c["head_dim"] * rp.get("partial_rotary_factor", c.get("partial_rotary_factor", 1.0)))
        self.theta = rp["rope_theta"]
        # attention
        self.nh, self.nkv, self.hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.n_ih, self.ihd = c["indexer_n_heads"], c["indexer_head_dim"]
        self.ratio, self.budget = c["indexer_compress_ratio"], c["indexer_budget"]
        # gated deltanet
        self.nk, self.nv = c["linear_num_key_heads"], c["linear_num_value_heads"]
        self.dk, self.dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
        self.conv_k = c["linear_conv_kernel_dim"]
        # moe
        self.n_exp, self.top_k = c["num_experts"], c["num_experts_per_tok"]
        self.norm_topk = c.get("norm_topk_prob", True)
        # ple
        self.ple_layers = {i - 1 for i in c.get("ple_layer_ids") or []}
        self.ngram = c.get("ngram_size", 3)
        self.hpn = c.get("heads_per_ngram", 8)
        self.ple_state_len = (c.get("ple_conv_kernel_size", 4) - 1) * self.ngram
        self.sample_layers = (list(range(self.n_layers)) if self.n_layers <= 12
                              else [i for i in REAL_SAMPLE_LAYERS if i < self.n_layers])
        self.tap_layers = list(tap_layers)
        self.embed = ckpt.t("embed_tokens.weight")
        self.lm_head = ckpt.get("lm_head.weight")
        self.mixer = self._gated_residual("hyper_connection_mixer", combine=False)
        self._dense_cache: dict[int, dict] = {}
        self._expert_cache: dict | None = {} if self.n_layers * self.n_exp <= 1024 else None

    # --- weights
    def _gated_residual(self, p, combine=True):
        t = self.ck.t
        d = {"norm": t(f"{p}.hc_norm.weight"), "down": t(f"{p}.input_mix_weight_down.weight"),
             "up": t(f"{p}.input_mix_weight_up.weight")}
        if combine:
            d["inject"] = t(f"{p}.block_inject_weight.weight")
        return d

    def dense(self, i):
        if i in self._dense_cache:
            return self._dense_cache[i]
        t = self.ck.t
        p = f"layers.{i}"
        d = {
            "attn_hc": self._gated_residual(f"{p}.attn_hyper_connection"),
            "mlp_hc": self._gated_residual(f"{p}.mlp_hyper_connection"),
            "router": t(f"{p}.mlp.gate.weight"),
            "sh_gate": t(f"{p}.mlp.shared_expert.gate_proj.weight"),
            "sh_up": t(f"{p}.mlp.shared_expert.up_proj.weight"),
            "sh_down": t(f"{p}.mlp.shared_expert.down_proj.weight"),
            "sh_g": t(f"{p}.mlp.shared_expert_gate.weight"),
        }
        if self.layer_types[i] == "linear_attention":
            for n in ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj", "conv1d", "norm"]:
                d[n] = t(f"{p}.linear_attn.{n}.weight")
            d["A_log"] = t(f"{p}.linear_attn.A_log")
            d["dt_bias"] = t(f"{p}.linear_attn.dt_bias")
        else:
            for n in ["q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"]:
                d[n] = t(f"{p}.self_attn.{n}.weight")
            for n in ["index_qk_proj", "q_layernorm", "k_layernorm"]:
                d["idx_" + n] = t(f"{p}.self_attn.indexer.{n}.weight")
        if i in self.ple_layers:
            for n in ["key_proj", "value_proj", "norm_key", "norm_query", "norm_conv", "conv1d"]:
                d["ple_" + n] = t(f"{p}.ple.{n}.weight")
            pe = f"{p}.ple.ple_embedding"
            d["ple_mult"] = t(f"{pe}.layer_multipliers")
            d["ple_vs"] = t(f"{pe}.ngram_heads_vocab_sizes")
            d["ple_off"] = t(f"{pe}.ngram_heads_offsets")
            d["ple_scale"] = t(f"{pe}.ngram_embedding.weight_scale")
        self._dense_cache[i] = d
        return d

    def expert(self, i, e):
        """Dequantized expert e of layer i: f32 gate_up [2I, H] (HF fused layout), down [H, I], input scales."""
        key = (i, e)
        if self._expert_cache is not None and key in self._expert_cache:
            return self._expert_cache[key]
        g = self.ck.t
        p = f"layers.{i}.mlp.experts.{e}"
        out = {}
        for n in ["gate_proj", "up_proj", "down_proj"]:
            out[n] = dequant_nvfp4(g(f"{p}.{n}.weight"), g(f"{p}.{n}.weight_scale"), g(f"{p}.{n}.weight_scale_2"))
            out[n + "_in"] = g(f"{p}.{n}.input_scale")
        out["gate_up"] = torch.cat([out["gate_proj"], out["up_proj"]])
        if self._expert_cache is not None:
            self._expert_cache[key] = out
        return out

    # --- blocks
    def mix(self, hc, x):
        """Qwen4ExpTextGatedResidual: returns (mixed [S,h], normed [S,4h])."""
        normed = rms_1p(x, hc["norm"], self.eps, group=self.h)
        w = F.silu(F.linear(normed, hc["down"]) / self.hc)
        w = torch.sigmoid(F.linear(w, hc["up"])).unflatten(-1, (self.hc, self.h))
        mixed = (w * normed.unflatten(-1, (self.hc, self.h))).mean(dim=-2)
        return mixed, normed

    def combine(self, hc, normed, x, out):
        inj = 2 * torch.sigmoid(F.linear(normed, hc["inject"]) / self.hc)
        return x + (out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

    def ple_ids(self, d, hist: torch.Tensor) -> torch.Tensor:
        """hist: [(ngram-1) ctx + S] token history -> [S, (ngram-1)*hpn] global n-gram row ids."""
        n_ctx = self.ngram - 1
        L = hist.shape[0]
        pos = torch.arange(L, device=DEV)
        eos_pos = torch.where(hist == self.eos, pos, -1)
        prev_incl = torch.cummax(eos_pos, 0).values
        prev = torch.cat([prev_incl.new_full((1,), -1), prev_incl[:-1]])
        in_seg = pos - (prev + 1)
        shifted = [hist]
        for s in range(1, self.ngram):
            src = pos - s
            g = hist[src.clamp_min(0)]
            valid = (in_seg >= s) & (src >= 0)
            shifted.append(torch.where(valid, g, torch.full_like(g, self.eos)))
        mult = d["ple_mult"]
        blocks = []
        for ng in range(2, self.ngram + 1):
            mixed = shifted[0] * mult[0]
            for p in range(1, ng):
                mixed = torch.bitwise_xor(mixed, shifted[p] * mult[p])
            sl = slice((ng - 2) * self.hpn, (ng - 1) * self.hpn)
            blocks.append(torch.remainder(mixed[:, None], d["ple_vs"][sl][None]) + d["ple_off"][sl][None])
        return torch.cat(blocks, -1)[n_ctx:]

    def ple_rows(self, layer, ids: torch.Tensor, scale) -> torch.Tensor:
        """Gather FP8 rows for ids [S, heads] from the sharded table -> BF16 [S, heads*head_dim]."""
        flat = ids.flatten().cpu().numpy()
        base = f"{self.ck.prefix}layers.{layer}.ple.ple_embedding.ngram_embedding"
        _, _, shape0 = self.ck.raw_rows(f"{base}.shard_0.weight")
        rows_per, hd = shape0
        out = np.empty((flat.size, hd), dtype=np.uint8)
        for sh in np.unique(flat // rows_per):
            mm, off, shape = self.ck.raw_rows(f"{base}.shard_{sh}.weight")
            sel = np.nonzero(flat // rows_per == sh)[0]
            view = mm[off: off + shape[0] * hd].reshape(shape[0], hd)
            out[sel] = view[flat[sel] - sh * rows_per]
        emb = (fp8_e4m3_to_f32(torch.from_numpy(out).to(DEV)) * scale.float()).to(BF16)
        return emb.reshape(ids.shape[0], -1)

    def ple(self, i, d, x, new_ids, st, ops=None):
        hist = torch.cat([st["ple_ctx"], new_ids])
        st["ple_ctx"] = hist[-(self.ngram - 1):]
        ids = self.ple_ids(d, hist)
        emb = self.ple_rows(i, ids, d["ple_scale"])
        key = rms_1p(F.linear(emb, d["ple_key_proj"]), d["ple_norm_key"], self.eps, self.h).unflatten(-1, (self.hc, self.h))
        val = F.linear(emb, d["ple_value_proj"])
        qn = rms_1p(x, d["ple_norm_query"], self.eps, self.h).unflatten(-1, (self.hc, self.h))
        gate = (key * qn).sum(-1, keepdim=True) / math.sqrt(self.h)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = torch.sigmoid(gate) * val.unsqueeze(-2)
        gated_n = rms_1p(gated.flatten(-2), d["ple_norm_conv"], self.eps, self.h)
        gated = gated.flatten(-2)
        S = gated_n.shape[0]
        hist_c = torch.cat([st["ple_conv"], gated_n])  # [state_len + S, 4h]
        st["ple_conv"] = hist_c[-self.ple_state_len:]
        w = d["ple_conv1d"]  # [4h, 1, k]
        conv = F.conv1d(hist_c.t().unsqueeze(0).to(w.dtype), w, groups=w.shape[0], dilation=self.ngram)[0].t()[-S:]
        out = gated + F.silu(conv).to(gated.dtype)
        if ops is not None:
            ops.update(ple_ids=ids.to(torch.int64), ple_emb=emb, ple_gate=gate.squeeze(-1).float(), ple_out=out)
        return out

    def deltanet(self, d, x, st):
        S = x.shape[0]
        kd, vd = self.nk * self.dk, self.nv * self.dv
        qkv = F.linear(x, d["in_proj_qkv"])
        z = F.linear(x, d["in_proj_z"]).reshape(S, -1, self.dv)
        b = F.linear(x, d["in_proj_b"])
        a = F.linear(x, d["in_proj_a"])
        hist = torch.cat([st["conv"], qkv])  # [(k-1) + S, 2kd + vd]
        st["conv"] = hist[-(self.conv_k - 1):]
        w = d["conv1d"]
        qkv = F.silu(F.conv1d(hist.t().unsqueeze(0).to(w.dtype), w, groups=w.shape[0])[0].t()[-S:]).to(x.dtype)
        q, k, v = torch.split(qkv, [kd, kd, vd], dim=-1)
        q, k, v = q.reshape(1, S, -1, self.dk), k.reshape(1, S, -1, self.dk), v.reshape(1, S, -1, self.dv)
        beta = b.sigmoid()[None]
        g = (-d["A_log"].float().exp() * F.softplus(a.float() + d["dt_bias"]))[None]
        if st["rec"] is not None and S == 1:  # HF: recurrent rule only for cached single-token steps
            o, st["rec"] = recurrent_gated_delta_rule(q, k, v, g, beta, st["rec"])
        else:
            o, st["rec"] = chunk_gated_delta_rule(q, k, v, g, beta, initial_state=st["rec"])
        o = o.reshape(-1, self.dv)
        of = o.float()
        of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + self.eps)
        o = ((d["norm"] * of.to(o.dtype)) * torch.sigmoid(z.reshape(-1, self.dv).float())).to(o.dtype)
        return F.linear(o.reshape(S, -1), d["out_proj"])

    def attention(self, d, x, pos, st, stats, ops=None):
        S, nh, nkv, hd, r = x.shape[0], self.nh, self.nkv, self.hd, self.ratio
        cos, sin = rope_cos_sin(pos, self.rot, self.theta)
        qg = F.linear(x, d["q_proj"]).view(S, nh, 2 * hd)  # per head: [hd q | hd gate]
        q, gate = qg[..., :hd], qg[..., hd:].reshape(S, -1)
        q = rms_1p(q, d["q_norm"], self.eps)
        k = rms_1p(F.linear(x, d["k_proj"]).view(S, nkv, hd), d["k_norm"], self.eps)
        v = F.linear(x, d["v_proj"]).view(S, nkv, hd)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        st["k"] = torch.cat([st["k"], k]) if st["k"] is not None else k
        st["v"] = torch.cat([st["v"], v]) if st["v"] is not None else v
        # QSA indexer: per-head queries, one key head mean-pooled over blocks of r tokens
        iq, ik = torch.split(F.linear(x, d["idx_index_qk_proj"]), [self.n_ih * self.ihd, self.ihd], dim=-1)
        iq = apply_rope(rms_1p(iq.view(S, self.n_ih, self.ihd), d["idx_q_layernorm"], self.eps), cos, sin)
        st["ik"] = torch.cat([st["ik"], ik]) if st["ik"] is not None else ik
        T = st["k"].shape[0]
        n_groups = T // r
        have = st["gk"].shape[0] if st["gk"] is not None else 0
        if n_groups > have:
            raw = st["ik"][have * r: n_groups * r].view(-1, r, self.ihd)
            gk = rms_1p(raw.float().mean(1).to(BF16), d["idx_k_layernorm"], self.eps)
            gc, gs = rope_cos_sin(torch.arange(have, n_groups, device=DEV) * r, self.rot, self.theta)
            gk = apply_rope(gk[:, None], gc, gs)[:, 0]  # rope at the block's first position
            st["gk"] = torch.cat([st["gk"], gk]) if st["gk"] is not None else gk
        budget_groups = self.budget // r
        out = torch.empty(S, nh, hd, dtype=BF16, device=DEV)
        kk = st["k"].repeat_interleave(nh // nkv, dim=1).transpose(0, 1)  # [nh, T, hd]
        vv = st["v"].repeat_interleave(nh // nkv, dim=1).transpose(0, 1)
        attended, sels = [], []
        for c0 in range(0, S, 512):
            c1 = min(S, c0 + 512)
            p = pos[c0:c1]
            complete = (p + 1) // r
            sel = torch.zeros(c1 - c0, T, dtype=torch.bool, device=DEV)
            if st["gk"] is not None and st["gk"].shape[0] > 0:
                G = st["gk"].shape[0]
                sc = torch.matmul(iq[c0:c1].float(), st["gk"].float().t().unsqueeze(0))  # [s, heads, G]
                sc = sc.relu().sum(1) / math.sqrt(self.ihd)
                sc = sc.masked_fill(torch.arange(G, device=DEV)[None] >= complete[:, None], float("-inf"))
                top_v, top_i = sc.topk(min(budget_groups, G), dim=-1)
                top_i = top_i.masked_fill(top_v == float("-inf"), -1)
                tok = (top_i[..., None] * r + torch.arange(r, device=DEV)).flatten(-2)
                tok = torch.where(top_i.repeat_interleave(r, -1) >= 0, tok, T)
                sel = torch.zeros(c1 - c0, T + 1, dtype=torch.bool, device=DEV).scatter_(1, tok, True)[:, :T]
            tail = complete[:, None] * r + torch.arange(r - 1, device=DEV)[None]  # 0..r-1 unfinished-block tokens
            tail = torch.where(tail <= p[:, None], tail, T)
            sel = torch.cat([sel, torch.zeros(c1 - c0, 1, dtype=torch.bool, device=DEV)], 1).scatter_(1, tail, True)[:, :T]
            attended.append(sel.sum(-1))
            if ops is not None:
                sels.append(sel)
            qq = q[c0:c1].transpose(0, 1)  # [nh, s, hd]
            w = torch.matmul(qq, kk.transpose(1, 2)) * (hd ** -0.5)
            w = w + torch.where(sel, 0.0, torch.finfo(BF16).min).to(BF16)[None]
            w = F.softmax(w, dim=-1, dtype=torch.float32).to(BF16)
            out[c0:c1] = torch.matmul(w, vv).transpose(0, 1)
        att = torch.cat(attended)
        stats["qsa_attended_max"] = max(stats.get("qsa_attended_max", 0), int(att.max()))
        stats["qsa_attended_last"] = int(att[-1])
        if ops is not None:
            ops.update(qsa_select=torch.cat(sels).to(torch.uint8), qsa_block_keys=st["gk"] if st["gk"] is not None
                       else torch.zeros(0, self.ihd, dtype=BF16, device=DEV))
        o = out.reshape(S, -1) * torch.sigmoid(gate)
        return F.linear(o, d["o_proj"])

    def moe(self, i, d, x):
        sh = F.linear(F.silu(F.linear(x, d["sh_gate"])) * F.linear(x, d["sh_up"]), d["sh_down"])
        logits = F.linear(x, d["router"])
        probs = F.softmax(logits, dtype=torch.float, dim=-1)
        top_v, top_i = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk:
            top_v = top_v / top_v.sum(-1, keepdim=True)
        top_v = top_v.to(logits.dtype)
        out = torch.zeros_like(x)
        for e in torch.unique(top_i).tolist():  # ascending expert order, as HF
            kpos, tok = torch.where(top_i.t() == e)  # HF row order: by top-k slot, then token
            W = self.expert(i, e)
            xs = x[tok]
            if self.w4a4:
                gu = fake_quant_nvfp4_act(xs, W["gate_proj_in"]) @ W["gate_proj"].t()
                up = fake_quant_nvfp4_act(xs, W["up_proj_in"]) @ W["up_proj"].t()
                act = F.silu(gu.to(BF16)) * up.to(BF16)
                y = (fake_quant_nvfp4_act(act, W["down_proj_in"]) @ W["down_proj"].t()).to(BF16)
            else:
                gt, up = F.linear(xs, W["gate_up"].to(BF16)).chunk(2, dim=-1)
                y = F.linear(F.silu(gt) * up, W["down_proj"].to(BF16))
            y = y * top_v[tok, kpos, None]
            out.index_add_(0, tok, y.to(out.dtype))
        sh = torch.sigmoid(F.linear(x, d["sh_g"])) * sh
        return out + sh

    # --- forward
    def new_state(self):
        st = []
        conv_w = 2 * self.nk * self.dk + self.nv * self.dv
        for i in range(self.n_layers):
            s = {}
            if self.layer_types[i] == "linear_attention":
                s.update(conv=torch.zeros(self.conv_k - 1, conv_w, dtype=BF16, device=DEV), rec=None)
            else:
                s.update(k=None, v=None, ik=None, gk=None)
            if i in self.ple_layers:
                s.update(ple_ctx=torch.full((self.ngram - 1,), self.eos, dtype=torch.long, device=DEV),
                         ple_conv=torch.zeros(self.ple_state_len, self.hc * self.h, dtype=BF16, device=DEV))
            st.append(s)
        return {"layers": st, "pos": 0}

    @torch.no_grad()
    def forward(self, ids: torch.Tensor, state, collect=False, keep_x=False, op_layers=()):
        """collect: per-layer stats + taps; keep_x: also every layer output; op_layers: per-op tensors."""
        S = ids.shape[0]
        pos = torch.arange(state["pos"], state["pos"] + S, device=DEV)
        x = F.embedding(ids, self.embed).repeat(1, self.hc)
        info = {"layers": {}, "taps": {m: {} for m in TAP_MODES}, "qsa": {}, "x": {}, "ops": {}}
        taps = info["taps"]
        for i in range(self.n_layers):
            d = self.dense(i)
            st = state["layers"][i]
            ops = {"x_in": x} if i in op_layers else None
            if i in self.ple_layers:
                x = x + self.ple(i, d, x, ids, st, ops)
            h, normed = self.mix(d["attn_hc"], x)
            if collect and i in self.tap_layers:
                taps["attn_hc_mix_input"][i] = h
            if collect and (i - 1) in self.tap_layers:
                taps["attn_hc_mix_next"][i - 1] = h
            if self.layer_types[i] == "linear_attention":
                o = self.deltanet(d, h, st)
            else:
                qs = {}
                o = self.attention(d, h, pos, st, qs, ops)
                info["qsa"][i] = qs
            x = self.combine(d["attn_hc"], normed, x, o)
            h2, normed = self.mix(d["mlp_hc"], x)
            m = self.moe(i, d, h2)
            if ops is not None:
                ops.update(attn_in=h, attn_out=o, x_mid=x, mlp_in=h2, moe_out=m)
            x = self.combine(d["mlp_hc"], normed, x, m)
            if ops is not None:
                ops["x_out"] = x
                info["ops"][i] = ops
            if collect and i in self.tap_layers:
                taps["stream_mean"][i] = x.unflatten(-1, (self.hc, self.h)).float().mean(-2).to(BF16)
                taps["stream0"][i] = x[:, : self.h].clone()
            if keep_x:
                info["x"][i] = x
            if collect and i in self.sample_layers:
                xf = x.float()
                info["layers"][i] = {
                    "mean": float(xf.mean()), "std": float(xf.std()), "absmax": float(xf.abs().max()),
                    "sha256_16": sha(x),
                    "first_tok_slice": x[0, :: 512][:16].float().tolist(),
                    "last_tok_slice": x[-1, :: 512][:16].float().tolist(),
                    "stream_rms_last": xf[-1].unflatten(-1, (self.hc, self.h)).pow(2).mean(-1).sqrt().tolist(),
                }
        state["pos"] += S
        hfin, _ = self.mix(self.mixer, x)
        if collect and (self.n_layers - 1) in self.tap_layers:
            taps["attn_hc_mix_next"][self.n_layers - 1] = hfin
        info["final_hidden"] = hfin
        return F.linear(hfin, self.lm_head), info


# ----------------------------------------------------------------------------- DFlash2 drafter (BARE semantics)
class Dflash2Oracle:
    def __init__(self, ddir: Path, target: Qwen4Oracle):
        from safetensors.torch import load_file

        self.cfg = json.loads((ddir / "config.json").read_text())
        self.w = {k: v.to(DEV) for k, v in load_file(str(ddir / "model.safetensors")).items()}
        self.t = target
        c, dc = self.cfg, self.cfg["dflash_config"]
        self.target_layer_ids = dc.get("target_layer_ids") or build_target_layer_ids(target.n_layers, c["num_hidden_layers"])
        self.mask = dc["mask_token_id"]
        self.blk = dc["block_size"]
        self.top_k = dc.get("selector_top_k", 16)
        self.win = c.get("sliding_window") or 1 << 62
        self.theta = c["rope_parameters"]["rope_theta"]
        self.eps = c["rms_norm_eps"]
        self.L = c["num_hidden_layers"]
        self.nq, self.nkv, self.hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.softcap = dc.get("final_logit_softcapping")

    def rope(self, x, start):
        p = torch.arange(start, start + x.shape[0], device=DEV)
        c, s = rope_cos_sin(p, self.hd, self.theta)
        return apply_rope(x, c.float(), s.float()).to(BF16)

    def ctx_kv(self, taps: torch.Tensor):
        """taps [T, n_taps*h] -> per-layer (K [T,nkv,hd] roped at absolute positions, V)."""
        w = self.w
        x = rms_plain(F.linear(taps, w["fc.weight"]), w["hidden_norm.weight"], self.eps)
        kv = []
        for i in range(self.L):
            p = f"layers.{i}.self_attn"
            k = rms_plain(F.linear(x, w[f"{p}.k_proj.weight"]).view(-1, self.nkv, self.hd), w[f"{p}.k_norm.weight"], self.eps)
            kv.append((self.rope(k, 0), F.linear(x, w[f"{p}.v_proj.weight"]).view(-1, self.nkv, self.hd)))
        return kv

    @staticmethod
    def dyn_conv(x, base, dw, stage):
        G = dw.shape[-1] // 4  # kernel_projection rows = [2 stages, 2 taps, G groups]
        gs = x.shape[-1] // G
        d = dw.float().view(-1, 2, 2, G)[:, stage].repeat_interleave(gs, -1)  # [N, 2, D]
        w0 = base[stage, 0].float() + d[:, 0]
        w1 = base[stage, 1].float() + d[:, 1]
        prev = torch.cat([torch.zeros_like(x[:1]), x[:-1]]).float()
        return (w0 * x.float() + w1 * prev).to(BF16)

    @torch.no_grad()
    def draft(self, kv, ctx_len: int, anchor: int):
        """One block: [anchor, mask x (blk-1)] -> (selected tokens, head top-1, logits f32 [blk-1, V])."""
        w, blk, G = self.w, self.blk, self.nq // self.nkv
        emb = self.t.embed
        hid = torch.cat([emb[anchor][None], emb[self.mask][None].expand(blk - 1, -1)])
        res = hid.clone()
        lo = max(0, ctx_len - self.win)
        for i in range(self.L):
            p = f"layers.{i}"
            n = rms_plain(res, w[f"{p}.input_layernorm.weight"], self.eps)
            dw = F.linear(n, w[f"{p}.attention_conv.kernel_projection.weight"])
            c = self.dyn_conv(n, w[f"{p}.attention_conv.base_kernel"], dw, 0)
            a = f"{p}.self_attn"
            q = rms_plain(F.linear(c, w[f"{a}.q_proj.weight"]).view(blk, self.nq, self.hd), w[f"{a}.q_norm.weight"], self.eps)
            k = rms_plain(F.linear(c, w[f"{a}.k_proj.weight"]).view(blk, self.nkv, self.hd), w[f"{a}.k_norm.weight"], self.eps)
            v = F.linear(c, w[f"{a}.v_proj.weight"]).view(blk, self.nkv, self.hd)
            q, k = self.rope(q, ctx_len), self.rope(k, ctx_len)
            K = torch.cat([kv[i][0][lo:ctx_len], k]).repeat_interleave(G, 1).float()
            V = torch.cat([kv[i][1][lo:ctx_len], v]).repeat_interleave(G, 1).float()
            sc = torch.einsum("bhd,thd->hbt", q.float() * self.hd ** -0.5, K)
            o = torch.einsum("hbt,thd->bhd", sc.softmax(-1), V).to(BF16).reshape(blk, -1)
            o = F.linear(o, w[f"{a}.o_proj.weight"])
            res = res + self.dyn_conv(o, w[f"{p}.attention_conv.base_kernel"], dw, 1)
            n = rms_plain(res, w[f"{p}.post_attention_layernorm.weight"], self.eps)
            dw = F.linear(n, w[f"{p}.mlp_conv.kernel_projection.weight"])
            c = self.dyn_conv(n, w[f"{p}.mlp_conv.base_kernel"], dw, 0)
            m = F.linear(F.silu(F.linear(c, w[f"{p}.mlp.gate_proj.weight"])) * F.linear(c, w[f"{p}.mlp.up_proj.weight"]),
                         w[f"{p}.mlp.down_proj.weight"])
            res = res + self.dyn_conv(m, w[f"{p}.mlp_conv.base_kernel"], dw, 1)
        hn = rms_plain(res, w["norm.weight"], self.eps)[1:]
        logits = (hn @ self.t.lm_head.t()).float()
        if self.softcap:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        tv, ti = logits.topk(self.top_k, dim=-1)
        hp = F.linear(hn, w["candidate_selector.hidden_projection.weight"]).float()
        pred = w["candidate_selector.predecessor_codebook"]
        succ = w["candidate_selector.successor_codebook"]
        prev, toks = anchor, []
        for s in range(blk - 1):
            score = tv[s] + succ[ti[s]].float() @ (pred[prev].float() * hp[s])
            prev = int(ti[s][int(score.argmax())])
            toks.append(prev)
        return toks, [int(x) for x in ti[:, 0]], logits


def build_target_layer_ids(num_target_layers: int, num_draft_layers: int) -> list[int]:
    """SGLang dflash_utils.build_target_layer_ids: the fallback when a drafter config names no taps."""
    if num_draft_layers == 1:
        return [num_target_layers // 2]
    start, end = 1, num_target_layers - 3
    return [int(round(start + (i * (end - start)) / (num_draft_layers - 1))) for i in range(num_draft_layers)]


def accept_len(draft, truth):
    n = 0
    for a, b in zip(draft, truth):
        if a != b:
            break
        n += 1
    return n


# ----------------------------------------------------------------------------- prompts
def load_encoder(model_dir: Path):
    """Loads the checkpoint's own tokenizer + chat encoder (no remote-code import checks)."""
    import types

    pkg = types.ModuleType("qwen4_ckpt")
    pkg.__path__ = [str(model_dir)]
    sys.modules["qwen4_ckpt"] = pkg
    mods = {}
    for name in ("encoding_qwen4", "tokenization_qwen4"):
        spec = importlib.util.spec_from_file_location(f"qwen4_ckpt.{name}", model_dir / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"qwen4_ckpt.{name}"] = mod
        spec.loader.exec_module(mod)
        mods[name] = mod
    from tokenizers import AddedToken

    cfg = json.loads((model_dir / "tokenizer_config.json").read_text())
    added = {int(k): AddedToken(**v) for k, v in cfg.get("added_tokens_decoder", {}).items()}
    tok = mods["tokenization_qwen4"].Qwen4Tokenizer(
        vocab_file=str(model_dir / "tiktoken.model"), eos_token=cfg.get("eos_token"),
        pad_token=cfg.get("pad_token"), added_tokens_decoder=added)
    return tok, mods["encoding_qwen4"].Qwen4ChatEncoder(tok)


def build_chat_prompts(enc, tok, long_source: str):
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                       "required": ["city"]}}}]
    src_ids = tok.encode(long_source, allow_special_tokens=False)
    while len(src_ids) < 9000:
        src_ids = src_ids + src_ids
    long_ids = src_ids[:9000]
    long_text = tok.decode(long_ids)
    medium_text = tok.decode(long_ids[:1350])
    return {
        "short": enc.render_tokens([{"role": "user", "content": "Name three prime numbers greater than 100 and explain why each is prime."}],
                                   add_generation_prompt=True, reasoning_effort="off"),
        "medium": enc.render_tokens([{"role": "user", "content": medium_text + "\n\nExplain what the code above does, step by step."}],
                                    add_generation_prompt=True, reasoning_effort="off"),
        "long": enc.render_tokens([{"role": "user", "content": long_text + "\n\nSummarize how the gated residual hyper-connections work in the code above."}],
                                  add_generation_prompt=True, reasoning_effort="off"),
        "thinking": enc.render_tokens([{"role": "user", "content": "A train leaves at 9:40 and arrives at 13:05. How long is the trip in minutes?"}],
                                      add_generation_prompt=True, reasoning_effort="high"),
        "tool_call": enc.render_tokens([
            {"role": "user", "content": "What's the weather in Paris in celsius?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "unit": "c"}}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 14, \"sky\": \"light rain\"}"},
        ], tools, add_generation_prompt=True, reasoning_effort="off"),
    }


def build_synth_prompts(vocab: int, eos: int) -> dict[str, list[int]]:
    """Deterministic id prompts: every T % 4 residue, eos resets (incl. back-to-back), repeated n-grams,
    and > indexer_budget tokens so QSA drops blocks."""
    g = torch.Generator().manual_seed(4242)

    def rnd(n):
        ids = torch.randint(0, vocab - 16, (n,), generator=g).tolist()
        return [i if i != eos else i + 1 for i in ids]

    t67 = rnd(67)
    t67[20] = t67[21] = eos
    t67[40:46] = t67[10:16]  # repeated 6-gram -> repeated PLE bigram/trigram rows
    t150 = rnd(150)
    t150[70] = eos
    t301 = rnd(301)
    t301[0] = eos
    t301[150] = eos
    t13 = rnd(13)
    t13[5] = eos
    return {"t1": rnd(1), "t6": rnd(6), "t13": t13, "t67": t67, "t150": t150, "t301": t301}


# ----------------------------------------------------------------------------- fixtures
def topk_lp(row: torch.Tensor, k: int):
    lp = F.log_softmax(row.float(), -1)
    v, i = lp.topk(k)
    return {"ids": i.tolist(), "logprobs": [round(float(x), 5) for x in v]}


def save_st(tensors: dict, path: Path, meta: dict | None = None):
    from safetensors.torch import save_file

    save_file({k: v.detach().contiguous().cpu() for k, v in tensors.items()}, str(path),
              metadata={k: str(v) for k, v in (meta or {}).items()})


def run_fixtures(args, ck, model, drafter, prompts, tok):
    synthetic = ck.synthetic
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    n_dec = args.decode_steps if args.decode_steps is not None else (8 if synthetic else 64)
    op_prompt = "t13" if synthetic else "short"
    op_layers = [0, 1, 3]  # DeltaNet, PLE + DeltaNet, QSA (first of each kind)
    tap_prompts = {"t67"} if synthetic else {"short"}
    tap_layers = model.tap_layers
    summary = {"model": str(args.model), "synthetic": synthetic, "tap_mode": args.tap_mode, "tap_layers": tap_layers,
               "decode_steps": n_dec, "topk": args.topk, "prompts": {}}
    for name, ids in prompts.items():
        if args.only and name not in args.only.split(","):
            continue
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        x = torch.tensor(ids, device=DEV)
        S = len(ids)
        res = {"n_prompt": S, "prompt_ids": ids, "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
        prefill_logits = {}
        for mode in args.modes.split(","):
            model.w4a4 = mode == "w4a4"
            st = model.new_state()
            collect = mode == "bf16"
            logits, info = model.forward(x, st, collect=collect, op_layers=op_layers if (collect and name == op_prompt) else ())
            lf = logits.float()
            prefill_logits[mode] = lf
            r = {"mean_nll": float(F.cross_entropy(lf[:-1], x[1:])) if S > 1 else None,
                 "prefill_top": {str(p): topk_lp(lf[p], args.topk) for p in range(max(0, S - 4), S)}}
            # incremental greedy decode from the prefill state
            gen, steps = [], []
            nxt = int(lf[-1].argmax())
            for _ in range(n_dec):
                gen.append(nxt)
                if nxt in ck.eos_ids and not synthetic:
                    break
                lg, _ = model.forward(torch.tensor([nxt], device=DEV), st)
                steps.append(topk_lp(lg[-1], args.topk))
                nxt = int(lg[-1].float().argmax())
            r["greedy"] = gen
            r["decode_top"] = steps
            if tok is not None:
                r["greedy_text"] = tok.decode(gen)
            res[mode] = r
            if collect:
                res["layers"] = {str(k): v for k, v in info["layers"].items()}
                res["qsa"] = {str(k): v for k, v in info["qsa"].items()}
                taps = info["taps"]
                if info["ops"]:
                    flat = {}
                    for li, ops in info["ops"].items():
                        flat.update({f"L{li}.{k}": v for k, v in ops.items()})
                    flat["prompt_ids"] = x.to(torch.int64)
                    flat["final_hidden"] = info["final_hidden"]
                    flat["logits"] = logits
                    save_st(flat, out / f"ops_{name}.safetensors", {"layers": op_layers, "prompt": name})
        model.w4a4 = False
        if "bf16" in prefill_logits and "w4a4" in prefill_logits:
            lb, lq = prefill_logits["bf16"], prefill_logits["w4a4"]
            lpb, lpq = F.log_softmax(lb, -1), F.log_softmax(lq, -1)
            kl = (lpb.exp() * (lpb - lpq)).sum(-1)
            res["w4a4_vs_bf16"] = {
                "top1_agree": float((lb.argmax(-1) == lq.argmax(-1)).float().mean()),
                "kl_mean": float(kl.mean()), "kl_max": float(kl.max()),
                "logit_maxabs": float((lb - lq).abs().max()), "logit_rms": float((lb - lq).pow(2).mean().sqrt()),
                "nll_delta": (res["w4a4"]["mean_nll"] - res["bf16"]["mean_nll"]) if S > 1 else None,
            }
        # DFlash2 taps + drafts
        res["taps"] = {}
        tap_tensors = {}
        for mode, dd in taps.items():
            if len(dd) != len(tap_layers):
                continue
            tt = torch.cat([dd[L] for L in tap_layers], dim=-1)
            tap_tensors[mode] = tt
            res["taps"][mode] = {"shape": list(tt.shape), "sha256_16": sha(tt), "rms": float(tt.float().pow(2).mean().sqrt())}
        tt = tap_tensors[args.tap_mode]
        kv = drafter.ctx_kv(tt)
        anchors = list(range(max(1, S // 4), S, max(1, S // 8)))[:8]
        drafts = [drafter.draft(kv, p, ids[p]) for p in anchors]
        res["dflash2"] = {"tap_mode": args.tap_mode, "anchors": anchors,
                          "note": "ctx = taps[0:anchor]; block = [prompt[anchor], mask x (blk-1)] at position anchor",
                          "tokens": [d[0] for d in drafts], "head_top1": [d[1] for d in drafts],
                          "head_top16": [[topk_lp(row, 16) for row in d[2]] for d in drafts[:2]]}
        if name in tap_prompts:
            save_st({"taps": tt, "ids": x.to(torch.int32),
                     **{f"draft_logits_anchor{p}": d[2] for p, d in zip(anchors[:4], drafts[:4])}},
                    out / f"taps_{name}_{args.tap_mode}.safetensors",
                    {"tap_layers": tap_layers, "tap_mode": args.tap_mode, "anchors": anchors[:4]})
        if not synthetic:
            # acceptance of every tap candidate on the prompt (teacher forced) and on the greedy continuation
            full = ids + res["bf16"]["greedy"]
            _, info2 = model.forward(torch.tensor(full, device=DEV), model.new_state(), collect=True)
            res["dflash2_tap_candidates"] = {}
            for mode, dd in info2["taps"].items():
                if len(dd) != len(tap_layers):
                    continue
                kv2 = drafter.ctx_kv(torch.cat([dd[L] for L in tap_layers], dim=-1))
                k = drafter.blk - 1
                pa = list(range(min(16, S - k - 1), S - k, max(1, (S - 24) // 48)))
                ga = list(range(S, len(full) - k))
                acc_p = [accept_len(drafter.draft(kv2, p, full[p])[0], full[p + 1: p + 1 + k]) for p in pa]
                acc_g = [accept_len(drafter.draft(kv2, p, full[p])[0], full[p + 1: p + 1 + k]) for p in ga]
                res["dflash2_tap_candidates"][mode] = {
                    "prompt_mean_accept": sum(acc_p) / max(1, len(acc_p)), "prompt_anchors": len(acc_p),
                    "greedy_mean_accept": sum(acc_g) / max(1, len(acc_g)), "greedy_anchors": len(acc_g)}
        res["peak_gpu_gib"] = torch.cuda.max_memory_allocated() / 2**30
        res["seconds"] = time.time() - t0
        (out / f"{name}.json").write_text(json.dumps(res, indent=1))
        s = {k: res[k] for k in ("n_prompt", "w4a4_vs_bf16", "peak_gpu_gib", "seconds") if k in res}
        s["nll"] = {m: res[m]["mean_nll"] for m in args.modes.split(",")}
        s["greedy_bf16"] = res["bf16"]["greedy"][:16]
        s["qsa_attended_max"] = max((v.get("qsa_attended_max", 0) for v in res["qsa"].values()), default=0)
        if "dflash2_tap_candidates" in res:
            s["dflash2_tap_candidates"] = res["dflash2_tap_candidates"]
        summary["prompts"][name] = s
        print(json.dumps({name: s}), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


# ----------------------------------------------------------------------------- HF parity
def cmp(a: torch.Tensor, b: torch.Tensor) -> dict:
    a, b = a.float().flatten(), b.float().flatten()
    return {"max_abs_diff": float((a - b).abs().max()), "ref_absmax": float(b.abs().max()),
            "cosine": float(F.cosine_similarity(a, b, dim=0)), "bit_exact": bool(torch.equal(a, b))}


def hf_parity(args, ck: Checkpoint):
    sys.path.insert(0, str(args.hf_src))
    import transformers
    from transformers.models.qwen4_exp import modeling_qwen4_exp as hfm
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    mod_sha = hashlib.sha256(Path(hfm.__file__).read_bytes()).hexdigest()
    fields = set(Qwen4ExpTextConfig.__dataclass_fields__) if hasattr(Qwen4ExpTextConfig, "__dataclass_fields__") else None
    kw = {k: v for k, v in ck.cfg.items() if (fields is None or k in fields) and k not in ("model_type", "dtype")}
    cfg = Qwen4ExpTextConfig(**kw)
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"  # the per-expert loop in modeling_qwen4_exp.py
    torch.set_default_dtype(BF16)
    model = hfm.Qwen4ExpForCausalLM(cfg)
    torch.set_default_dtype(torch.float32)
    model = model.to(DEV).eval()
    # state dict: dense tensors verbatim, NVFP4 experts dequantized into HF's fused [E, 2I, H] layout,
    # FP8 PLE table shards concatenated and scaled
    oracle = Qwen4Oracle(ck, tap_layers=range(ck.cfg["num_hidden_layers"]))
    sd = {}
    for k in ck.index:
        if ".mlp.experts." in k or ".ngram_embedding." in k:
            continue
        sd[("model." + k[len(ck.prefix):]) if k.startswith(ck.prefix) else k] = ck.get(k)
    for i in range(cfg.num_hidden_layers):
        ex = [oracle.expert(i, e) for e in range(cfg.num_experts)]
        sd[f"model.layers.{i}.mlp.experts.gate_up_proj"] = torch.stack([e["gate_up"] for e in ex]).to(BF16)
        sd[f"model.layers.{i}.mlp.experts.down_proj"] = torch.stack([e["down_proj"] for e in ex]).to(BF16)
        if i in oracle.ple_layers:
            base = f"{ck.prefix}layers.{i}.ple.ple_embedding.ngram_embedding"
            n_sh = len([k for k in ck.index if k.startswith(base + ".shard_")])
            table = torch.cat([ck.get(f"{base}.shard_{s}.weight") for s in range(n_sh)])
            sd[f"model.layers.{i}.ple.ple_embedding.ngram_embedding.weight"] = (
                fp8_e4m3_to_f32(table) * ck.get(f"{base}.weight_scale").float()).to(BF16)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert not missing, missing
    del sd
    # hooks: every decoder layer output and every attn_hyper_connection mix (= attn_hc_mix_input tap)
    rec = {"x": {}, "mix": {}}
    for i, layer in enumerate(model.model.layers):
        layer.register_forward_hook(lambda m, a, o, i=i: rec["x"].__setitem__(i, o[0] if isinstance(o, tuple) else o))
        layer.attn_hyper_connection.register_forward_hook(lambda m, a, o, i=i: rec["mix"].__setitem__(i, o[0]))

    def hf_step(ids, cache, use_cache):
        rec["x"].clear(), rec["mix"].clear()
        o = model(input_ids=ids[None], cache=cache, use_cache=use_cache)
        nc = getattr(o, "cache", None) or getattr(o, "past_key_values", None)
        return o.logits[0], {i: v[0] for i, v in rec["x"].items()}, {i: v[0] for i, v in rec["mix"].items()}, nc

    prompts = build_synth_prompts(cfg.vocab_size, oracle.eos)
    cases = []
    for name, ids in prompts.items():  # single-shot prefill, no cache (HF default forward)
        cases.append((f"prefill_{name}_T{len(ids)}", [ids], False))
    t150, t301, t67 = prompts["t150"], prompts["t301"], prompts["t67"]
    cases.append(("chunked_prefill_t150_61+89", [t150[:61], t150[61:]], True))
    cases.append(("decode_t67_prefill+14x1", [t67[:53]] + [[t] for t in t67[53:]], True))
    cases.append(("decode_t301_prefill+21x1", [t301[:280]] + [[t] for t in t301[280:]], True))
    cases.append(("chunked_t150_3+1+1+3+142", [t150[:3], t150[3:4], t150[4:5], t150[5:8], t150[8:]], True))
    results, worst = {}, {"min_cosine": 1.0, "max_abs_diff_logits": 0.0}
    with torch.no_grad():
        for cname, chunks, use_cache in cases:
            cache = None
            st = oracle.new_state()
            steps = []
            for ci, ch in enumerate(chunks):
                ids = torch.tensor(ch, device=DEV)
                hl, hx, hmix, cache = hf_step(ids, cache, use_cache)
                ol, info = oracle.forward(ids, st, collect=True, keep_x=True)
                m = {"T_in": len(ch), "pos0": st["pos"] - len(ch), "logits": cmp(ol, hl),
                     "argmax_agree": float((ol.argmax(-1) == hl.argmax(-1)).float().mean()),
                     "layers": {str(i): cmp(info["x"][i], hx[i]) for i in hx},
                     "attn_hc_mix_input": {str(i): cmp(info["taps"]["attn_hc_mix_input"][i], hmix[i]) for i in hmix}}
                steps.append(m)
                worst["min_cosine"] = min(worst["min_cosine"], m["logits"]["cosine"],
                                          *[v["cosine"] for v in m["layers"].values()],
                                          *[v["cosine"] for v in m["attn_hc_mix_input"].values()])
                worst["max_abs_diff_logits"] = max(worst["max_abs_diff_logits"], m["logits"]["max_abs_diff"])
            results[cname] = steps
            last = steps[-1]
            print(json.dumps({cname: {"steps": len(steps),
                                      "logits_cos_min": min(s["logits"]["cosine"] for s in steps),
                                      "logits_maxabs": max(s["logits"]["max_abs_diff"] for s in steps),
                                      "layer_cos_min": min(v["cosine"] for s in steps for v in s["layers"].values()),
                                      "bit_exact_logits": all(s["logits"]["bit_exact"] for s in steps),
                                      "last_argmax_agree": last["argmax_agree"]}}), flush=True)
    report = {"transformers_commit": "4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0",
              "transformers_file": hfm.__file__, "modeling_qwen4_exp_sha256": mod_sha,
              "transformers_version": transformers.__version__, "attn_implementation": "eager",
              "model": str(args.model), "worst": worst, "cases": results}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "hf_parity.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({"worst": worst}))
    if worst["min_cosine"] <= 0.99999:
        sys.exit("HF parity FAILED: min cosine %.7f" % worst["min_cosine"])


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path("/home/decapostos/Qwen4-35B-A3B"))
    ap.add_argument("--drafter", type=Path, default=None, help="default: <model>/Dflash2")
    ap.add_argument("--out", type=Path, default=Path("fixtures/qwen4"))
    ap.add_argument("--long-source", type=Path, default=None,
                    help="text for the long / medium chat prompts (default: this script, repeated to >= 9000 tokens)")
    ap.add_argument("--decode-steps", type=int, default=None, help="default 64 (real) / 8 (synthetic)")
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--modes", default="bf16,w4a4")
    ap.add_argument("--only", default="")
    ap.add_argument("--tap-mode", choices=TAP_MODES, default="attn_hc_mix_input")
    ap.add_argument("--tap-layers", default="", help="comma list; default: drafter dflash_config.target_layer_ids")
    ap.add_argument("--hf-parity", action="store_true")
    ap.add_argument("--hf-src", type=Path, default=None)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    ck = Checkpoint(args.model)
    if args.hf_parity:
        hf_parity(args, ck)
        return
    drafter_dir = args.drafter or args.model / "Dflash2"
    dcfg = json.loads((drafter_dir / "config.json").read_text())
    tap_layers = ([int(v) for v in args.tap_layers.split(",")] if args.tap_layers else
                  dcfg["dflash_config"].get("target_layer_ids")
                  or build_target_layer_ids(ck.cfg["num_hidden_layers"], dcfg["num_hidden_layers"]))
    model = Qwen4Oracle(ck, tap_layers=tap_layers)
    drafter = Dflash2Oracle(drafter_dir, model)
    if ck.synthetic:
        tok, prompts = None, build_synth_prompts(ck.cfg["vocab_size"], model.eos)
    else:
        tok, enc = load_encoder(args.model)
        src = (args.long_source or Path(__file__)).read_text()
        prompts = build_chat_prompts(enc, tok, src)
    run_fixtures(args, ck, model, drafter, prompts, tok)


if __name__ == "__main__":
    main()
