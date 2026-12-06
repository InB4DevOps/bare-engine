"""Reproduce the saved-trace DFlash2 proposal oracle on CPU (Python + NumPy).

BARE_QWEN4_DIR, BARE_QWEN4_DRAFT, BARE_QWEN4_TRACE point to the target, draft,
and BARE's 46-token math-prompt trace. No GPU, framework inference, or outputs
on disk. Uses FP32 linear accumulation with explicit BF16 activation rounding.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np


class Archive:
    def __init__(self, path):
        self.path = path
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            self.header = json.loads(f.read(length))
            self.offset = 8 + length

    def tensor(self, key):
        meta = self.header[key]
        assert meta["dtype"] == "BF16"
        return np.memmap(
            self.path, dtype="<u2", mode="r",
            offset=self.offset + meta["data_offsets"][0], shape=tuple(meta["shape"]),
        )


def decode(bits):
    return (bits.astype("uint32") << 16).view("float32")


def bf16(x):
    u = np.asarray(x, dtype="float32").view("uint32")
    return ((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000).view("float32")


def rotary(x, positions):
    angle = positions.astype("float32")[:, None, None] * np.power(
        np.float32(1e7), -np.arange(64, dtype="float32") / 64
    )
    a, b = np.split(x, 2, axis=-1)
    cos, sin = np.cos(angle), np.sin(angle)
    return bf16(np.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1))


def convolve(x, base, dynamic, side):
    coeff = base[side] + np.repeat(dynamic[:, side], 16, axis=-1)
    out = coeff[:, 0] * x
    out[1:] += coeff[1:, 1] * x[:-1]
    return bf16(out)


def propose(taps, draft, embedding, head, anchor):
    def weight(name):
        return decode(draft.tensor(name))

    def linear(x, name):
        return bf16(x @ weight(name + ".weight").T)

    def norm(x, name):
        return bf16(x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * weight(name + ".weight"))

    def prepare(x, name):
        base = weight(name + ".base_kernel")
        dynamic = linear(x, name + ".kernel_projection").reshape(8, 2, 2, 128)
        return convolve(x, base, dynamic, 0), base, dynamic

    context = norm(linear(taps, "fc"), "hidden_norm")
    x = decode(embedding[[anchor] + [248077] * 7])
    query_positions = len(context) + np.arange(8)
    key_positions = np.arange(len(context) + 8)
    allowed = (key_positions[None, :] <= query_positions[:, None]) & (
        key_positions[None, :] > query_positions[:, None] - 2048
    )
    for i in range(5):
        layer = f"layers.{i}."
        att = layer + "self_attn."
        z, base, dynamic = prepare(norm(x, layer + "input_layernorm"), layer + "attention_conv")
        q = rotary(norm(linear(z, att + "q_proj").reshape(8, 16, 128), att + "q_norm"), query_positions)
        all_rows = np.concatenate([context, z])
        k = rotary(norm(linear(all_rows, att + "k_proj").reshape(-1, 2, 128), att + "k_norm"), key_positions)
        v = linear(all_rows, att + "v_proj").reshape(-1, 2, 128)
        scores = np.einsum("qhd,khd->qhk", q, np.repeat(k, 8, axis=1)) / np.float32(np.sqrt(128))
        scores = np.where(allowed[:, None, :], scores, -np.inf)
        probs = np.exp(scores - scores.max(-1, keepdims=True))
        probs /= probs.sum(-1, keepdims=True)
        out = bf16(np.einsum("qhk,khd->qhd", probs, np.repeat(v, 8, axis=1)).reshape(8, 2048))
        x = bf16(x + convolve(linear(out, att + "o_proj"), base, dynamic, 1))

        z, base, dynamic = prepare(norm(x, layer + "post_attention_layernorm"), layer + "mlp_conv")
        gate = linear(z, layer + "mlp.gate_proj")
        act = bf16((gate / (1 + np.exp(-gate))) * linear(z, layer + "mlp.up_proj"))
        x = bf16(x + convolve(linear(act, layer + "mlp.down_proj"), base, dynamic, 1))

    z = norm(x[1:], "norm")
    h = linear(z, "candidate_selector.hidden_projection")
    logits = np.concatenate([z @ decode(head[i:i + 4096]).T for i in range(0, len(head), 4096)], axis=1)
    candidates = np.argsort(-logits, axis=1, kind="stable")[:, :16]
    pred = draft.tensor("candidate_selector.predecessor_codebook")
    succ = draft.tensor("candidate_selector.successor_codebook")
    ids = []
    prev = anchor
    for i, c in enumerate(candidates):
        scores = logits[i, c] + decode(succ[c]) @ (decode(pred[prev]) * h[i])
        prev = int(c[np.lexsort((c, -scores))[0]])
        ids.append(prev)
    return ids


if __name__ == "__main__":
    trace = Path(os.environ["BARE_QWEN4_TRACE"])
    target = Path(os.environ["BARE_QWEN4_DIR"])
    draft = Archive(Path(os.environ["BARE_QWEN4_DRAFT"]) / "model.safetensors")
    taps = np.concatenate([
        np.fromfile(trace / f"{i}.mixed", "<f4").reshape(-1, 2048) for i in [20, 24, 28, 32, 36]
    ], axis=1)
    assert taps.shape == (46, 10240) and np.array_equal(bf16(taps), taps)
    packed = (taps.view("uint32") >> 16).astype("<u2")
    assert hashlib.sha256(packed.tobytes()).hexdigest() == "2c5fa00a53f1c9b712239f38d232252a583539e35e47f094b3f8961a25ed28f5"
    index = json.loads((target / "model.safetensors.index.json").read_bytes())["weight_map"]

    def target_tensor(name):
        return Archive(target / index[name]).tensor(name)

    embedding = target_tensor("model.language_model.embed_tokens.weight")
    head = target_tensor("lm_head.weight")
    for n, anchor, expected in [
        (46, 760, [1156, 6348, 264, 220, 17, 478, 220]),
        (46, 19, [248046, 198, 234, 232, 248046, 198, 17]),
        (33, 760, [1156, 682, 1066, 328, 9008, 234, 232]),
    ]:
        ids = propose(taps[:n], draft, embedding, head, anchor)
        print(f"context {n}, anchor {anchor}:", ids)
        assert ids == expected
