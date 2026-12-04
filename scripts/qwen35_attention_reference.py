"""Generate kbench_qwen35_full_attention's fixture in the task-1 vLLM image.

python3 qwen35_attention_reference.py OUTPUT.bin [--boundary]
Synthetic projections/affines; the two calibration scalars are from layer 3.
"""
import argparse
import math

import torch
from flashinfer import BatchPrefillWithPagedKVCacheWrapper
from flashinfer.decode import xqa_batch_decode_with_kv_cache
from vllm import _custom_ops  # registers the cache writer
from vllm.model_executor.layers.fused_qk_norm_rope import fused_qk_rmsnorm_rope_gate


def main(path, boundary=False):
    rows, nq, nk, dim = 4, 24, 4, 256
    ks, vs = 0.0274658203125, 0.0245361328125
    bf, fp8 = torch.bfloat16, torch.float8_e4m3fn
    rng = torch.Generator().manual_seed(6319 if boundary else 4107)

    def rand(*shape):
        return torch.randn(*shape, generator=rng).to("cuda", bf)

    qg = rand(rows, nq * 2 * dim)
    k, v = rand(rows, nk, dim), rand(rows, nk, dim)
    v[-1] += 5  # A visible future row changes even the sign of many outputs.
    qw, kw = rand(dim) / 2, rand(dim) / 2
    # The long-context fixture compresses two repeated runs. At the dispatch
    # boundary every historical key and value is generated independently.
    prefix_rows = 255 if boundary else 2
    pk, pv = [(rand(prefix_rows, nk, dim).float() * 32).to(fp8) for _ in range(2)]
    theta = 10_000_000.
    freq = 1. / (theta ** (torch.arange(0, 64, 2, device="cuda").float() / 64))
    angle = torch.outer(torch.arange(131072, device="cuda").float(), freq)
    trig = torch.cat((angle.cos(), angle.sin()), -1).to(bf)
    work = torch.empty(128 << 20, dtype=torch.uint8, device="cuda")
    decode_work = torch.zeros_like(work)
    scalars = torch.tensor([ks, vs], device="cuda")
    tensors = [scalars.to(bf), qw, kw, qg, k, v, pk, pv]
    for base in ((255,) if boundary else (0, 3, 63, 131068)):
        pos = torch.arange(base, base + rows, device="cuda")
        q, key, gate = fused_qk_rmsnorm_rope_gate(
            qg, k.flatten(1), qw, kw, trig, pos.expand(3, -1), 1e-6,
            nq, nk, dim, 64, mrope_section=[11, 11, 10], norm_beta=1.)
        q, gate = q.view(rows, nq, dim), gate.view(rows, nq, dim)
        total, page = base + rows, 16
        pages = math.ceil(total / page)
        cache = torch.empty((2, pages, page, nk, dim), device="cuda", dtype=fp8)
        for plane, prefix in zip(cache, (pk, pv)):
            flat = plane.view(-1, nk, dim)
            if boundary:
                flat[:base] = prefix
            else:
                flat[:base // 2] = prefix[0]
                flat[base // 2:base] = prefix[1]
        torch.ops._C_cache_ops.reshape_and_cache_flash(
            key.view_as(k), v, cache[0], cache[1], pos, "fp8", scalars[:1], scalars[1:])
        ck, cv = [plane.view(-1, nk, dim)[base:total] for plane in cache]
        # Independent dense reference in FP64: repeated prefix keys contribute
        # count * exp(score), so two log-count biases replace up to 131068 rows.
        repeats = [1] * base if boundary else [base // 2, base - base // 2]
        counts = torch.tensor(repeats + [1] * rows,
                              dtype=torch.float64, device="cuda")
        keys = torch.cat((pk.double(), ck.double())).repeat_interleave(nq // nk, dim=1)
        vals = torch.cat((pv.double(), cv.double())).repeat_interleave(nq // nk, dim=1)
        scores = torch.einsum("qhd,khd->qhk", q.double(), keys) * (ks / math.sqrt(dim))
        scores += counts.log()
        future = torch.arange(rows + prefix_rows, device="cuda")[None, :] > (
            prefix_rows + torch.arange(rows, device="cuda")[:, None])
        scores.masked_fill_(future[:, None, :], -math.inf)
        ideal = (torch.einsum("qhk,khd->qhd", scores.softmax(-1), vals) * vs).to(bf)
        ideal = ideal * gate.sigmoid()
        # Measure BF16 attention variation before looking at BARE results.
        fi = BatchPrefillWithPagedKVCacheWrapper(work, "NHD")
        ints = lambda a: torch.tensor(a, dtype=torch.int32)
        fi.plan(ints([0, rows]), ints([0, pages]), torch.arange(pages, dtype=torch.int32),
                ints([1 + (total - 1) % page]), nq, nk, dim, page, causal=True,
                sm_scale=dim ** -0.5, q_data_type=bf, kv_data_type=fp8, o_data_type=bf)
        actual = fi.run(q, tuple(cache), k_scale=ks, v_scale=vs) * gate.sigmoid()
        table = torch.arange(pages, device="cuda", dtype=torch.int32).view(1, -1)
        serial = []
        for r in range(rows):
            seq = torch.tensor([base + r + 1], device="cuda", dtype=torch.uint32)
            a = xqa_batch_decode_with_kv_cache(
                q[r:r + 1], tuple(cache), decode_work, table, seq, base + r + 1,
                bmm1_scale=ks / math.sqrt(dim), bmm2_scale=vs, kv_layout="NHD")
            serial.append(a * gate[r:r + 1].sigmoid())
        serial = torch.cat(serial)
        for name, a, b in (("prefill/dense", actual, ideal),
                           ("decode/dense", serial, ideal), ("prefill/decode", actual, serial)):
            err = (a.float() - b.float()).abs()
            print(base, name, err.max().item(), err.mean().item(), flush=True)
        tensors.extend([ck, cv, ideal, actual, serial])
    with open(path, "wb") as file:
        for tensor in tensors:
            file.write(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--boundary", action="store_true", help="vary all 255 committed K/V rows")
    args = parser.parse_args()
    main(args.output, args.boundary)
