"""Capture teacher-forced predictions from a non-speculative SGLang server.

Example: python3 scripts/qwen4_reference.py http://localhost:30000 cases.json
The cases file is an array of {input_ids, forced_ids} objects. Stdout is JSON.
Point the reference server at the pinned Hub snapshot (not a renamed copy).
"""
import argparse
import hashlib
import json
import math
import struct
import urllib.request

MODEL = "RadixArk/Qwen4-35B-A3B-NVFP4"
REVISION = "7d83fac3c8f038eebf69d6373e332853fb5001a7"


def validate_trace(trace):
    if trace["revision"] != REVISION:
        raise ValueError("unexpected checkpoint revision")
    length = len(trace["forced_ids"])
    if not trace["input_ids"] or not length or not all(
        len(trace[field]) == length for field in ("greedy_ids", "logprobs")
    ):
        raise ValueError("missing input or teacher-forced position")
    for field in ("input_ids", "forced_ids", "greedy_ids"):
        if not all(type(i) is int and 0 <= i < 248320 for i in trace[field]):
            raise ValueError(f"invalid token in {field}")
    if not all(math.isfinite(p) and p <= 0 for p in trace["logprobs"]):
        raise ValueError("invalid log probability")


def request(url, data=None):
    req = urllib.request.Request(url, data=None if data is None else json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)


def capture(url, prompt, forced, *, record_independent=False):
    def generate(ids, **options):
        return request(url + "/generate", dict(input_ids=ids, sampling_params={
            "temperature": 0, "max_new_tokens": 1}, **options))

    independent = generate(prompt)["output_ids"][0]
    trace = dict(revision=REVISION, input_ids=prompt, forced_ids=forced,
                 greedy_ids=[], logprobs=[], top_logprobs=[])
    prefix = list(prompt)
    for token in forced:
        # A separate prefix at each position avoids mixing prompt-logprob
        # and generation kernels: both measurements use the same last row.
        prediction = generate(prefix, return_logprob=True, top_logprobs_num=3,
                              token_ids_logprob=[token])
        meta = prediction["meta_info"]
        row, = meta["output_token_ids_logprobs"][0]
        if row[1] != token:
            raise ValueError("SGLang returned a different requested token")
        trace["logprobs"].append(row[0])
        trace["greedy_ids"].append(prediction["output_ids"][0])
        trace["top_logprobs"].append([[r[1], r[0]] for r in meta["output_top_logprobs"][0]])
        prefix.append(token)
    validate_trace(trace)
    if record_independent:
        trace["independent_greedy_id"] = independent
    elif independent != trace["greedy_ids"][0]:
        raise ValueError("first forced position disagrees with independent next-token prediction")
    return trace


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("cases", type=argparse.FileType())
    parser.add_argument("--sparse-case", action="store_true",
                         help="also force two positions beyond the 2048-token QSA budget")
    parser.add_argument("--record-independent", action="store_true",
                        help="record the independent prediction even if the scored path disagrees")
    args = parser.parse_args()
    url = args.url.rstrip("/")
    info = request(url + "/server_info")
    path = request(url + "/model_info")["model_path"]
    info["model_path"] = path
    if not (path == MODEL and info.get("revision") == REVISION or
            path.endswith(f"models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/{REVISION}")):
        parser.error("server does not identify the pinned RadixArk snapshot")
    if info.get("speculative_algorithm") not in (None, "NONE"):
        parser.error("disable speculative decoding on the reference server")
    if args.record_independent and not (
        info.get("disable_radix_cache") is True
        or "--disable-radix-cache" in (info.get("launch_command") or "").split()
    ):
        parser.error("--record-independent requires a reference server with --disable-radix-cache")
    fields = ("model_path", "revision", "version", "dtype", "tp_size", "launch_command",
              "mamba_ssm_dtype", "qsa_indexer_dtype", "kv_cache_dtype", "speculative_algorithm")
    cases = json.load(args.cases)
    if args.sparse_case:
        # 513 complete groups plus one tail token. The cycle includes EOS to
        # exercise PLE history resets without ending teacher-forced generation.
        ids = ([760, 6511, 314, 9338, 369, 11751, 13, 248044] * 257)[:2053]
        cases.append({"input_ids": ids, "forced_ids": [11751, 13]})
    traces = []
    for case in cases:
        trace = capture(url, case["input_ids"], case["forced_ids"],
                        record_independent=args.record_independent)
        trace["input_ids_sha256_le_u32"] = hashlib.sha256(
            b"".join(struct.pack("<I", i) for i in trace["input_ids"])).hexdigest()
        traces.append(trace)
    print(json.dumps({"server": {k: info.get(k) for k in fields}, "cases": traces}, indent=2))
