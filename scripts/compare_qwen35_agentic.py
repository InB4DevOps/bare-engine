#!/usr/bin/env python3
"""Check greedy parity, then compare paired qwen35_agentic JSONL runs."""
import json
import math
import sys
from collections import defaultdict
from statistics import median

CONTROLS = {(21, "rust"), (32768, "repeat")}
CODING_CASES = {"new", "edit", "tool", "heldout"}


def read(path, mode):
    results = defaultdict(dict)
    with open(path, encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            key = row["length"], row["case"]
            run = row["run"]
            if row["mode"] != mode or not row["ids"]:
                raise ValueError(f"{path}: invalid {mode} result {key}")
            if mode == "target" and row["trees"]:
                raise ValueError(f"{path}: target used speculative decoding {key}")
            if row["warmup"] != (run == 0) or run < 0:
                raise ValueError(f"{path}: invalid run {key} {run}")
            if run in results[key]:
                raise ValueError(f"{path}: duplicate {key} run {run}")
            if not (math.isfinite(row["decode_ms"]) and row["decode_ms"] > 0):
                raise ValueError(f"{path}: invalid time {key} run {run}")
            results[key][run] = row
    return results


def rate(rows):
    return 1000 * sum(len(r["ids"]) - 1 for r in rows) / sum(r["decode_ms"] for r in rows)


def describe(values):
    return f"{median(values):.2f} [{min(values):.2f}, {max(values):.2f}]"


def counters(rows):
    trees = sum(r["trees"] for r in rows)
    acceptance = sum(r["accepted"] for r in rows) / trees if trees else 0
    return f"{acceptance:.2f}/{sum(r['hits'] for r in rows)}/{sum(r['adapter_calls'] for r in rows)}"


def main(target_path, base_path, trial_path):
    target = read(target_path, "target")
    builds = [read(path, "solospec") for path in (base_path, trial_path)]
    # All three files can be truncated at the same turn. Check the workload
    # itself, keeping the 32K repeat separate from the 32K coding turns.
    lengths = {length for length, case in target if case in CODING_CASES}
    workload = {(length, case) for length in lengths for case in CODING_CASES}
    if target.keys() & CONTROLS:
        workload.update(CONTROLS)
    if not workload or any(build.keys() != workload for build in [target, *builds]):
        raise ValueError("missing or extra prompt cases")
    groups = defaultdict(list)
    for key in sorted(target):
        ref = next(iter(target[key].values()))
        for build in [target, *builds]:
            for run, row in build[key].items():
                for field in ("hash", "ids", "stop"):
                    if row[field] != ref[field]:
                        raise ValueError(f"{key} run {run}: {field} mismatch")
        groups[key if key in CONTROLS else (key[0], "pooled")].append(key)

    print("tokens/s: base -> trial; paired delta; accepted/tree, total hits and adapter calls")
    for group, keys in groups.items():
        runs = sorted(builds[0][keys[0]].keys() - {0})
        expected = {0, *runs}
        if len(runs) < 3 or any(build[key].keys() != expected for key in keys for build in builds):
            raise ValueError(f"{group}: need a warmup and at least three matched measured runs")
        for label, subset in [(k, [k]) for k in keys] + ([(group, keys)] if len(keys) > 1 else []):
            rates, counts = [], []
            for build in builds:
                rows = [[build[k][r] for k in subset] for r in runs]
                rates.append([rate(pair) for pair in rows])
                counts.append(counters([row for pair in rows for row in pair]))
            delta = [100 * (b / a - 1) if a else 0 for a, b in zip(*rates)]
            stop = next(iter(target[label].values()))["stop"] if label in target else ""
            print(*label, stop, describe(rates[0]), "->", describe(rates[1]),
                  describe(delta) + "%", *counts)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(f"usage: {sys.argv[0]} TARGET.jsonl BASE.jsonl TRIAL.jsonl")
    try:
        main(*sys.argv[1:])
    except (ValueError, KeyError) as error:
        sys.exit(str(error))
