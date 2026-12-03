#!/usr/bin/env python3
"""Compare sampled JSON array decode at two output lengths on the same input."""

import argparse
import json
import re
import statistics
import sys

from bench_compare import run_chat_stream
from bench_stream_ab import serve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("model")
    parser.add_argument("--drafter", default="dflash2")
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--tokens", type=int, choices=[384, 1024], default=1024)
    parser.add_argument("--min-gain", type=float, default=3.0,
                        help="minimum median paired throughput gain in percent (default: 3)")
    args = parser.parse_args()
    if args.pairs < 2:
        parser.error("at least two pairs are required")

    data = [100 + (i * 73 + i * i * 7) % 900 for i in range(512)]
    prompt = ("Transcribe every sensor reading below in order into a single JSON object "
              "with the key \"readings\" and an array of integers. Do not shorten the series "
              "or add an explanation.\n\n" + ", ".join(map(str, data)))
    schema = {"type": "object", "required": ["readings"], "additionalProperties": False,
              "properties": {"readings": {"type": "array", "items": {"type": "integer",
                                                                     "minimum": 100, "maximum": 999}}}}
    messages = [{"role": "user", "content": prompt}]
    response_format = {"type": "json_schema", "json_schema": {"name": "readings", "strict": True,
                                                               "schema": schema}}
    options = dict(require_full_length=True, response_format=response_format)
    reference = None
    deltas = []
    for pair in range(args.pairs):
        rates = {}
        arms = [("A", args.baseline), ("B", args.candidate)]
        for arm, binary in (arms if pair % 2 == 0 else reversed(arms)):
            with serve(binary, args) as url:
                run_chat_stream(url, "bare", None, messages, 16, 0.7, **options)
                row = run_chat_stream(url, "bare", None, messages, args.tokens, 0.7, **options)
            content = row.pop("content")
            row.pop("reasoning")
            prefix = re.match(r'\s*\{\s*"readings"\s*:\s*\[\s*((?:[1-9]\d\d\s*,\s*)+)', content)
            if not prefix or prefix[1].count(",") < args.tokens // 8:
                raise ValueError(f"{arm} did not stream the expected integer array")
            if reference is None:
                reference = row["sha256"]
            if row["sha256"] != reference:
                raise ValueError(f"{arm} output differs")
            print(json.dumps(dict(pair=pair + 1, arm=arm, completed_items=prefix[1].count(","), **row)),
                  flush=True)
            rates[arm] = row["tok_s"]
        deltas.append(100 * (rates["B"] / rates["A"] - 1))
    gain = statistics.median(deltas)
    print(f"Median paired throughput change: {gain:+.2f}% "
          f"(range {min(deltas):+.2f}% to {max(deltas):+.2f}%)", file=sys.stderr)
    return 0 if gain >= args.min_gain else 1


if __name__ == "__main__":
    sys.exit(main())
