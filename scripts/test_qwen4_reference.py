import copy
import hashlib
import json
from pathlib import Path
import struct
import unittest
from unittest.mock import patch

from qwen4_reference import REVISION, capture, validate_trace


class TeacherForcedTrace(unittest.TestCase):
    def test_diagnostic_capture_keeps_disagreeing_reference_paths(self):
        prediction = {"output_ids": [5], "meta_info": {
            "output_token_ids_logprobs": [[[-1.2, 3, None]]],
            "output_top_logprobs": [[[-0.4, 5, None]]],
        }}
        with patch("qwen4_reference.request", side_effect=[{"output_ids": [7]}, prediction]):
            with self.assertRaisesRegex(ValueError, "independent"):
                capture("http://reference", [1], [3])
        with patch("qwen4_reference.request", side_effect=[{"output_ids": [7]}, prediction]):
            trace = capture("http://reference", [1], [3], record_independent=True)
        self.assertEqual(trace["independent_greedy_id"], 7)
        self.assertEqual(trace["greedy_ids"], [5])

    def test_probe_conditions_on_forced_token_after_greedy_divergence(self):
        requests = []
        def oracle(_, data):
            requests.append(list(data["input_ids"]))
            if not data.get("return_logprob"):
                return {"output_ids": [5]}
            target, = data["token_ids_logprob"]
            return {"output_ids": [5], "meta_info": {
                "output_token_ids_logprobs": [[[-1.2, target, None]]],
                "output_top_logprobs": [[[-0.4, 5, None]]],
            }}
        with patch("qwen4_reference.request", side_effect=oracle):
            result = capture("http://reference", [1, 2], [3, 4])
        self.assertEqual(requests, [[1, 2], [1, 2], [1, 2, 3]])
        self.assertEqual(result["logprobs"], [-1.2, -1.2])
        self.assertEqual(result["greedy_ids"], [5, 5])

    def test_pinned_oracle_covers_prompt_fixtures(self):
        root = Path(__file__).resolve().parents[1] / "crates/bare-model/tests/fixtures/qwen4"
        prompts = json.loads((root / "prompts.json").read_text())
        for name in ("sglang-gb10", "sglang-gb10-bf16"):
            capture = json.loads((root / f"{name}.json").read_text())
            expected = list(prompts)
            if name.endswith("bf16"):
                expected.append({"input_ids": ([760, 6511, 314, 9338, 369, 11751, 13, 248044] * 257)[:2053],
                                 "forced_ids": [11751, 13]})
            self.assertEqual(len(expected), len(capture["cases"]))
            self.assertIsNone(capture["server"]["speculative_algorithm"])
            for prompt, trace in zip(expected, capture["cases"]):
                validate_trace(trace)
                self.assertEqual(prompt["input_ids"], trace["input_ids"])
                self.assertEqual(prompt["forced_ids"], trace["forced_ids"])
                data = b"".join(struct.pack("<I", i) for i in trace["input_ids"])
                self.assertEqual(hashlib.sha256(data).hexdigest(), trace["input_ids_sha256_le_u32"])

    def test_rejects_unusable_reference(self):
        trace = dict(revision=REVISION, input_ids=[12, 14], forced_ids=[91, 4],
                     greedy_ids=[91, 31], logprobs=[-0.13, -2.7])
        validate_trace(trace)
        for field, value in [("revision", "main"), ("greedy_ids", [91]),
                             ("logprobs", [-0.13, float("nan")])]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                broken = copy.deepcopy(trace)
                broken[field] = value
                validate_trace(broken)
