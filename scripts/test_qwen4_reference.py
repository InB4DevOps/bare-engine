import copy
import hashlib
import json
from pathlib import Path
import struct
import unittest

from qwen4_reference import REVISION, validate_trace


class TeacherForcedTrace(unittest.TestCase):
    def test_pinned_oracle_covers_prompt_fixtures(self):
        root = Path(__file__).resolve().parents[1] / "crates/bare-model/tests/fixtures/qwen4"
        capture = json.loads((root / "sglang-gb10.json").read_text())
        prompts = json.loads((root / "prompts.json").read_text())
        self.assertEqual(len(prompts), len(capture["cases"]))
        self.assertIsNone(capture["server"]["speculative_algorithm"])
        for prompt, trace in zip(prompts, capture["cases"]):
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
