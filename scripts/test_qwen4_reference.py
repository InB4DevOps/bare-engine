import copy
import unittest

from qwen4_reference import REVISION, validate_trace


class TeacherForcedTrace(unittest.TestCase):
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
