"""CPU regression for packed prefill/decode row selection in the vLLM oracle."""
import unittest

import torch

from qwen35_reference import sampled_residual


class CaptureRows(unittest.TestCase):
    def test_logits_lane_and_residual_lane_match(self):
        # Distinct lanes deliberately break the equal-prompt coincidence.
        branch = torch.tensor([[10], [11], [12], [20], [21]])
        residual = torch.tensor([[1], [2], [3], [4], [5]])
        for starts, expected in [([0, 3, 5], 15), ([0, 1, 2], 11)]:
            row = sampled_residual(branch, residual, starts, lane=0)
            self.assertEqual(row.item(), expected)
