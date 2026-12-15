"""Regression tests for the SoloSpec replay comparison."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from compare_qwen35_agentic import main, rate


class CompareAgentic(unittest.TestCase):
    def compare(self, cases):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as output:
            target, solo = Path(tmp) / "target", Path(tmp) / "solo"
            for path, mode in [(target, "target"), (solo, "solospec")]:
                with path.open("w") as file:
                    for length, case in cases:
                        for run in range(1 if mode == "target" else 4):
                            row = dict(length=length, case=case, mode=mode, hash=case,
                                       ids=[1, 2], stop="length", run=run, warmup=run == 0,
                                       decode_ms=100, trees=int(mode == "solospec"),
                                       accepted=0, hits=0, adapter_calls=int(mode == "solospec"))
                            print(json.dumps(row), file=file)
            main(target, solo, solo)
            return output.getvalue()

    def test_shared_omissions(self):
        coding = [(32768, case) for case in ("new", "edit", "tool", "heldout")]
        controls = [(21, "rust"), (32768, "repeat")]
        for missing in coding + controls:
            with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, "missing"):
                self.compare([key for key in coding + controls if key != missing])
        self.assertIn("32768 pooled", self.compare(coding))
        self.assertIn("32768 repeat", self.compare(controls))

    def test_pooled_rate_excludes_each_first_token(self):
        self.assertEqual(rate([dict(ids=[1] * 11, decode_ms=1000),
                               dict(ids=[1] * 51, decode_ms=3000)]), 15.0)
