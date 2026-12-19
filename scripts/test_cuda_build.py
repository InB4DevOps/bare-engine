"""Exercise incremental Cargo/NVCC builds without loading a model or GPU."""
import hashlib
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class CudaBuild(unittest.TestCase):
    def test_embedded_kernel_follows_headers_and_flags(self):
        crate = Path(__file__).resolve().parents[1] / "crates/bare-cuda"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copy(crate / "build.rs", root)
            (root / "Cargo.toml").write_text(
                '[package]\nname = "cuda-probe"\nversion = "0.0.0"\nedition = "2021"\n'
            )
            (root / "src").mkdir()
            (root / "src/main.rs").write_text(
                'fn main() { std::fs::write("linked.bin", include_bytes!(concat!('
                'env!("OUT_DIR"), "/smoke.cubin"))).unwrap(); }\n'
            )
            kernels = root / "kernels"
            kernels.mkdir()
            for path in (crate / "kernels").glob("*.cu*"):
                (kernels / path.name).touch()
            (kernels / "smoke.cu").write_text(
                '#include "nested.cuh"\n'
                '#ifndef PROBE\n#define PROBE 0\n#endif\n'
                'extern "C" __global__ void probe(int *p) { *p = VALUE + OFFSET + PROBE; }\n'
            )
            nested = kernels / "nested.cuh"
            nested.write_text('#include "../outer.cuh"\n#define OFFSET 1\n')
            outer = root / "outer.cuh"
            outer.write_text("#define VALUE 1\n")
            env = dict(os.environ, CARGO_TARGET_DIR=str(root / "target"))
            for key in ("NVCC_CCBIN", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"):
                env.pop(key, None)

            def build():
                subprocess.run(["cargo", "run", "--offline"], cwd=root, env=env, check=True)
                return hashlib.sha256((root / "linked.bin").read_bytes()).digest()

            original = build()
            nested.write_text('#include "../outer.cuh"\n#define OFFSET 2\n')
            local = build()
            self.assertNotEqual(original, local, "local header change was ignored")
            outer.write_text("#define VALUE 2\n")
            external = build()
            self.assertNotEqual(local, external, "transitive header change was ignored")
            env["NVCC_APPEND_FLAGS"] = "-DPROBE=1"
            flagged = build()
            self.assertNotEqual(external, flagged, "NVCC flag change was ignored")

            # Keep each flag string constant while changing the file it names.
            with self.subTest(input="options file"):
                options = root / "probe.opts"
                env["NVCC_APPEND_FLAGS"] = f"--options-file={options}"
                options.write_text("-DPROBE=0\n")
                self.assertEqual(build(), external)
                options.write_text("-DPROBE=1\n")
                self.assertEqual(build(), flagged, "NVCC options file edit was ignored")

            with self.subTest(input="host compiler"):
                env.pop("NVCC_APPEND_FLAGS")
                host = root / "gcc"
                env["NVCC_PREPEND_FLAGS"] = f"-ccbin {host}"
                for value, expected in enumerate([external, flagged]):
                    host.write_text(f'#!/bin/sh\nexec "{shutil.which("gcc")}" -DPROBE={value} "$@"\n')
                    host.chmod(0o755)
                    self.assertEqual(build(), expected, "NVCC host compiler edit was ignored")


if __name__ == "__main__":
    unittest.main()
