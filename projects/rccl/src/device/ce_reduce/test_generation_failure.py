#!/usr/bin/env python3
"""Regression tests for generate.py's handling of a missing template.

generate.py must not destroy a usable output directory when it cannot read
ce_reduce_impl.h.in or ce_reduce_launcher.cpp.in: a failed regeneration should
exit with an error and leave the previous generated sources in place, while a
normal run must still replace stale output. These tests run a private copy of
the generator and its templates (generate.py resolves the templates relative
to its own location) so a template can be removed without touching the source
tree.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = ("generate.py", "ce_reduce_impl.h.in", "ce_reduce_launcher.cpp.in")

TAGS = ("f32", "f64", "f16", "bf16", "i32", "u32", "i64", "u64", "i8", "u8")
REDNAMES = ("Sum", "Prod", "Min", "Max")
EXPECTED_OUTPUT = {"ce_reduce_impl.h"} | {
    "ce_reduce_%s_%s.cpp" % (tag, redname) for tag in TAGS for redname in REDNAMES
}


def _run(script_dir: str, out_dir: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, os.path.join(script_dir, "generate.py"), out_dir],
        capture_output=True,
        text=True,
    )


def _snapshot(out_dir: str) -> dict[str, str]:
    contents = {}
    for name in os.listdir(out_dir):
        with open(os.path.join(out_dir, name)) as f:
            contents[name] = f.read()
    return contents


class GenerationFailureTest(unittest.TestCase):
    _root: str
    script_dir: str
    out_dir: str

    def setUp(self) -> None:
        for name in SOURCES:
            self.assertTrue(os.path.exists(os.path.join(HERE, name)), "%s not found next to test" % name)
        self._root = tempfile.mkdtemp(prefix="rccl_ce_reduce_failure_")
        self.script_dir = os.path.join(self._root, "generator")
        self.out_dir = os.path.join(self._root, "out")
        os.makedirs(self.script_dir)
        for name in SOURCES:
            shutil.copy(os.path.join(HERE, name), self.script_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self._root, ignore_errors=True)

    def test_missing_launcher_preserves_output(self) -> None:
        first = _run(self.script_dir, self.out_dir)
        self.assertEqual(first.returncode, 0, first.stderr)
        before = _snapshot(self.out_dir)
        self.assertEqual(set(before), EXPECTED_OUTPUT)

        os.remove(os.path.join(self.script_dir, "ce_reduce_launcher.cpp.in"))
        second = _run(self.script_dir, self.out_dir)

        self.assertNotEqual(second.returncode, 0, "generator succeeded without its launcher template")
        self.assertTrue(os.path.isdir(self.out_dir), "failed run removed the output directory")
        # Compare names first so a wiped directory reports as a short set diff.
        self.assertEqual(set(os.listdir(self.out_dir)), set(before))
        self.assertEqual(_snapshot(self.out_dir), before)

    def test_normal_run_replaces_stale_output(self) -> None:
        os.makedirs(os.path.join(self.out_dir, "stale_subdir"))
        with open(os.path.join(self.out_dir, "stale.cpp"), "w") as f:
            f.write("stale")
        with open(os.path.join(self.out_dir, "ce_reduce_f32_Sum.cpp"), "w") as f:
            f.write("stale")

        result = _run(self.script_dir, self.out_dir)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(os.listdir(self.out_dir)), EXPECTED_OUTPUT)
        after = _snapshot(self.out_dir)
        self.assertIn("ncclCeLocalReduceKernelVec", after["ce_reduce_impl.h"])
        self.assertIn("ncclCeLocalReduceLaunch_f32_Sum(", after["ce_reduce_f32_Sum.cpp"])


if __name__ == "__main__":
    unittest.main()
