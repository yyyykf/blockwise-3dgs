"""Ensure native packages and training sources live inside the release."""

import os
from pathlib import Path
import unittest
from unittest.mock import patch

from blockwise import runtime


class StandaloneTest(unittest.TestCase):
    def test_bundled_sources(self):
        for folder, train in [
            (runtime.MINI, "msv2/train.py"),
            (runtime.GS, "train.py"),
        ]:
            self.assertTrue((folder / train).is_file())
            self.assertTrue((folder / "LICENSE.md").is_file())
        for name in runtime.libraries().keys() | runtime.libraries(gs=True).keys():
            self.assertTrue((runtime.EXTENSIONS / name / "setup.py").is_file())
        self.assertTrue((runtime.ROOT / "third_party/glm/glm/glm.hpp").is_file())

    def test_isolated_backends(self):
        with (
            patch.dict(os.environ, {"PYTHONPATH": "/ignored"}),
            patch.object(runtime, "check_build"),
        ):
            for gs in [False, True]:
                paths = [
                    Path(s)
                    for s in runtime.training_env(gs)["PYTHONPATH"].split(os.pathsep)
                ]
                self.assertTrue(all(p.is_relative_to(runtime.ROOT) for p in paths))
                self.assertIn(runtime.GS if gs else runtime.MINI, paths)
                self.assertNotIn(runtime.MINI if gs else runtime.GS, paths)
                self.assertEqual(
                    len(
                        [
                            p
                            for p in paths
                            if (p / "diff_gaussian_rasterization").exists()
                        ]
                    ),
                    1,
                )

    def test_missing_build_is_actionable(self):
        with patch.object(runtime, "EXTENSION_SUFFIXES", []):
            with self.assertRaisesRegex(RuntimeError, "scripts/build.sh"):
                runtime.check_build()
