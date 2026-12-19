"""Ensure benchmark jobs still invoke the public CLI with the same defaults."""

import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.scheduler import build_command, parse_args
from blockwise.cli import parser, resolve_arguments


class BenchmarkTest(unittest.TestCase):
    def test_jobs(self):
        with patch("sys.argv", ["benchmark.py", "--data", "data", "--out", "runs"]):
            args = parse_args()
        for scene, kind, images in (
            ("flowers", "outdoor", "images_4"),
            ("room", "indoor", "images_2"),
        ):
            for method in args.methods:
                with self.subTest(scene=scene, method=method):
                    cmd = build_command(
                        args, scene, method, args.out / scene / method, 1
                    )
                    self.assertEqual(
                        Path(cmd[2]), Path(__file__).resolve().parents[1] / "run.py"
                    )
                    job = resolve_arguments(parser().parse_args(cmd[3:]))
                    self.assertEqual(
                        (job.method, job.kind, job.images), (method, kind, images)
                    )
                    self.assertEqual(
                        (job.profile, job.cell, job.hold), ("mip360", 0, 8)
                    )
                    if method == "ours":
                        self.assertEqual(job.preset, kind)
