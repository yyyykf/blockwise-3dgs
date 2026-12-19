"""Freeze the released stage schedule and check safe configuration overrides."""

import json
from pathlib import Path
import tempfile
import unittest

from blockwise.config import load_settings, save_settings
from blockwise.training.schedule import resolve_schedule


class SettingsTest(unittest.TestCase):
    def test_original_schedule(self):
        cfg = load_settings()
        full = resolve_schedule(cfg, "full", "split", 14)
        self.assertEqual(
            list(full), "fresh native fusion unified refine dense polish".split()
        )
        self.assertEqual([v.passes for v in full.values()], [16, 12, 16, 6, 28, 36, 18])
        self.assertEqual(
            [v.split_after for v in full.values()],
            [[3, 6, 10], [2, 5, 9], [], [], [1, 4, 8], [1, 5, 9], [1, 5]],
        )
        self.assertEqual(
            [v.cap for v in full.values()],
            [2400000, 4000000, 0, 0, 8300000, 11300000, 11300000],
        )
        self.assertEqual(
            [v.resolution_divisor for v in full.values()], [2, 1, 2, 1, 1, 1, 1]
        )
        self.assertEqual(full, resolve_schedule(cfg, "mip360", "split", 240))
        scaled = resolve_schedule(cfg, "mip360", "fixed", 90)
        self.assertEqual(scaled["refine"].passes, 56)
        self.assertEqual(scaled["refine"].split_after, [2, 8, 16])
        self.assertEqual(scaled["polish"].split_after, [])
        self.assertNotIn("polish", resolve_schedule(cfg, "full", "none", 14))
        self.assertEqual(cfg.stages["polish"].split_after, [1, 5])

    def test_overrides_and_resume(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            path = out / "custom.json"
            path.write_text('{"fusion":{"min_views":5}}')
            custom = load_settings(path)
            self.assertEqual(custom.fusion.min_views, 5)
            self.assertEqual(load_settings().fusion.min_views, 4)
            self.assertEqual(custom.stages, load_settings().stages)
            with self.assertRaisesRegex(ValueError, "legacy"):
                save_settings(out, custom, legacy=True)
            save_settings(out, custom)
            save_settings(out, custom, legacy=True)
            with self.assertRaisesRegex(ValueError, "different settings"):
                save_settings(out, load_settings())

    def test_bad_override(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "custom.json"
            for bad in (
                {"fusion": {"missing": 2}},
                {"partition": {"sample_limit": 3.5}},
                {"fusion": {"max_scale": 0}},
                {"training": {"seed": True}},
                {"stages": {"fresh": {"passes": 2}}},
                {"stages": {"dense": {"decay": [1]}}},
            ):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    path.write_text(json.dumps(bad))
                    load_settings(path)
