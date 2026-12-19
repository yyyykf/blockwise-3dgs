"""CPU-only regression tests with a generated COLMAP model."""

import json
import struct
from unittest.mock import patch
import run
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from plyfile import PlyData, PlyElement
from blockwise.data.scene import Scene
from blockwise.data.colmap import read_cameras, read_cloud
from blockwise.config import load_settings

from blockwise.data.saved_run import reopen_run
from blockwise.partitioning.assignment import plan
from blockwise.fusion.core import extract_core_gaussians


DEFAULT = load_settings()


class PipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        sparse = root / "sparse" / "0"
        sparse.mkdir(parents=True)
        (root / "images").mkdir()
        (sparse / "cameras.bin").write_bytes(
            struct.pack("<QiiQQddd", 1, 1, 0, 32, 24, 20, 16, 12)
        )
        with (sparse / "images.bin").open("wb") as f:
            f.write(struct.pack("<Q", 16))
            for i in reversed(range(16)):
                name = f"{i:02d}.png"
                (root / "images" / name).touch()
                f.write(
                    struct.pack("<i7di", i + 1, 1, 0, 0, 0, -0.3 - i * 0.01, -0.2, 0, 1)
                )
                f.write(name.encode() + bytes(1) + struct.pack("<Qddq", 1, 1.0, 2.0, 1))
        with (sparse / "points3D.bin").open("wb") as f:
            f.write(struct.pack("<Q", 10))
            for i in range(10):
                f.write(
                    struct.pack(
                        "<Q3d3BdQii",
                        i + 1,
                        0.1 + i * 0.1,
                        0.1,
                        2.0,
                        128,
                        128,
                        128,
                        0.0,
                        1,
                        1,
                        0,
                    )
                )
        self.args = SimpleNamespace(
            scene=root,
            images="images",
            out=root / "out",
            hold=8,
            ply=None,
            cell=4,
            budget=5,
        )
        self.s = Scene(self.args)

    def test_legacy_resume(self):
        out = self.s.out
        config = out / "run.json"
        args = ["run.py", "--scene", str(self.s.root), "--out", str(out), "--plan-only"]
        with patch("sys.argv", args):
            run.main()
        saved = json.loads(config.read_text())
        self.assertEqual(saved["preset"], "outdoor")
        saved["preset"] = "s"
        saved.pop("mini_config")
        config.write_text(json.dumps(saved))
        with patch("sys.argv", args + ["--preset", "outdoor"]):
            run.main()
        self.assertEqual(json.loads(config.read_text())["preset"], "outdoor")
        with patch("sys.argv", args + ["--cell", "3"]):
            with self.assertRaisesRegex(ValueError, "different run"):
                run.main()

    def test_reopen_model_checks_names_without_initial_cloud(self):
        s = self.s
        args = SimpleNamespace(scene=None, run=s.out)
        (s.sparse / "points3D.bin").unlink()
        spec = dict(scene=str(s.root), images="images", hold=8, split=s.split)
        path = s.out / "run.json"
        for method, model in (
            ("ours", "final.ply"),
            ("mini", "model/point_cloud/iteration_18000/point_cloud.ply"),
            ("gs", "model/point_cloud/iteration_30000/point_cloud.ply"),
        ):
            path.write_text(json.dumps(dict(spec, method=method)))
            (s.out / model).parent.mkdir(parents=True, exist_ok=True)
            (s.out / model).touch()
            scene, checkpoint, _ = reopen_run(args)
            self.assertEqual(scene.split, s.split)
            self.assertIsNone(scene.points)
            self.assertEqual(checkpoint, s.out / model)
        spec["split"]["test"].reverse()
        path.write_text(json.dumps(dict(spec, method="ours")))
        with self.assertRaisesRegex(ValueError, "saved split"):
            reopen_run(args)

    def test_split_and_stage(self):
        s = self.s
        self.assertEqual(s.split["test"], ["00.png", "08.png"])
        stage = s.out / "source"
        with self.assertRaises(ValueError):
            s.stage(stage, s.test, s.points)
        s.stage(stage, s.train, s.points)
        sp = stage / "sparse" / "0"
        self.assertEqual(len(read_cameras(sp)), 14)
        np.testing.assert_array_equal(read_cloud(sp), s.points)
        self.assertTrue((s.points["tracks"] == 0).all())

    def test_capacity(self):
        s = self.s
        blocks = plan(s, self.args, DEFAULT.partition)["blocks"]
        self.assertEqual(len(blocks), 3)
        self.assertEqual(sorted(i for b in blocks for i in b["primary"]), s.train)
        for b in blocks:
            self.assertLessEqual(len(b["train"]), 5)
            self.assertTrue(set(b["primary"]) <= set(b["train"]) <= set(s.train))
        self.args.cell = 0
        layout = plan(s, self.args, DEFAULT.partition)
        s.poses[s.test] = 1e5
        self.assertEqual(plan(s, self.args, DEFAULT.partition), layout)

    def test_detail(self):
        s = self.s
        arr = np.zeros(
            5,
            dtype=[(k, "f4") for k in "x y z opacity scale_0 scale_1 scale_2".split()],
        )
        arr["x"] = [0.1, 0.1, 0.2, 3.0, -0.01]
        arr["y"] = 0.1
        arr["z"] = 2
        arr["opacity"] = [0.5, 1, 1, 1, 1]
        for i in range(3):
            arr[f"scale_{i}"] = -5
        arr["scale_0"][2] = 0
        path = s.out / "model.ply"
        PlyData([PlyElement.describe(arr, "vertex")]).write(str(path))
        extract_core_gaussians(
            s,
            dict(cell=4, axes=[0, 1], blocks=[dict(low=[0, 0], tag="test")]),
            [path],
            DEFAULT.fusion,
        )
        out = PlyData.read(str(s.out / "detail.ply"))["vertex"].data
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(float(out["opacity"][0]), -2.2, places=5)


if __name__ == "__main__":
    unittest.main()
