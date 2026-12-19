"""Exercise the release defaults, baseline isolation and public data converter."""

import unittest
from pathlib import Path
from types import SimpleNamespace
import tempfile
import struct
import numpy as np
from PIL import Image
from blockwise.data.colmap import read_cameras, read_cloud
from blockwise.config import load_settings
from run import parser
from blockwise.presets import options
from blockwise.partitioning.assignment import build_spatial_partitions
from prepare_scene import prepare


class ReleaseTest(unittest.TestCase):
    def config(self, *flags, kind="outdoor"):
        args = parser().parse_args(["--scene", "scene", "--out", "out", *flags])
        return options(args, kind)

    def test_defaults(self):
        s = self.config()
        self.assertEqual(
            s,
            dict(
                preset="outdoor",
                feedback=2,
                camera_guard=True,
                polish="split",
                band3=0.75,
                preserve_mean=True,
                indoor_shell=False,
            ),
        )
        self.assertEqual(self.config("--preset", "outdoor"), s)
        self.assertEqual(self.config("--preset", "s"), s)
        q = self.config(kind="indoor")
        self.assertTrue(q["indoor_shell"] and q["camera_guard"])
        self.assertEqual(q["preset"], "indoor")
        for name in ("q", "indoor"):
            self.assertEqual(self.config("--preset", name, kind="indoor"), q)
        self.assertEqual(q["polish"], "none")
        self.assertEqual(self.config("--feedback", "1")["preset"], "custom")
        with self.assertRaises(ValueError):
            self.config("--preset", "s", "--feedback", "0")
        with self.assertRaises(ValueError):
            self.config("--preset", "q")

    def test_fixed_axes_equivalent_to_permuted_scene(self):
        rng = np.random.default_rng(43)
        p = np.zeros((110, 18))
        p[:, :6] = [1024, 690, 500, 500, 512, 345]
        p[:, 6:15] = np.eye(3).reshape(-1)
        p[:, 15:] = rng.uniform(-3, 3, (110, 3))
        xyz = rng.uniform(-3, 3, (900, 3))
        s = SimpleNamespace(poses=p, train=list(range(110)), points={"xyz": xyz})
        args = SimpleNamespace(cell=1.5, budget=35, axes="xz")
        result = build_spatial_partitions(s, args, load_settings().partition)
        perm = [0, 2, 1]
        p[:, 6:15] = p[:, 6:15].reshape(-1, 3, 3)[:, :, perm].reshape(-1, 9)
        s.points["xyz"] = xyz[:, perm]
        args.axes = "xy"
        self.assertEqual(result["axes"], [0, 2])
        self.assertEqual(
            result["blocks"],
            build_spatial_partitions(s, args, load_settings().partition)["blocks"],
        )

    def test_prepare(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "cameras.bin").write_bytes(
                struct.pack("<QiiQQdddd", 1, 3, 1, 35, 26, 21.0, 22.0, 17.5, 13.0)
            )
            (d / "images.bin").write_bytes(
                struct.pack("<Qi7di", 1, 5, 1, 0, 0, 0, 0, 0, 0, 3)
                + b"nested/img.jpg"
                + bytes(9)
            )
            (d / "points3D.bin").write_bytes(
                struct.pack("<Q", 4)
                + b"".join(
                    struct.pack("<Q3d3BdQii", i + 1, i, 1, 2, 20, 30, 40, 0, 1, 5, 0)
                    for i in range(4)
                )
            )
            (d / "nested").mkdir()
            Image.new("RGB", (35, 26)).save(d / "nested/img.jpg")
            out = d / "prepared"
            prepare(d, d, out, 4, 1)
            name, _, p = read_cameras(out / "sparse/0")[0]
            self.assertEqual(name, "nested/img.png")
            with Image.open(out / "images" / name) as im:
                self.assertEqual(im.size, (9, 6))
            np.testing.assert_allclose(
                p[:6], [9, 6, 21 * 9 / 35, 22 * 6 / 26, 4.5, 3.0]
            )
            np.testing.assert_array_equal(read_cloud(out / "sparse/0"), read_cloud(d))
            with self.assertRaises(FileExistsError):
                prepare(d, d, out, 4, 1)
