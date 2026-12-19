"""COLMAP readers and training-only staging. No changes to the input scene."""

import struct
from pathlib import Path
import numpy as np
from plyfile import PlyData

POINT = np.dtype(
    [
        ("id", "<u8"),
        ("xyz", "<f8", 3),
        ("rgb", "u1", 3),
        ("error", "<f8"),
        ("tracks", "<u8"),
    ]
)


def unpack(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))


def read_cameras(sparse):
    intr = {}
    with (sparse / "cameras.bin").open("rb") as f:
        for _ in range(unpack(f, "Q")[0]):
            k, kind, w, h = unpack(f, "iiQQ")
            if kind not in (0, 1):
                raise ValueError("Undistort images to SIMPLE_PINHOLE or PINHOLE first")
            v = unpack(f, "dddd" if kind else "ddd")
            intr[k] = [w, h, *(v if kind else (v[0], *v))]
    rows = []
    with (sparse / "images.bin").open("rb") as f:
        for _ in range(unpack(f, "Q")[0]):
            head = f.read(64)
            _, a, b, c, d, x, y, z, k = struct.unpack("<i7di", head)
            name = bytearray()
            while (ch := f.read(1)) != b"\0":
                if not ch:
                    raise EOFError
                name += ch
            f.seek(24 * unpack(f, "Q")[0], 1)
            R = [
                1 - 2 * (c * c + d * d),
                2 * (b * c - a * d),
                2 * (b * d + a * c),
                2 * (b * c + a * d),
                1 - 2 * (b * b + d * d),
                2 * (c * d - a * b),
                2 * (b * d - a * c),
                2 * (c * d + a * b),
                1 - 2 * (b * b + c * c),
            ]
            path = Path(name.decode())
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe image path")
            rows.append((path.as_posix(), head, [*intr[k], *R, x, y, z]))
    rows.sort()
    if not rows or len(set(r[0] for r in rows)) != len(rows):
        raise ValueError("Empty or duplicate image list")
    return rows


def read_cloud(sparse, ply=None):
    if ply or not (sparse / "points3D.bin").exists():
        data = PlyData.read(str(ply or sparse / "points3D.ply"))["vertex"]
        pts = np.zeros(len(data), dtype=POINT)
        pts["xyz"] = np.stack([data[k] for k in "xyz"], 1)
        pts["rgb"] = np.stack([data[k] for k in ["red", "green", "blue"]], 1)
    else:
        with (sparse / "points3D.bin").open("rb") as f:
            pts = np.empty(unpack(f, "Q")[0], dtype=POINT)
            for i in range(len(pts)):
                h = f.read(51)
                pts[i] = np.frombuffer(h, dtype=POINT, count=1)[0]
                f.seek(8 * int(pts["tracks"][i]), 1)
    if len(pts) < 4 or not np.isfinite(pts["xyz"]).all():
        raise ValueError("Invalid initialization cloud")
    pts["id"] = np.arange(1, len(pts) + 1)
    pts["tracks"] = 0
    return pts
