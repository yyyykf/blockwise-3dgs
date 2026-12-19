"""A registered scene and its reproducible train/test split."""

import json
import shutil
import struct
from pathlib import Path
import numpy as np
from blockwise.data.colmap import read_cameras, read_cloud


class Scene:
    def __init__(self, args, *, load_points=True):
        self.root = args.scene.resolve()
        self.images = self.root / args.images
        self.sparse = self.root / "sparse" / "0"
        self.rows = read_cameras(self.sparse)
        self.poses = np.array([r[2] for r in self.rows])
        self.names = [r[0] for r in self.rows]
        for n in self.names:
            if not (self.images / n).is_file():
                raise FileNotFoundError(self.images / n)
        self.test = list(range(0, len(self.names), args.hold)) if args.hold else []
        self.train = sorted(set(range(len(self.names))) - set(self.test))
        if len(self.train) < 2:
            raise ValueError("Too few training views")
        self.out = args.out.resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.points = read_cloud(self.sparse, args.ply) if load_points else None
        self.split = dict(
            train=[self.names[i] for i in self.train],
            test=[self.names[i] for i in self.test],
        )

    def stage(self, folder, ids, pts):
        if not set(ids) <= set(self.train):
            raise ValueError("Test image in training stage")
        sp = folder / "sparse" / "0"
        sp.mkdir(parents=True, exist_ok=True)
        images = folder / "images"
        images.mkdir(exist_ok=True)
        shutil.copyfile(self.sparse / "cameras.bin", sp / "cameras.bin")
        with (sp / "images.bin").open("wb") as f:
            f.write(struct.pack("<Q", len(ids)))
            for i in sorted(ids):
                name, head, _ = self.rows[i]
                flat = f"im{i:08d}" + Path(name).suffix
                dest = images / flat
                src = self.images / name
                if not dest.is_symlink():
                    dest.symlink_to(src)
                if dest.resolve() != src.resolve():
                    raise ValueError("Stale image link")
                f.write(head + flat.encode() + bytes(9))
        with (sp / "points3D.bin").open("wb") as f:
            f.write(struct.pack("<Q", len(pts)))
            pts.tofile(f)
        (folder / "ids.json").write_text(json.dumps(list(map(int, ids))))
