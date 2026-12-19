"""Build one scene from independent blocks and a global reconstruction."""

import json
import numpy as np
from plyfile import PlyData, PlyElement
from blockwise.geometry.partition import plan, region


def voxel(xyz, size, shift=0.0):
    rows = np.ascontiguousarray(np.floor(xyz / size + shift), dtype=np.int64)
    return rows.view("V24").ravel()


def detail(s, layout, paths, filename="detail.ply"):
    unit = layout["cell"] / 4
    support = [np.unique(voxel(s.points["xyz"], 0.16 * unit, d)) for d in (0, 0.5)]
    chunks = []
    for block, path in zip(layout["blocks"], paths):
        data = PlyData.read(str(path))["vertex"].data
        xyz = np.column_stack([data[k] for k in "xyz"])
        valid = region(xyz, layout, block) & (data["opacity"] > -1.7)
        for j in range(3):
            valid &= data[f"scale_{j}"] < np.log(0.07 * unit)
        ix = np.flatnonzero(valid)
        near = np.zeros(len(ix), bool)
        for d, ref in zip((0, 0.5), support):
            near |= np.isin(voxel(xyz[ix], 0.16 * unit, d), ref)
        chunks.append(data[ix[near]].copy())
        print(block["tag"], "supported", int(near.sum()), flush=True)
    data = np.concatenate(chunks)
    order = np.argsort(-data["opacity"])
    xyz = np.column_stack([data[k][order] for k in "xyz"])
    keep = order[np.unique(voxel(xyz, 0.018 * unit), return_index=True)[1]]
    if len(keep) > 2600000:
        keep = np.random.default_rng(520).choice(keep, 2600000, replace=False)
    data = data[keep]
    data["opacity"] -= 3.2
    if not len(data):
        raise RuntimeError(
            "No supported local details. Check registration and cell scale."
        )
    dest = s.out / filename
    tmp = dest.with_suffix(".tmp")
    PlyData([PlyElement.describe(data, "vertex")]).write(str(tmp))
    tmp.replace(dest)
    print("Detail", len(data), flush=True)


def reconstruct(s, args, backend):
    manifest = s.out / "scene.json"
    if manifest.is_file():
        layout = json.loads(manifest.read_text())
    else:
        layout = plan(s, args)
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(layout, indent=2))
        tmp.replace(manifest)
    print(
        "Cell",
        layout["cell"],
        "blocks",
        [(len(b["primary"]), len(b["train"])) for b in layout["blocks"]],
        flush=True,
    )
    if args.plan_only:
        return
    if (s.out / "final.ply").is_file():
        return s.out / "final.ply"
    target = "core.ply" if args.feedback else "detail.ply"
    if not (s.out / target).is_file():
        paths = []
        for b in layout["blocks"]:
            pts = s.points[region(s.points["xyz"], layout, b, 1.25)]
            if len(pts) < 4:
                raise ValueError("Insufficient points in " + b["tag"])
            print("Training", b["tag"], len(pts), flush=True)
            paths.append(
                backend(
                    s,
                    args,
                    s.out / "locals" / b["tag"],
                    b["train"],
                    pts,
                    "mini",
                    local=True,
                )
            )
        detail(s, layout, paths, target)
    from blockwise.training.optimize import fit

    return fit(
        s,
        layout["cell"] / 4,
        args.profile,
        layout,
        args.feedback,
        args.mini_config["iterations"],
        args.camera_guard,
        args.polish,
        args.band3,
        args.preserve_mean,
        args.indoor_shell,
    )
