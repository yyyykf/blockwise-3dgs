"""Extract well-supported compact Gaussians inside each primary block."""

import numpy as np
from plyfile import PlyData, PlyElement
from blockwise.partitioning.grid import in_block
from blockwise.utils.spatial import voxel


def extract_core_gaussians(s, layout, paths, cfg, filename="detail.ply"):
    unit = layout["cell"] / 4
    support = [
        np.unique(voxel(s.points["xyz"], cfg.support_voxel * unit, d)) for d in (0, 0.5)
    ]
    chunks = []
    for block, path in zip(layout["blocks"], paths, strict=True):
        data = PlyData.read(str(path))["vertex"].data
        xyz = np.column_stack([data[k] for k in "xyz"])
        valid = in_block(xyz, layout, block) & (data["opacity"] > cfg.min_logit)
        for j in range(3):
            valid &= data[f"scale_{j}"] < np.log(cfg.max_scale * unit)
        ix = np.flatnonzero(valid)
        near = np.zeros(len(ix), bool)
        for d, ref in zip((0, 0.5), support):
            near |= np.isin(voxel(xyz[ix], cfg.support_voxel * unit, d), ref)
        chunks.append(data[ix[near]].copy())
        print(block["tag"], "supported", int(near.sum()), flush=True)
    data = np.concatenate(chunks)
    order = np.argsort(-data["opacity"])
    xyz = np.column_stack([data[k][order] for k in "xyz"])
    keep = order[np.unique(voxel(xyz, cfg.dedup_voxel * unit), return_index=True)[1]]
    if len(keep) > cfg.core_limit:
        keep = np.random.default_rng(520).choice(keep, cfg.core_limit, replace=False)
    data = data[keep]
    data["opacity"] -= cfg.logit_reduction
    if not len(data):
        raise RuntimeError(
            "No supported local details. Check registration and cell scale."
        )
    dest = s.out / filename
    tmp = dest.with_suffix(".tmp")
    PlyData([PlyElement.describe(data, "vertex")]).write(str(tmp))
    tmp.replace(dest)
    print("Detail", len(data), flush=True)
