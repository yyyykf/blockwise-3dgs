"""Restore compact multi-view details beyond sparse/core clipping. Train views only."""

import json
import numpy as np
from plyfile import PlyData, PlyElement
import torch
from blockwise.rendering.views import Views
from blockwise.rendering.backend import load_model, PIPE, render_simp
from blockwise.utils.spatial import voxel
from .filtering import select_candidates, filter_near_camera_gaussians
from .deduplication import coordinates, rank_unique
from blockwise.partitioning.grid import in_block


def data(path):
    return PlyData.read(str(path))["vertex"].data


def patch_errors(img, gt):
    err = (img.clamp(0, 1) - gt).abs().mean(0)
    return torch.nn.functional.avg_pool2d(err[None], 9, 4, 4, count_include_pad=False)[
        0
    ]


@torch.no_grad()
def compute_multiview_support(view, s, model, b, native, cfg):
    x = model._xyz
    n = len(x)
    stats = x.new_zeros((5, n))
    hits, better, quality, foreign, weight = stats
    members = set(b["train"])
    for i in s.train:
        cam, gt = view.get(i)
        pkg = render_simp(cam, model, PIPE, view.bg)
        strength = pkg["accum_weights"].flatten()
        rad = pkg["radii"].flatten()
        local = patch_errors(pkg["render"], gt)
        index = torch.where(
            (strength > cfg.min_weight) & (rad > 0) & (rad <= cfg.max_radius)
        )[0]
        mat = cam.full_proj_transform
        pos = x[index] @ mat[:3] + mat[3]
        uv = 0.5 * (pos[:, :2] / pos[:, 3:].clamp_min(0.01) + 1)
        ok = (uv > 0).all(1) & (uv < 1).all(1) & (pos[:, 3] > 0)
        index = index[ok]
        uv = uv[ok]
        a = (uv[:, 0] * cam.image_width / 4).long().clamp_max(local.shape[1] - 1)
        c = (uv[:, 1] * cam.image_height / 4).long().clamp_max(local.shape[0] - 1)
        ref = native[i][c, a].float()
        err = local[c, a]
        gain = torch.log((ref + 0.01) / (err + 0.01)).clamp(-1.5, 1.5)
        hits[index] += 1
        better[index] += (gain > 0).float()
        quality[index] += gain
        if i not in members:
            foreign[index] += 1
        weight[index] += strength[index].clamp(max=8)
    return stats.cpu().numpy()


@torch.no_grad()
def recover_multiview_details(s, layout, paths, cfg, multiplier, camera_guard=False):
    base = s.out
    prev = data(base / "core.ply")
    unit = layout["cell"] / 4
    size = cfg.dedup_voxel * unit
    occupied = np.unique(voxel(coordinates(prev), size))
    view = Views(s)
    model = load_model(base / "native.ply")
    native = {}
    for i in s.train:
        pkg, gt = view.draw(model, i)
        native[i] = patch_errors(pkg["render"], gt).half()
        del pkg, gt
    del model
    chunks = []
    scores = []
    outside = []
    for b, path in zip(layout["blocks"], paths, strict=True):
        model = load_model(path)
        stats = compute_multiview_support(view, s, model, b, native, cfg)
        del model
        arr = data(path)
        xyz = coordinates(arr)
        # Include visible off-core and far points, limiting their projected radius.
        ix, score = select_candidates(stats, arr, xyz, size, occupied, cfg)
        chunks.append(arr[ix].copy())
        outside.append(~in_block(xyz[ix], layout, b))
        scores.append(score)
    cand = np.concatenate(chunks)
    keep = rank_unique(cand, np.concatenate(scores), size)
    cap = min(cfg.extra_limit, len(prev)) * multiplier
    keep = keep[:cap]
    before = len(keep)
    if camera_guard and before:
        centers = torch.stack([view.get(i)[0].camera_center for i in s.train])
        points = torch.as_tensor(
            s.points["xyz"].copy(), device=centers.device, dtype=centers.dtype
        )
        candidates = torch.as_tensor(
            coordinates(cand[keep]), device=centers.device, dtype=centers.dtype
        )
        keep = keep[
            filter_near_camera_gaussians(points, centers, candidates, cfg).cpu().numpy()
        ]
    extra = cand[keep].copy()
    extra["opacity"] -= cfg.logit_reduction
    detail = np.concatenate([prev, extra])
    summary = dict(
        base=len(prev),
        added=len(keep),
        guard_removed=before - len(keep),
        outside=int(np.concatenate(outside)[keep].sum()),
        eligible=len(cand),
    )
    print(summary, flush=True)
    (s.out / "extra.json").write_text(json.dumps(summary, indent=2))
    tmp = s.out / "detail.tmp"
    PlyData([PlyElement.describe(detail, "vertex")]).write(str(tmp))
    tmp.replace(s.out / "detail.ply")
