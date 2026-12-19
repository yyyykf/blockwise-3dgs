"""Restore compact multi-view details beyond sparse/core clipping. Train views only."""

import json
import numpy as np
from plyfile import PlyData, PlyElement
import torch
from blockwise.rendering import Views, load, PIPE
from gaussian_renderer import render_simp
from blockwise.pipeline import voxel
from blockwise.geometry.partition import region


def data(path):
    return PlyData.read(str(path))["vertex"].data


def coords(arr):
    return np.column_stack([arr[k] for k in "xyz"])


def errmap(img, gt):
    err = (img.clamp(0, 1) - gt).abs().mean(0)
    return torch.nn.functional.avg_pool2d(err[None], 9, 4, 4, count_include_pad=False)[
        0
    ]


@torch.no_grad()
def votes(view, s, model, b, native):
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
        local = errmap(pkg["render"], gt)
        index = torch.where((strength > 0.05) & (rad > 0) & (rad <= 36))[0]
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
def rescue(s, layout, paths, multiplier, camera_guard=False):
    base = s.out
    prev = data(base / "core.ply")
    unit = layout["cell"] / 4
    size = 0.018 * unit
    occupied = np.unique(voxel(coords(prev), size))
    view = Views(s)
    model = load(base / "native.ply")
    native = {}
    for i in s.train:
        pkg, gt = view.draw(model, i)
        native[i] = errmap(pkg["render"], gt).half()
        del pkg, gt
    del model
    chunks = []
    scores = []
    outside = []
    for b, path in zip(layout["blocks"], paths):
        model = load(path)
        n, win, gain, foreign, w = votes(view, s, model, b, native)
        del model
        arr = data(path)
        xyz = coords(arr)
        # Include visible off-core and far points, limiting their projected radius.
        ok = (n >= 4) & (arr["opacity"] > -1.7) & np.isfinite(gain)
        ok &= (win >= 0.55 * n) & (gain > 0.04 * n)
        ix = np.flatnonzero(ok)
        ix = ix[~np.isin(voxel(xyz[ix], size), occupied)]
        chunks.append(arr[ix].copy())
        outside.append(~region(xyz[ix], layout, b))
        score = (
            (gain[ix] / n[ix]) * 0.8
            + 0.16 * np.log1p(n[ix])
            + 0.07 * np.log1p(w[ix])
            + 0.12 * (foreign[ix] > 0)
        )
        scores.append(score)
        print("Eligible", b["tag"], len(ix), flush=True)
    cand = np.concatenate(chunks)
    rank = np.argsort(-np.concatenate(scores), kind="stable")
    keep = rank[
        np.sort(np.unique(voxel(coords(cand)[rank], size), return_index=True)[1])
    ]
    cap = min(300000, len(prev)) * multiplier
    keep = keep[:cap]
    before = len(keep)
    if camera_guard and before:
        from blockwise.training.guard import keep_extra

        centers = torch.stack([view.get(i)[0].camera_center for i in s.train])
        points = torch.as_tensor(
            s.points["xyz"].copy(), device=centers.device, dtype=centers.dtype
        )
        candidates = torch.as_tensor(
            coords(cand[keep]), device=centers.device, dtype=centers.dtype
        )
        keep = keep[keep_extra(points, centers, candidates).cpu().numpy()]
    extra = cand[keep].copy()
    extra["opacity"] -= 3.2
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
