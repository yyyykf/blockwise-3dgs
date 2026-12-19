"""Select multi-view candidates and protect camera neighborhoods."""

import numpy as np
import torch
from blockwise.utils.spatial import voxel


def select_candidates(stats, arr, xyz, size, occupied, cfg):
    n, win, gain, foreign, w = stats
    ok = (n >= cfg.min_views) & (arr["opacity"] > cfg.min_logit) & np.isfinite(gain)
    ok &= (win >= cfg.min_win_ratio * n) & (gain > cfg.min_log_gain * n)
    ix = np.flatnonzero(ok)
    ix = ix[~np.isin(voxel(xyz[ix], size), occupied)]
    score = (
        (gain[ix] / n[ix]) * 0.8
        + 0.16 * np.log1p(n[ix])
        + 0.07 * np.log1p(w[ix])
        + 0.12 * (foreign[ix] > 0)
    )
    return ix, score


@torch.no_grad()
def filter_near_camera_gaussians(points, centers, extra, cfg):
    """Estimate free space from an unordered cloud using train camera centers."""
    if len(points) == 0 or len(centers) == 0:
        raise ValueError("Need initial points and training cameras")
    if not all(torch.isfinite(x).all() for x in (points, centers, extra)):
        raise ValueError("Non-finite geometry")
    k = min(cfg.guard_neighbors, len(points))
    radii = torch.stack([(points - c).norm(dim=1).kthvalue(k).values for c in centers])
    radii = radii.clamp(max=radii.median() * cfg.guard_cap).clamp_min(1e-6)
    keep = torch.ones(len(extra), device=extra.device, dtype=torch.bool)
    for c, r in zip(centers, radii):
        keep &= (extra - c).norm(dim=1) / r >= cfg.guard_fraction
    return keep
