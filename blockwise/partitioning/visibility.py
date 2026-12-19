"""Estimate visible coverage without SfM tracks or depth inputs."""

import numpy as np
from .grid import CameraGrid


def score_cameras(points, grid: CameraGrid, cfg):
    cell, low = grid.cell, grid.low
    xyz = points["xyz"][
        :: max(1, (len(points) + cfg.sample_limit - 1) // cfg.sample_limit)
    ]
    plane = xyz[:, grid.axes]
    # A point may support multiple cells across an overlap band.
    memberships = [
        np.flatnonzero(
            (
                (plane >= v - cell * cfg.overlap)
                & (plane < v + cell * (1 + cfg.overlap))
            ).all(1)
        )
        for v in low
    ]
    scores = []
    for p, r, c, q in zip(grid.poses, grid.rotations, grid.centers, grid.xy):
        w, h, fx, fy, cx, cy = p[:6]
        x, y, z = ((xyz - c) @ r.T).T
        u = (fx * x / z.clip(0.01) + cx) * 128 / w
        v = (fy * y / z.clip(0.01) + cy) * 96 / h
        vis = np.flatnonzero((z > 0.01) & (u >= 0) & (u < 128) & (v >= 0) & (v < 96))
        pix = v[vis].astype(int) * 128 + u[vis].astype(int)
        depth = np.full(128 * 96, np.inf)
        np.minimum.at(depth, pix, z[vis])
        seen = np.zeros(len(z), bool)
        seen[vis] = z[vis] <= depth[pix] + cfg.depth_tolerance * cell
        coverage = np.array([seen[ix].sum() for ix in memberships])
        proximity = np.linalg.norm((low - q) / cell + 0.5, axis=1)
        scores.append(
            coverage / max(1, coverage.max())
            + cfg.proximity_weight / (1 + proximity**2)
        )
    return np.array(scores)
