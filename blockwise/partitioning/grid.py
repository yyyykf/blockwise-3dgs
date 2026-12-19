"""Set up the camera grid and test padded cell membership."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CameraGrid:
    poses: np.ndarray
    rotations: np.ndarray
    centers: np.ndarray
    axes: list[int]
    xy: np.ndarray
    cell: float
    low: np.ndarray


def camera_grid(s, args) -> CameraGrid:
    poses = s.poses[s.train]
    rotations = poses[:, 6:15].reshape(-1, 3, 3)
    centers = -np.einsum("nji,nj->ni", rotations, poses[:, 15:])
    auto = not args.cell
    axes = ["xyz".index(c) for c in getattr(args, "axes", "xy")]
    if auto:
        span = np.ptp(np.percentile(centers, [5, 95], axis=0), axis=0)
        axes = sorted(np.argsort(span)[-2:].tolist())
    xy = centers[:, axes]
    origin = np.median(xy, axis=0) if auto else np.zeros(2)
    cell = args.cell or float(np.percentile(abs(xy - origin), 95) * 1.25)
    if cell < 1e-6:
        raise ValueError("Set a positive --cell for coincident cameras")
    grid = np.floor((xy - origin) / cell).astype(int)
    if auto:
        grid = grid.clip(-1, 0)
    cells = np.unique(grid, axis=0)
    low = origin + cell * cells
    return CameraGrid(poses, rotations, centers, axes, xy, cell, low)


def in_block(xyz, layout, b, pad=0):
    if "high" not in b:
        delta = (xyz[:, layout["axes"]] - np.array(b["low"])) / layout["cell"]
        return ((delta >= -pad) & (delta < 1 + pad)).all(1)
    xy = xyz[:, layout["axes"]]
    margin = pad * layout["cell"]
    return (
        (xy >= np.array(b["low"]) - margin) & (xy < np.array(b["high"]) + margin)
    ).all(1)
