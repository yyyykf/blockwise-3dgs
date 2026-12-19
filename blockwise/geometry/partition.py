"""Geometry-only camera assignment. No observation tracks or image colors."""

import numpy as np


def original_plan(s, args):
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
    xyz = s.points["xyz"][:: max(1, (len(s.points) + 249999) // 250000)]
    plane = xyz[:, axes]
    # A point may support multiple cells across an overlap band.
    memberships = [
        np.flatnonzero(((plane >= v - cell * 0.25) & (plane < v + cell * 1.25)).all(1))
        for v in low
    ]
    scores = []
    for p, r, c, q in zip(poses, rotations, centers, xy):
        w, h, fx, fy, cx, cy = p[:6]
        x, y, z = ((xyz - c) @ r.T).T
        u = (fx * x / z.clip(0.01) + cx) * 128 / w
        v = (fy * y / z.clip(0.01) + cy) * 96 / h
        vis = np.flatnonzero((z > 0.01) & (u >= 0) & (u < 128) & (v >= 0) & (v < 96))
        pix = v[vis].astype(int) * 128 + u[vis].astype(int)
        depth = np.full(128 * 96, np.inf)
        np.minimum.at(depth, pix, z[vis])
        seen = np.zeros(len(z), bool)
        seen[vis] = z[vis] <= depth[pix] + 0.025 * cell
        coverage = np.array([seen[ix].sum() for ix in memberships])
        proximity = np.linalg.norm((low - q) / cell + 0.5, axis=1)
        scores.append(coverage / max(1, coverage.max()) + 0.32 / (1 + proximity**2))
    scores = np.array(scores)
    winners = scores.argmax(1)
    count = np.bincount(winners, minlength=len(low))
    active = np.flatnonzero(count >= max(2, min(20, len(poses) // (2 * len(low)))))
    if not len(active):
        active = np.array([count.argmax()])
    if auto and len(active) < 2 and len(low) > 1:
        active = count.argsort()[-2:]
    winners = active[scores[:, active].argmax(1)]
    blocks = []
    for k in active:
        main = np.flatnonzero(winners == k)
        if not len(main):
            continue
        # Keep every primary view. Split crowded cells into separate training jobs.
        for group in np.array_split(main, int(np.ceil(len(main) / args.budget))):
            target = max(24 if auto else 80, int(np.ceil(len(group) * 1.35)))
            if auto:
                target = max(target, int(0.55 * len(poses)))
            ids = list(map(int, group))
            for j in np.argsort(-scores[:, k]):
                if len(ids) >= min(args.budget, target):
                    break
                if j not in ids:
                    ids.append(int(j))
            blocks.append(
                dict(
                    tag=f"block_{len(blocks):04d}",
                    low=low[k].tolist(),
                    primary=[s.train[i] for i in group],
                    train=[s.train[i] for i in ids],
                )
            )
    assert sorted(i for b in blocks for i in b["primary"]) == s.train
    return dict(axes=axes, cell=cell, blocks=blocks)


def plan(s, args):
    old = original_plan(s, args)
    if args.cell == 0 and getattr(args, "profile", None) == "mip360":
        from blockwise.geometry.study import choose

        return choose(s, old)
    return old


def region(xyz, layout, b, pad=0):
    if "high" not in b:
        delta = (xyz[:, layout["axes"]] - np.array(b["low"])) / layout["cell"]
        return ((delta >= -pad) & (delta < 1 + pad)).all(1)
    xy = xyz[:, layout["axes"]]
    margin = pad * layout["cell"]
    return (
        (xy >= np.array(b["low"]) - margin) & (xy < np.array(b["high"]) + margin)
    ).all(1)
