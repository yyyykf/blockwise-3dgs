"""Assign every primary camera once and add overlapping training views."""

import numpy as np
from blockwise.partitioning.grid import camera_grid
from blockwise.partitioning.visibility import score_cameras


def build_spatial_partitions(s, args, cfg):
    grid = camera_grid(s, args)
    low = grid.low
    scores = score_cameras(s.points, grid, cfg)
    auto = not args.cell
    winners = scores.argmax(1)
    count = np.bincount(winners, minlength=len(low))
    active = np.flatnonzero(count >= max(2, min(20, len(grid.poses) // (2 * len(low)))))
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
            target = max(
                cfg.auto_min_views if auto else cfg.min_views,
                int(np.ceil(len(group) * cfg.support_ratio)),
            )
            if auto:
                target = max(target, int(cfg.auto_share * len(grid.poses)))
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
    return dict(axes=grid.axes, cell=grid.cell, blocks=blocks)


def plan(s, args, cfg):
    layout = build_spatial_partitions(s, args, cfg)
    if args.cell == 0 and getattr(args, "profile", None) == "mip360":
        from blockwise.partitioning.adaptive import select_partition_strategy

        return select_partition_strategy(s, layout)
    return layout
