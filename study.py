"""Train-only surface coverage, assignment and spatial partition study."""

import json, os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from dataset import Scene
from benchmark import SCENES, INDOOR


def visible(s):
    xyz = s.points["xyz"][:: max(1, (len(s.points) + 199999) // 200000)]

    def project(p):
        w, h, fx, fy, cx, cy = p[:6]
        x, y, z = (xyz @ p[6:15].reshape(3, 3).T + p[15:]).T
        u = (x * fx / z.clip(0.01) + cx) * 96 / w
        v = (y * fy / z.clip(0.01) + cy) * 72 / h
        ix = np.flatnonzero((z > 0.01) & (u >= 0) & (v >= 0) & (u < 96) & (v < 72))
        pix = v[ix].astype(int) * 96 + u[ix].astype(int)
        depth = np.full(96 * 72, np.inf)
        np.minimum.at(depth, pix, z[ix])
        return ix[z[ix] == depth[pix]]

    return xyz, [project(p) for p in s.poses[s.train]]


def boxes(xy, w, lo, hi, k, seam=False):
    if k == 1:
        return [(lo, hi)]
    left = k // 2
    mask = np.flatnonzero((w > 0) & ((xy >= lo) & (xy < hi)).all(1))
    options = []
    for d in [0, 1]:
        ids = mask[np.argsort(xy[mask, d])]
        x = xy[ids, d]
        c = np.cumsum(w[ids])
        c /= c[-1]
        width = hi[d] - lo[d]
        for t in np.linspace(-0.12, 0.12, 13) if seam else [0]:
            cut = x[np.searchsorted(c, left / k + t)]
            if not lo[d] < cut < hi[d]:
                continue
            band = abs(x - cut) < 0.04 * width
            cost = abs(t) + float(w[ids[band]].sum() / w[ids].sum()) * (
                1 if seam else 0
            )
            cost += 0.15 * (1 - width / max(hi - lo))
            options.append((cost, d, cut))
    _, d, cut = min(options)
    a, b = hi.copy(), lo.copy()
    a[d] = b[d] = cut
    return boxes(xy, w, lo, a, left, seam) + boxes(xy, w, b, hi, k - left, seam)


def mask(xy, b):
    return ((xy >= b["low"]) & (xy < b["high"])).all(1)


def assign(layout, ids, xy, vis, bounds):
    caps = [len(b["train"]) for b in layout["blocks"]]
    blocks = [
        dict(
            tag=f"block_{i:04d}", low=l.tolist(), high=h.tolist(), primary=[], train=[]
        )
        for i, (l, h) in enumerate(bounds)
    ]
    score = np.array(
        [
            [inside[v].mean() if len(v) else 0 for v in vis]
            for inside in [mask(xy, b) for b in blocks]
        ]
    ).T
    # Reserve a primary per cell, then prioritize cameras with no good alternative.
    available = set(range(len(ids)))
    for j, b in enumerate(blocks):
        i = max(sorted(available), key=lambda i: score[i, j])
        b["primary"].append(ids[i])
        available.remove(i)
    rank = np.sort(score, axis=1)
    for i in np.argsort(-(rank[:, -1] - rank[:, -2]), kind="stable"):
        if i not in available:
            continue
        j = next(
            j for j in np.argsort(-score[i]) if len(blocks[j]["primary"]) < caps[j]
        )
        blocks[j]["primary"].append(ids[i])
    for j, b in enumerate(blocks):
        b["train"] = (
            b["primary"]
            + [ids[i] for i in np.argsort(-score[:, j]) if ids[i] not in b["primary"]]
        )[: caps[j]]
    assert sorted(i for b in blocks for i in b["primary"]) == ids
    return dict(layout, blocks=blocks)


def audit(layout, ids, xy, vis):
    owned = np.zeros(len(xy), bool)
    covered = owned.copy()
    primary = np.zeros(len(ids))
    index = {v: i for i, v in enumerate(ids)}
    for b in layout["blocks"]:
        inside = mask(xy, b)
        owned |= inside
        counts = np.bincount(
            np.concatenate([vis[index[i]] for i in b["train"]]), minlength=len(xy)
        )
        covered |= inside & (counts >= 4)
        for i in b["primary"]:
            v = vis[index[i]]
            primary[index[i]] = inside[v].sum() / max(1, len(v))

    def pct(m):
        return float(np.mean([m[v].sum() / max(1, len(v)) for v in vis]))

    per = [covered[v].sum() / max(1, len(v)) for v in vis]
    return dict(
        core=pct(owned),
        support=pct(covered),
        p10=float(np.percentile(per, 10)),
        primary=float(primary.mean()),
    )


def study(name):
    from partition import original_plan

    s = Scene(
        SimpleNamespace(
            scene=Path(os.environ["DATA"]) / name,
            images="images_2" if name in INDOOR else "images_4",
            hold=8,
            ply=None,
            out=Path("crit") / name,
        )
    )
    return choose(s, original_plan(s, SimpleNamespace(cell=0, budget=150)))


def choose(s, old):
    name = s.root.name
    if not 2 <= len(old["blocks"]) <= 8:
        return old
    for b in old["blocks"]:
        b["high"] = (np.array(b["low"]) + old["cell"]).tolist()
    xyz, vis = visible(s)
    xy = xyz[:, old["axes"]]
    w = np.bincount(
        np.concatenate(vis),
        weights=np.repeat([1 / max(1, len(v)) for v in vis], list(map(len, vis))),
        minlength=len(xy),
    )
    poses = s.poses[s.train]
    center = np.median(
        -np.einsum("nji,nj->ni", poses[:, 6:15].reshape(-1, 3, 3), poses[:, 15:])[
            :, old["axes"]
        ],
        axis=0,
    )
    lo = center - old["cell"]
    hi = center + old["cell"]
    variants = {"base": old}
    for tag in ["equal", "mass", "seam"]:
        if tag == "equal":
            n = len(old["blocks"])
            bounds = [
                (lo + (hi - lo) * [j / n, 0], lo + (hi - lo) * [(j + 1) / n, 1])
                for j in range(n)
            ]
        else:
            bounds = boxes(xy, w, lo, hi, len(old["blocks"]), tag == "seam")
        variants[tag] = assign(old, s.train, xy, vis, bounds)
    for axis in [0, 1]:
        for shift in [-0.06, 0, 0.06]:
            cuts = np.linspace(0, 1, n + 1)
            cuts[1:-1] += shift
            bounds = []
            for l, h in zip(cuts, cuts[1:]):
                a, b = lo.copy(), hi.copy()
                a[axis] = lo[axis] + l * (hi - lo)[axis]
                b[axis] = lo[axis] + h * (hi - lo)[axis]
                bounds.append((a, b))
            variants[f"stripe_{axis}_{shift}"] = assign(old, s.train, xy, vis, bounds)
    metrics = {}
    for tag, layout in variants.items():
        metrics[tag] = audit(layout, s.train, xy, vis)
        (s.out / (tag + ".json")).write_text(json.dumps(layout))

    def quality(tag):
        r = metrics[tag]
        return 0.5 * r["support"] + 0.25 * r["p10"] + 0.25 * r["primary"]

    choice = max((k for k in metrics if k != "base"), key=quality)
    best = dict(variants[choice], criterion=choice)
    (s.out / "chosen.json").write_text(json.dumps(best, indent=2))
    (s.out / "audit.json").write_text(json.dumps(metrics, indent=2))
    print(
        name,
        [(k, *[round(v, 3) for v in metrics[k].values()]) for k in ("base", choice)],
        flush=True,
    )
    return best


if __name__ == "__main__":
    for scene in sys.argv[1:] or SCENES:
        study(scene)
