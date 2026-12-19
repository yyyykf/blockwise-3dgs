"""Recompute scene metrics and paired deltas from the published numeric records."""

import csv
import math
import statistics as stats
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent / "results"


def load():
    views = defaultdict(dict)
    scenes = {}
    with (ROOT / "views.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["scene"], row["method"]
            if row["view"] in views[key]:
                raise ValueError(f"Duplicate view in {key}")
            views[key][row["view"]] = row
    with (ROOT / "scenes.csv").open() as f:
        for r in csv.DictReader(f):
            scene, method = key = r["scene"], r["method"]
            if key in scenes or int(r["test"]) != len(views[key]):
                raise ValueError(f"Unexpected row count for {key}")
            if views[key].keys() != views[scene, "3DGS"].keys():
                raise ValueError(f"Different test sets for {key}")
            for field in ("psnr", "ssim", "lpips"):
                avg = stats.mean(float(x[field]) for x in views[key].values())
                if not math.isfinite(avg) or abs(float(r[field]) - avg) > 1e-6:
                    raise ValueError(f"Invalid {field} in {key}")
            scenes[key] = r
    if set(views) != set(scenes):
        raise ValueError("Unmatched scenes")
    return scenes, views


def diff(views, scene, method):
    ref = views[scene, "3DGS"]
    return [
        float(v["psnr"]) - float(ref[name]["psnr"])
        for name, v in views[scene, method].items()
    ]


def main():
    scenes, views = load()
    print(
        f"Verified {len(scenes)} runs and {sum(map(len, views.values())):,} per-view records."
    )
    for key in scenes:
        d = diff(views, *key)
        print(
            *key,
            f"PSNR {float(scenes[key]['psnr']):.4f}   delta {stats.mean(d):+.4f}   wins {sum(x > 0 for x in d)}/{len(d)}   drops >1 dB {sum(x < -1 for x in d)}",
        )
    indoor = {"bonsai", "counter", "kitchen", "room"}
    outdoor = {"bicycle", "garden", "flowers", "treehill", "stump"}
    for group, names in [
        ("Outdoor", outdoor),
        ("Indoor", indoor),
        ("All", outdoor | indoor),
    ]:
        for method in ["3DGS", "Mini-Splatting2", "default"]:
            records = [
                scenes[
                    s, ("Q" if s in indoor else "S") if method == "default" else method
                ]
                for s in names
            ]
            print(
                "Mip-NeRF 360",
                group,
                method,
                *[
                    f"{stats.mean(float(r[k]) for r in records):.6f}"
                    for k in ("psnr", "ssim", "lpips")
                ],
            )


if __name__ == "__main__":
    main()
