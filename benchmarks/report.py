"""Summarize only paired scenes. The test list must match exactly."""

import argparse, csv, json, statistics, math
from pathlib import Path
from benchmarks.scheduler import SCENES, INDOOR

METHODS = ("gs", "mini", "ours")
LABELS = {"gs": "3DGS", "mini": "Mini-Splatting2", "ours": "Blockwise 3DGS"}
METRICS = ("psnr", "ssim", "lpips", "gaussians", "seconds")


def audit(folder, method, config):
    split = config["split"]
    names = sorted(split["train"] + split["test"])
    if config["method"] != method or names[:: config["hold"]] != split["test"]:
        raise ValueError(f"Invalid holdout in {folder}")
    train = {i for i, n in enumerate(names) if n in set(split["train"])}

    def read_ids(path):
        return json.loads(path.read_text())

    if method != "ours":
        if read_ids(folder / "source" / "ids.json") != sorted(train):
            raise ValueError(f"Staging mismatch in {folder}")
        return
    blocks = read_ids(folder / "scene.json")["blocks"]
    if (
        sorted(i for b in blocks for i in b["primary"]) != sorted(train)
        or not set(read_ids(folder / "weak.json")) <= train
    ):
        raise ValueError(f"Invalid primary or refinement views in {folder}")
    for b in blocks:
        ids = read_ids(folder / "locals" / b["tag"] / "source" / "ids.json")
        if (
            ids != b["train"]
            or not set(b["primary"]) <= set(ids) <= train
            or len(ids) > config["budget"]
        ):
            raise ValueError(f"Invalid block in {folder}")


def collect(root, scenes):
    rows = []
    views = []
    for scene in scenes:
        expected = None
        for method in METHODS:
            folder = root / scene / method
            path = folder / "metrics.json"
            if not path.exists():
                continue
            metrics = json.loads(path.read_text())
            config = json.loads((folder / "run.json").read_text())
            audit(folder, method, config)
            split = config["split"]
            names = [r["name"] for r in metrics["views"]]
            protocol = (split, config["images"], config["hold"], config["kind"])
            if expected is not None and protocol != expected:
                raise ValueError(f"Protocol mismatch in {scene}")
            expected = protocol
            if (
                split["test"] != names
                or set(split["train"]) & set(names)
                or len(names) != metrics["test"]
                or len(set(names)) != len(names)
                or len(split["train"]) != metrics["train"]
            ):
                raise ValueError(f"Invalid split in {scene}/{method}")
            for k in METRICS:
                if not math.isfinite(metrics[k]):
                    raise ValueError(k)
            for k in METRICS[:3]:
                if not math.isclose(
                    metrics[k],
                    statistics.mean(v[k] for v in metrics["views"]),
                    abs_tol=1e-6,
                ):
                    raise ValueError(f"Inconsistent {k} in {scene}/{method}")
            views.extend(
                dict(scene=scene, method=method, **v) for v in metrics.pop("views")
            )
            rows.append(dict(scene=scene, method=method, **metrics))
    return rows, views


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--scenes", nargs="+", default=SCENES, choices=SCENES)
    p.add_argument("--strict", action="store_true")
    a = p.parse_args()
    rows, views = collect(a.root, a.scenes)
    paired = [s for s in a.scenes if sum(r["scene"] == s for r in rows) == 3]
    print(f"{len(rows)}/{3 * len(a.scenes)} results, {len(paired)} paired scenes")
    if a.strict and len(paired) != len(a.scenes):
        raise SystemExit("Incomplete benchmark")
    if not rows:
        return
    for filename, records in [("results.csv", rows), ("views.csv", views)]:
        with (a.root / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    table = [
        "# Mip-NeRF 360",
        "",
        f"{len(rows)} runs completed. Means use {len(paired)} fully paired scenes with equal weight.",
        "",
        "| Scene | Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Gaussians (M) | Training (min) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for title, subset in [
        ("Indoor", [s for s in paired if s in INDOOR]),
        ("Outdoor", [s for s in paired if s not in INDOOR]),
        ("Mean", paired),
    ]:
        if not subset:
            continue
        for m in METHODS:
            group = [r for r in rows if r["method"] == m and r["scene"] in subset]
            rows.append(
                dict(
                    scene=title,
                    method=m,
                    **{k: statistics.mean(r[k] for r in group) for k in METRICS},
                )
            )
    for r in rows:
        table.append(
            "| {scene} | {method} | {psnr:.3f} | {ssim:.4f} | {lpips:.4f} | {million:.3f} | {minutes:.1f} |".format(
                **dict(r, method=LABELS[r["method"]]),
                million=r["gaussians"] / 1e6,
                minutes=r["seconds"] / 60,
            )
        )
    (a.root / "results.md").write_text("\n".join(table) + "\n")
    print("\n".join(table))


if __name__ == "__main__":
    main()
