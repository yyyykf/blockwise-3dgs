"""Reopen a saved camera split without invoking partitioning or training."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from .scene import Scene


def run_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--run",
        required=True,
        type=Path,
        help="Directory containing run.json and a trained model",
    )
    parser.add_argument(
        "--scene",
        type=Path,
        help="Override the saved COLMAP input root after moving a run",
    )
    return parser


def reopen_run(args):
    run = args.run.resolve()
    spec = json.loads((run / "run.json").read_text())
    if spec["method"] == "ours":
        model = run / "final.ply"
    else:
        steps = (
            30000
            if spec["method"] == "gs"
            else spec.get("mini_config", {}).get("iterations", 18000)
        )
        model = run / f"model/point_cloud/iteration_{steps}/point_cloud.ply"
    if not model.is_file():
        raise FileNotFoundError(model)
    # Reuse the sorted camera names and holdout. The sparse initialization
    # cloud is no longer needed once the model has been serialized.
    scene = Scene(
        SimpleNamespace(
            scene=args.scene or Path(spec["scene"]),
            images=spec["images"],
            hold=spec["hold"],
            out=run,
        ),
        load_points=False,
    )
    if scene.split != spec["split"]:
        raise ValueError("Camera names or holdout differ from the saved split")
    return scene, model, spec
