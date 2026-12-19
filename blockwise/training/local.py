"""Launch isolated Mini-Splatting2 and original 3DGS training processes."""

import json
import subprocess
import sys

from blockwise.partitioning.grid import in_block
from blockwise.runtime import GS, MINI, ROOT, training_env


def mini_config(local):
    config = json.loads((ROOT / "configs/mini.json").read_text())
    if local:
        config["warn_until_iter"] = 0
    return config


def train_backend(scene, args, folder, ids, points, method, local=False):
    gs = method == "gs"
    repo = GS if gs else MINI
    env = training_env(gs)
    scene.stage(folder / "source", ids, points)
    if gs:
        steps = 30000
    else:
        config = args.mini_config
        steps = config["iterations"]
    cmd = [
        sys.executable,
        "-u",
        "train.py" if gs else "msv2/train.py",
        "-s",
        str(folder / "source"),
        "-m",
        str(folder / "model"),
        "--resolution",
        "1",
        "--data_device",
        "cuda:0" if gs else "cpu",
        "--test_iterations",
        "-1",
        "--save_iterations",
        str(steps),
        "--port",
        str(args.port),
    ]
    if getattr(args, "compact_baseline", False) and not local:
        cmd[2:3] = [
            "-m",
            "blockwise.baseline_storage",
            method,
        ]
        cmd[cmd.index("--data_device") + 1] = "cpu"
        env.update(MALLOC_ARENA_MAX="2", MALLOC_MMAP_THRESHOLD_="131072")
    if gs:
        cmd += ["--disable_viewer"]
    else:
        cmd += ["--imp_metric", args.kind]
        for key, value in config.items():
            cmd.extend(["--" + key, str(value)])
    final = folder / f"model/point_cloud/iteration_{steps}/point_cloud.ply"
    if not (folder / "trained").exists() or not final.is_file():
        with (folder / "train.log").open("a") as log:
            print(cmd, file=log, flush=True)
            subprocess.run(
                cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        if not final.is_file():
            raise RuntimeError("Missing model")
        (folder / "trained").touch()
    return final


def local_checkpoints(out, layout, iterations):
    return [
        out
        / "locals"
        / b["tag"]
        / f"model/point_cloud/iteration_{iterations}/point_cloud.ply"
        for b in layout["blocks"]
    ]


def train_local_models(scene, args, layout, cfg):
    paths = []
    for block in layout["blocks"]:
        mask = in_block(scene.points["xyz"], layout, block, cfg.margin)
        points = scene.points[mask]
        if len(points) < 4:
            raise ValueError("Insufficient points in " + block["tag"])
        print("Training", block["tag"], len(points), flush=True)
        paths.append(
            train_backend(
                scene,
                args,
                scene.out / "locals" / block["tag"],
                block["train"],
                points,
                "mini",
                local=True,
            )
        )
    return paths
