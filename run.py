"""Run one reconstruction. The environment selects the upstream installations."""

import argparse, os, json, subprocess, sys, time
from pathlib import Path
from dataset import Scene
from presets import CUSTOM, add_options, canonical_preset, options


def root(key):
    if not os.getenv(key):
        raise ValueError("Set " + key + " to the upstream source directory")
    return Path(os.environ[key]).expanduser().resolve()


def backend(scene, args, folder, ids, points, method, local=False):
    scene.stage(folder / "source", ids, points)
    gs = method == "gs"
    repo = root("GS_ROOT" if gs else "MINI_ROOT")
    py = os.getenv("GS_PYTHON", sys.executable) if gs else sys.executable
    steps = 30000 if gs else 18000
    cmd = [
        py,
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
    env = dict(os.environ)
    if getattr(args, "compact_baseline", False) and not local:
        cmd[2:3] = [
            str(Path(__file__).resolve().with_name("baseline_storage.py")),
            method,
        ]
        cmd[cmd.index("--data_device") + 1] = "cpu"
        env.update(MALLOC_ARENA_MAX="2", MALLOC_MMAP_THRESHOLD_="131072")
    if gs:
        cmd += ["--disable_viewer"]
        env.pop("PYTHONPATH", None)
    else:
        config = repo / "config" / "fast"
        if local:
            config = folder / "local.config"
            config.write_text(
                "Namespace(iterations=18000,densify_until_iter=3000,aggressive_clone_from_iter=500,aggressive_clone_interval=250,warn_until_iter=0,depth_reinit_iter=2000,simp_iteration1=3000,simp_iteration2=8000)"
            )
        cmd += ["--imp_metric", args.kind, "--config_path", str(config)]
        env["PYTHONPATH"] = os.pathsep.join(
            [str(repo), str(repo / ".pydeps"), env.get("PYTHONPATH", "")]
        )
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


def parser():
    p = argparse.ArgumentParser()
    add_options(p)
    p.add_argument(
        "--axes",
        choices=["xy", "xz", "yz"],
        default="xy",
        help="Fixed grid plane in world coordinates",
    )
    p.add_argument(
        "--compact-baseline",
        action="store_true",
        help="Store baseline RGB and Mini-Splatting2 culling masks on CPU",
    )
    p.add_argument("--scene", required=True, type=Path)
    p.add_argument("--images", default="images")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--ply", type=Path, help="Override COLMAP initial cloud with XYZ/RGB PLY"
    )
    p.add_argument(
        "--hold",
        type=int,
        default=8,
        help="Every Nth sorted image is test. 0 uses all images",
    )
    p.add_argument("--method", choices=["gs", "mini", "ours"], default="ours")
    p.add_argument(
        "--kind",
        choices=["indoor", "outdoor"],
        help="Defaults to outdoor unless the indoor preset is selected",
    )
    p.add_argument("--port", type=int, default=6481)
    p.add_argument(
        "--cell",
        type=float,
        default=4.0,
        help="Cell width in scene units, 0 for automatic scale",
    )
    p.add_argument("--budget", type=int, default=150)
    p.add_argument("--profile", choices=["full", "mip360"], default="full")
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--plan-only", action="store_true")
    return p


def main():
    args = parser().parse_args()
    if args.kind is None:
        args.kind = "indoor" if args.preset == "indoor" else "outdoor"
    if args.hold < 0 or args.hold == 1 or args.budget < 2 or args.cell < 0:
        raise ValueError("Invalid settings")
    if not args.cell and args.axes != "xy":
        raise ValueError("Automatic scale selects the grid plane automatically")
    if args.method == "ours":
        if args.compact_baseline:
            raise ValueError("--compact-baseline applies to gs or mini")
        vars(args).update(options(args, args.kind))
    elif args.preset != "auto" or any(getattr(args, k) is not None for k in CUSTOM):
        raise ValueError("Fusion settings require --method ours")
    start = time.time()
    s = Scene(args)
    spec = dict(vars(args), scene=str(s.root), out=str(s.out), split=s.split)
    for key in ("port", "plan_only", "train_only"):
        spec.pop(key)
    config = s.out / "run.json"
    encoded = json.dumps(spec, default=str, indent=2)
    if config.exists():
        saved = json.loads(config.read_text())
        if "preset" in saved:
            saved["preset"] = canonical_preset(saved["preset"])
        if saved != json.loads(encoded):
            raise ValueError("Use a new output directory for a different run")
    config.write_text(encoded)
    if args.method == "ours":
        from pipeline import reconstruct

        path = reconstruct(s, args, backend)
        if args.plan_only:
            return
    else:
        if args.plan_only:
            return
        path = backend(s, args, s.out, s.train, s.points, args.method)
    if not (s.out / "elapsed.txt").exists():
        (s.out / "elapsed.txt").write_text(str(time.time() - start))
    if not args.train_only and s.test:
        from evaluate import evaluate

        evaluate(s, path)
    print("Model", path, flush=True)


if __name__ == "__main__":
    main()
