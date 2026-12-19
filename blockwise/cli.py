"""Run one reconstruction. All training backends ship with this checkout."""

import argparse, json, time
from pathlib import Path
from blockwise.data.scene import Scene
from blockwise.config import load_settings, save_settings
from blockwise.presets import CUSTOM, add_options, canonical_preset, options
from blockwise.training.local import train_backend, mini_config


def parser():
    p = argparse.ArgumentParser()
    add_options(p)
    p.add_argument(
        "--config", type=Path, help="JSON file overriding the Blockwise defaults"
    )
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
    p.add_argument(
        "--skip-lpips",
        action="store_true",
        help="Evaluate PSNR and SSIM without downloading perceptual weights",
    )
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--plan-only", action="store_true")
    return p


def resolve_arguments(args):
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
    if args.method != "gs":
        args.mini_config = mini_config(local=args.method == "ours")
    if args.method != "ours" and args.config is not None:
        raise ValueError("--config applies to Blockwise reconstruction")
    return args


def record_run(s, args, settings):
    spec = dict(vars(args), scene=str(s.root), out=str(s.out), split=s.split)
    for key in ("port", "plan_only", "train_only", "config"):
        spec.pop(key)
    if not args.skip_lpips:
        spec.pop("skip_lpips")
    config = s.out / "run.json"
    encoded = json.dumps(spec, default=str, indent=2)
    if config.exists():
        saved = json.loads(config.read_text())
        if "preset" in saved:
            saved["preset"] = canonical_preset(saved["preset"])
        if "mini_config" in spec and "mini_config" not in saved:
            # Pre-bundle runs used the same fixed fast schedule.
            saved["mini_config"] = dict(
                iterations=18000,
                densify_until_iter=3000,
                aggressive_clone_from_iter=500,
                aggressive_clone_interval=250,
                warn_until_iter=0 if args.method == "ours" else 3000,
                depth_reinit_iter=2000,
                simp_iteration1=3000,
                simp_iteration2=8000,
            )
        if saved != json.loads(encoded):
            raise ValueError("Use a new output directory for a different run")
    if settings is not None:
        save_settings(s.out, settings, legacy=config.exists())
    tmp = config.with_suffix(".tmp")
    tmp.write_text(encoded)
    tmp.replace(config)


def main(*, train_only=False):
    args = resolve_arguments(parser().parse_args())
    args.train_only |= train_only
    settings = load_settings(args.config) if args.method == "ours" else None
    start = time.time()
    s = Scene(args)
    record_run(s, args, settings)
    if args.method == "ours":
        from blockwise.pipeline import reconstruct

        path = reconstruct(s, args, settings)
        if args.plan_only:
            return
    else:
        if args.plan_only:
            return
        path = train_backend(s, args, s.out, s.train, s.points, args.method)
    if not (s.out / "elapsed.txt").exists():
        (s.out / "elapsed.txt").write_text(str(time.time() - start))
    if not args.train_only and s.test:
        from blockwise.rendering.metrics import evaluate

        evaluate(s, path, use_lpips=not args.skip_lpips)
    print("Model", path, flush=True)
