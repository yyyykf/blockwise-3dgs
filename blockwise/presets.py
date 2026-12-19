"""Shared method selection for reconstruction and the benchmark runner."""

# Explicit ablation flags keep the historical defaults for all other options.
CUSTOM = dict(
    feedback=1,
    camera_guard=False,
    polish="none",
    band3=1.0,
    preserve_mean=False,
    indoor_shell=False,
)
PRESETS = {
    "custom": CUSTOM,
    "outdoor": dict(
        CUSTOM,
        feedback=2,
        camera_guard=True,
        polish="split",
        band3=0.75,
        preserve_mean=True,
    ),
    "indoor": dict(CUSTOM, feedback=2, camera_guard=True, indoor_shell=True),
}


def canonical_preset(name):
    """Accept old CLI flags and saved run configurations."""
    return {"s": "outdoor", "q": "indoor"}.get(name, name)


def add_options(p):
    p.add_argument(
        "--preset",
        type=canonical_preset,
        choices=["auto", *PRESETS],
        default="auto",
        help="Auto follows the scene kind. Manual fusion flags select custom.",
    )
    p.add_argument(
        "--feedback", type=int, choices=[0, 1, 2], help="Extra detail cap multiplier"
    )
    p.add_argument("--camera-guard", action="store_true", default=None)
    p.add_argument("--polish", choices=["none", "split", "fixed"])
    p.add_argument("--band3", type=float, choices=[1.0, 0.75])
    p.add_argument("--preserve-mean", action="store_true", default=None)
    p.add_argument("--indoor-shell", action="store_true", default=None)


def options(args, kind):
    manual = {
        key: getattr(args, key) for key in CUSTOM if getattr(args, key) is not None
    }
    preset = args.preset
    if preset == "auto":
        preset = "custom" if manual else kind
    if manual and preset != "custom":
        raise ValueError("Use --preset custom for manual fusion flags")
    config = dict(PRESETS[preset], **manual)
    if config["camera_guard"] and not config["feedback"]:
        raise ValueError("--camera-guard needs positive --feedback")
    if config["preserve_mean"] and config["band3"] != 0.75:
        raise ValueError("--preserve-mean needs --band3 0.75")
    if config["indoor_shell"] and (
        kind != "indoor" or config["polish"] != "none" or config["band3"] != 1
    ):
        raise ValueError(
            "The background shell needs --kind indoor, --polish none and --band3 1"
        )
    return dict(preset=preset, **config)
