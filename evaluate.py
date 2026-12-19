"""Evaluate final.ply on the original held-out views without retraining."""

from blockwise.data.saved_run import reopen_run, run_parser


def main():
    parser = run_parser(__doc__)
    parser.add_argument(
        "--skip-lpips", action="store_true", help="Compute PSNR and SSIM only"
    )
    args = parser.parse_args()
    scene, model, spec = reopen_run(args)
    if not scene.test:
        parser.error("This run has no held-out views. Use render.py --split all")
    from blockwise.rendering.metrics import evaluate

    evaluate(
        scene, model, use_lpips=not (args.skip_lpips or spec.get("skip_lpips", False))
    )


if __name__ == "__main__":
    main()
