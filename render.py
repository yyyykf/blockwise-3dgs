"""Render the final model at saved test, training or all camera poses."""

from pathlib import Path
from blockwise.data.saved_run import reopen_run, run_parser


def main():
    parser = run_parser(__doc__)
    parser.add_argument("--split", choices=["train", "test", "all"], default="test")
    parser.add_argument(
        "--out", type=Path, help="Destination for RGB PNGs and views.json"
    )
    args = parser.parse_args()
    scene, model, _ = reopen_run(args)
    ids = (
        list(range(len(scene.names)))
        if args.split == "all"
        else getattr(scene, args.split)
    )
    if not ids:
        parser.error("Empty split. Use --split all for a run with --hold 0")
    from blockwise.rendering.export import render_views

    render_views(scene, model, ids, args.out or scene.out / "renders" / args.split)


if __name__ == "__main__":
    main()
