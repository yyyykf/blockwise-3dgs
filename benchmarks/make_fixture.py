"""Create the 16-view regression scene from a local Mip-NeRF 360 flowers copy."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from blockwise.data.scene import Scene
from prepare_scene import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "flowers", type=Path, help="Scene with original images and sparse/0"
    )
    parser.add_argument(
        "out", type=Path, help="New directory for the downsampled scene"
    )
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        scene = Scene(
            SimpleNamespace(
                scene=args.flowers, images="images", hold=0, out=Path(tmp), ply=None
            )
        )
        if len(scene.names) < 16:
            parser.error("Expected at least 16 registered images")
        scene.stage(scene.out, list(range(16)), scene.points)
        prepare(scene.out / "sparse/0", scene.out / "images", args.out, 16, 2)


if __name__ == "__main__":
    main()
