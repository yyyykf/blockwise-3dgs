"""Convert extracted SmallCity or Uni10K files to a standalone COLMAP input."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
from PIL import Image
from blockwise.data.colmap import read_cameras, unpack


def prepare(sparse, rgb, out, divisor, workers):
    rows = read_cameras(sparse)
    names = [Path(r[0]).with_suffix(".png").as_posix() for r in rows]
    if len(set(names)) != len(rows) or sorted(names) != names:
        raise ValueError("Conversion would change the sorted split or overwrite images")
    if divisor < 1 or workers < 1:
        raise ValueError("Expected a positive divisor and worker count")
    if out.exists():
        raise FileExistsError("Choose a new output directory")
    stage = out.with_name(out.name + ".building")
    stage.mkdir(parents=True, exist_ok=False)
    target = stage / "sparse/0"
    target.mkdir(parents=True)
    with (
        (sparse / "cameras.bin").open("rb") as f,
        (target / "cameras.bin").open("wb") as g,
    ):
        count = unpack(f, "Q")[0]
        g.write(struct.pack("<Q", count))
        for _ in range(count):
            cam, kind, w, h = unpack(f, "iiQQ")
            if kind == 1:
                fx, fy, cx, cy = unpack(f, "dddd")
            elif kind == 0:
                fx, cx, cy = unpack(f, "ddd")
                fy = fx
            else:
                raise ValueError("Undistorted pinhole cameras required")
            nw, nh = round(w / divisor), round(h / divisor)
            g.write(
                struct.pack(
                    "<iiQQdddd",
                    cam,
                    1,
                    nw,
                    nh,
                    fx * nw / w,
                    fy * nh / h,
                    cx * nw / w,
                    cy * nh / h,
                )
            )
    with (target / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(rows)))
        for (_, head, _), name in zip(rows, names):
            f.write(head + name.encode() + bytes(9))
    # The staged camera file has no observations. Strip the reciprocal tracks too.
    with (
        (sparse / "points3D.bin").open("rb") as f,
        (target / "points3D.bin").open("wb") as g,
    ):
        n = unpack(f, "Q")[0]
        g.write(struct.pack("<Q", n))
        for _ in range(n):
            record = f.read(43)
            length = unpack(f, "Q")[0]
            f.seek(8 * length, 1)
            g.write(record + bytes(8))

    def convert(i):
        source, _, p = rows[i]
        dest = stage / "images" / names[i]
        dest.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(rgb / source) as im:
            if im.size != tuple(p[:2]):
                raise ValueError(
                    f"Calibration and image dimensions differ for {source}"
                )
            image = im.convert("RGB")
            if divisor > 1:
                image = image.resize(
                    tuple(round(x / divisor) for x in im.size), Image.Resampling.LANCZOS
                )
            image.save(dest, compress_level=1)

    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(convert, range(len(rows))), 1):
            if i % 500 == 0:
                print("Converted", i, "of", len(rows), flush=True)
    if out.exists():
        raise FileExistsError(out)
    stage.rename(out)
    print(out, len(rows), "registered views,", n, "points")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["smallcity", "uni10k"])
    parser.add_argument(
        "source", type=Path, help="Extracted small_city or undistorted directory"
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.dataset == "smallcity":
        base = args.source / "camera_calibration"
        prepare(
            base / "aligned/sparse/0",
            base / "rectified/images",
            args.out,
            1,
            args.workers,
        )
    else:
        prepare(
            args.source / "sparse", args.source / "images", args.out, 4, args.workers
        )
