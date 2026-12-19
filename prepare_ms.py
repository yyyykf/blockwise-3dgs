"""Prepare an isolated MS extension build tree with empty-tile guards."""

import argparse
from pathlib import Path
import shutil


def prepare(repo, out):
    source = repo / "submodules" / "diff-gaussian-rasterization_ms"
    cuda = Path("cuda_rasterizer/rasterizer_impl.cu")
    wrapper = Path("diff_gaussian_rasterization_ms/__init__.py")
    code = (source / cuda).read_text()
    python = (source / wrapper).read_text()

    def replace(text, old, new):
        if text.count(old) != 1:
            raise ValueError(
                "Expected a clean Mini-Splatting2 checkout at the documented revision"
            )
        return text.replace(old, new)

    code = replace(
        code, "ranges[currtile].x = 0;", "{ if (valid_tile) ranges[currtile].x = 0; }"
    )
    code = replace(
        code,
        "ranges[prevtile].y = idx;",
        "if (prevtile != (uint32_t)-1) ranges[prevtile].y = idx;",
    )
    marker = "num_buckets = ctx.num_buckets"
    python = replace(
        python,
        marker,
        marker
        + "\n        if num_rendered <= 0 or num_buckets <= 0:\n            return (None,) * 12",
    )
    if source.resolve() in out.resolve().parents:
        raise ValueError("Use an external build directory")
    shutil.copytree(
        source,
        out,
        ignore=shutil.ignore_patterns(
            "build", "*.so", "*.egg-info", "__pycache__", ".git"
        ),
    )
    (out / cuda).write_text(code)
    (out / wrapper).write_text(python)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("repo", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    prepare(args.repo, args.out)
