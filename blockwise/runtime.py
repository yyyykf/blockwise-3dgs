"""Select a checkout-local backend. Resolve native modules before importing them."""

from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
EXTENSIONS = ROOT / "extensions"
MINI = ROOT / "third_party" / "minisplatting2"
GS = ROOT / "third_party" / "graphdeco"


def libraries(gs=False):
    modules = {"knn": "simple_knn/_C", "ssim": "fused_ssim_cuda"}
    if gs:
        modules["rasterizer_gs"] = "diff_gaussian_rasterization/_C"
    else:
        modules["rasterizer"] = "diff_gaussian_rasterization/_C"
        modules["rasterizer_ms"] = "diff_gaussian_rasterization_ms/_C"
    return modules


def paths(gs=False):
    return [GS if gs else MINI, *(EXTENSIONS / name for name in libraries(gs))]


def check_build(gs=False):
    missing = []
    for name, lib in libraries(gs).items():
        folder = EXTENSIONS / name
        if not any(
            (folder / (lib + suffix)).is_file() for suffix in EXTENSION_SUFFIXES
        ):
            missing.append(name)
    if missing:
        raise RuntimeError(
            f"Missing local CUDA modules ({', '.join(missing)}). "
            "Run bash scripts/build.sh with the same Python environment."
        )


def training_env(gs=False):
    check_build(gs)
    # Never inherit a sibling checkout or another project's extension directory.
    return dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [ROOT, *paths(gs)])))


def activate_renderer():
    check_build()
    sys.path[:0] = [str(p) for p in paths() if str(p) not in sys.path]
