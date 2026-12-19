"""Verify both local backends in fresh processes and exercise CUDA kernels."""

import argparse
import importlib
from pathlib import Path
import subprocess
import sys

from blockwise.runtime import EXTENSIONS, GS, MINI, ROOT, libraries, training_env


def check(gs):
    import torch

    backend = GS if gs else MINI
    for name, lib in libraries(gs).items():
        native = importlib.import_module(lib.replace("/", "."))
        if not Path(native.__file__).resolve().is_relative_to(EXTENSIONS / name):
            raise ImportError(f"Unexpected extension at {native.__file__}")
    from gaussian_renderer import render
    from fused_ssim import fused_ssim
    from simple_knn._C import distCUDA2

    renderer = sys.modules[render.__module__]
    if not Path(renderer.__file__).resolve().is_relative_to(backend):
        raise ImportError(f"Unexpected renderer at {renderer.__file__}")
    if not gs:
        from blockwise.training import global_trainer
        from blockwise.rendering import metrics

        assert callable(global_trainer.train_stage) and callable(metrics.evaluate)
    x = torch.rand(1, 3, 32, 32, device="cuda", requires_grad=True)
    fused_ssim(x, x.detach().clone()).backward()
    dist = distCUDA2(torch.rand(2048, 3, device="cuda"))
    if not torch.isfinite(x.grad).all() or not torch.isfinite(dist).all():
        raise RuntimeError("CUDA kernel returned non-finite values")
    print(backend.name, "OK", torch.cuda.get_device_name())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["gs", "mini"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.backend:
        check(args.backend == "gs")
        return
    for method in ("mini", "gs"):
        subprocess.run(
            [sys.executable, "-m", "blockwise.check", "--backend", method],
            env=training_env(gs=method == "gs"),
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()
