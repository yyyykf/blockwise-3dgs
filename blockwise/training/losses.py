"""Stage-specific image reconstruction loss."""

import torch
from blockwise.rendering.backend import fused_ssim
from blockwise.refinement.exposure import estimate_exposure


def objective(p, target, tag):
    if tag == "fresh":
        gain, bias = estimate_exposure(p, target)
        p = p * gain + bias
    err = p - target
    mae = err.abs().mean()
    mse = err.square().mean()
    structural = 1 - fused_ssim(p[None], target[None])
    if tag == "fresh":
        return 0.65 * mae + 0.18 * structural + 0.55 * mse
    if tag in ("native", "fusion"):
        return 0.38 * mae + 0.25 * structural + 1.5 * mse
    return 0.33 * mae + 0.30 * structural + 0.043 * torch.log(mse + 0.002)
