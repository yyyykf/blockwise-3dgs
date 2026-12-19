"""Training-only affine color compensation for the initial half-resolution pass."""

import torch


@torch.no_grad()
def estimate_exposure(p, target):
    a = p[:, ::8, ::8].flatten(1)
    b = target[:, ::8, ::8].flatten(1)
    ma = a.mean(1, keepdim=True)
    mb = b.mean(1, keepdim=True)
    slope = (((a - ma) * (b - mb)).mean(1, keepdim=True) + 0.01) / (
        (a - ma).square().mean(1, keepdim=True) + 0.01
    )
    gain = 1 + 0.85 * (slope.clamp(0.55, 1.65) - 1)
    bias = 0.85 * (mb - gain * ma).clamp(-0.15, 0.15)
    return gain[..., None], bias[..., None]
