"""Optional protection near the trajectory. Operates on extra candidates only."""

import torch


@torch.no_grad()
def keep_extra(points, centers, extra):
    """Estimate free space from an unordered cloud using train camera centers."""
    if len(points) == 0 or len(centers) == 0:
        raise ValueError("Need initial points and training cameras")
    if not all(torch.isfinite(x).all() for x in (points, centers, extra)):
        raise ValueError("Non-finite geometry")
    k = min(64, len(points))
    radii = torch.stack([(points - c).norm(dim=1).kthvalue(k).values for c in centers])
    radii = radii.clamp(max=radii.median() * 1.4).clamp_min(1e-6)
    keep = torch.ones(len(extra), device=extra.device, dtype=torch.bool)
    for c, r in zip(centers, radii):
        keep &= (extra - c).norm(dim=1) / r >= 0.65
    return keep
