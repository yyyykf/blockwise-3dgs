"""Select and split projected-gradient candidates at the end of a growth pass."""

import math
import torch
from blockwise.rendering.ply import PARAMETER_KEYS
from blockwise.rendering.backend import build_rotation


@torch.no_grad()
def split_gaussians(m, sums, counts, tag, cap, unit, cfg):
    n = len(m._xyz)
    score = sums / counts.clamp_min(1).pow(
        {"refine": cfg.refine_power, "dense": cfg.dense_power}.get(
            tag, cfg.default_power
        )
    )
    valid = (
        (counts >= cfg.min_views)
        & (m.get_opacity[:, 0] > cfg.min_opacity)
        & (m.get_scaling.amax(1) > cfg.min_scale * unit)
    )
    fresh = tag == "fresh"
    num = min(
        int(n * (cfg.fresh_growth if fresh else cfg.growth)), int(valid.sum()), cap - n
    )
    if num <= 0:
        return
    pick = score.masked_fill(~valid, -1).topk(num).indices
    scales = m.get_scaling[pick]
    offsets = (
        torch.randn_like(scales) * scales * (cfg.fresh_offset if fresh else cfg.offset)
    )
    off = (build_rotation(m._rotation[pick]) @ offsets.unsqueeze(-1)).squeeze(-1)
    m._scaling[pick] -= math.log(cfg.fresh_shrink if fresh else cfg.shrink)
    alpha = 1 - (1 - m.get_opacity[pick]).clamp_min(1e-6).pow(cfg.opacity_power)
    m._opacity[pick] = torch.logit(alpha.clamp(0.001, 0.999))
    for k in PARAMETER_KEYS:
        v = getattr(m, k)
        setattr(m, k, torch.nn.Parameter(torch.cat([v, v[pick]], 0).contiguous()))
    m._xyz[pick] += off
    m._xyz[n:] -= off
