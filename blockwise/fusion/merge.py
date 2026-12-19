"""Prune the global model and optionally concatenate local Gaussians."""

import torch
from blockwise.rendering.ply import PARAMETER_KEYS


@torch.no_grad()
def merge_gaussians(m, threshold, detail=None):
    keep = m.get_opacity[:, 0] > threshold
    for k in PARAMETER_KEYS:
        v = getattr(m, k)[keep]
        if detail is not None:
            v = torch.cat([v, getattr(detail, k)])
        setattr(m, k, torch.nn.Parameter(v.contiguous()))
    if not len(m._xyz):
        raise ValueError("Empty scene after pruning")


def prepare_stage(model, tag, out, cfg):
    from blockwise.rendering.backend import load_model

    if tag == "fusion":
        merge_gaussians(model, cfg.fusion_prune, load_model(out / "detail.ply"))
    elif tag == "refine":
        merge_gaussians(model, cfg.refine_prune)
    elif tag == "dense":
        merge_gaussians(model, cfg.dense_prune)
