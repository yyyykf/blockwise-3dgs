"""Initialize a global scene and optimize a single stage in complete camera passes."""

import math, json, random
from types import SimpleNamespace
import torch
import numpy as np
from blockwise.rendering.backend import GaussianModel, SparseGaussianAdam
from blockwise.rendering.ply import PARAMETER_KEYS
from blockwise.rendering.views import Views
from blockwise.utils.spatial import voxel
from .losses import objective
from .densification import split_gaussians


@torch.no_grad()
def initialize_global_model(s, unit, cfg):
    xyz = s.points["xyz"]
    ix = np.unique(voxel(xyz, cfg.initial_voxel * unit), return_index=True)[1]
    m = GaussianModel(3)
    m.create_from_pcd(
        SimpleNamespace(
            points=xyz[ix].astype("f"), colors=s.points["rgb"][ix].astype("f") / 255
        ),
        1.0,
    )
    m.active_sh_degree = 3
    m._scaling.clamp_(max=math.log(cfg.max_initial_scale * unit))
    return m


@torch.no_grad()
def weak_views(views, m, ids, threshold_db):
    weak = []
    for i in ids:
        pkg, gt = views.draw(m, i)
        if float((pkg["render"].clamp(0, 1) - gt).square().mean()) > 10 ** (
            -threshold_db / 10
        ):
            weak.append(i)
    return weak


def train_stage(s, m, unit, tag, stage, settings):
    epochs, milestones, cap, div = (
        stage.passes,
        stage.split_after,
        stage.cap,
        stage.resolution_divisor,
    )
    rng = random.Random(settings.training.seed)
    torch.manual_seed(settings.training.seed)
    views = Views(s, div)
    opt = None
    weak = (
        weak_views(views, m, s.train, settings.training.weak_psnr)
        if tag == "dense"
        else []
    )
    if tag == "dense":
        (s.out / "weak.json").write_text(json.dumps(weak))
    start, decay = stage.learning_rates, stage.decay
    for epoch in range(1, epochs + 1):
        n = len(m._xyz)
        fraction = (epoch - 1) / max(epochs - 1, 1)
        if opt is None:
            opt = SparseGaussianAdam(
                [dict(params=[getattr(m, k)]) for k in PARAMETER_KEYS],
                lr=0.0,
                eps=1e-15,
            )
        for j, group in enumerate(opt.param_groups):
            group["lr"] = start[j] * decay[j] ** fraction * (unit if j == 0 else 1.0)
        grow = epoch in milestones and n < cap
        if grow:
            sums = torch.zeros(n, device="cuda")
            counts = torch.zeros_like(sums)
        order = s.train.copy()
        if 1 < epoch <= epochs - 4:
            order.extend(weak)
        rng.shuffle(order)
        total = torch.zeros((), device="cuda")
        for i in order:
            pkg, gt = views.draw(m, i)
            loss = objective(pkg["render"], gt, tag)
            loss.backward()
            with torch.no_grad():
                total += loss.detach()
                if pkg["viewspace_points"].grad is None:
                    opt.zero_grad(set_to_none=True)
                    continue
                if grow:
                    grad = pkg["viewspace_points"].grad[:, :2].norm(dim=-1)
                    sums += grad
                    counts += grad > 1e-10
                    del grad
                opt.step(pkg["visibility_filter"], n)
                opt.zero_grad(set_to_none=True)
            del pkg, loss
        if not torch.isfinite(total):
            raise FloatingPointError(tag)
        print(tag, epoch, epochs, n, len(order), float(total) / len(order), flush=True)
        if grow:
            opt = None
            split_gaussians(m, sums, counts, tag, cap, unit, settings.densification)
            del sums, counts
            torch.cuda.empty_cache()
