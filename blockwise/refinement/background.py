"""Fit a calibrated background for holes, then bake a fixed sphere into the PLY."""

import math, random, torch
from blockwise.rendering.views import Views
from blockwise.rendering.ply import PARAMETER_KEYS
from blockwise.training.losses import objective
from blockwise.rendering.backend import SparseGaussianAdam
import json


@torch.no_grad()
def append_shell(s, v, m, level, n):
    centers = torch.stack([v.get(i)[0].camera_center for i in s.train])
    c = centers.mean(0)
    radius = max(
        float((centers - c).norm(dim=1).amax()) * 4,
        float(torch.quantile((m._xyz - c).norm(dim=1), 0.999)) * 2,
    )
    j = torch.arange(n, device=c.device)
    z = 1 - 2 * (j + 0.5) / n
    a = j * (math.pi * (3 - math.sqrt(5)))
    d = torch.sqrt(1 - z * z)
    xyz = c + radius * torch.stack([d * a.cos(), d * a.sin(), z], 1)
    for k in PARAMETER_KEYS:
        param = getattr(m, k)
        tail = param.new_zeros((n,) + param.shape[1:])
        if k == "_xyz":
            tail.copy_(xyz)
        if k == "_features_dc":
            tail.copy_((level - 0.5) / 0.28209479177387814)
        if k == "_opacity":
            tail.fill_(2.5)
        if k == "_rotation":
            tail[:, 0] = 1
        if k == "_scaling":
            tail.fill_(math.log(radius * 0.036))
        setattr(m, k, torch.nn.Parameter(torch.cat([param.detach(), tail])))
    return dict(count=n, radius=radius, center=c.tolist(), rgb=level.tolist())


def optimize_background_shell(s, m, cfg, seed):
    v = Views(s)
    level = (
        torch.stack([v.get(i)[1][:, ::16, ::16].mean((1, 2)) for i in s.train]).mean(0)
        * cfg.brightness
    )
    v.bg = level.contiguous()
    params = [m._features_dc, m._features_rest, m._opacity]
    for k in ("_xyz", "_scaling", "_rotation"):
        getattr(m, k).requires_grad_(False)
    opt = SparseGaussianAdam([dict(params=[p]) for p in params], lr=0.0, eps=1e-15)
    rng = random.Random(seed)
    for epoch in range(cfg.passes):
        for g, lr in zip(opt.param_groups, (0.002, 0.0006, 0.008)):
            g["lr"] = lr * 0.1 ** (epoch / max(1, cfg.passes - 1))
        order = s.train.copy()
        rng.shuffle(order)
        total = torch.zeros((), device=level.device)
        for i in order:
            pkg, t = v.draw(m, i)
            loss = objective(pkg["render"], t, "polish")
            loss.backward()
            total += loss.detach()
            opt.step(pkg["visibility_filter"], len(m._xyz))
            opt.zero_grad(set_to_none=True)
        print(
            "background", epoch + 1, cfg.passes, float(total) / len(order), flush=True
        )
    shell = append_shell(s, v, m, level, cfg.count)
    (s.out / "shell.json").write_text(json.dumps(shell, indent=2))
