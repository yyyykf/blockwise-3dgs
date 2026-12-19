"""Epoch-based optimization for the global scene and merged Gaussians."""

import json, math, random
from types import SimpleNamespace
import numpy as np
import torch
from plyfile import PlyData, PlyElement
from blockwise.pipeline import voxel
from blockwise.rendering import Views, GaussianModel, load
from utils.general_utils import build_rotation
from diff_gaussian_rasterization_ms import SparseGaussianAdam
from fused_ssim import fused_ssim

keys = ["_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation"]


def write(m, path):
    with torch.no_grad():
        n = len(m._xyz)
        dt = np.dtype([(a, "<f4") for a in m.construct_list_of_attributes()])
        buf = np.empty(n, dtype=dt)
        for j in range(0, n, 100000):
            ids = slice(j, j + 100000)
            xyz, dc, rest, op, sc, rot = [getattr(m, k)[ids] for k in keys]
            arr = torch.cat(
                [
                    xyz,
                    torch.zeros_like(xyz),
                    dc.flatten(1),
                    rest.transpose(1, 2).flatten(1),
                    op,
                    sc,
                    rot,
                ],
                1,
            )
            if not torch.isfinite(arr).all():
                raise FloatingPointError("Non-finite Gaussian")
            buf[ids] = arr.cpu().numpy().view(dt).ravel()
        tmp = path.with_suffix(".tmp")
        PlyData([PlyElement.describe(buf, "vertex")]).write(str(tmp))
        tmp.replace(path)


# Per-parameter initial learning rates and end/start ratios, in keys order.
RATES = {
    "fresh": (
        [0.00065, 0.004, 0.00033, 0.032, 0.004, 0.0008],
        [0.04, 0.33, 0.4, 0.2, 0.3, 0.3],
    ),
    "native": (
        [0.00016, 0.002, 0.0002, 0.015, 0.002, 0.00045],
        [0.08, 0.25, 0.35, 0.3, 0.25, 0.35],
    ),
    "unified": (
        [0.000105, 0.0018, 0.0003, 0.011, 0.0019, 0.0004],
        [0.12, 0.25, 0.3, 0.25, 0.24, 0.25],
    ),
    "refine": (
        [0.000095, 0.0019, 0.00135, 0.014, 0.00245, 0.00065],
        [0.1, 0.14, 0.12, 0.16, 0.15, 0.15],
    ),
    "dense": (
        [0.00007, 0.0015, 0.0018, 0.011, 0.0017, 0.0005],
        [0.08, 0.14, 0.09, 0.16, 0.15, 0.15],
    ),
}
RATES["fusion"] = RATES["native"]


@torch.no_grad()
def initialize(s, unit):
    xyz = s.points["xyz"]
    ix = np.unique(voxel(xyz, 0.047 * unit), return_index=True)[1]
    m = GaussianModel(3)
    m.create_from_pcd(
        SimpleNamespace(
            points=xyz[ix].astype("f"), colors=s.points["rgb"][ix].astype("f") / 255
        ),
        1.0,
    )
    m.active_sh_degree = 3
    m._scaling.clamp_(max=math.log(1.5 * unit))
    return m


@torch.no_grad()
def prune(m, threshold, detail=None):
    keep = m.get_opacity[:, 0] > threshold
    for k in keys:
        v = getattr(m, k)[keep]
        if detail is not None:
            v = torch.cat([v, getattr(detail, k)])
        setattr(m, k, torch.nn.Parameter(v.contiguous()))
    if not len(m._xyz):
        raise ValueError("Empty scene after pruning")


@torch.no_grad()
def split(m, sums, counts, tag, cap, unit):
    n = len(m._xyz)
    score = sums / counts.clamp_min(1).pow(
        {"refine": 0.78, "dense": 0.88}.get(tag, 0.65)
    )
    valid = (
        (counts >= 4)
        & (m.get_opacity[:, 0] > 0.02)
        & (m.get_scaling.amax(1) > 0.002 * unit)
    )
    fresh = tag == "fresh"
    num = min(int(n * (0.38 if fresh else 0.24)), int(valid.sum()), cap - n)
    if num <= 0:
        return
    pick = score.masked_fill(~valid, -1).topk(num).indices
    scales = m.get_scaling[pick]
    offsets = torch.randn_like(scales) * scales * (0.43 if fresh else 0.35)
    off = (build_rotation(m._rotation[pick]) @ offsets.unsqueeze(-1)).squeeze(-1)
    m._scaling[pick] -= math.log(1.34 if fresh else 1.23)
    alpha = 1 - (1 - m.get_opacity[pick]).clamp_min(1e-6).pow(0.65)
    m._opacity[pick] = torch.logit(alpha.clamp(0.001, 0.999))
    for k in keys:
        v = getattr(m, k)
        setattr(m, k, torch.nn.Parameter(torch.cat([v, v[pick]], 0).contiguous()))
    m._xyz[pick] += off
    m._xyz[n:] -= off


@torch.no_grad()
def response(p, target):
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


def objective(p, target, tag):
    if tag == "fresh":
        gain, bias = response(p, target)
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


@torch.no_grad()
def weak_views(views, m, ids):
    weak = []
    for i in ids:
        pkg, gt = views.draw(m, i)
        if float((pkg["render"].clamp(0, 1) - gt).square().mean()) > 10 ** (-2.05):
            weak.append(i)
    return weak


def train(s, m, unit, tag, epochs, milestones, cap, div):
    rng = random.Random(317)
    torch.manual_seed(317)
    views = Views(s, div)
    opt = None
    weak = weak_views(views, m, s.train) if tag == "dense" else []
    if tag == "dense":
        (s.out / "weak.json").write_text(json.dumps(weak))
    start, decay = RATES[tag]
    for epoch in range(1, epochs + 1):
        n = len(m._xyz)
        fraction = (epoch - 1) / max(epochs - 1, 1)
        if opt is None:
            opt = SparseGaussianAdam(
                [dict(params=[getattr(m, k)]) for k in keys], lr=0.0, eps=1e-15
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
            split(m, sums, counts, tag, cap, unit)
            del sums, counts
            torch.cuda.empty_cache()


def fit(
    s,
    unit,
    profile,
    layout,
    feedback,
    local_steps,
    camera_guard=False,
    polish="none",
    band3=1.0,
    preserve_mean=False,
    indoor_shell=False,
):
    # stage, passes, growth passes, growth ceiling, resolution divisor
    schedule = [
        ("fresh", 16, [3, 6, 10], 2400000, 2),
        ("native", 12, [2, 5, 9], 4000000, 1),
        ("fusion", 16, [], 0, 2),
        ("unified", 6, [], 0, 1),
        ("refine", 28, [1, 4, 8], 8300000, 1),
        ("dense", 36, [1, 5, 9], 11300000, 1),
    ]
    if polish != "none":
        RATES["polish"] = (
            [0.000035, 0.00085, 0.00065, 0.007, 0.0011, 0.00030],
            [0.10, 0.10, 0.12, 0.15, 0.15, 0.15],
        )
        schedule.append(
            ("polish", 18, [1, 5] if polish == "split" else [], 11300000, 1)
        )
    last = schedule[-1][0]
    previous = None
    for tag, epochs, milestones, cap, div in schedule:
        dest = s.out / (
            "final.ply" if tag == last and not indoor_shell else tag + ".ply"
        )
        if not dest.exists():
            if tag == "fusion" and feedback and not (s.out / "detail.ply").exists():
                from blockwise.training.rescue import rescue

                paths = [
                    s.out
                    / "locals"
                    / b["tag"]
                    / f"model/point_cloud/iteration_{local_steps}/point_cloud.ply"
                    for b in layout["blocks"]
                ]
                rescue(s, layout, paths, feedback, camera_guard)
                torch.cuda.empty_cache()
            if previous is None:
                torch.manual_seed(317)
            m = initialize(s, unit) if previous is None else load(previous)
            if tag == "fusion":
                prune(m, 0.012, load(s.out / "detail.ply"))
            if tag == "refine":
                prune(m, 0.012)
            if tag == "dense":
                prune(m, 0.02)
            if profile == "mip360":
                # More passes for a small camera set, keep the growth schedule proportional.
                factor = max(1, 180 / len(s.train))
                epochs = round(epochs * factor)
                milestones = [round(ep * factor) for ep in milestones]
            train(s, m, unit, tag, epochs, milestones, cap, div)
            if tag == last and preserve_mean:
                from blockwise.training.angular import conserve

                conserve(s, m)
            elif tag == last and band3 != 1:
                with torch.no_grad():
                    assert m._features_rest.shape[1:] == (15, 3)
                    m._features_rest[:, 8:] *= band3
            write(m, dest)
            del m
            torch.cuda.empty_cache()
        previous = dest
    if indoor_shell:
        from blockwise.training.background import complete

        m = load(previous)
        complete(s, m)
        previous = s.out / "final.ply"
        write(m, previous)
    return previous
