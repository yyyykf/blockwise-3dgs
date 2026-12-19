"""Reduce extrapolation of the highest SH band while retaining observed mean color."""

import torch
from blockwise.rendering import Views, PIPE
from gaussian_renderer import render_simp
from utils.sh_utils import C0, eval_sh


@torch.no_grad()
def conserve(s, m):
    view = Views(s)
    denom = torch.zeros_like(m._opacity)
    num = torch.zeros_like(m._xyz)
    for i in s.train:
        cam, _ = view.get(i)
        weight = render_simp(cam, m, PIPE, view.bg)["accum_weights"].flatten()
        ix = torch.where(weight > 0.05)[0]
        for subset in ix.split(262144):
            direction = torch.nn.functional.normalize(
                m._xyz[subset] - cam.camera_center, dim=-1
            )
            sh = direction.new_zeros((len(subset), 3, 16))
            sh[:, :, 9:] = m._features_rest[subset, 8:].transpose(1, 2)
            w = weight[subset, None].clamp(max=8)
            num[subset] += eval_sh(3, sh, direction) * w
            denom[subset] += w
    m._features_rest[:, 8:] *= 0.75
    m._features_dc[:, 0] += (0.25 / C0) * num / denom.clamp_min(1e-6)
    print(
        "Gaussians without significant train contribution",
        int((denom == 0).sum()),
        flush=True,
    )
