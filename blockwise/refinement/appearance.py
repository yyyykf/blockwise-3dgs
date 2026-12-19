"""Reduce extrapolation of the highest SH band while retaining observed mean color."""

import torch
from blockwise.rendering.views import Views
from blockwise.rendering.backend import PIPE, render_simp, C0, eval_sh


@torch.no_grad()
def preserve_mean_appearance(s, m, attenuation):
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
    m._features_rest[:, 8:] *= attenuation
    m._features_dc[:, 0] += ((1.0 - attenuation) / C0) * num / denom.clamp_min(1e-6)
    print(
        "Gaussians without significant train contribution",
        int((denom == 0).sum()),
        flush=True,
    )


@torch.no_grad()
def finish_appearance(scene, model, band3, preserve_mean):
    if preserve_mean:
        preserve_mean_appearance(scene, model, band3)
    elif band3 != 1:
        assert model._features_rest.shape[1:] == (15, 3)
        model._features_rest[:, 8:] *= band3
