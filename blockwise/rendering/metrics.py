"""Evaluate a serialized PLY on test views only. No GT fitting or block selection."""

import json, math, statistics
import torch
from PIL import Image
from .views import Views
from .backend import load_model, ssim, lpips


@torch.no_grad()
def evaluate(scene, path, *, use_lpips=True):
    m = load_model(path)
    views = Views(scene)
    rows = []
    for i in scene.test:
        pkg, gt = views.draw(m, i)
        p = pkg["render"].clamp(0, 1).contiguous()
        psnr = -10 * math.log10(max(float((p - gt).square().mean()), 1e-12))
        rows.append(
            dict(
                name=scene.names[i],
                psnr=psnr,
                ssim=float(ssim(p[None], gt[None])),
            )
        )
        if use_lpips:
            rows[-1]["lpips"] = float(lpips(p[None], gt[None], net_type="vgg"))
        if len(rows) == 1:
            arr = (
                (torch.cat([gt, p], 2).permute(1, 2, 0) * 255)
                .round()
                .byte()
                .cpu()
                .numpy()
            )
            Image.fromarray(arr).save(scene.out / "preview.png")
    metrics = ("psnr", "ssim", "lpips") if use_lpips else ("psnr", "ssim")
    result = {k: statistics.mean(r[k] for r in rows) for k in metrics}
    result.update(
        gaussians=len(m._xyz),
        train=len(scene.train),
        test=len(rows),
        seconds=float((scene.out / "elapsed.txt").read_text()),
    )
    print(result, flush=True)
    tmp = scene.out / "metrics.tmp"
    tmp.write_text(json.dumps(dict(result, views=rows), allow_nan=False, indent=2))
    tmp.replace(scene.out / "metrics.json")
