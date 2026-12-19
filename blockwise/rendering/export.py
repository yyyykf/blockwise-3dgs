"""Save RGB renders and preserve the correspondence to COLMAP image names."""

import json
import torch
from PIL import Image
from .backend import load_model
from .views import Views


@torch.no_grad()
def render_views(scene, path, ids, out):
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(path)
    views = Views(scene)
    names = {}
    for i in ids:
        package, _ = views.draw(model, i)
        rgb = package["render"].clamp(0, 1)
        pixels = (rgb.permute(1, 2, 0) * 255).round().byte().cpu().numpy()
        filename = f"{i:08d}.png"
        Image.fromarray(pixels).save(out / filename)
        names[filename] = scene.names[i]
    (out / "views.json").write_text(json.dumps(names, indent=2))
    print("Rendered", len(names), "views to", out)
