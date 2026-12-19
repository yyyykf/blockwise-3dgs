"""A single renderer for local training, global fitting and all evaluations."""

import math
import sys
from types import SimpleNamespace
from collections import OrderedDict
import numpy as np
from PIL import Image
import torch
from run import root

repo = root("MINI_ROOT")
sys.path[:0] = [str(repo), str(repo / ".pydeps")]
from gaussian_renderer import render
from utils.loss_utils import ssim as ssim
from lpipsPyTorch import lpips as lpips
from scene.gaussian_model import GaussianModel
from utils.graphics_utils import getProjectionMatrix, getWorld2View2

PIPE = SimpleNamespace(
    debug=False, compute_cov3D_python=False, convert_SHs_python=False
)


class Views:
    def __init__(self, scene, div=1, cache_gib=6):
        self.s = scene
        self.div = div
        self.cache = OrderedDict()
        self.cameras = {}
        self.limit = cache_gib * 1024**3
        self.used = 0
        self.bg = torch.zeros(3, device="cuda")

    def get(self, i):
        if i not in self.cache:
            with Image.open(self.s.images / self.s.names[i]) as im:
                im = im.convert("RGB")
                if self.div != 1:
                    im = im.resize(tuple(round(x / self.div) for x in im.size))
                data = torch.from_numpy(np.array(im)).permute(2, 0, 1).contiguous()
            while self.cache and self.used + data.numel() > self.limit:
                self.used -= self.cache.popitem(last=False)[1].numel()
            self.cache[i] = data
            self.used += data.numel()
        self.cache.move_to_end(i)
        gt = self.cache[i].cuda().float() / 255.0
        if i not in self.cameras:
            p = self.s.poses[i]
            w, h, fx, fy = p[:4]
            x, y = 2 * math.atan(w / 2 / fx), 2 * math.atan(h / 2 / fy)
            W = torch.tensor(getWorld2View2(p[6:15].reshape(3, 3).T, p[15:])).T.cuda()
            P = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=x, fovY=y).T.cuda()
            self.cameras[i] = SimpleNamespace(
                image_height=gt.shape[1],
                image_width=gt.shape[2],
                FoVx=x,
                FoVy=y,
                world_view_transform=W,
                full_proj_transform=W @ P,
                camera_center=W.inverse()[3, :3],
            )
        return self.cameras[i], gt

    def draw(self, m, i):
        cam, target = self.get(i)
        return render(cam, m, PIPE, self.bg), target


def load(path):
    model = GaussianModel(3)
    model.load_ply(str(path))
    return model
