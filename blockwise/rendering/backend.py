"""All CUDA bindings and upstream imports enter through this module."""

from types import SimpleNamespace
from blockwise.runtime import activate_renderer

activate_renderer()
from gaussian_renderer import render as render, render_simp as render_simp
from utils.loss_utils import ssim as ssim
from lpipsPyTorch import lpips as lpips
from scene.gaussian_model import GaussianModel as GaussianModel
from utils.graphics_utils import (
    getProjectionMatrix as getProjectionMatrix,
    getWorld2View2 as getWorld2View2,
)
from utils.sh_utils import C0 as C0, eval_sh as eval_sh
from utils.general_utils import build_rotation as build_rotation
from diff_gaussian_rasterization_ms import SparseGaussianAdam as SparseGaussianAdam
from fused_ssim import fused_ssim as fused_ssim

PIPE = SimpleNamespace(
    debug=False, compute_cov3D_python=False, convert_SHs_python=False
)


def load_model(path):
    model = GaussianModel(3)
    model.load_ply(str(path))
    return model
