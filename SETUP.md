# Environment setup

## GPU setup

Install CUDA-enabled PyTorch and matching torchvision, CUDA toolkit and C++ compiler. Use separate Python environments for the two upstream projects because both provide a module named `diff_gaussian_rasterization`. Run these commands from this repository in the Mini-Splatting2 environment. Use trusted upstream sources. Upstream config loading evaluates Python expressions.

```bash
mkdir -p external
export MINI_ROOT="$PWD/external/mini-splatting2"
git clone https://github.com/fatPeter/mini-splatting2.git "$MINI_ROOT"
git -C "$MINI_ROOT" checkout 5ec9202c2db7d900728bfc09733e85467cff885e
git -C "$MINI_ROOT" submodule update --init --recursive
python -m pip install numpy plyfile "Pillow>=9.1" tqdm open3d
python prepare_ms.py "$MINI_ROOT" external/ms-build
python -m pip install --no-build-isolation "$MINI_ROOT/submodules/simple-knn" \
  "$MINI_ROOT/submodules/fused-ssim" "$MINI_ROOT/submodules/diff-gaussian-rasterization" external/ms-build
python run.py --help
```

`prepare_ms.py` creates a fresh build tree for the MS extension. It guards invalid tile indices and skips backward for empty tiles. It leaves the checkout untouched. The same guards apply to both the Mini-Splatting2 baseline and local jobs. The benchmark environment uses Python 3.11 and PyTorch 2.9.1+cu126 for these steps. Preinstall the VGG16 and LPIPS VGG weights in the Torch Hub cache for offline evaluation. Otherwise torchvision and the upstream LPIPS implementation may download them on first use.

For the optional 3DGS baseline, set `GS_PYTHON` to the Python executable in your **separate** 3DGS environment. Install compatible PyTorch and torchvision there first. The experiment uses Python 3.8 and PyTorch 2.4.1+cu118 for this subprocess.

```bash
export GS_ROOT="$PWD/external/gaussian-splatting"
git clone https://github.com/graphdeco-inria/gaussian-splatting.git "$GS_ROOT"
git -C "$GS_ROOT" checkout 54c035f7834b564019656c3e3fcc3646292f727d
git -C "$GS_ROOT" submodule update --init --recursive -- submodules
"$GS_PYTHON" -m pip install 'numpy<2' tqdm plyfile Pillow opencv-python
"$GS_PYTHON" -m pip install --no-build-isolation "$GS_ROOT/submodules/simple-knn" \
  "$GS_ROOT/submodules/fused-ssim" "$GS_ROOT/submodules/diff-gaussian-rasterization"
```

## Baseline checks

Set `GS_PYTHON` to an absolute path before running the 3DGS install commands above. Keep `MINI_ROOT` set for every evaluation, including original 3DGS. The evaluation process reads all PLYs using the same renderer. Run `python baseline_storage.py check` in the Mini-Splatting2 environment to verify packing, pruning and cloning on synthetic Boolean masks.

## References

- Kerbl et al., [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/).
- Fang and Wang, [Mini-Splatting2](https://arxiv.org/abs/2411.12788).
- Schönberger and Frahm, [COLMAP](https://colmap.github.io/bibliography.html).
- Barron et al., [Mip-NeRF 360](https://jonbarron.info/mipnerf360/).
- Kerbl et al., [A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets](https://github.com/graphdeco-inria/hierarchical-3d-gaussians) (SmallCity).
- [Uni10K dataset and source files](https://huggingface.co/datasets/mattia-durso/Uni10K).
- Zhang et al., [LPIPS](https://github.com/richzhang/PerceptualSimilarity).

## Distribution

The authors have not selected a license for this project yet. Third-party code, data and weights remain under their own terms. Review [Graphdeco](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md), [Mini-Splatting2](https://github.com/fatPeter/mini-splatting2/blob/main/LICENSE), and the [MS rasterizer](https://github.com/fatPeter/mini-splatting2/blob/main/submodules/diff-gaussian-rasterization_ms/LICENSE.md) before use or redistribution. The rasterizer includes non-commercial restrictions.
