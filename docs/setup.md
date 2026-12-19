# Environment setup

The repository includes the training and rendering sources, CUDA kernels, GLM headers, evaluation code and baseline trainers. A GitHub source ZIP works too. No additional Git checkouts, submodules or project path variables are needed. Install the Python packages and compile the extensions on the machine that will use them.

## GPU setup

The reference build targets Linux x86-64, an NVIDIA GPU, Python 3.11, PyTorch 2.9.1 with CUDA 12.6, torchvision 0.24.1 and a compatible C++ compiler. The NVIDIA driver and CUDA toolkit including `nvcc` must already be installed. PyTorch wheels alone do not supply the compiler.

From the repository root, create a dedicated environment and build locally.

```bash
conda env create -f environment.yml
conda activate blockwise-3dgs
nvidia-smi
nvcc --version
bash scripts/setup.sh
```

Without Conda, use `python3.11 -m venv .venv` followed by `source .venv/bin/activate` and run the same setup script. The [installer](../scripts/setup.sh) installs the [PyTorch CUDA 12.6 wheels](https://pytorch.org/get-started/previous-versions/), installs [Python dependencies](../requirements.txt), runs the [local build](../scripts/build.sh) and checks both backends on the GPU. The initial package installation needs access to the package indexes or a local mirror.

If you have multiple CUDA toolkits, select the matching one before running the installer.

```bash
# Example for a system with this toolkit location.
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
```

### Build in an existing environment

If PyTorch and torchvision are already installed, use the following steps. With all dependencies already installed, start at the build command for an offline build.

```bash
python -m pip install -r requirements.txt
bash scripts/build.sh
python -m blockwise.check
python -m unittest -v
python -m blockwise.baseline_storage check
python verify_results.py
```

- The build produces five local extensions. Two renderer variants share a Python module name. The [runtime](../blockwise/runtime.py) keeps them in separate directories and starts each trainer in its own process. Avoid installing these extensions globally.
- The GPU check verifies the actual module paths and exercises CUDA nearest-neighbor search and fused SSIM backward. The unit tests also check the camera split, legacy resume and backend isolation.
- Set `MAX_JOBS=2` to reduce compilation memory. To compile without a visible GPU, set `TORCH_CUDA_ARCH_LIST` to the target compute capability and run `bash scripts/build.sh`. Run the GPU check on the target machine.
- Compiled binaries are local build products. Rebuild in a fresh checkout when changing Python, PyTorch or the target GPU architecture.

## CPU planning

Planning requires only Python 3.10+, NumPy, Pillow and plyfile. Run this in the project root with your own registered [COLMAP scene](../README.md#2-prepare-your-photos-and-camera-poses).

```bash
python -m pip install numpy plyfile 'Pillow>=9.1'
python run.py --scene data/site --out runs/site --cell 4 --axes xy --hold 8 --plan-only
```

After GPU setup, remove `--plan-only` to train from the same plan. Use a new output directory if you change the grid, split, training configuration or evaluation mode.

## Offline training and evaluation

Reconstruction uses the included sources and your images, poses and initial point cloud. It needs no pretrained model. Use `--hold 0` to train on all photos, or `--train-only` to defer evaluation while keeping a test split.

```bash
# Train, save the PLY and evaluate PSNR and SSIM without any weight downloads.
python run.py --scene data/site --out runs/site-offline --hold 8 --skip-lpips
```

Full evaluation additionally computes VGG LPIPS. The first use may download VGG16 and LPIPS weights. For offline use, place `vgg16-397923af.pth` and `vgg.pth` in the `checkpoints` directory under `torch.hub.get_dir()`. These weights are not part of the repository. Keep LPIPS enabled when reproducing the full [benchmark tables](results.md).

## Standalone validation

See the [refactoring regression report](regression.md) for the two-block test, fixed-input comparisons and repeat runs.

We compiled all five extensions from the bundled sources on Linux with Python 3.11, PyTorch 2.9.1+cu126, CUDA Toolkit 12.6, GCC 10.5 and an RTX 4090. We used an existing Python environment with the project path variables cleared. The backend check verified that each compiled module came from the local checkout.

For an end-to-end check we used 16 downsampled images from Mip-NeRF 360 flowers with 14 training and two held-out views. We tested two local jobs at 18,000 steps each, detail recovery, fusion, a single exported PLY and full evaluation. A separate automatic-grid run also completed with `--skip-lpips`. The two compact baseline trainers each completed a five-step PLY export check. These small tests verify integration only. The [published benchmarks](results.md) use the original evaluation protocol.

## Distribution

The bundled components retain their own licenses, including the Gaussian-Splatting non-commercial research and evaluation terms. Read the [component list, revisions and modifications](../THIRD_PARTY.md) before redistribution. No additional license has been selected for the original Blockwise code. Datasets, trained reconstructions and pretrained weights are excluded.
