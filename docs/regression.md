# Reconstruction regression checks

The reference checkout was [ea29e30](https://github.com/yyyykf/blockwise-3dgs/tree/ea29e3045d04573ad8584bbd9aa59957a9beb8de). These checks cover the code reorganization. The [published scene benchmarks](results.md) have a different resolution, camera count and evaluation protocol.

## Reproduce the small run

After [setup](setup.md), run these commands from the repository root. Use a local copy of Mip-NeRF 360 flowers with original images, COLMAP poses and initial points. The helper selects the first 16 registered images in filename order, divides both image dimensions by 16 and rescales intrinsics. It retains the initial cloud. Use new directories for the generated fixture and the training run.

```bash
python -m unittest -q
python -m blockwise.check
python -m benchmarks.make_fixture data/mip360/flowers data/fixture
python run.py --scene data/fixture --out runs/fixture --cell 4 --axes xy --hold 8 --plan-only
python train.py --scene data/fixture --out runs/fixture --cell 4 --axes xy --hold 8
python render.py --run runs/fixture --split test
python evaluate.py --run runs/fixture
python verify_results.py
```

The combined `run.py` command without `--plan-only` can also train and evaluate. Training uses 14 views. The two blocks have eight and six primary cameras respectively, and each receives all 14 training cameras with overlap. Indices 0 and 8 are held out. Both local jobs use 18,000 steps. The outdoor preset runs all seven global stages.

## Fixed inputs

- The fixed-grid manifest matched the reference byte for byte. The automatic grid also matched for the full flowers scene with `--images images_4 --cell 0 --profile mip360 --plan-only`. Only planning was tested on the full scene.
- With the same local and native PLYs, core extraction returned 36,751 points. Recovery added 73,498 points after removing four near cameras. The 110,249 rows of `detail.ply` were identical after sorting by XYZ. Their file order differed in 50 positions. Repeating the reference code also changed row order. Merging identical ordered inputs produced byte-identical PLYs.
- On fixed tensors, exposure estimates, all seven losses and their image gradients matched exactly. With fixed gradient sums, counts, model and seed, all five stages that split Gaussians produced byte-identical PLYs.
- Instrumented training loops with a simulated renderer and optimizer matched on camera order, learning rates, stage transitions and split calls. The check covered the full profile with 14 cameras and the scaled Mip-NeRF 360 profile with 91 cameras.
- Re-evaluating the reference PLY reproduced `metrics.json` and `preview.png` byte for byte. On both new runs the exported test render matched the rendered half of the preview. All PLY fields were finite and the per-view scores reproduced the reported means.

## Independent training runs

Each row uses fresh local and global training. The runs used the same images and holdout. The reference repeat and both refactored runs used the same RTX 4090 and Conda environment. The two refactored runs used separate commands and the combined command respectively.

| Run | View 0 PSNR | View 8 PSNR | Mean PSNR ↑ | SSIM ↑ | VGG LPIPS ↓ | Gaussians |
|---|---:|---:|---:|---:|---:|---:|
| Earlier integration check | 13.9516 | 17.6680 | 15.8098 | 0.40379 | 0.36636 | 1,252,613 |
| Reference checkout | 14.4007 | 17.7965 | 16.0986 | 0.40808 | 0.35292 | 1,261,545 |
| Reference checkout, same-GPU repeat | 14.3692 | 16.8841 | 15.6266 | 0.39666 | 0.36431 | 1,257,007 |
| Refactored, separate commands | 14.2454 | 17.4844 | 15.8649 | 0.40622 | 0.35955 | 1,255,126 |
| Refactored, combined command | 14.7074 | 16.6638 | 15.6856 | 0.39948 | 0.37172 | 1,255,063 |

Both new PSNR averages fell within the range observed across the two reference checkout runs. The combined run gained 0.31 dB on view 0 and lost 1.13 dB on view 8 relative to the reference checkout. Independent training did not reproduce identical models. The fixed-input checks establish agreement for the operations tested. Two held-out images cannot establish scene-wide quality equivalence. The 38 runs and 6,271 per-view records checked by `verify_results.py` are historical measurements.
