# Blockwise 3DGS · Large-scale 3D Gaussian Splatting from thousands of photos

**English** · [简体中文 · 大场景 3DGS 分块训练与高斯致密化](README.zh-CN.md) · [Project page & interactive comparison](https://yyyykf.github.io/blockwise-3dgs/)

[Blockwise training](https://yyyykf.github.io/blockwise-3dgs/guides/blockwise-training/) · [Densification calculator](https://yyyykf.github.io/blockwise-3dgs/guides/densification/) · [Training with Thousands of Photos](https://yyyykf.github.io/blockwise-3dgs/guides/5000-photos/)

## Why do more photos still give you blurry renders?

You photographed an entire street, registered thousands of images in COLMAP and ran the original 3DGS code. The buildings look good from some angles, but nearby cars blur into the road. **Are 30,000 training steps enough? How often should you densify when your capture grows from one building to a whole neighborhood?**

At one image per step, 30,000 steps give each of 100 photos **300 visits** on average. With 5,000 photos, that drops to **just six**. If you densify every 100 steps, at most **2%** of your photos can contribute between splits. An entire storefront may go unseen.

**Blockwise 3DGS** uses blockwise training for large-scale scene reconstruction. It groups overlapping COLMAP views, trains a Mini-Splatting2 model for each group and schedules global Gaussian densification by full passes through the training photos. Multi-view fusion recovers details across block boundaries and exports **one standard 3DGS PLY**.

| Original 3DGS | Blockwise 3DGS |
| :---: | :---: |
| [<img src="results/smallcity/pass4_0461-3dgs.png" alt="White car at the curb rendered by 3DGS" width="440">](results/smallcity/pass4_0461-3dgs.png) | [<img src="results/smallcity/pass4_0461-blockwise.png" alt="White car at the curb rendered by Blockwise 3DGS" width="440">](results/smallcity/pass4_0461-blockwise.png) |
| 21.02 dB | 26.95 dB |

**SmallCity · `pass4_0461` · +5.93 dB PSNR.** Compare the side mirror, front wheel and pavement in the lower right. This is a selected held-out view. The mean gain over all 728 views was **+2.224 dB**, with more training and a larger model. [More comparisons and a failure case](#smallcity-render-comparisons)

[Method](#how-it-works) · [Training steps and densification](#training-steps-and-densification) · [Quick start](#how-to-use-it) · [Results](#benchmark-results) · [References](#references) · [BibTeX](references.bib)

## How it works

1. **Group photos by what they see.** Project the initial point cloud into each training camera. Combine visible coverage with camera position to assign a primary block and add overlapping views. When a cell exceeds the default 150-photo budget, split the work into more jobs. Every training photo keeps a primary assignment.
2. **Train each block with context.** Each [Mini-Splatting2](https://arxiv.org/abs/2411.12788v1) job runs for 18,000 steps with a margin of 1.25 cell widths on each side. A full 150-photo job gets about 120 updates per photo on average.
3. **Schedule global splits by camera coverage.** A separate model trains on the whole scene. Each base pass visits every training view in shuffled order. In the first stage of the full schedule, the model collects gradients during passes 3, 6 and 10 and can split Gaussians at the end of each of those passes. Larger photo sets therefore get more steps between splits.
4. **Multi-view detail recovery.** A hard crop can cut off a car that one block reconstructed well. Keeping everything can introduce floaters. We compare local and global renders against patches in the training photos. A Gaussian outside its block can survive if the local model consistently fits those patches better across views. We remove duplicates and reject extra points too close to training cameras.
5. **Refine one scene.** Merge the selected Gaussians at reduced opacity, refine the combined model and revisit weak training views. The exported PLY works in a standard viewer without switching blocks at render time.

The **outdoor** preset finishes with a low-rate refinement stage and attenuates degree-three spherical harmonics while preserving mean training-view color. The **indoor** preset fits appearance with a fixed background shell. See the [training schedule and ablations](docs/method.md) and [preset definitions](blockwise/presets.py).

## Training steps and densification

### How many training iterations do I need for 5,000 photos?

Count **training views after the holdout**. Local jobs keep the [Mini-Splatting2 schedule](configs/mini.json) of 18,000 steps each. Global training uses passes. With 5,000 training views, one base pass takes 5,000 image steps. The 16 passes of the first stage (`fresh`) therefore take 80,000 steps. Later stages have their own budgets, and `dense` revisits weak views.

### How should I set the 3DGS densification interval?

The [original 3DGS baseline](third_party/graphdeco/arguments/__init__.py) uses `densification_interval` in iterations. For the Blockwise global model, set `stages.<stage>.split_after` in a [JSON override](docs/method.md#configuration-and-checkpoints). In the default `full` profile, `fresh` collects projected gradients over passes 3, 6 and 10. With 5,000 training views, Gaussian splitting can occur at steps **15,000, 30,000 and 50,000** of that stage, subject to the point cap and [candidate filters](blockwise/training/densification.py).

### How do I merge overlapping 3DGS blocks without losing details?

A crop can remove a well-reconstructed car at a block boundary. A simple concatenation can keep duplicates and floaters. The [fusion code](blockwise/fusion/) compares local and global patch errors on training views, keeps supported details, removes duplicates and filters extra Gaussians near cameras. Check `extra.json` for the number recovered outside their original blocks.

## How to use it

### 1. Set up the project

**One checkout, one Python environment.** The repository includes Mini-Splatting2, the original 3DGS baseline, CUDA extensions and the evaluation code. On Linux with an NVIDIA GPU, CUDA 12.6 toolkit and a compatible C++ compiler, run the following commands.

```bash
git clone https://github.com/yyyykf/blockwise-3dgs.git
cd blockwise-3dgs
conda env create -f environment.yml
conda activate blockwise-3dgs
bash scripts/setup.sh
```

The installer fetches Python packages and compiles the bundled sources locally. See [CPU-only planning](docs/setup.md#cpu-planning), [manual GPU setup](docs/setup.md#gpu-setup) and [offline evaluation](docs/setup.md#offline-training-and-evaluation).

### 2. Prepare your photos and camera poses

Supply an undistorted, registered COLMAP scene. Image paths must match the relative names in the camera model.

```text
data/site/
  images/
  sparse/0/
    cameras.bin
    images.bin
    points3D.bin
```

Use PINHOLE or SIMPLE_PINHOLE cameras with approximately centered principal points. Initial points can also come from `points3D.ply` or `--ply cloud.ply` with XYZ and 8-bit RGB in the same world coordinate system as the camera poses. Camera assignment uses geometry and poses. It requires neither observation tracks nor external depth maps.

### 3. Inspect the blocks, then train

For a Z-up scene measured in meters, start with a 4 × 4 m grid. The first command prints the primary and total image counts for each job. Check the assignments in `scene.json` before committing GPU time.

```bash
# Plan on CPU.
python run.py --scene data/site --out runs/site --cell 4 --axes xy --hold 8 --plan-only

# Train and evaluate using the same plan. Add --skip-lpips for offline PSNR and SSIM.
python run.py --scene data/site --out runs/site --cell 4 --axes xy --hold 8
```

Open **`runs/site/final.ply`** in a 3DGS viewer that supports degree-3 spherical harmonics. The run also writes the command options and split to `run.json`, the Blockwise settings to `settings.json`, camera assignments to `scene.json`, recovery counts to `extra.json`, and held-out scores to `metrics.json`. Use a fresh directory for a different configuration. Repeating a command reuses completed stages.

| Option | How to choose |
|---|---|
| `--cell 4` | Width in scene units. Four units mean four meters only for metric coordinates. If scale is unknown, try `--cell 0` to estimate the grid plane and width from camera positions. |
| `--axes xy` | Grid plane. Use `xz` for a Y-up scene or `yz` for an X-up scene. The third dimension stays continuous. |
| `--budget 150` | Maximum training images per local job. Busy cells split into multiple jobs. Every training image retains a primary assignment. |
| `--hold 8` | Hold out every eighth sorted photo starting at index zero. Use `--hold 0` for an all-photo reconstruction without test metrics. |
| `--kind outdoor` | Selects the outdoor preset by default. Use `--kind indoor` for the indoor preset. |

### 4. Train, render or evaluate separately

Use the following commands when you want to inspect renders before scoring them. If you already ran step 3, you can start with `render.py`.

```bash
python train.py --scene data/site --out runs/site --cell 4 --axes xy --hold 8
python render.py --run runs/site --split test
python evaluate.py --run runs/site
```

The renderer writes RGB PNGs and a map to the original image names in `runs/site/renders/test/`. Choose `--split train` or `--split all` to inspect other cameras. Evaluation writes `metrics.json` and a ground-truth/render pair in `preview.png`. It requires held-out cameras. Both commands check the saved split and accept `--scene` if the input moved.

The [configuration guide](docs/method.md#configuration-and-checkpoints) covers overrides, stage order and resume behavior. See the [regression checks](docs/regression.md) for a small end-to-end test.

### Project layout

| Path | Responsibility |
|---|---|
| [run.py](run.py) · [CLI](blockwise/cli.py) · [pipeline](blockwise/pipeline.py) | Parse options, resume checkpoints and run stages in order |
| [data](blockwise/data/) · [partitioning](blockwise/partitioning/) | Read COLMAP, hold out test cameras, score visibility and assign local jobs |
| [training](blockwise/training/) | Launch local training, optimize the global model and schedule Gaussian splits |
| [fusion](blockwise/fusion/) | Extract the core, recover multi-view details, filter near cameras and merge |
| [refinement](blockwise/refinement/) | Estimate training exposure, adjust spherical harmonics and fit the indoor background |
| [rendering](blockwise/rendering/) | Load the backend, render cameras, serialize PLYs and evaluate held-out views |
| [configs](configs/) | Base settings, indoor/outdoor presets and the Mini-Splatting2 schedule |
| [third_party](third_party/) · [extensions](extensions/) | Bundled trainers, headers and CUDA sources |
| [scripts](scripts/) · [tests](tests/) | Installation, compilation and regression tests |
| [benchmarks](benchmarks/) · [results](results/) | Schedule comparisons, verify published scores and inspect renders |

## Benchmark results

| Dataset | Original 3DGS | Mini-Splatting2 | Blockwise 3DGS | Protocol |
|---|---:|---:|---:|---|
| SmallCity | 21.080 | 20.758 | **23.304** | Outdoor, 728 test views |
| Mip-NeRF 360 outdoor | 24.700 | 24.652 | **24.898** | 5 scenes |
| Mip-NeRF 360 indoor | 31.130 | 30.742 | **31.935** | 4 scenes |
| Mip-NeRF 360 overall | 27.558 | 27.359 | **28.026** | 9 scenes, equal scene weight |
| Uni10K | 21.939 | 20.385 | Pending | 1,258 test views |

All values are PSNR in dB. The Mip-NeRF 360 rows overlap. These datasets informed development. See [full results](docs/results.md) for SSIM, VGG LPIPS, per-scene regressions and compute costs.

### SmallCity render comparisons

On SmallCity, Blockwise 3DGS improved PSNR on **693 of 728** held-out views. It used **11.30 million** Gaussians versus **1.54 million** for original 3DGS. The methods used different [training budgets](docs/results.md#resources-and-scope).

![SmallCity PSNR change across all 728 test views, sorted from worst to best](results/smallcity.svg)

The examples below use the same held-out camera across all three methods. Click any render to open the original 1024 × 690 PNG. Scores are full-frame PSNR and include blacked-out regions in the source photos.

#### Storefront · `pass1_0984` · +7.05 dB

| Original 3DGS | Mini-Splatting2 | Blockwise 3DGS |
| :---: | :---: | :---: |
| [<img src="results/smallcity/pass1_0984-3dgs.png" alt="Storefront and parked cars rendered by 3DGS" width="288">](results/smallcity/pass1_0984-3dgs.png) | [<img src="results/smallcity/pass1_0984-mini.png" alt="Storefront and parked cars rendered by Mini-Splatting2" width="288">](results/smallcity/pass1_0984-mini.png) | [<img src="results/smallcity/pass1_0984-blockwise.png" alt="Storefront and parked cars rendered by Blockwise 3DGS" width="288">](results/smallcity/pass1_0984-blockwise.png) |
| 21.65 dB | 22.22 dB | 28.71 dB |

Look at the garage lettering and the windshield of the dark car at the bottom right.

#### Crosswalk · `pass2_0189` · +0.74 dB

| Original 3DGS | Mini-Splatting2 | Blockwise 3DGS |
| :---: | :---: | :---: |
| [<img src="results/smallcity/pass2_0189-3dgs.png" alt="Crosswalk and scooter rendered by 3DGS" width="288">](results/smallcity/pass2_0189-3dgs.png) | [<img src="results/smallcity/pass2_0189-mini.png" alt="Crosswalk and scooter rendered by Mini-Splatting2" width="288">](results/smallcity/pass2_0189-mini.png) | [<img src="results/smallcity/pass2_0189-blockwise.png" alt="Crosswalk and scooter rendered by Blockwise 3DGS" width="288">](results/smallcity/pass2_0189-blockwise.png) |
| 24.32 dB | 22.63 dB | 25.07 dB |

The PSNR gain is smaller here. Compare the asphalt texture, the painted stripes and the scooter at the right edge.

#### Failure case · `pass4_0991` · −6.56 dB

| Original 3DGS | Mini-Splatting2 | Blockwise 3DGS |
| :---: | :---: | :---: |
| [<img src="results/smallcity/pass4_0991-3dgs.png" alt="Street with a dark foreground artifact rendered by 3DGS" width="288">](results/smallcity/pass4_0991-3dgs.png) | [<img src="results/smallcity/pass4_0991-mini.png" alt="Street with a dark foreground artifact rendered by Mini-Splatting2" width="288">](results/smallcity/pass4_0991-mini.png) | [<img src="results/smallcity/pass4_0991-blockwise.png" alt="Street with a dark foreground artifact rendered by Blockwise 3DGS" width="288">](results/smallcity/pass4_0991-blockwise.png) |
| 14.75 dB | 12.52 dB | 8.19 dB |

A dark foreground artifact obscures much of the building and road. This was the largest drop on SmallCity. Five views lost more than 3 dB. See the [mask sensitivity analysis](docs/results.md#smallcity) and [all per-view scores](results/views.csv).

[Compare the failure case](https://yyyykf.github.io/blockwise-3dgs/#pass4_0991) · [Reproduce the benchmarks](docs/results.md#reproduce-the-runs) · [Scene metrics](results/scenes.csv) · [GPU setup](docs/setup.md)

## Limitations and distribution

- SmallCity includes blacked-out regions. Whole-frame scores count these pixels. Severe dark occlusions remain in some held-out views.
- Feedback cost grows with the product of local jobs and training cameras. Plan for large intermediate PLYs, CPU memory and GPU memory. The [resource notes](docs/results.md#resources-and-scope) explain how the experiments ran.
- Datasets and pretrained weights are excluded. Bundled Gaussian-Splatting code is for non-commercial research and evaluation. Review [third-party licenses and changes](THIRD_PARTY.md) and [distribution terms](docs/setup.md#distribution).

## References

[Download BibTeX](references.bib) · [Included implementations](THIRD_PARTY.md) · [Dataset downloads](docs/results.md#reproduce-the-runs)

### Reconstruction

- **Representation, rendering and original baseline.** Kerbl et al., [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/), ACM TOG 2023.
- **Local training, shared renderer and fast baseline.** Fang and Wang, [Mini-Splatting2: Building 360 Scenes within Minutes via Aggressive Gaussian Densification](https://arxiv.org/abs/2411.12788v1), 2024. We cite the version corresponding to the [upstream code](https://github.com/fatPeter/mini-splatting2).
- **Registered cameras and sparse scene format.** Schönberger and Frahm, [Structure-from-Motion Revisited](https://colmap.github.io/bibliography.html), CVPR 2016. We read an existing [COLMAP reconstruction](https://colmap.github.io/format.html).
- **Upstream work credited by Mini-Splatting2.** Fang and Wang, [Mini-Splatting](https://arxiv.org/abs/2403.14166), ECCV 2024, and Mallick et al., [Taming 3DGS](https://doi.org/10.1145/3680528.3687694), SIGGRAPH Asia 2024.

### Datasets

- **SmallCity.** Kerbl et al., [A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets](https://repo-sam.inria.fr/fungraph/hierarchical-3d-gaussians/), ACM TOG 2024.
- **[Uni10K](https://huggingface.co/datasets/mattia-durso/Uni10K).** Windisch et al., [A LoD of Gaussians: Unified Training and Rendering for Ultra-Large Scale Reconstruction with External Memory](https://arxiv.org/abs/2507.01110), SIGGRAPH 2026.
- **Mip-NeRF 360.** Barron et al., [Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields](https://jonbarron.info/mipnerf360/), CVPR 2022.

### Image quality

- **SSIM in training and evaluation.** Wang et al., [Image Quality Assessment: From Error Visibility to Structural Similarity](https://doi.org/10.1109/TIP.2003.819861), IEEE TIP 2004.
- **LPIPS with VGG features.** Zhang et al., [The Unreasonable Effectiveness of Deep Features as a Perceptual Metric](https://richzhang.github.io/PerceptualSimilarity/), CVPR 2018, using the network of Simonyan and Zisserman, [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556), ICLR 2015.

### Related work on large scenes

For other spatial partitioning and rendering strategies, see Lin et al., [VastGaussian](https://arxiv.org/abs/2402.17427), CVPR 2024, and Liu et al., [CityGaussian](https://arxiv.org/abs/2404.01133), ECCV 2024. Neither method was evaluated in the tables above.
