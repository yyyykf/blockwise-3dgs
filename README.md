# Blockwise 3DGS · Large-scale Gaussian splatting from thousands of photos

Train overlapping spatial blocks with Mini-Splatting2, recover details across block boundaries using multi-view comparisons, and export **one degree-3 3D Gaussian Splatting PLY**. A standard 3DGS viewer can render the entire scene directly.

[Setup](SETUP.md) · [Benchmark results](RESULTS.md) · [Reproduction commands](RESULTS.md#reproduce-the-runs) · [Per-view scores](results/views.csv) · [References](SETUP.md#references)

On **SmallCity**, the outdoor preset **S** reached **23.304 dB** across 728 held-out views, up **2.224 dB** from original 3DGS. It improved 693 views. The model uses 11.30 million Gaussians versus 1.54 million for 3DGS and requires substantially more training. The comparison measures reconstruction quality under different compute budgets.

![SmallCity PSNR change across all 728 test views, sorted from worst to best](results/smallcity.svg)

## Why train by block?

At one photo per step, 30,000 updates give each of 100 photos about 300 visits. With 5,094 training photos, that falls to about six. A surface visible in a few photos may receive little supervision between densification events.

Local training gives those surfaces more updates. A strict spatial crop can then discard a sharp car or façade just outside the block. Keeping every local Gaussian can introduce overlapping geometry and dark foreground artifacts. We use the training photos to decide which details merit a second pass in the global model.

## Quick start

Use Linux and Python 3.10 or newer. The split and planning steps run on CPU. Training and evaluation require NVIDIA CUDA, PyTorch and the extensions in [SETUP.md](SETUP.md).

```bash
git clone https://github.com/yyyykf/blockwise-3dgs.git
cd blockwise-3dgs
python -m pip install numpy plyfile 'Pillow>=9.1'
python -m unittest -v
python verify_results.py
```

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

```bash
# Inspect the split and spatial plan before training.
python run.py --scene data/site --out runs/site --cell 4 --axes xy --hold 8 --plan-only

# After GPU setup, run the same configuration.
python run.py --scene data/site --out runs/site --cell 4 --axes xy --hold 8
```

Open **`runs/site/final.ply`** in a 3DGS viewer. The run also writes the resolved settings and split to `run.json`, camera assignments to `scene.json`, recovery counts to `extra.json`, and held-out scores to `metrics.json`. Use a fresh directory for a different configuration. Repeating a command reuses completed stages.

| Option | How to choose |
|---|---|
| `--cell 4` | Width in scene units. Four units correspond to four meters only for metric coordinates. |
| `--axes xy` | Grid plane. Use `xz` for a Y-up scene or `yz` for an X-up scene. The third dimension stays continuous. |
| `--budget 150` | Maximum training images per local job. Busy cells split into multiple jobs. Every training image retains a primary assignment. |
| `--hold 8` | Hold out every eighth sorted photo starting at index zero. Use `--hold 0` for an all-photo reconstruction without test metrics. |
| `--kind outdoor` | Selects S by default. Use `--kind indoor` for the indoor Q variant. |

## How S builds one model

1. **Assign cameras.** Project a sample of the initial cloud into a coarse depth buffer. Combine visible coverage with camera proximity. Add overlapping support views up to the job budget.
2. **Train local and global models.** Each local Mini-Splatting2 job runs for 18,000 steps with a margin of 1.25 cell widths on each side. A global model learns the full scene over complete passes through the training images.
3. **Recover boundary details.** Keep compact, geometrically supported core points. Render each local model against all training views and compare local patch errors with the global model. Keep additional points supported across views, remove duplicates and filter candidates too close to training cameras.
4. **Fuse and refine.** Insert local detail at reduced opacity. Train one model jointly, revisit weak training views and finish with low-rate refinement. Attenuate the third spherical harmonic band while compensating the mean color observed by training cameras.

The default outdoor recipe is **S**. Z2 adds a local-error-guided opacity adjustment to the global model before fusion. Its mean SmallCity gain over S was only 0.0009 dB. We keep Z2 as a measured ablation. Q uses the same protected fusion for interiors with a fixed background shell. See [method details](GUARD_RESULTS.md) and [preset definitions](presets.py).

## Results at a glance

| Dataset | Original 3DGS | Mini-Splatting2 | Blockwise 3DGS | Protocol |
|---|---:|---:|---:|---|
| SmallCity | 21.080 | 20.758 | **23.304** | S, 728 test views |
| Mip-NeRF 360 outdoor | 24.700 | 24.652 | **24.898** | S, 5 scenes |
| Mip-NeRF 360 indoor | 31.130 | 30.742 | **31.935** | Q, 4 scenes |
| Mip-NeRF 360 overall | 27.558 | 27.359 | **28.026** | S outdoors and Q indoors, equal scene weight |
| Uni10K | 21.939 | 20.385 | Pending | 1,258 test views |

All values are PSNR in dB. The Mip-NeRF 360 rows overlap. These datasets informed development. See [full results](RESULTS.md) for SSIM, VGG LPIPS, per-scene regressions and compute costs.

## Limitations and distribution

- SmallCity includes blacked-out regions. Whole-frame scores count these pixels. Severe dark occlusions remain in some held-out views.
- Feedback cost grows with the product of local jobs and training cameras. Plan for large intermediate PLYs, CPU memory and GPU memory. The [resource notes](RESULTS.md#resources-and-scope) explain how the experiments ran.
- Datasets, trained models and third-party code are excluded. Read [distribution terms](SETUP.md#distribution) before using or redistributing the implementation.
