# Evaluation and reproduction

[Overview](../README.md) · [Scene metrics](../results/scenes.csv) · [Per-view scores](../results/views.csv) · [Method and ablations](method.md) · [Dataset and metric references](../README.md#references)

## Protocol

Sort the registered images by relative filename and reserve indices 0, 8, 16, … for evaluation. Each method uses the same split, camera calibration, initial scene geometry and evaluation resolution. The datasets provide calibration and initial geometry for the full scene. Only training views contribute to assignment, point selection, appearance fitting and weak-view selection. Test views can be close to training views.

Each model is exported and reloaded as a single PLY. We render with the same Mini-Splatting2 renderer and black background, clamp RGB to [0, 1] and average the individual image metrics. Higher PSNR and SSIM are better. Lower VGG LPIPS is better. One run per configuration is reported. The scenes informed method development.

## SmallCity

5,822 registered photos, 5,094 training views, 728 held-out views, 1024 × 690 pixels. Blockwise 3DGS and its opacity ablation share 88 local models across 86 spatial cells. Groups contain 80–150 images. The overlap gives 8,048 assignments.

| Method | PSNR (dB) | SSIM | LPIPS | Gaussians (M) | Views ≥20 dB | Wins vs 3DGS | Drops >1 dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original 3DGS | 21.0798 | 0.68663 | 0.39302 | 1.537 | 509 | — | — |
| Mini-Splatting2 | 20.7578 | 0.67094 | 0.41572 | 0.723 | 480 | 200 | 102 |
| Blockwise 3DGS | 23.3037 | 0.78991 | 0.22809 | 11.300 | 587 | 693 | 21 |
| Blockwise 3DGS + opacity attenuation | 23.3047 | 0.78988 | 0.22791 | 11.300 | 589 | 691 | 22 |

**Where it helps.** Blockwise 3DGS improved the median view by 2.333 dB over 3DGS. On the same 73 views with the lowest baseline PSNR, the mean improved from 14.713 to 16.036 dB. The method improved 60 of those 73 views. The 73 lowest scores under Blockwise 3DGS cover a different subset and average 15.487 dB.

**Where it fails.** Five views lost more than 3 dB with Blockwise 3DGS. On `pass4_0991.jpg` a dark foreground artifact obscures part of the building and road. PSNR fell by 6.56 dB there. The cause has not been isolated.

**Mask sensitivity.** The source images contain blacked-out regions. The main training and evaluation runs used the RGB images as provided, including those regions. A separate check on 16 deliberately selected examples computed PSNR from 8-bit PNGs over white pixels in the supplied masks. On `pass4_0293.jpg`, 39.5% of the frame was excluded and the PSNR gain fell from 7.81 to about 0.06 dB. On `pass4_0461.jpg` the gain remained about 6.55 dB on valid pixels. The 16 examples cannot establish a dataset-wide masked score.

## Uni10K

10,063 registered photos, 8,805 training views, 1,258 held-out views. We reduced the source width and height by a factor of four with Lanczos resampling, rounded the dimensions and scaled the camera intrinsics accordingly. The working resolution is 954 × 536. The fixed XZ grid yields 81 local jobs across 44 cells.

| Method | PSNR (dB) | SSIM | LPIPS | Gaussians (M) | Views ≥20 dB |
|---|---:|---:|---:|---:|---:|
| Original 3DGS | 21.9392 | 0.74938 | 0.28696 | 2.039 | 1,130 |
| Mini-Splatting2 | 20.3852 | 0.68299 | 0.35718 | 0.632 | 728 |
| Blockwise 3DGS | Pending | — | — | — | — |
| Blockwise 3DGS + opacity attenuation | Pending | — | — | — | — |

Only completed evaluations appear in the CSVs. All averages exclude the pending Uni10K runs.

## Mip-NeRF 360

1,694 training views and 246 held-out views. Each scene has equal weight. Blockwise 3DGS uses the outdoor preset on five scenes and the indoor preset on four. Outdoor images use `images_4`, indoor images use `images_2`.

| Split | Method | PSNR (dB) | SSIM | LPIPS | Gaussians (M) |
|---|---|---:|---:|---:|---:|
| Outdoor | 3DGS | 24.7002 | 0.72958 | 0.23770 | 3.928 |
| Outdoor | Mini-Splatting2 | 24.6521 | 0.73615 | 0.24498 | 0.649 |
| Outdoor | Blockwise 3DGS | 24.8976 | 0.73673 | 0.23626 | 4.216 |
| Indoor | 3DGS | 31.1305 | 0.92570 | 0.18852 | 1.263 |
| Indoor | Mini-Splatting2 | 30.7425 | 0.92678 | 0.18144 | 0.566 |
| Indoor | Blockwise 3DGS | 31.9354 | 0.93189 | 0.17323 | 1.643 |
| All | 3DGS | 27.5581 | 0.81674 | 0.21584 | 2.744 |
| All | Mini-Splatting2 | 27.3589 | 0.82088 | 0.21674 | 0.613 |
| All | Blockwise 3DGS | 28.0255 | 0.82347 | 0.20824 | 3.072 |

The default presets improved 203 of 246 test views. On flowers the mean PSNR was 0.032 dB below 3DGS. On room one test image fell by 1.566 dB. The controlled ablations reuse the same local and pre-fusion global checkpoints. A separate stump run reached 26.823 dB compared with 26.873 dB in the controlled run.

## Resources and scope

The published numbers come from the original experiments. They used Python 3.11 and PyTorch 2.9.1+cu126 for Blockwise 3DGS and Mini-Splatting2, and a separate Python 3.8 / PyTorch 2.4.1+cu118 environment for original 3DGS. The standalone release runs all three in one Python environment with isolated renderer builds. The tables have not been regenerated with the new packaging.

Original 3DGS used 30,000 steps. Mini-Splatting2 used the upstream fast configuration with 18,000 steps. The default pipeline trains each local model for 18,000 steps and then optimizes over many passes through the scene. Compute and point counts differ.

On SmallCity, recorded cumulative task time was about 0.65 h for 3DGS, 1.00 h for Mini-Splatting2 and 20.36 h for Blockwise 3DGS. The last value sums shared preprocessing and reconstruction jobs, counting the shared reconstruction once and excluding RGB cache creation and final evaluation. It includes CPU tasks. Jobs ran in parallel on shared hardware, so these times cannot be interpreted as elapsed time or pure GPU hours.

The large runs used a multi-GPU job queue, memory-mapped RGB caches and per-block feedback jobs. This release runs the reconstruction stages sequentially with a bounded RGB cache. It uses the same outdoor selection rules and stage schedule. Exact timing and floating-point results may vary. The release omits the experimental opacity attenuation branch. Large scenes require substantial host memory, disk space and VRAM for full-scene refinement. The 24 GiB free-memory dispatch threshold used by the benchmark scheduler is not a guarantee that every scene fits.

## Reproduce the runs

Follow [the setup guide](setup.md) first. The public downloads are [SmallCity](https://repo-sam.inria.fr/fungraph/hierarchical-3d-gaussians/datasets/full_scenes/small_city.zip), [Uni10K](https://huggingface.co/datasets/mattia-durso/Uni10K/tree/main/shards) and [Mip-NeRF 360](https://jonbarron.info/mipnerf360/). Use the complete SmallCity archive and extract all Uni10K shards into a common directory.

```bash
# Use empty destinations. Original images and calibration remain untouched.
python prepare_scene.py smallcity raw/small_city data/smallcity
python prepare_scene.py uni10k raw/undistorted data/uni10k

# Single-model reconstruction and evaluation. Add --plan-only for a CPU dry run.
python run.py --scene data/smallcity --out runs/smallcity/ours --preset outdoor --axes xy --cell 4 --hold 8
python run.py --scene data/uni10k --out runs/uni10k/ours --preset outdoor --axes xz --cell 0.8 --hold 8

# The same environment runs both included baselines.
for scene in smallcity uni10k; do
  for method in gs mini; do
    python run.py --scene "data/$scene" --out "runs/$scene/$method" \
      --method "$method" --compact-baseline --hold 8
  done
done

# Place all nine scene directories directly under data/mip360.
python benchmark.py --data data/mip360 --out runs/mip360 --methods gs mini ours
python report.py runs/mip360 --strict
```

The converter expects `small_city/camera_calibration/{aligned/sparse/0,rectified/images}` and `undistorted/{sparse,images}`. It writes RGB PNGs, adjusted intrinsics, poses and an initialization cloud without observation tracks. The optional compact baseline wrapper stores lossless RGB8 on the host and packs Mini-Splatting2's Boolean visibility table. It runs in the baseline subprocess.

Use `python verify_results.py` to recompute the reported means from the included tables using only the Python standard library. This checks arithmetic, unique image names and matching test sets. It does not retrain the models.
