# Method and ablations

[Project overview](../README.md) · [Reproduction and data](results.md)

## From registered views to one PLY

**Camera assignment.** Fixed grids use two world axes. We project up to 250,000 initial points into a 128 × 96 depth buffer for each training camera. The score combines visible support in a cell and its overlap band with camera proximity. Primary assignments cover every training view. Overloaded cells split into multiple jobs before secondary views are added. The default cap is 150 images. The Mip-NeRF 360 profile also considers alternative partitions using training-view coverage.

**Local geometry.** Each local Mini-Splatting2 job receives initial points in the cell and its 1.25-cell margin. The core keeps compact points inside their assigned cell that have support in the initial cloud. We merge duplicate voxels and cap the core at 2.6 million points.

**Multi-view feedback.** Each local model renders every training view. A candidate must have a projected radius at most 36 pixels and a contribution above 0.05 in at least four views. Compare the mean absolute RGB errors of the local and global renders around its projected center using 9 × 9 patches sampled at stride four. For at least 55% of valid observations the local error must be lower. The mean clipped log ratio of global to local error must exceed 0.04. The score measures neighborhood quality and does not isolate the contribution of an individual Gaussian.

**Camera protection.** Both presets recover up to twice the smaller of the core count and 300,000, before applying the guard. The guard estimates the distance to the 64th nearest initial point from each training camera, capped at 1.4 times the median distance. It removes extra candidates within 65% of that radius. The core is unchanged. On SmallCity, 531,104 of the 565,469 added points came from outside their original cell. Sparse foreground geometry or a dense LiDAR cloud can change the effective guard radius.

**Global optimization.** Local opacity logits are reduced by 3.2 before integration. Each base pass shuffles the training views. During the dense stage, views below 20.5 dB at its start are revisited during intermediate passes. The initial half-resolution stage adjusts gain and bias for the training loss. Evaluation uses the saved model directly.

| Stage | Base passes | Split after passes | Growth ceiling | Scale |
|---|---:|---|---:|---|
| Fresh | 16 | 3, 6, 10 | 2.4 M | ½ |
| Native | 12 | 2, 5, 9 | 4.0 M | Full |
| Fusion | 16 | — | — | ½ |
| Unified | 6 | — | — | Full |
| Refine | 28 | 1, 4, 8 | 8.3 M | Full |
| Dense | 36 | 1, 5, 9 | 11.3 M | Full |
| Polish (outdoor) | 18 | 1, 5 | 11.3 M | Full |

Mip-NeRF 360 scales the base schedule and split milestones by `max(1, 180 / training_views)` and rounds to whole passes. The full profile uses the schedule above.

## Preset choice

- **Outdoor (`--preset outdoor`).** After polishing, multiply the seven degree-three spherical harmonic coefficients per channel by 0.75. Restore the contribution-weighted mean color lost across the training views in the DC coefficient. Points with no significant contribution receive only the attenuation.
- **Indoor (`--preset indoor`).** After the dense stage, freeze geometry. Optimize appearance and opacity for ten passes against a constant background at one quarter of the sampled mean training RGB. Append 16,384 Gaussians on a distant sphere to approximate that background. This approximation can change dark or transparent regions.
- **Opacity attenuation (experimental comparison).** Before fusion, reduce global opacity where local renders have a clear error advantage. Use the same weak-view list as the outdoor preset for the dense stage. This added 0.0009 dB on SmallCity and 0.0092 dB on the five outdoor Mip-NeRF 360 scenes. The extra pass and dependency on a separate outdoor run make it a poor default for these measured gains.

## Configuration and checkpoints

The [pipeline](../blockwise/pipeline.py) stages only training cameras for each local trainer. It writes `core.ply` before global training. The global model starts from the input point cloud and produces `fresh.ply` and `native.ply`. Only then can the recovery step compare the local models with the native render. It writes `detail.ply`, which combines the core and the recovered Gaussians. Fusion prunes the native model and appends that detail once. With feedback disabled, core extraction writes `detail.ply` directly. The last stage saves `final.ply` for both presets.

- [default.json](../configs/default.json) defines partition thresholds, fusion limits, training settings, densification, background and the per-stage schedule. Each learning-rate and decay array follows XYZ, DC color, remaining SH coefficients, opacity, scale and rotation.
- [outdoor.json](../configs/outdoor.json) and [indoor.json](../configs/indoor.json) define the preset switches. The CLI chooses these with `--kind` or `--preset`. The legacy preset names `s` and `q` remain valid. Manual fusion flags use the custom preset.
- [mini.json](../configs/mini.json) holds the Mini-Splatting2 schedule. Local jobs use 18,000 iterations and set `warn_until_iter` to zero. The baseline keeps its original warm-up.

To run a separate experiment, pass a partial JSON file with keys from `default.json`. For example, raise the recovery threshold from four to five supporting views.

```bash
printf '%s\n' '{"fusion":{"min_views":5}}' > five-views.json
python run.py --scene data/site --out runs/five-views --config five-views.json
```

The loader rejects unknown keys. The run records the merged base settings in `settings.json` and the selected preset, profile, local schedule and camera split in `run.json`. Reuse the same effective options to resume. An older run without `settings.json` can resume with the original defaults. Use a separate output directory when changing settings.

## Development ablations

The table shows scene-weighted mean PSNR on nine Mip-NeRF 360 scenes. A drop counts a test view more than 1 dB below original 3DGS.

| Configuration | PSNR | SSIM | LPIPS | Drops / 246 |
|---|---:|---:|---:|---:|
| Original 3DGS | 27.5581 | 0.81674 | 0.21584 | 0 |
| Core only | 27.7237 | 0.80813 | 0.24039 | 5 |
| Feedback cap ×1 | 27.9454 | 0.81922 | 0.22084 | 3 |
| Feedback cap ×2 | 27.8570 | 0.82037 | 0.21288 | 7 |
| Feedback cap ×2 with camera protection | 27.9736 | 0.82144 | 0.21266 | 3 |
| Blockwise 3DGS (scene defaults) | 28.0255 | 0.82347 | 0.20824 | 1 |

On stump, camera protection raised PSNR from 25.794 to 26.749 dB at the ×2 cap. The gain ranged from 0.926 to 0.964 dB across three trials. The camera guard changed only additional candidates. The trials used the same pre-fusion checkpoints.

Use `--preset custom` for controlled ablations. Set the cap with `--feedback 1` or `--feedback 2` and add `--camera-guard` to enable camera protection. Any explicit manual fusion flag under `--preset auto` selects the custom defaults. The exact outdoor settings are `--feedback 2 --camera-guard --polish split --band3 0.75 --preserve-mean`. Each configuration needs a separate output directory.

## Earlier experiment labels

The original logs used **S** for outdoor, **Q** for indoor and **Z2** for the outdoor opacity ablation. The CLI still accepts `--preset s` and `--preset q`, and existing run directories can resume. The published CSVs now label both scene defaults as `Blockwise 3DGS` and the ablation as `Blockwise 3DGS + opacity attenuation`. The ablation is reported for comparison only.
