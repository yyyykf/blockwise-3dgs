# Included source and licenses

The standalone distribution contains selected training, rendering and evaluation sources. It omits external Git metadata, build products, datasets, pretrained weights, demos and upstream viewers. Keep the license texts, attribution notices and modification notices with copies of the corresponding code. The Gaussian-Splatting license restricts covered components to non-commercial research and evaluation.

| Component | Source and revision | Local notices |
|---|---|---|
| Mini-Splatting2 | [fatPeter/mini-splatting2 at 5ec9202](https://github.com/fatPeter/mini-splatting2/tree/5ec9202c2db7d900728bfc09733e85467cff885e) | [Apache 2.0](third_party/minisplatting2/LICENSE) and [Gaussian-Splatting](third_party/minisplatting2/LICENSE.md) for files carrying Inria headers |
| Original 3DGS baseline | [graphdeco-inria/gaussian-splatting at 54c035f](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d) | [Gaussian-Splatting](third_party/graphdeco/LICENSE.md) |
| Original baseline rasterizer | [graphdeco-inria/diff-gaussian-rasterization at 9c5c202](https://github.com/graphdeco-inria/diff-gaussian-rasterization/tree/9c5c2028f6fbee2be239bc4c9421ff894fe4fbe0) | [Gaussian-Splatting](extensions/rasterizer_gs/LICENSE.md) |
| Mini-Splatting2 rasterizers | From the Mini-Splatting2 snapshot above | [Standard](extensions/rasterizer/LICENSE.md) and [MS](extensions/rasterizer_ms/LICENSE.md) |
| Simple KNN | Mini-Splatting2 snapshot, Inria source headers | [Gaussian-Splatting](extensions/knn/LICENSE.md) |
| Fused SSIM | Rahul Goel, Mini-Splatting2 snapshot | [MIT](extensions/ssim/LICENSE) |
| GLM | Shared headers from the Mini-Splatting2 snapshot | [GLM license text](third_party/glm/copying.txt) |
| LPIPS PyTorch wrapper | Mini-Splatting2 version of [Sou Uchida's implementation](https://github.com/S-aiueo32/lpips-pytorch) | [BSD 2-Clause](third_party/minisplatting2/lpipsPyTorch/LICENSE) |

## Integration changes

- Mini-Splatting2 receives explicit arguments from [the fast schedule](configs/mini.json). Local jobs set `warn_until_iter` to zero for full-resolution training. The bundled entry point runs headlessly. The original executable configuration readers were removed from both trainers.
- The Mini-Splatting2 Gaussian model exposes a culling-buffer factory. The optional [compact baseline](blockwise/baseline_storage.py) uses it to store visibility masks losslessly on the host. The regular path keeps the original CUDA Boolean allocation.
- The original 3DGS baseline imports OpenCV only in optional depth paths. The documented RGB workflows do not use depth inputs.
- The three rasterizer build files use the shared GLM include directory. The MS code guards invalid tile indices and empty backward work. Simple KNN includes the floating-point limits header explicitly and has a local package initializer.
- Both trainers use the same in-tree KNN and fused SSIM sources. Each has its own rasterizer. The [benchmark history](docs/results.md#resources-and-scope) describes the original experiments.

See [references](README.md#references) and [BibTeX](references.bib) for the research papers.
