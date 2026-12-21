# Blockwise 3DGS · 大场景三维高斯重建与分块训练

[English](README.md) · **简体中文** · [项目主页与交互式渲染对比](https://yyyykf.github.io/blockwise-3dgs/zh/)

[大场景 3DGS 分块训练](https://yyyykf.github.io/blockwise-3dgs/zh/guides/blockwise-training/) · [致密化步数计算器](https://yyyykf.github.io/blockwise-3dgs/zh/guides/densification/) · [用 5,000 张照片训练](https://yyyykf.github.io/blockwise-3dgs/zh/guides/5000-photos/)

## 为什么拍了几千张照片，3DGS 渲染还是很模糊？

你沿街拍了几千张照片，用 COLMAP 解出了相机位姿，再用原始 3D Gaussian Splatting（3DGS，三维高斯泼溅）训练。大楼的轮廓已经很清楚，路边的车却和地面糊在一起。**从拍一栋楼到拍一整条街，训练步数该加多少？高斯致密化的间隔又该怎么定？**

假设每步用一张训练图，训练 30,000 步时，100 张图平均每张能用 **300 次**，换成 5,000 张图就只剩 **6 次**。如果每 100 步做一次致密化，这 100 步最多只覆盖 **2%** 的训练图。两次分裂之间，模型可能一次都没看到那家店的正面。

**Blockwise 3DGS** 用重叠视角做分块训练。每个局部模型只处理一部分照片，全局模型按遍历训练相机的轮次安排高斯致密化（densification）。最后通过多视角对比找回跨块细节，输出**一个标准的 3DGS PLY 文件**。

| 原始 3DGS | Blockwise 3DGS |
| :---: | :---: |
| [<img src="results/smallcity/pass4_0461-3dgs.png" alt="路边白车的渲染结果 · 3DGS" width="440">](results/smallcity/pass4_0461-3dgs.png) | [<img src="results/smallcity/pass4_0461-blockwise.png" alt="路边白车的渲染结果 · Blockwise 3DGS" width="440">](results/smallcity/pass4_0461-blockwise.png) |
| 21.02 dB | 26.95 dB |

**SmallCity · `pass4_0461` · PSNR 提升 5.93 dB。** 可以放大看白车的后视镜、前轮和画面右下方的路面。这是一个提升明显的测试视角。全部 728 个测试视角平均提升 **2.224 dB**，同时也用了更多训练时间和高斯点。[查看更多对比和失败案例](#smallcity-渲染对比)

[重建流程](#重建流程) · [训练步数与致密化间隔](#训练步数与致密化间隔) · [快速开始](#快速开始) · [实验结果](#实验结果) · [参考文献](#参考文献)

## 重建流程

1. **根据相机可见范围分块。** 把初始点云投影到每个训练相机，结合各网格内的可见点数和相机位置，为每张照片分配一个主块。相邻块可以共用照片。每个局部训练任务默认最多 150 张图，过密的网格会拆成多个任务，所有训练图都保留主分配。
2. **带保护区训练局部模型。** 每个任务用 [Mini-Splatting2](https://arxiv.org/abs/2411.12788v1) 训练 18,000 步。初始化时在网格每侧额外保留 1.25 倍边长范围内的点云，让边界物体也有足够的上下文。一个包含 150 张图的任务平均每张图训练约 120 次。
3. **训练全局模型。** 从初始点云单独建立全局模型。每轮打乱训练相机顺序，遍历所有训练视角。在指定轮次内累积屏幕空间梯度，轮末再选择要分裂的高斯。初期的半分辨率训练会估计每张图的颜色增益与偏置，缓解曝光差异。
4. **找回跨块细节。** 对同一训练相机，分别渲染局部模型和全局模型，比较它们与原图在对应小块上的误差。如果局部模型在多个视角下持续表现更好，就有机会保留落在块外的高斯。随后按体素去重，并过滤离相机过近的新增点。
5. **融合成一个模型。** 降低局部高斯的初始不透明度后并入全局模型，联合优化。后期会额外训练效果较弱的视角。最终渲染只需加载一个 PLY，无需按相机切换分块。

**室外预设**在最后以较低学习率细化模型，衰减三阶球谐系数并补偿训练视角的平均颜色。**室内预设**在后期固定几何、优化外观，再把背景球写入最终模型。详见[训练阶段与消融实验](docs/method.md)和[预设配置](blockwise/presets.py)。

## 训练步数与致密化间隔

### 5,000 张照片训练 3DGS 要多少步？

先扣除测试集，再计算训练相机数。局部任务沿用 [Mini-Splatting2 的固定训练步数](configs/mini.json)。全局训练按轮次计算。以 **5,000 张训练图**为例，基础轮次每轮有 5,000 个图像训练步，第一阶段 `fresh` 共 16 轮，即 80,000 步。后续各阶段另计，`dense` 阶段还会重复采样弱视角。

### 3DGS 的 densification_interval 怎么设置？

[原始 3DGS](third_party/graphdeco/arguments/__init__.py) 用 `densification_interval` 指定多少次迭代执行一次致密化。本项目的全局模型用 `stages.<阶段名>.split_after` 指定在哪些轮次末尾尝试分裂。以默认 `full` 配置的 `fresh` 阶段为例，表中列出每次分裂检查所在的步数。

| 训练图数量 | 每轮步数 | 第 3 轮结束 | 第 6 轮结束 | 第 10 轮结束 |
|---:|---:|---:|---:|---:|
| 100 | 100 | 300 | 600 | 1,000 |
| 5,000 | 5,000 | 15,000 | 30,000 | 50,000 |

步数从该阶段开始累计。只在指定轮次内累积梯度，是否实际分裂还取决于点数上限、有效观测次数、不透明度和高斯尺度。可查看[默认参数](configs/default.json)、[分裂逻辑](blockwise/training/densification.py)和[自定义配置方法](docs/method.md#configuration-and-checkpoints)。

### 分块训练 GS 后，怎么拼接才能减少接缝和漂浮物？

如果一辆车横跨两个网格，直接裁剪可能切掉其中一块重建得很好的车头。直接拼接又可能保留重复表面和漂浮物（floaters）。[融合模块](blockwise/fusion/)会根据多视角误差筛选块外细节。可以查看 `extra.json` 中的 `outside` 和 `guard_removed`，分别了解保留了多少块外高斯、过滤了多少靠近相机的新增高斯。

## 快速开始

### 1. 配置 Python 和 CUDA 环境

仓库包含 Mini-Splatting2、原始 3DGS、CUDA 扩展和评测代码。推荐使用 Linux、NVIDIA GPU、CUDA Toolkit 12.6 和兼容的 C++ 编译器。安装 Conda 后执行以下命令。

```bash
git clone https://github.com/yyyykf/blockwise-3dgs.git
cd blockwise-3dgs
conda env create -f environment.yml
conda activate blockwise-3dgs
bash scripts/setup.sh
```

安装脚本会下载 Python 依赖并在本地编译 CUDA 扩展。另见[仅用 CPU 规划分块](docs/setup.md#cpu-planning)、[手动配置 GPU 环境](docs/setup.md#gpu-setup)和[离线评测](docs/setup.md#offline-training-and-evaluation)。

### 2. 准备照片、相机位姿和初始点云

输入已经去畸变并完成配准的 COLMAP 场景。照片的相对路径要和相机模型中记录的文件名一致。

```text
data/site/
  images/
  sparse/0/
    cameras.bin
    images.bin
    points3D.bin
```

相机模型支持 `PINHOLE` 和 `SIMPLE_PINHOLE`，主点应接近图像中心。也可以使用 `sparse/0/points3D.ply` 或通过 `--ply cloud.ply` 指定初始点云。点云需要包含 XYZ 和 8 位 RGB，与相机位姿处于同一世界坐标系。相机分配不需要 SfM 点和图像之间的观测对应关系，也不需要外部深度图。

### 3. 先检查分块，再开始训练

如果场景以米为单位、Z 轴向上，可先试 4 × 4 米网格。第一条命令会输出每个任务的主分配照片数和包含重叠视角的训练图总数。可以先在 `scene.json` 中检查分配情况。

```bash
# 在 CPU 上规划分块
python run.py --scene data/site --out runs/site --cell 4 --axes xy --hold 8 --plan-only

# 复用分块方案训练并评测。离线只算 PSNR 和 SSIM 时可加 --skip-lpips
python run.py --scene data/site --out runs/site --cell 4 --axes xy --hold 8
```

最终模型是 **`runs/site/final.ply`**，可以用支持三阶球谐的 3DGS 查看器打开。`run.json` 记录命令选项和训练、测试划分，`settings.json` 记录重建参数，`metrics.json` 保存测试结果。相同命令可以复用已完成的阶段，修改配置时请换用新输出目录。

| 参数 | 选择建议 |
|---|---|
| `--cell 4` | 网格边长按场景单位计算。只有公制场景中的 4 才表示 4 米。尺度未知时可用 `--cell 0` 根据相机位置估计分块平面和边长。 |
| `--axes xy` | 选择分块平面。Y 轴向上用 `xz`，X 轴向上用 `yz`。第三个方向不切分。 |
| `--budget 150` | 每个局部训练任务的照片数上限，包括重叠视角。 |
| `--hold 8` | 按相对文件名排序，从第 0 张开始每 8 张留一张测试。`--hold 0` 用所有照片训练，不计算测试指标。 |
| `--kind outdoor` | 默认为室外。室内场景可用 `--kind indoor`。 |

### 4. 分别训练、渲染和评测

如果已经完成上一步，可以直接运行 `render.py` 查看结果。

```bash
python train.py --scene data/site --out runs/site --cell 4 --axes xy --hold 8
python render.py --run runs/site --split test
python evaluate.py --run runs/site
```

渲染结果和文件名映射保存在 `runs/site/renders/test/`。也可以用 `--split train` 或 `--split all` 查看其他相机。评测需要预留测试视角，并会输出原图与渲染图并排的 `preview.png`。如果输入场景搬了位置，可以给渲染和评测命令加上 `--scene`。另见[小样本完整验证](docs/regression.md)。

### 项目目录

| 路径 | 用途 |
|---|---|
| [run.py](run.py) · [命令行接口](blockwise/cli.py) · [流程调度](blockwise/pipeline.py) | 解析参数，加载已有结果，依次执行各阶段 |
| [data](blockwise/data/) · [partitioning](blockwise/partitioning/) | 读取 COLMAP、划分测试集、估计可见性、分配相机 |
| [training](blockwise/training/) | 局部与全局训练、损失函数和高斯分裂 |
| [fusion](blockwise/fusion/) | 提取核心点、恢复跨块细节、过滤近相机高斯并合并模型 |
| [refinement](blockwise/refinement/) | 曝光补偿、球谐调整、室内背景 |
| [rendering](blockwise/rendering/) | 渲染、读写 PLY 和评测 |
| [configs](configs/) | 默认参数、室内外预设、Mini-Splatting2 训练计划 |
| [third_party](third_party/) · [extensions](extensions/) | 内置训练器、头文件和 CUDA 源码 |
| [scripts](scripts/) · [tests](tests/) | 安装、编译和回归测试 |
| [benchmarks](benchmarks/) · [results](results/) | 对比实验、逐视角指标和渲染图 |

## 实验结果

下表为测试集平均 PSNR，单位为 dB，越高越好。Mip-NeRF 360 的总体结果对 9 个场景等权平均，已包含室内和室外两组。

| 数据集 | 原始 3DGS | Mini-Splatting2 | Blockwise 3DGS | 评测范围 |
|---|---:|---:|---:|---|
| SmallCity | 21.080 | 20.758 | **23.304** | 室外，728 个测试视角 |
| Mip-NeRF 360 室外 | 24.700 | 24.652 | **24.898** | 5 个场景 |
| Mip-NeRF 360 室内 | 31.130 | 30.742 | **31.935** | 4 个场景 |
| Mip-NeRF 360 总体 | 27.558 | 27.359 | **28.026** | 9 个场景 |
| Uni10K | 21.939 | 20.385 | 待完成 | 1,258 个测试视角 |

开发过程中参考过这些数据集的表现。[完整实验记录](docs/results.md)列出了 SSIM、VGG LPIPS、效果退化的场景以及计算成本。

### SmallCity 渲染对比

与原始 3DGS 相比，Blockwise 3DGS 在 **728 个测试视角中的 693 个**取得了更高的 PSNR。两种方法的[训练预算](docs/results.md#resources-and-scope)不同，Blockwise 3DGS 约有 1,130 万个高斯点，原始 3DGS 约有 154 万个。

![SmallCity 全部 728 个测试视角的 PSNR 变化，按增益从低到高排列](results/smallcity.svg)

每组图片使用同一个测试相机。点击可查看 1024 × 690 的 PNG 原图。PSNR 在整幅图像上计算，包含原照片中被涂黑的区域。

#### 临街店面 · `pass1_0984` · +7.05 dB

| 原始 3DGS | Mini-Splatting2 | Blockwise 3DGS |
| :---: | :---: | :---: |
| [<img src="results/smallcity/pass1_0984-3dgs.png" alt="店面和停放车辆的渲染结果 · 3DGS" width="288">](results/smallcity/pass1_0984-3dgs.png) | [<img src="results/smallcity/pass1_0984-mini.png" alt="店面和停放车辆的渲染结果 · Mini-Splatting2" width="288">](results/smallcity/pass1_0984-mini.png) | [<img src="results/smallcity/pass1_0984-blockwise.png" alt="店面和停放车辆的渲染结果 · Blockwise 3DGS" width="288">](results/smallcity/pass1_0984-blockwise.png) |
| 21.65 dB | 22.22 dB | 28.71 dB |

可以对比车库门上的文字和右下方深色汽车的挡风玻璃。

#### 人行横道 · `pass2_0189` · +0.74 dB

| 原始 3DGS | Mini-Splatting2 | Blockwise 3DGS |
| :---: | :---: | :---: |
| [<img src="results/smallcity/pass2_0189-3dgs.png" alt="人行横道与踏板车的渲染结果 · 3DGS" width="288">](results/smallcity/pass2_0189-3dgs.png) | [<img src="results/smallcity/pass2_0189-mini.png" alt="人行横道与踏板车的渲染结果 · Mini-Splatting2" width="288">](results/smallcity/pass2_0189-mini.png) | [<img src="results/smallcity/pass2_0189-blockwise.png" alt="人行横道与踏板车的渲染结果 · Blockwise 3DGS" width="288">](results/smallcity/pass2_0189-blockwise.png) |
| 24.32 dB | 22.63 dB | 25.07 dB |

这个视角的提升较小。可以对比沥青纹理、斑马线边缘和右侧的踏板车。

#### 失败案例 · `pass4_0991` · −6.56 dB

| 原始 3DGS | Mini-Splatting2 | Blockwise 3DGS |
| :---: | :---: | :---: |
| [<img src="results/smallcity/pass4_0991-3dgs.png" alt="前景有暗斑的街景渲染结果 · 3DGS" width="288">](results/smallcity/pass4_0991-3dgs.png) | [<img src="results/smallcity/pass4_0991-mini.png" alt="前景有暗斑的街景渲染结果 · Mini-Splatting2" width="288">](results/smallcity/pass4_0991-mini.png) | [<img src="results/smallcity/pass4_0991-blockwise.png" alt="前景有暗斑的街景渲染结果 · Blockwise 3DGS" width="288">](results/smallcity/pass4_0991-blockwise.png) |
| 14.75 dB | 12.52 dB | 8.19 dB |

前景出现大面积暗斑，遮挡了建筑和道路。这是 SmallCity 中退化最明显的视角。共有 5 个视角的 PSNR 下降超过 3 dB。详见[遮罩敏感性分析](docs/results.md#smallcity)和[逐视角指标](results/views.csv)。

[拖动对比失败视角](https://yyyykf.github.io/blockwise-3dgs/zh/#pass4_0991) · [复现实验](docs/results.md#reproduce-the-runs) · [逐场景指标](results/scenes.csv) · [GPU 环境配置](docs/setup.md)

## 局限与许可

- 部分测试视角仍会出现近相机遮挡和漂浮物。SmallCity 照片中的黑色遮罩也会影响整图指标。
- 多视角反馈需要让每个局部模型渲染所有训练相机，计算量随局部任务数和训练相机数的乘积增长。运行前请查看[硬件与存储需求](docs/results.md#resources-and-scope)。
- 仓库不包含数据集和预训练权重。内置的 Gaussian-Splatting 代码限非商业研究和评测使用。再分发前请查看[第三方许可和修改说明](THIRD_PARTY.md)及[分发条款](docs/setup.md#distribution)。

## 参考文献

[下载 BibTeX](references.bib) · [英文完整引用](README.md#references) · [上游实现](THIRD_PARTY.md) · [数据集下载](docs/results.md#reproduce-the-runs)

- **三维高斯表示与渲染**采用 Kerbl 等人的 [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)（ACM TOG 2023）。
- **局部训练与共用渲染器**采用 Fang 和 Wang 的 [Mini-Splatting2](https://arxiv.org/abs/2411.12788v1)，对应[上游代码](https://github.com/fatPeter/mini-splatting2)。相关工作包括 [Mini-Splatting](https://arxiv.org/abs/2403.14166) 和 [Taming 3DGS](https://doi.org/10.1145/3680528.3687694)。
- **相机与初始点云**采用 [COLMAP 模型格式](https://colmap.github.io/format.html)，参见 Schönberger 和 Frahm 的 [Structure-from-Motion Revisited](https://colmap.github.io/bibliography.html)（CVPR 2016）。
- **数据集**包括 [SmallCity](https://repo-sam.inria.fr/fungraph/hierarchical-3d-gaussians/)、[Uni10K](https://huggingface.co/datasets/mattia-durso/Uni10K) 和 [Mip-NeRF 360](https://jonbarron.info/mipnerf360/)。
- **图像质量评估**使用 [SSIM](https://doi.org/10.1109/TIP.2003.819861) 和基于 [VGG](https://arxiv.org/abs/1409.1556) 的 [LPIPS](https://richzhang.github.io/PerceptualSimilarity/)。
- **其他大场景重建方法**可参考 [VastGaussian](https://arxiv.org/abs/2402.17427) 和 [CityGaussian](https://arxiv.org/abs/2404.01133)。上表没有评测这两种方法。
