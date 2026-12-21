"""Build the bilingual project site and guides from the published measurements."""

import argparse
import csv
import json
import shutil
import statistics
from html import escape
from pathlib import Path

if __package__:
    from .guides import GUIDES, guide_content
else:
    from guides import GUIDES, guide_content

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
REPO = "https://github.com/yyyykf/blockwise-3dgs"
BASE = "https://yyyykf.github.io/blockwise-3dgs/"
DOC = REPO + "/blob/main/"
METHODS = {"3dgs": "3DGS", "mini": "Mini-Splatting2", "blockwise": "Blockwise 3DGS"}
VIEWS = {
    "pass4_0461": (
        "Parked cars",
        "路边车辆",
        "Compare the white car’s mirror, wheel and the texture of the road.",
        "对比右下方白车的后视镜、车轮和路面纹理。",
    ),
    "pass1_0984": (
        "Storefront",
        "临街店面",
        "Look at the garage lettering and the reflections in the windshield.",
        "注意车库墙上的小字和前挡风玻璃的反光。",
    ),
    "pass2_0189": (
        "Crosswalk",
        "人行横道",
        "The gain is smaller here. Look at the painted stripes and the scooter.",
        "这张图的提升较小，可以对比斑马线边缘和踏板车。",
    ),
    "pass4_0991": (
        "Failure case",
        "失败案例",
        "A dark artifact obscures the street. This was the largest drop vs. original 3DGS on SmallCity.",
        "暗斑遮挡了街道。与原始 3DGS 相比，这是 SmallCity 中 PSNR 退化最明显的视角。",
    ),
}
LANG = {"en": "", "zh-Hans": "zh/", "x-default": ""}
ICONS = {
    "github": '<path fill="currentColor" stroke="none" d="M12 .7a11.5 11.5 0 0 0-3.64 22.42c.58.1.79-.25.79-.55v-2.16c-3.2.7-3.87-1.36-3.87-1.36-.52-1.33-1.28-1.69-1.28-1.69-1.04-.71.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.76 2.69 1.25 3.35.96.1-.75.4-1.25.73-1.54-2.56-.29-5.25-1.28-5.25-5.69 0-1.26.45-2.28 1.19-3.09-.12-.29-.52-1.46.11-3.04 0 0 .97-.31 3.16 1.18a11 11 0 0 1 5.76 0c2.19-1.49 3.16-1.18 3.16-1.18.63 1.58.23 2.75.11 3.04.74.81 1.19 1.83 1.19 3.09 0 4.42-2.7 5.39-5.27 5.68.42.36.78 1.06.78 2.14v3.17c0 .31.21.66.8.55A11.5 11.5 0 0 0 12 .7Z"/>',
    "open": '<path d="M5 19 19 5M6 5h13v13"/>',
    "expand": '<path d="M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6"/>',
    "close": '<path d="m5 5 14 14M5 19 19 5"/>',
    "split": '<path d="m8 7-5 5 5 5m8-10 5 5-5 5"/>',
    "down": '<path d="m6 9 6 6 6-6"/>',
    "copy": '<rect x="8" y="8" width="13" height="13" rx="2"/><path d="M15 5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2"/>',
    "camera": '<path d="M3 6h4l2-3h6l2 3h4q1 0 1 2v10q0 2-2 2H4q-2 0-2-2V8q0-2 1-2Z"/><circle cx="12" cy="13" r="4"/>',
}


def icon(name):
    return f'<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linejoin="round" stroke-linecap="round" stroke-width="1.9">{ICONS[name]}</svg>'


def scores():
    with (RESULTS / "views.csv").open() as f:
        return {
            (r["view"].split(".")[0], r["method"]): float(r["psnr"])
            for r in csv.DictReader(f)
            if r["scene"] == "SmallCity"
        }


def benchmarks(zh):
    indoor = {"bonsai", "counter", "kitchen", "room"}
    with (RESULTS / "scenes.csv").open() as f:
        rows = list(csv.DictReader(f))
    scenes = {r["scene"] for r in rows if r["scene"].islower()}
    assert len(scenes) == 9
    groups = [
        ("SmallCity", {"SmallCity"}),
        ("Mip-NeRF 360 · " + ("室外" if zh else "Outdoor"), scenes - indoor),
        ("Mip-NeRF 360 · " + ("室内" if zh else "Indoor"), indoor),
        ("Mip-NeRF 360 · " + ("全部" if zh else "All"), scenes),
    ]
    result = []
    for label, group in groups:
        values = []
        for method in METHODS.values():
            group_rows = [
                r for r in rows if r["scene"] in group and r["method"] == method
            ]
            assert len(group_rows) == len(group)
            values.append(statistics.mean(float(r["psnr"]) for r in group_rows))
        result.append(
            f'<tr><th scope="row">{label}</th>'
            + "".join(f"<td>{x:.3f}</td>" for x in values)
            + "</tr>"
        )
    return "\n".join(result)


def guide_links(zh, home, current=""):
    links = []
    for i, (key, guide) in enumerate(GUIDES.items(), 1):
        if key != current:
            title, desc = guide[zh]
            links.append(f"""<a class="reading" href="{home}guides/{key}/">
<span class="overline">0{i}</span><span><b>{escape(title)}</b>
<small>{escape(desc)}</small></span>{icon("open")}</a>""")
    return "".join(links)


def render(zh, slug=""):
    def t(en, cn):
        return cn if zh else en

    lang = t("en", "zh-Hans")
    suffix = f"guides/{slug}/" if slug else ""
    home = "../../" if slug else "./"
    root = ("../../" if slug else "") + ("../" if zh else "") or "./"
    url = BASE + LANG[lang] + suffix
    readme = DOC + t("README.md", "README.zh-CN.md")
    title = t(
        "Blockwise 3DGS | Large-scale 3D Gaussian Splatting & Densification",
        "Blockwise 3DGS | 大场景三维高斯重建、分块训练与致密化",
    )
    desc = t(
        "Learn how blockwise training and Gaussian densification scale to thousands of COLMAP photos. Compare 3DGS and Mini-Splatting2 renders on SmallCity.",
        "如何用几千张照片训练 3DGS？了解大场景分块训练、相机可见性分配、高斯致密化间隔和跨块融合。拖动对比 SmallCity 上原始 3DGS、Mini-Splatting2 和 Blockwise 3DGS 的真实渲染结果。",
    )
    if slug:
        headline, desc = GUIDES[slug][zh]
        title = headline + " | Blockwise 3DGS"
    alternates = "\n".join(
        f'<link rel="alternate" hreflang="{key}" href="{BASE}{path}{suffix}">'
        for key, path in LANG.items()
    )
    meta = {
        "@context": "https://schema.org",
        "@type": "SoftwareSourceCode",
        "name": "Blockwise 3DGS",
        "description": desc,
        "url": url,
        "inLanguage": lang,
        "codeRepository": REPO,
        "programmingLanguage": ["Python", "CUDA"],
        "image": BASE + "images/pass4_0461-blockwise.png",
    }
    share_image = meta["image"]
    if slug:
        meta = {
            "@context": "https://schema.org",
            "@type": "TechArticle",
            "headline": headline,
            "description": desc,
            "url": url,
            "inLanguage": lang,
            "isPartOf": BASE + LANG[lang],
            "about": "3D Gaussian Splatting",
        }
    nav = {
        "compare": t("Compare", "渲染对比"),
        "method": t("Method", "方法"),
        "results": t("Results", "实验结果"),
        "start": t("Quick start", "快速开始"),
        "guides": t("Guides", "教程"),
    }
    prefix = home if slug else ""
    links = "".join(
        f'<a href="{prefix}#{key}">{label}</a>' for key, label in nav.items()
    )
    psnr = scores()
    thumbs = []
    for i, (key, info) in enumerate(VIEWS.items()):
        orig, mini, ours = [psnr[key, m] for m in METHODS.values()]
        name = info[zh]
        thumbs.append(f"""<a class="thumb" href="#{key}" data-id="{key}" data-original="{orig}" data-mini="{mini}" data-ours="{ours}" data-caption="{info[2 + zh]}" aria-current="{str(i == 0).lower()}">
          <img width="1024" height="690" src="{root}images/{key}-blockwise.png" alt="SmallCity · {name} · Blockwise 3DGS" fetchpriority="low">
          <span>{name}<small>{ours - orig:+.2f} dB</small></span></a>""")
    first = next(iter(VIEWS))
    original = t("Original 3DGS", "原始 3DGS")
    alt = VIEWS[first][zh]
    code = """git clone https://github.com/yyyykf/blockwise-3dgs.git
cd blockwise-3dgs
conda env create -f environment.yml
conda activate blockwise-3dgs
bash scripts/setup.sh"""
    run = """python run.py --scene data/site --out runs/site --cell 0 --plan-only
python run.py --scene data/site --out runs/site --cell 0"""

    def shell(cmd):
        return f'<div class="shell"><pre><code>{escape(cmd)}</code></pre><button aria-label="{t("Copy commands", "复制命令")}">{icon("copy")}<span>{t("Copy", "复制")}</span></button></div>'

    viewer_script = "" if slug else f'<script defer src="{root}site.js"></script>'
    head = f"""<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title>
<meta name="description" content="{desc}">
<link rel="sitemap" type="application/xml" href="{BASE}sitemap.xml">
<link rel="canonical" href="{url}">
{alternates}
<meta property="og:type" content="{"article" if slug else "website"}">
<meta property="og:site_name" content="Blockwise 3DGS">
<meta property="og:title" content="{escape(title)}">
<meta property="og:description" content="{desc}">
<meta property="og:url" content="{url}">
<meta property="og:image" content="{share_image}">
<meta property="og:image:alt" content="{t("SmallCity street rendered by Blockwise 3DGS", "Blockwise 3DGS 渲染的 SmallCity 街道")}">
<meta name="twitter:card" content="summary_large_image">
<meta name="theme-color" content="#fafaf8">
<script type="application/ld+json">{json.dumps(meta, ensure_ascii=False)}</script>
<link rel="icon" href="{root}mark.svg" type="image/svg+xml">
<link rel="stylesheet" href="{root}site.css">
<script defer src="{root}guide.js"></script>
{viewer_script}
</head>
<body>
<header><div class="bar wrap">
<a class="wordmark" href="{home}"><img src="{root}mark.svg" alt="" width="33" height="35">Blockwise 3DGS</a>
<nav aria-label="{t("Section navigation", "页面导航")}">{links}</nav>
<div class="tools"><div class="language"><a lang="en" hreflang="en" href="{root}{suffix}"{t(' aria-current="page"', "")}>EN</a><span>/</span><a lang="zh-Hans" hreflang="zh-Hans" href="{root}zh/{suffix}"{t("", ' aria-current="page"')}>中文</a></div>
<a class="github" href="{REPO}">{icon("github")}GitHub {icon("open")}</a></div></div></header>
"""
    footer = f"""<footer><div class="wrap"><p>{t("Built on", "本项目基于")} <a href="https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/">3D Gaussian Splatting</a> {t("and", "和")} <a href="https://arxiv.org/abs/2411.12788v1">Mini-Splatting2</a>{t(".", "。")} {t("Bundled 3DGS code is for non-commercial research and evaluation.", "内置的 3DGS 代码仅限非商业研究和评测。")}</p>
<div class="links"><a href="{DOC}THIRD_PARTY.md">{t("Licenses", "许可")}</a><a href="{DOC}README.md#references">{t("References", "参考文献")}</a><a href="{REPO}">GitHub ↗</a></div></div></footer>
</body></html>
"""

    if slug:
        content = guide_content(slug, zh, shell, DOC, home, root, psnr)
        return (
            head
            + f"""<main class="wrap guide">
<article>
<a class="overline" href="{home}#guides">← {t("Training guides", "训练教程")}</a>
<h1>{escape(headline)}</h1>
{content}
</article>
<aside><h2>{t("Related guides", "延伸阅读")}</h2>{guide_links(zh, home, slug)}</aside>
</main>"""
            + footer
        )

    return (
        head
        + f"""<main>
<div class="intro">
<canvas aria-hidden="true" id="city"></canvas>
<h1>Blockwise <span>3DGS</span></h1>
<p>{t("Large-scale 3D Gaussian Splatting from thousands of photos", "<span>用数千张照片分块训练，</span><span>重建一个完整的 3D 高斯场景</span>")}</p>
</div>
<section id="compare" class="wrap comparison" aria-label="{t("Interactive SmallCity render comparisons", "SmallCity 渲染对比")}">
<div id="viewer">
<div class="frame">
<img class="render" id="right" width="1024" height="690" src="{root}images/{first}-blockwise.png" fetchpriority="high" alt="Blockwise 3DGS · SmallCity · {alt}">
<img class="render" id="left" width="1024" height="690" src="{root}images/{first}-3dgs.png" fetchpriority="high" alt="{original} · SmallCity · {alt}">
<div class="seam"><span>{icon("split")}</span></div>
<input class="slider" type="range" min="0" max="100" value="50" aria-label="{t("Drag to compare renders", "拖动分隔线对比渲染图")}">
<label class="tag base"><span id="baseline">{original}</span>{icon("down")}<select aria-label="{t("Comparison baseline", "选择对比方法")}"><option value="3dgs">{original}</option><option value="mini">Mini-Splatting2</option></select><span id="orig-score">{psnr[first, "3DGS"]:.2f} dB</span></label>
<div class="tag ours"><i></i>Blockwise 3DGS<span id="our-score">{psnr[first, "Blockwise 3DGS"]:.2f} dB</span></div>
<div class="camera">{icon("camera")}SmallCity <span>/</span> <b>{first}</b></div>
<button id="expand" aria-label="{t("Show full frame", "查看完整画幅")}">{icon("expand")}{icon("close")}</button>
</div>
</div>
<dialog aria-label="{t("Full-frame comparison", "完整画幅对比")}"></dialog>
<div class="thumbs">{"".join(thumbs)}</div>
<div class="caption"><p aria-live="polite" id="caption">{VIEWS[first][2 + zh]}</p>
<span>{t("Full-frame PSNR", "全图 PSNR")} · <a id="before" href="{root}images/{first}-3dgs.png">{t("Left PNG", "左图 PNG")}</a> / <a id="after" href="{root}images/{first}-blockwise.png">{t("Right PNG", "右图 PNG")}</a></span></div>
<noscript><p>{t("Enable JavaScript for the slider, or browse the full comparisons in the", "开启 JavaScript 使用滑块，或直接查看")} <a href="{readme}">README</a>.</p></noscript>
</section>
<section id="method" class="wrap section">
<p class="overline">01 / {t("Method", "方法")}</p>
<h2>{t("How blockwise training works", "大场景 3DGS 分块训练如何实现？")}</h2>
<p class="lead">{t("With 30,000 training steps and 5,000 photos, each photo gets just six updates on average. We train local models on overlapping sets of views, then use all training cameras to recover details across block boundaries.", "用 5,000 张照片训练 30,000 步，平均每张照片只参与 6 次更新。我们让局部模型集中训练有重叠的视角，再用所有训练相机找回跨越分块边界的细节。")}</p>
<div class="steps">
<article><canvas width="630" height="240" aria-hidden="true"></canvas><h3>{t("Partition by visibility", "按可见性分配相机")}</h3>
<p>{t("Project the initial point cloud into COLMAP cameras. Each photo has a primary block and can support neighboring blocks. Local Mini-Splatting2 jobs train on up to 150 images for 18,000 steps.", "把初始点云投影到 COLMAP 相机。每张照片有一个主块，也能为相邻块提供重叠视角。每个局部任务最多使用 150 张图，用 Mini-Splatting2 训练 18,000 步。")}</p></article>
<article><canvas width="630" height="240" aria-hidden="true"></canvas><h3>{t("Densify by camera coverage", "按相机遍历轮次致密化")}</h3>
<p>{t("A global model visits every training camera once per base pass. On selected passes, it accumulates projected gradients across the views before splitting eligible Gaussians.", "全局模型在每个基础轮次遍历所有训练相机。在指定轮次内累积屏幕空间梯度，轮末再分裂满足条件的高斯。照片越多，两次分裂之间的步数就越多。")}</p></article>
<article><canvas width="630" height="240" aria-hidden="true"></canvas><h3>{t("Fuse into one model", "跨块融合成一个模型")}</h3>
<p>{t("Compare local and global renders against the same training photos. Recover details that win across views, filter duplicates and near-camera floaters, then refine one standard 3DGS PLY.", "将局部和全局渲染分别与同一张训练照片比较，找回在多个视角下误差更低的细节。去重并过滤相机附近的漂浮物，联合优化后输出一个标准 3DGS PLY。")}</p></article>
</div>
<details><summary>{t("How do I set the 3DGS densification interval for 5,000 photos?", "5,000 张照片训练 3DGS，致密化间隔怎么设？")}{icon("down")}</summary>
<p>{t("Original 3DGS specifies <code>densification_interval</code> in steps. In Blockwise 3DGS, the default global <code>fresh</code> stage uses <code>split_after</code> at passes 3, 6 and 10. With 5,000 training views after the holdout, those are steps 15,000, 30,000 and 50,000 in that stage. Splits still depend on visibility, opacity, scale and the point budget.", "原始 3DGS 的 <code>densification_interval</code> 按迭代步数计算。本项目在全局模型的 <code>fresh</code> 阶段默认用 <code>split_after</code> 指定第 3、6、10 轮。如果扣除测试集后有 5,000 张训练图，对应本阶段内第 15,000、30,000、50,000 步。是否实际分裂还要看有效观测次数、不透明度、高斯尺度和点数上限。")} <a href="{DOC}configs/default.json">{t("Default schedule", "查看默认配置")} ↗</a></p></details>
<details><summary>{t("How do overlapping blocks avoid cutting off objects?", "分块训练后，怎样减少边界缺失和漂浮物？")}{icon("down")}</summary>
<p>{t("A car can cross a cell boundary. Each local job includes a margin of 1.25 cell widths on each side. A Gaussian outside the cell can still contribute if its local patch consistently fits the photos better than the global render. This check uses training views only.", "一辆车可能横跨两个网格。局部训练时，每侧额外保留 1.25 倍网格边长的保护区。如果局部模型在多张训练图的对应区域比全局模型更接近原图，就有机会保留网格外的细节。这个筛选过程只使用训练视角。")} <a href="{DOC}docs/method.md">{t("Method and ablations", "方法与消融实验")} ↗</a></p></details>
</section>
<section id="results" class="wrap section">
<p class="overline">02 / {t("Results", "实验结果")}</p>
<h2>{t("Held-out view quality", "未参与训练的视角，效果如何？")}</h2>
<div class="numbers">
<div><strong>+2.224 <small>dB</small></strong>{t("Mean PSNR gain on SmallCity", "SmallCity 平均 PSNR 提升")}</div>
<div><strong>693 <small>/ 728</small></strong>{t("SmallCity views improved", "SmallCity 中效果提升的视角数")}</div>
<div><strong>+0.467 <small>dB</small></strong>{t("Mean PSNR gain on Mip-NeRF 360", "Mip-NeRF 360 平均 PSNR 提升")}</div>
</div>
<div class="tablebox"><table>
<caption>{t("Average PSNR in dB · Higher is better", "平均 PSNR，单位 dB，越高越好")}</caption>
<thead><tr><th>{t("Dataset", "数据集")}</th><th>3DGS</th><th>Mini-Splatting2</th><th>Blockwise 3DGS</th></tr></thead>
<tbody>{benchmarks(zh)}</tbody></table></div>
<p>{t("Gains are relative to original 3DGS. Mip-NeRF 360 averages nine scenes equally. On SmallCity the full-frame scores include blacked-out regions. Five views lost more than 3 dB, including", "增益均以原始 3DGS 为基准。Mip-NeRF 360 取 9 个场景的等权平均。SmallCity 评测包含照片中的黑色遮罩区域，有 5 个视角下降超过 3 dB，其中降幅最大的是")} <a href="#pass4_0991">pass4_0991 (−6.56 dB)</a>{t(".", "。")}</p>
<p>{t("The training budgets differ. On SmallCity, Blockwise 3DGS used 11.30 million Gaussians and 20.36 cumulative task hours, compared with 1.54 million and 0.65 hours for 3DGS. Task time includes CPU work and does not measure wall-clock time.", "各方法的训练预算不同。在 SmallCity 上，Blockwise 3DGS 约有 1,130 万个高斯点，累计任务用时 20.36 小时。原始 3DGS 约有 154 万个高斯点，累计任务用时 0.65 小时。累计用时包含 CPU 任务，不等于实际等待时间。")}</p>
<div class="links"><a href="{DOC}docs/results.md">{t("Full benchmarks", "完整评测")} ↗</a><a href="{DOC}results/views.csv">{t("Per-view scores", "逐视角数据")} ↗</a></div>
</section>
<section id="start" class="wrap section">
<p class="overline">03 / {t("Quick start", "快速开始")}</p>
<h2>{t("Reconstruct your own scene", "重建自己的场景")}</h2>
<p>{t("Start on Linux with an NVIDIA GPU, CUDA Toolkit 12.6, a compatible C++ compiler and Conda. The repository includes both trainers and the CUDA extensions.", "准备 Linux、NVIDIA GPU、CUDA Toolkit 12.6、兼容的 C++ 编译器和 Conda。仓库已经包含训练器和 CUDA 扩展。")}</p>
{shell(code)}
<p>{t("Place undistorted images in <code>data/site/images</code> and the registered COLMAP model in <code>data/site/sparse/0</code>. Preview the automatic grid on CPU, then train and evaluate.", "把去畸变照片放入 <code>data/site/images</code>，完成配准的 COLMAP 模型放入 <code>data/site/sparse/0</code>。先在 CPU 上检查自动分块，再训练和评测。")}</p>
{shell(run)}
<p>{t("Open <code>runs/site/final.ply</code> in a 3DGS viewer that supports degree-three spherical harmonics.", "用支持三阶球谐的 3DGS 查看器打开 <code>runs/site/final.ply</code>。")}</p>
<div class="links"><a href="{readme}">{t("Read the guide", "中文使用指南")} ↗</a><a href="{DOC}docs/setup.md">{t("GPU setup", "GPU 配置")} ↗</a><a href="{DOC}references.bib">BibTeX ↗</a></div>
</section>
<section id="guides" class="wrap section">
<p class="overline">04 / {t("Guides", "教程")}</p>
<h2>{t("3DGS training guides", "3DGS 训练教程")}</h2>
{guide_links(zh, home)}
</section>
</main>
"""
        + footer
    )


def build(out):
    (out / "zh").mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    for name in ("site.css", "site.js", "guide.js", "mark.svg"):
        shutil.copyfile(HERE / name, out / name)
    for view in VIEWS:
        for key in METHODS:
            name = f"{view}-{key}.png"
            shutil.copyfile(RESULTS / "smallcity" / name, out / "images" / name)
    urls = []
    for zh in (False, True):
        for slug in ("", *GUIDES):
            path = ("zh/" if zh else "") + (f"guides/{slug}/" if slug else "")
            target = out / path
            target.mkdir(parents=True, exist_ok=True)
            (target / "index.html").write_text(render(zh, slug), encoding="utf-8")
            urls.append(BASE + path)
    entries = "".join(f"  <url><loc>{escape(url)}</loc></url>\n" for url in urls)
    (out / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + entries
        + "</urlset>\n",
        encoding="utf-8",
    )
    (out / "sitemap.txt").write_text(
        "".join(url + "\n" for url in urls), encoding="utf-8"
    )
    (out / ".nojekyll").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "out", type=Path, help="Site output directory or gh-pages worktree"
    )
    build(parser.parse_args().out)
