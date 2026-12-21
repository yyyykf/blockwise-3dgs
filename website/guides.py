"""Localized guide metadata and examples generated from the release data."""

import csv
import json
from pathlib import Path
from string import Template

HERE = Path(__file__).resolve().parent
GUIDES = {
    "blockwise-training": (
        (
            "Blockwise 3DGS training for large scenes",
            "Plan overlapping COLMAP camera groups, check coverage and recover detail across block boundaries.",
        ),
        (
            "大场景 3DGS 分块训练教程",
            "从 COLMAP 相机分组到跨块融合，检查视角覆盖，找回分块边界的细节。",
        ),
    ),
    "densification": (
        (
            "How to tune 3DGS densification for large scenes",
            "Calculate split steps from your training view count and check why a scheduled split might add no Gaussians.",
        ),
        (
            "大场景 3DGS 致密化间隔怎么设？",
            "输入训练图数，计算各阶段的分裂步数，排查到达致密化轮次却没有新增高斯的原因。",
        ),
    ),
    "5000-photos": (
        (
            "Training 3D Gaussian Splatting with Thousands of Photos",
            "Estimate the training budget, reproduce the SmallCity comparison and inspect a view that lost 6.56 dB.",
        ),
        (
            "用 5,000 张照片训练 3D Gaussian Splatting",
            "估算训练预算，复现 SmallCity 对比实验，检查一个下降了 6.56 dB 的视角。",
        ),
    ),
}


def schedule(zh):
    stages = json.loads((HERE.parent / "configs/default.json").read_text())["stages"]
    rows = []
    for name in ("fresh", "native", "fusion", "unified", "refine", "dense", "polish"):
        stage = stages[name]
        passes = stage["split_after"]
        rounds = ", ".join(map(str, passes)) or "—"
        steps = " · ".join(f"{v * 5000:,}" for v in passes) or "—"
        rows.append(
            f'<tr><th scope="row">{name}</th><td>{stage["passes"]}</td>'
            f'<td>{rounds}</td><td data-passes="{rounds}">{steps}</td></tr>'
        )
    label = "留出测试集后的训练图数" if zh else "Training views after holdout"
    headings = (
        ("阶段", "总轮数", "分裂轮次", "阶段内基础步数")
        if zh
        else ("Stage", "Passes", "Split after pass", "Base steps in stage")
    )
    headers = "".join(f'<th scope="col">{h}</th>' for h in headings)
    return f"""<div class="schedule">
<label hidden>{label}<input id="views" type="number" min="2" max="10000000" value="5000" required></label>
<div class="tablebox"><table><thead><tr>{headers}</tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
<output for="views" aria-live="polite"></output></div>"""


def comparison(key, zh, root, home, psnr):
    caption = "全图 PSNR · 拖动对比" if zh else "Full-frame PSNR · Open slider"
    panels = []
    for method, label in (("3dgs", "3DGS"), ("blockwise", "Blockwise 3DGS")):
        src = f"{root}images/{key}-{method}.png"
        panels.append(f"""<a href="{src}"><img src="{src}" width="1024" height="690"
        alt="SmallCity {key} · {label}" loading="lazy">
        <span>{label} <b>{psnr[key, label]:.2f} dB</b></span></a>""")
    return f"""<figure><div>{"".join(panels)}</div>
    <figcaption>SmallCity · {key} · <a href="{home}#{key}">{caption} ↗</a></figcaption></figure>"""


def smallcity_metrics():
    with (HERE.parent / "results/scenes.csv").open() as f:
        rows = list(csv.DictReader(f))
    result = []
    for method in ("3DGS", "Mini-Splatting2", "Blockwise 3DGS"):
        row = next(
            r for r in rows if r["scene"] == "SmallCity" and r["method"] == method
        )
        cells = "".join(
            f"<td>{float(row[k]):.3f}</td>" for k in ("psnr", "ssim", "lpips")
        )
        result.append(f'<tr><th scope="row">{method}</th>{cells}</tr>')
    return "\n".join(result)


def guide_content(slug, zh, shell, doc, home, root, psnr):
    lang = "zh" if zh else "en"
    template = Template(
        (HERE / "guides" / f"{slug}.{lang}.html").read_text(encoding="utf-8")
    )
    examples = {}
    if slug == "blockwise-training":
        cmd = "python run.py --scene data/site --out runs/xy4 --axes xy --cell 4 --budget 150"
        examples["plan"] = shell(cmd + " --plan-only")
        examples["train"] = shell(cmd)
        examples["car"] = comparison("pass4_0461", zh, root, home, psnr)
    elif slug == "densification":
        examples["schedule"] = schedule(zh)
        examples["config"] = (
            shell("""printf '%s\\n' '{"stages":{"fresh":{"split_after":[4,8,12]}}}' > later.json
python run.py --scene data/site --out runs/later --cell 0 --config later.json""")
        )
    elif slug == "5000-photos":
        examples["metrics"] = smallcity_metrics()
        examples["prepare"] = shell(
            "python prepare_scene.py smallcity raw/small_city data/smallcity"
        )
        cmd = "python run.py --scene data/smallcity --out runs/smallcity/ours --preset outdoor --axes xy --cell 4 --hold 8"
        examples["run"] = shell(cmd + " --plan-only\n" + cmd)
        examples["baselines"] = shell(
            "\n".join(
                f"python run.py --scene data/smallcity --out runs/smallcity/{m} --method {m} --compact-baseline --hold 8"
                for m in ("gs", "mini")
            )
        )
        examples["store"] = comparison("pass1_0984", zh, root, home, psnr)
        examples["failure"] = comparison("pass4_0991", zh, root, home, psnr)
    return template.substitute(doc=doc, home=home, **examples)
