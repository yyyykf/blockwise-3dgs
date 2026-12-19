"""Typed reconstruction settings. Only supplied fields override the checked-in recipe."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

from blockwise.runtime import ROOT


@dataclass(frozen=True)
class Partition:
    margin: float
    overlap: float
    sample_limit: int
    depth_tolerance: float
    proximity_weight: float
    min_views: int
    auto_min_views: int
    support_ratio: float
    auto_share: float


@dataclass(frozen=True)
class Fusion:
    core_limit: int
    support_voxel: float
    max_scale: float
    dedup_voxel: float
    min_logit: float
    logit_reduction: float
    min_weight: float
    max_radius: int
    min_views: int
    min_win_ratio: float
    min_log_gain: float
    extra_limit: int
    guard_neighbors: int
    guard_cap: float
    guard_fraction: float


@dataclass(frozen=True)
class Training:
    seed: int
    initial_voxel: float
    max_initial_scale: float
    weak_psnr: float
    mip_target_views: int
    fusion_prune: float
    refine_prune: float
    dense_prune: float


@dataclass(frozen=True)
class Densification:
    min_views: int
    min_opacity: float
    min_scale: float
    fresh_growth: float
    growth: float
    fresh_offset: float
    offset: float
    fresh_shrink: float
    shrink: float
    opacity_power: float
    refine_power: float
    dense_power: float
    default_power: float


@dataclass(frozen=True)
class Background:
    passes: int
    count: int
    brightness: float


@dataclass(frozen=True)
class Stage:
    passes: int
    split_after: list[int]
    cap: int
    resolution_divisor: int
    learning_rates: list[float]
    decay: list[float]


@dataclass(frozen=True)
class Settings:
    partition: Partition
    fusion: Fusion
    training: Training
    densification: Densification
    background: Background
    stages: dict[str, Stage]


def _validate_numbers(value, expected, key):
    if isinstance(expected, list):
        if not isinstance(value, list):
            raise ValueError(f"Expected an array at {key}")
        for item in value:
            _validate_numbers(item, 1 if key.endswith("split_after") else 1.0, key)
        return
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"Expected a finite number at {key}")
    if isinstance(expected, int) and type(value) is not int:
        raise ValueError(f"Expected an integer at {key}")
    if not key.endswith("min_logit") and value < 0:
        raise ValueError(f"Negative setting at {key}")


def _override(target, edits, prefix=""):
    if not isinstance(edits, dict):
        raise ValueError(f"Expected a JSON object at {prefix or 'root'}")
    for key, value in edits.items():
        path = prefix + key
        if key not in target:
            raise ValueError(f"Unknown configuration key {path}")
        if isinstance(target[key], dict):
            _override(target[key], value, path + ".")
        else:
            _validate_numbers(value, target[key], path)
            target[key] = value


def load_settings(path: Path | None = None) -> Settings:
    raw = json.loads((ROOT / "configs/default.json").read_text())
    if path is not None:
        _override(raw, json.loads(path.read_text()))
    settings = Settings(
        Partition(**raw["partition"]),
        Fusion(**raw["fusion"]),
        Training(**raw["training"]),
        Densification(**raw["densification"]),
        Background(**raw["background"]),
        {name: Stage(**params) for name, params in raw["stages"].items()},
    )
    p, f, d, t = (
        settings.partition,
        settings.fusion,
        settings.densification,
        settings.training,
    )
    if (
        min(
            p.sample_limit,
            f.min_views,
            f.max_scale,
            f.max_radius,
            f.guard_neighbors,
            f.core_limit,
            f.dedup_voxel,
            f.support_voxel,
            t.initial_voxel,
            t.max_initial_scale,
            d.shrink,
            d.fresh_shrink,
            settings.background.count,
            settings.background.passes,
        )
        <= 0
    ):
        raise ValueError("Counts, voxel widths and scale factors must be positive")
    if max(f.min_win_ratio, p.auto_share, d.min_opacity) > 1:
        raise ValueError("View fractions must be between zero and one")
    for name, stage in settings.stages.items():
        if (
            stage.passes < 1
            or stage.resolution_divisor < 1
            or len(stage.learning_rates) != 6
            or len(stage.decay) != 6
            or any(i < 1 or i > stage.passes for i in stage.split_after)
        ):
            raise ValueError(f"Invalid training schedule for {name}")
    return settings


def save_settings(out, settings, *, legacy=False):
    path = out / "settings.json"
    values = asdict(settings)
    if path.exists():
        if json.loads(path.read_text()) != values:
            raise ValueError("Use a new output directory for different settings")
    elif legacy and settings != load_settings():
        raise ValueError("A legacy run can resume only with default settings")
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(values, indent=2, allow_nan=False))
        tmp.replace(path)
