"""Translate the base pass schedule to the selected profile without mutating it."""

from dataclasses import replace
from blockwise.config import Settings, Stage

STAGE_ORDER = ("fresh", "native", "fusion", "unified", "refine", "dense", "polish")


def resolve_schedule(
    settings: Settings, profile: str, polish: str, train_views: int
) -> dict[str, Stage]:
    factor = (
        max(1, settings.training.mip_target_views / train_views)
        if profile == "mip360"
        else 1
    )
    result = {}
    for name in STAGE_ORDER:
        if name == "polish" and polish == "none":
            continue
        stage = settings.stages[name]
        milestones = [] if name == "polish" and polish != "split" else stage.split_after
        result[name] = replace(
            stage,
            passes=round(stage.passes * factor),
            split_after=[round(p * factor) for p in milestones],
        )
    return result
