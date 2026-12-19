"""Reconstruction orchestration. Planning and local scheduling need no CUDA imports."""

import json
from blockwise.partitioning.assignment import plan
from blockwise.training.local import train_local_models, local_checkpoints
from blockwise.fusion.core import extract_core_gaussians
from blockwise.training.schedule import resolve_schedule


def prepare_layout(scene, args, settings):
    manifest = scene.out / "scene.json"
    if manifest.is_file():
        layout = json.loads(manifest.read_text())
    else:
        layout = plan(scene, args, settings.partition)
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(layout, indent=2))
        tmp.replace(manifest)
    counts = [(len(b["primary"]), len(b["train"])) for b in layout["blocks"]]
    print("Cell", layout["cell"], "blocks", counts, flush=True)
    return layout


def reconstruct(scene, args, settings):
    layout = prepare_layout(scene, args, settings)
    if args.plan_only:
        return
    final = scene.out / "final.ply"
    if final.is_file():
        return final

    core = "core.ply" if args.feedback else "detail.ply"
    if not (scene.out / core).is_file():
        paths = train_local_models(scene, args, layout, settings.partition)
        extract_core_gaussians(scene, layout, paths, settings.fusion, core)
    else:
        paths = local_checkpoints(scene.out, layout, args.mini_config["iterations"])

    # The native checkpoint must exist before scoring local/global patch errors.
    return train_global_model(scene, args, settings, layout, paths)


def train_global_model(scene, args, settings, layout, local_paths):
    import torch
    from blockwise.fusion.multiview import recover_multiview_details
    from blockwise.rendering.backend import load_model
    from blockwise.rendering.ply import save_model
    from blockwise.training.global_trainer import initialize_global_model, train_stage
    from blockwise.refinement.appearance import finish_appearance
    from blockwise.refinement.background import optimize_background_shell
    from blockwise.fusion.merge import prepare_stage

    schedule = resolve_schedule(settings, args.profile, args.polish, len(scene.train))
    last = next(reversed(schedule))
    unit = layout["cell"] / 4
    previous = None
    final = scene.out / "final.ply"
    for tag, stage in schedule.items():
        dest = (
            final if tag == last and not args.indoor_shell else scene.out / f"{tag}.ply"
        )
        if dest.exists():
            previous = dest
            continue
        if (
            tag == "fusion"
            and args.feedback
            and not (scene.out / "detail.ply").exists()
        ):
            recover_multiview_details(
                scene,
                layout,
                local_paths,
                settings.fusion,
                args.feedback,
                args.camera_guard,
            )
            torch.cuda.empty_cache()
        if previous is None:
            torch.manual_seed(settings.training.seed)
            model = initialize_global_model(scene, unit, settings.training)
        else:
            model = load_model(previous)
        prepare_stage(model, tag, scene.out, settings.training)
        train_stage(scene, model, unit, tag, stage, settings)
        if tag == last:
            finish_appearance(scene, model, args.band3, args.preserve_mean)
        save_model(model, dest)
        del model
        torch.cuda.empty_cache()
        previous = dest
    if args.indoor_shell:
        model = load_model(previous)
        optimize_background_shell(
            scene, model, settings.background, settings.training.seed
        )
        save_model(model, final)
    return final
