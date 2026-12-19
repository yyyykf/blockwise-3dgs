"""Schedule isolated jobs sequentially per GPU. Re-run to resume completed jobs."""

import argparse, subprocess, sys, os, time, fcntl
from pathlib import Path
from blockwise.presets import CUSTOM, add_options, options

SCENES = "bicycle bonsai garden counter stump kitchen flowers room treehill".split()
INDOOR = {"bonsai", "counter", "kitchen", "room"}


def schedule():
    p = argparse.ArgumentParser()
    add_options(p)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--methods",
        nargs="+",
        choices=["gs", "mini", "ours"],
        default=["gs", "mini", "ours"],
    )
    p.add_argument("--scenes", nargs="+", default=SCENES, choices=SCENES)
    p.add_argument("--gpus", nargs="+", type=int)
    p.add_argument("--min-free", type=int, default=24576)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--train-only", action="store_true")
    mode.add_argument(
        "--wait-trained",
        action="store_true",
        help="Score each job once its training process writes elapsed.txt",
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = list(
        dict.fromkeys((scene, method) for scene in a.scenes for method in a.methods)
    )
    busy = {}
    bad = []
    while jobs or busy:
        for gpu, (job, proc, lock, log) in list(busy.items()):
            if proc.poll() is None:
                continue
            log.close()
            lock.close()
            print(time.ctime(), "END", job, gpu, proc.returncode, flush=True)
            if proc.returncode:
                bad.append(job)
            del busy[gpu]
        marker = "elapsed.txt" if a.train_only else "metrics.json"
        jobs = [(s, m) for s, m in jobs if not (a.out / s / m / marker).exists()]
        ready = [
            j
            for j in jobs
            if not a.wait_trained or (a.out / j[0] / j[1] / "elapsed.txt").exists()
        ]
        if ready:
            mem = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            for free, gpu in sorted(
                [(int(v), int(i)) for i, v in (l.split(",") for l in mem.splitlines())],
                reverse=True,
            ):
                if (
                    not ready
                    or gpu in busy
                    or free <= a.min_free
                    or (a.gpus and gpu not in a.gpus)
                ):
                    continue
                lock = (a.out / f"gpu{gpu}.lock").open("a")
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lock.close()
                    continue
                scene, m = ready.pop(0)
                jobs.remove((scene, m))
                out = a.out / scene / m
                out.mkdir(parents=True, exist_ok=True)
                if (out / "metrics.json").exists() or (
                    a.train_only and (out / "elapsed.txt").exists()
                ):
                    lock.close()
                    continue
                indoor = scene in INDOOR
                cmd = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).with_name("run.py")),
                    "--scene",
                    str(a.data / scene),
                    "--out",
                    str(out),
                    "--method",
                    m,
                    "--port",
                    str(7530 + gpu),
                    "--images",
                    "images_2" if indoor else "images_4",
                    "--kind",
                    "indoor" if indoor else "outdoor",
                    "--profile",
                    "mip360",
                    "--cell",
                    "0",
                ]
                if m == "ours":
                    cfg = options(a, "indoor" if indoor else "outdoor")
                    cmd.extend(["--preset", cfg["preset"]])
                    if cfg["preset"] == "custom":
                        for k in CUSTOM:
                            val = getattr(a, k)
                            if val is not None:
                                cmd.append("--" + k.replace("_", "-"))
                                if val is not True:
                                    cmd.append(str(val))
                if a.train_only:
                    cmd.append("--train-only")
                log = (out / "job.log").open("a")
                print(time.ctime(), "START", scene, m, gpu, free, flush=True)
                proc = subprocess.Popen(
                    cmd,
                    env=dict(
                        os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4"
                    ),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                busy[gpu] = ((scene, m), proc, lock, log)
        if busy or jobs:
            time.sleep(10)
    if bad:
        raise RuntimeError(bad)
    print("DONE", flush=True)


if __name__ == "__main__":
    schedule()
