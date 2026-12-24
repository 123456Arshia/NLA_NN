"""Run Phase 2 on a Kaggle GPU. This file is uploaded to Kaggle as a private script.

It does what notebooks/Phase2_Colab.ipynb does, without Google Drive. Kaggle
stops long runs, so training pauses in time and keeps its progress in the
output. A later run that has this output attached as its input continues it.

SETTINGS is replaced when the script is uploaded.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SETTINGS = {"commit": "main", "quick": True, "hours": 8.0}

START = time.time()
WORK = Path(os.environ.get("NLANN_WORK", "/kaggle/working"))
INPUT = Path(os.environ.get("NLANN_INPUT", "/kaggle/input"))
TEMPORARY = Path(os.environ.get("NLANN_TEMPORARY", "/tmp/nlann"))
SOURCE = os.environ.get("NLANN_SOURCE", "https://github.com/123456Arshia/NLA_NN")
REPO, DATA, OUT = TEMPORARY / "code", TEMPORARY / "data", WORK / "phase2"
QUICK = SETTINGS["quick"]
STEPS = 40 if QUICK else 6000
NETWORKS = ["local_8", "unet"] if QUICK else ["local_8", "local_32", "local_128", "multiscale", "unet", "fourier"]


def run(*command, cwd=REPO):
    print("$", " ".join(str(part) for part in command[-12:]), flush=True)
    subprocess.run([str(part) for part in command], cwd=cwd, check=True)


def finished_runs() -> int:
    return len(list(OUT.glob("*/done.json")))


def stage(name: str, needed: int) -> bool:
    """Train until the stage is complete or time is up."""
    hours = SETTINGS["hours"] - (time.time() - START) / 3600
    if hours > 0:
        run(sys.executable, "-W", "ignore", "-m", "train.phase2", "--data", DATA, "--output", OUT, "--stage", name, "--steps", STEPS,
            "--hours", f"{hours:.4f}", "--networks", *NETWORKS)
    return finished_runs() >= needed


def main() -> None:
    TEMPORARY.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    run("git", "clone", "--quiet", SOURCE, REPO, cwd=TEMPORARY)
    run("git", "checkout", "--quiet", SETTINGS["commit"])
    run(sys.executable, "-m", "pip", "install", "--quiet", "-r", "requirements-research.txt")

    import torch
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    if gpu:
        torch.ones(8, device="cuda").sum().item()  # Fails at once if this PyTorch does not support the GPU.
    elif not QUICK:
        raise RuntimeError("Kaggle gave this run no GPU.")
    print("Device:", gpu or "CPU", flush=True)

    # The newest attached progress wins, by number of finished runs.
    earlier = sorted(INPUT.rglob("phase2/settings.json"), key=lambda p: len(list(p.parent.glob("*/done.json"))))
    if earlier:
        saved = json.loads(earlier[-1].read_text())
        if (saved["commit"], saved["quick"]) != (SETTINGS["commit"], QUICK):
            raise RuntimeError("The attached progress belongs to another version of the code or another mode.")
        shutil.copytree(earlier[-1].parent, OUT)
        print(f"Continuing with {finished_runs()} finished runs", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "settings.json").write_text(json.dumps(SETTINGS | {"gpu": gpu}) + "\n")

    run(sys.executable, "-W", "ignore", "-m", "datasets.build_dataset", "--output", DATA, "--profile", "full", "--families", "poisson", "--no-real")
    common = ["--data", DATA, "--output", OUT, "--steps", STEPS, "--networks", *NETWORKS]
    run(sys.executable, "-W", "ignore", "-m", "train.phase2", "--stage", "speed", *common)
    complete = stage("screen", 2 * len(NETWORKS) + 2) and stage("seeds", 4 * len(NETWORKS) + 2)
    if complete:
        run(sys.executable, "-W", "ignore", "-m", "eval.phase2", "--data", DATA, "--runs", OUT,
            *(["--large", 1, "--timed", 2, "--repeats", 1] if QUICK else []))
    print(f"RESULT {'complete' if complete else 'paused'} with {finished_runs()} finished runs", flush=True)


if __name__ == "__main__":
    main()
