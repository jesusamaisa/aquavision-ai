"""The experiment plan: which data variants and which models are trained."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from aquavision.config import PROCESSED, RAW, ROOT, WEIGHTS
from aquavision.dataset import build_variant, load_sequences
from aquavision.enhance import CLASSICAL, ENHANCERS


@dataclass(frozen=True)
class Experiment:
    """One training run."""

    name: str
    variant: str = "none"
    weights: str = "yolo11n.pt"
    size: int = 640
    batch: int = 16
    seed: int = 0
    leaky: bool = False


# Ordered by importance, so that an interrupted run still answers the main questions.
EXPERIMENTS = [
    Experiment("yolo11n"),
    Experiment("yolo11n_leaky", leaky=True),
    *(Experiment(f"yolo11n_{name}", variant=name) for name in ENHANCERS if name != "none"),
    Experiment("yolo11n_s1", seed=1),
    Experiment("yolo11n_leaky_s1", leaky=True, seed=1),
    Experiment("yolo11n_s2", seed=2),
    Experiment("yolo26n", weights="yolo26n.pt"),
    Experiment("yolo11s", weights="yolo11s.pt"),
    Experiment("yolov8s", weights="yolov8s.pt"),
    Experiment("yolo11n_960", size=960, batch=8),
]


def build_datasets() -> None:
    """Write the training images of every variant that does not exist yet."""
    from aquavision.funie import gpu_enhancer
    from aquavision.train import STRIDE, load_split

    sequences = load_sequences(RAW)
    for name in CLASSICAL:
        if not (PROCESSED / name).exists():
            build_variant(sequences, PROCESSED / name, ENHANCERS[name], STRIDE, workers=8)
    if not (PROCESSED / "funie_gan").exists():
        build_variant(sequences, PROCESSED / "funie_gan", gpu_enhancer(WEIGHTS), STRIDE)
    if not (PROCESSED / "none_between").exists():
        split = load_split()
        held_out = [s for s in sequences if split[s.name]["split"] == "test"]
        target = PROCESSED / "none_between"
        build_variant(held_out, target, ENHANCERS["none"], STRIDE, offset=2, workers=8)


def run_experiment(name: str) -> dict:
    """Train one experiment of the plan in this process."""
    from aquavision.train import image_lists, train_model

    e = next(e for e in EXPERIMENTS if e.name == name)
    data = image_lists(load_sequences(RAW), e.variant, leaky=e.leaky)
    return train_model(e.name, data, weights=e.weights, size=e.size, batch=e.batch, seed=e.seed)


def run_all(parallel: int = 2) -> list[str]:
    """Train everything that is still missing and return the names of failed runs."""
    logs = ROOT / "runs" / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def run(e: Experiment) -> int:
        if (WEIGHTS / f"{e.name}.json").exists():
            return 0
        command = [sys.executable, "-m", "aquavision.cli", "train", e.name]
        with (logs / f"{e.name}.log").open("w", encoding="utf-8") as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"{e.name}: {'done' if code == 0 else f'FAILED ({code})'}", flush=True)
        return code

    with ThreadPoolExecutor(parallel) as pool:
        codes = list(pool.map(run, EXPERIMENTS))
    return [e.name for e, code in zip(EXPERIMENTS, codes, strict=True) if code]
