"""Train detectors with Ultralytics and run them on evaluation frames."""

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from aquavision.config import PROCESSED, ROOT, SPLIT_FILE, WEIGHTS
from aquavision.dataset import Sequence, sampled_frames, write_data_yaml
from aquavision.detector import Detections

# Keep the library's settings inside the project instead of the user profile.
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "data" / "ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

STRIDE = 5
EPOCHS = 15
RUNS = ROOT / "runs"


def _ultralytics():
    Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    import ultralytics

    quiet = {"sync": False, "mlflow": False, "clearml": False, "comet": False, "dvc": False}
    ultralytics.settings.update(quiet | {"weights_dir": str(WEIGHTS / "pretrained")})
    return ultralytics


def load_split() -> dict[str, dict]:
    """Read the committed assignment of sequences to splits."""
    return json.loads(SPLIT_FILE.read_text())["sequences"]


def image_lists(
    sequences: list[Sequence], variant: str, leaky: bool = False, seed: int = 0
) -> Path:
    """Write the image lists of a data variant and return its ``data.yaml``.

    ``leaky=True`` imitates a frame-level random split for the leakage experiment: training images
    are drawn from all videos, including neighbours of the test frames. The number of training
    images and the test frames themselves stay the same.
    """
    split, folder = load_split(), PROCESSED / variant
    lists: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    for s in sequences:
        images = [folder / "images" / s.name / f"{f:06d}.jpg" for f in sampled_frames(s, STRIDE)]
        lists[split[s.name]["split"]] += images
    if leaky:
        between = [
            PROCESSED / f"{variant}_between" / "images" / s.name / f"{f:06d}.jpg"
            for s in sequences
            if split[s.name]["split"] == "test"
            for f in sampled_frames(s, STRIDE, offset=2)
        ]
        pool = sorted(lists["train"] + lists["val"] + between)
        size = len(lists["train"])
        chosen = np.random.default_rng(seed).permutation(len(pool))
        lists["train"] = [pool[i] for i in sorted(chosen[:size])]
        lists["val"] = [pool[i] for i in sorted(chosen[size:])][: len(lists["val"])]
    return write_data_yaml(folder, "leaky" if leaky else "session", lists)


def train_model(
    name: str,
    data: Path,
    weights: str = "yolo11n.pt",
    epochs: int = EPOCHS,
    size: int = 640,
    batch: int = 16,
    seed: int = 0,
) -> dict:
    """Train one detector for a fixed number of epochs and keep the final checkpoint.

    The usual choice, the epoch with the best validation score, mostly follows noise here: the
    validation videos show one jellyfish and three shrimps, and those two classes are a third of
    the average.
    """
    ultralytics = _ultralytics()
    target = WEIGHTS / f"{name}.pt"
    info_file = target.with_suffix(".json")
    if target.exists() and info_file.exists():
        return json.loads(info_file.read_text())
    family = ultralytics.RTDETR if weights.startswith("rtdetr") else ultralytics.YOLO
    model = family(str(WEIGHTS / "pretrained" / weights))
    start = time.time()
    model.train(
        data=str(data),
        epochs=epochs,
        imgsz=size,
        batch=batch,
        seed=seed,
        project=str(RUNS),
        name=name,
        exist_ok=True,
        close_mosaic=3,
        # Worker processes start slowly on Windows and copy the image cache, so the images stay in
        # this process and several trainings run side by side instead.
        cache="ram" if size <= 640 else False,
        workers=0,
        plots=False,
        verbose=False,
    )
    shutil.copy(RUNS / name / "weights" / "last.pt", target)
    info = {
        "name": name,
        "weights": weights,
        "epochs": epochs,
        "image_size": size,
        "batch": batch,
        "seed": seed,
        "train_images": len(Path(str(data.parent / "train.txt")).read_text().splitlines()),
        "minutes": round((time.time() - start) / 60, 1),
    }
    info_file.write_text(json.dumps(info, indent=2))
    return info


def predict_torch(
    name: str, sequences: list[Sequence], variant: str = "none", size: int = 640
) -> dict[tuple[str, int], Detections]:
    """Run a trained checkpoint on the evaluation frames of ``sequences``."""
    ultralytics = _ultralytics()
    is_detr = json.loads((WEIGHTS / f"{name}.json").read_text())["weights"].startswith("rtdetr")
    model = (ultralytics.RTDETR if is_detr else ultralytics.YOLO)(str(WEIGHTS / f"{name}.pt"))
    keys, paths, scales = [], [], []
    for s in sequences:
        for frame in sampled_frames(s, STRIDE):
            keys.append((s.name, frame))
            paths.append(str(PROCESSED / variant / "images" / s.name / f"{frame:06d}.jpg"))
            scales.append(s.width)
    predictions = {}
    for start in range(0, len(paths), 16):
        results = model.predict(
            paths[start : start + 16], imgsz=size, conf=0.001, iou=0.7, max_det=300, verbose=False
        )
        for key, width, r in zip(keys[start:], scales[start:], results, strict=False):
            boxes = r.boxes.xyxy.cpu().numpy() * (width / r.orig_shape[1])
            predictions[key] = Detections(
                boxes, r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
            )
    return predictions
