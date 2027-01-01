"""Describe the recordings: who is in them, how large the animals are, how murky the water is."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from aquavision.config import CLASSES, RAW
from aquavision.dataset import Sequence, load_sequences
from aquavision.train import load_split


def light(sequence: Sequence, step: int = 30) -> np.ndarray:
    """Mean gray value, contrast and sharpness of every ``step``-th frame.

    Sharpness is the variance of the Laplacian; particles in the water raise it as well.
    """
    rows = []
    for path in sequence.frames[::step]:
        gray = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        rows.append([gray.mean(), gray.std(), cv2.Laplacian(gray, cv2.CV_32F).var()])
    return np.array(rows)


def _summary(values: np.ndarray) -> dict:
    low, middle, high = np.percentile(values, (10, 50, 90))
    return {"p10": low, "median": middle, "p90": high}


def describe(network_width: int = 640) -> dict:
    """Count animals and boxes, and measure box sizes in network pixels and light per split."""
    assigned, sequences = load_split(), load_sequences(RAW)
    with ThreadPoolExecutor(4) as pool:
        measured = dict(zip((s.name for s in sequences), pool.map(light, sequences), strict=True))
    report: dict = {"splits": {}, "box_size": {}}
    for split in ("train", "val", "test"):
        own = [s for s in sequences if assigned[s.name]["split"] == split]
        boxes = np.concatenate([s.ground_truth[:, 6] for s in own]).astype(int)
        animals = np.concatenate(
            [np.unique(s.ground_truth[:, [1, 6]], axis=0)[:, 1] for s in own]
        ).astype(int)
        numbers = np.concatenate([measured[s.name] for s in own])
        report["splits"][split] = {
            "sessions": len({assigned[s.name]["session"] for s in own}),
            "videos": len(own),
            "frames": sum(len(s.frames) for s in own),
            "animals": dict(zip(CLASSES, np.bincount(animals, minlength=6), strict=True)),
            "boxes": dict(zip(CLASSES, np.bincount(boxes, minlength=6), strict=True)),
            "brightness": _summary(numbers[:, 0]),
            "contrast": _summary(numbers[:, 1]),
            "sharpness": _summary(numbers[:, 2]),
        }
    for k, name in enumerate(CLASSES):
        sizes = []
        for s in sequences:
            rows = s.ground_truth[s.ground_truth[:, 6] == k]
            area = (rows[:, 4] - rows[:, 2]) * (rows[:, 5] - rows[:, 3])
            sizes.append(np.sqrt(np.maximum(area, 0)) * network_width / s.width)
        report["box_size"][name] = _summary(np.concatenate(sizes))
    return report
