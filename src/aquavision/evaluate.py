"""Detection metrics with uncertainty.

Every model, whatever framework it runs on, is scored by this module, so differences between two
rows of a table come from the models and not from two implementations of mAP.
"""

import contextlib
import io
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from aquavision.config import CLASSES, CORE_CLASSES
from aquavision.dataset import Sequence
from aquavision.detector import Detections

ImageKey = tuple[str, int]  # sequence name, frame number
SCORES = ("map50", "map50_95", "map50_core", "map50_95_core")
_CORE = [CLASSES.index(name) for name in CORE_CLASSES]


@dataclass
class DetectionResult:
    """Metrics of one model on one set of images."""

    summary: dict[str, float]
    per_class: dict[str, dict[str, float]]
    _evaluator: COCOeval
    _keys: list[ImageKey]

    def bootstrap(self, groups: dict[str, str], repeats: int = 300, seed: int = 0) -> np.ndarray:
        """Recompute ``SCORES`` on resampled groups, shape ``(repeats, len(SCORES))``.

        Frames of one session are not independent, so whole sessions are drawn with replacement.
        Calls with the same seed draw the same sessions, which allows paired comparisons.
        """
        members: dict[str, list[int]] = defaultdict(list)
        for index, (sequence, _) in enumerate(self._keys):
            members[groups[sequence]].append(index)
        names = sorted(members)
        rng = np.random.default_rng(seed)
        values = []
        for _ in range(repeats):
            chosen = [i for g in rng.choice(names, len(names)) for i in members[g]]
            values.append(self._scores(chosen))
        return np.array(values)

    def _scores(self, images: list[int]) -> tuple[float, ...]:
        source = self._evaluator
        params = source._paramsEval
        n_images, n_areas = len(params.imgIds), len(params.areaRng)
        table = np.empty((len(params.catIds), n_images), dtype=object)
        for k in range(len(params.catIds)):
            start = k * n_areas * n_images  # area range 0 is "all sizes"
            table[k, :] = source.evalImgs[start : start + n_images]
        clone = COCOeval(iouType="bbox")
        clone.params = _copy_params(params, len(images))
        clone._paramsEval = clone.params
        clone.evalImgs = list(table[:, images].reshape(-1))
        with contextlib.redirect_stdout(io.StringIO()):
            clone.accumulate()
        return _summaries(clone.eval["precision"][:, :, :, 0, -1])


def _copy_params(params, n_images: int):
    clone = COCOeval(iouType="bbox").params
    clone.imgIds = list(range(n_images))
    clone.catIds = params.catIds
    clone.iouThrs = params.iouThrs
    clone.maxDets = params.maxDets
    clone.areaRng = params.areaRng[:1]
    clone.areaRngLbl = params.areaRngLbl[:1]
    return clone


def _mean(precision: np.ndarray) -> float:
    valid = precision[precision > -1]
    return float(valid.mean()) if valid.size else float("nan")


def _summaries(precision: np.ndarray) -> tuple[float, ...]:
    """Compute ``SCORES`` from precision indexed by IoU threshold, recall and class."""
    core = precision[:, :, _CORE]
    return _mean(precision[0]), _mean(precision), _mean(core[0]), _mean(core)


def evaluate_detections(
    truth: dict[ImageKey, np.ndarray], predictions: dict[ImageKey, Detections]
) -> DetectionResult:
    """Score predictions against ground-truth rows of ``x1, y1, x2, y2, class``."""
    keys = sorted(truth)
    missing = [k for k in keys if k not in predictions]
    if missing:
        raise ValueError(f"no predictions for {len(missing)} images, for example {missing[0]}")
    coco = COCO()
    annotations = []
    for image_id, key in enumerate(keys, start=1):
        for x1, y1, x2, y2, class_id in truth[key]:
            w, h = x2 - x1, y2 - y1
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": int(class_id) + 1,
                    "bbox": [x1, y1, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
    coco.dataset = {
        "images": [{"id": i} for i in range(1, len(keys) + 1)],
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)],
    }
    rows = [
        [image_id, x1, y1, x2 - x1, y2 - y1, score, class_id + 1]
        for image_id, key in enumerate(keys, start=1)
        for (x1, y1, x2, y2), score, class_id in zip(
            predictions[key].boxes, predictions[key].scores, predictions[key].classes, strict=True
        )
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
        found = coco.loadRes(np.array(rows, dtype=np.float64).reshape(-1, 7)) if rows else COCO()
        if not rows:
            found.dataset = coco.dataset | {"annotations": []}
            found.createIndex()
        evaluator = COCOeval(coco, found, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    stats = evaluator.stats
    precision = evaluator.eval["precision"][:, :, :, 0, -1]
    summary = dict(zip(SCORES, _summaries(precision), strict=True)) | {"recall": stats[8]}
    per_class = {
        name: {
            "ap50": _mean(precision[0, :, k]),
            "ap50_95": _mean(precision[:, :, k]),
            "boxes": sum(a["category_id"] == k + 1 for a in annotations),
        }
        for k, name in enumerate(CLASSES)
    }
    return DetectionResult({k: float(v) for k, v in summary.items()}, per_class, evaluator, keys)


def collect_truth(sequences: Iterable[Sequence], frames) -> dict[ImageKey, np.ndarray]:
    """Ground truth of the frames chosen by ``frames(sequence)`` in original pixels."""
    return {(s.name, f): s.boxes(f)[:, 2:7] for s in sequences for f in frames(s)}
