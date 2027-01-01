"""Explain the mistakes of the detector at the confidence that the service uses."""

from collections import Counter

import numpy as np

from aquavision.boxes import iou_matrix
from aquavision.detector import Detections

# What can happen to an annotated animal, from best to worst.
OUTCOMES = ("found", "wrong class", "poor box", "missed")
# What can be behind a detection that is not a hit.
FALSE_ALARMS = ("wrong class", "poor box", "duplicate", "nothing there")


def match(truth: np.ndarray, found: Detections, iou: float = 0.5) -> np.ndarray:
    """Give every detection the annotated box it hits, or -1.

    ``truth`` has rows of ``x1, y1, x2, y2, class``. Confident detections choose first and every
    box can be hit once, as in the COCO evaluation.
    """
    hits = np.full(len(found.scores), -1)
    if not len(truth) or not len(hits):
        return hits
    overlap = iou_matrix(found.boxes, truth[:, :4])
    overlap[found.classes[:, None] != truth[None, :, 4]] = 0
    for i in np.argsort(-found.scores, kind="stable"):
        best = int(overlap[i].argmax())
        if overlap[i, best] >= iou:
            hits[i] = best
            overlap[:, best] = 0
    return hits


def explain(truth: np.ndarray, found: Detections) -> tuple[list[str], list[str | None]]:
    """Name the outcome of every annotated animal and the reason of every false alarm.

    A box counts as poor if it overlaps the animal by 0.1 to 0.5. Detections that are hits get
    ``None``.
    """
    hits = match(truth, found)
    if not len(truth):
        return [], ["nothing there"] * len(hits)
    if not len(hits):
        return ["missed"] * len(truth), []
    overlap = iou_matrix(found.boxes, truth[:, :4])
    same = found.classes[:, None] == truth[None, :, 4]
    outcomes = []
    for j in range(len(truth)):
        if j in hits:
            outcomes.append("found")
        elif (overlap[~same[:, j], j] >= 0.5).any():
            outcomes.append("wrong class")
        else:
            outcomes.append("poor box" if (overlap[same[:, j], j] >= 0.1).any() else "missed")
    reasons: list[str | None] = []
    for i, hit in enumerate(hits):
        if hit >= 0:
            reasons.append(None)
        elif (overlap[i, same[i]] >= 0.5).any():
            reasons.append("duplicate")
        elif (overlap[i, ~same[i]] >= 0.5).any():
            reasons.append("wrong class")
        else:
            reasons.append("poor box" if (overlap[i, same[i]] >= 0.1).any() else "nothing there")
    return outcomes, reasons


def summarise(pairs: list[tuple[np.ndarray, Detections]], names: tuple[str, ...]) -> dict:
    """Count precision, recall, F1 and the kinds of mistakes per class and in total."""
    outcomes = {name: Counter() for name in names}
    alarms = {name: Counter() for name in names}
    for truth, found in pairs:
        animals, reasons = explain(truth, found)
        for class_id, outcome in zip(truth[:, 4], animals, strict=True):
            outcomes[names[int(class_id)]][outcome] += 1
        for class_id, reason in zip(found.classes, reasons, strict=True):
            alarms[names[int(class_id)]][reason or "hit"] += 1

    def row(animals: Counter, detections: Counter) -> dict:
        hits, present, reported = detections["hit"], animals.total(), detections.total()
        return {
            "precision": hits / reported if reported else float("nan"),
            "recall": hits / present if present else float("nan"),
            "f1": 2 * hits / (reported + present) if reported + present else float("nan"),
            "animals": {k: animals[k] for k in OUTCOMES},
            "false_alarms": {k: detections[k] for k in FALSE_ALARMS},
        }

    total = row(sum(outcomes.values(), Counter()), sum(alarms.values(), Counter()))
    return {"total": total, "classes": {n: row(outcomes[n], alarms[n]) for n in names}}
