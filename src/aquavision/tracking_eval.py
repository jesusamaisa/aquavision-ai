"""Run the full pipeline on videos and score the tracks with HOTA, IDF1 and MOTA."""

import contextlib
import io
from collections.abc import Iterable
from types import SimpleNamespace

import cv2
import numpy as np
from trackeval.metrics import CLEAR, HOTA, Identity

from aquavision.boxes import iou_matrix, xyxy_to_cxcywh
from aquavision.config import CLASSES
from aquavision.dataset import Sequence
from aquavision.detector import Detections, Detector
from aquavision.tracker import Tracker, TrackerConfig

# Rows of ``frame, track, x1, y1, x2, y2, class``, the layout of ``Sequence.ground_truth``.
Tracks = np.ndarray


def detect_sequence(detector: Detector, sequence: Sequence) -> list[Detections]:
    """Detect objects in every frame, keeping weak ones for the second association step."""
    return [detector(cv2.imread(str(path)), confidence=0.05) for path in sequence.frames]


def track_sequence(
    detections: Iterable[Detections], config: TrackerConfig
) -> tuple[Tracks, np.ndarray]:
    """Track precomputed detections; also return the number of animals counted per class."""
    tracker, rows = Tracker(config), []
    for frame, found in enumerate(detections, start=1):
        for t in tracker.update(found.boxes, found.scores, found.classes):
            rows.append([frame, t.track_id, *t.box, t.class_id])
    counted = [t.class_id for t in tracker.confirmed_tracks()]
    counts = np.bincount(np.array(counted, dtype=int), minlength=len(CLASSES))
    return np.array(rows, dtype=float).reshape(-1, 7), counts


class _Boxes:
    """The few attributes that the Ultralytics tracker reads from its own result type."""

    def __init__(self, boxes: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh, self.conf, self.cls = boxes, conf, cls

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, index) -> "_Boxes":
        return _Boxes(self.xywh[index], self.conf[index], self.cls[index])


def reference_tracks(detections: Iterable[Detections]) -> Tracks:
    """Track with the ByteTrack implementation of Ultralytics, as an independent check."""
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.utils import matching

    matching.linear_assignment.__defaults__ = (False,)  # use SciPy instead of the "lap" package
    settings = SimpleNamespace(
        track_high_thresh=0.5,
        track_low_thresh=0.1,
        new_track_thresh=0.6,
        track_buffer=30,
        match_thresh=0.8,
        fuse_score=False,
    )
    tracker, rows = BYTETracker(settings), []
    for frame, found in enumerate(detections, start=1):
        result = tracker.update(
            _Boxes(xyxy_to_cxcywh(found.boxes), found.scores, found.classes), None
        )
        rows += [[frame, r[4], *r[:4], r[6]] for r in result]
    return np.array(rows, dtype=float).reshape(-1, 7)


def true_counts(sequence: Sequence) -> np.ndarray:
    """Number of annotated individuals per class."""
    identities = np.unique(sequence.ground_truth[:, [1, 6]], axis=0)
    return np.bincount(identities[:, 1].astype(int), minlength=len(CLASSES))


def _trackeval_input(truth: Tracks, tracks: Tracks, frames: int) -> dict:
    """Build the dictionary TrackEval expects for one sequence."""
    truth_ids = {v: i for i, v in enumerate(np.unique(truth[:, 1]))}
    track_ids = {v: i for i, v in enumerate(np.unique(tracks[:, 1]))}
    data: dict = {"gt_ids": [], "tracker_ids": [], "similarity_scores": []}
    for frame in range(1, frames + 1):
        own, found = truth[truth[:, 0] == frame], tracks[tracks[:, 0] == frame]
        data["gt_ids"].append(np.array([truth_ids[v] for v in own[:, 1]], dtype=int))
        data["tracker_ids"].append(np.array([track_ids[v] for v in found[:, 1]], dtype=int))
        # A box with the wrong class is no match, however well it overlaps.
        same_class = own[:, None, 6] == found[None, :, 6]
        data["similarity_scores"].append(iou_matrix(own[:, 2:6], found[:, 2:6]) * same_class)
    return data | {
        "num_timesteps": frames,
        "num_gt_ids": len(truth_ids),
        "num_tracker_ids": len(track_ids),
        "num_gt_dets": len(truth),
        "num_tracker_dets": len(tracks),
    }


def score_tracks(items: dict[str, tuple[Tracks, Tracks, int]]) -> dict[str, float]:
    """Score ``{sequence: (truth, tracks, frames)}`` over all sequences together."""
    with contextlib.redirect_stdout(io.StringIO()):
        metrics = {"hota": HOTA(), "clear": CLEAR(), "identity": Identity()}
        inputs = {name: _trackeval_input(*item) for name, item in items.items()}
        total = {
            key: metric.combine_sequences(
                {name: metric.eval_sequence(data) for name, data in inputs.items()}
            )
            for key, metric in metrics.items()
        }
    return {
        "hota": float(np.mean(total["hota"]["HOTA"])),
        "det_a": float(np.mean(total["hota"]["DetA"])),
        "ass_a": float(np.mean(total["hota"]["AssA"])),
        "mota": float(total["clear"]["MOTA"]),
        "idf1": float(total["identity"]["IDF1"]),
        "id_switches": int(total["clear"]["IDSW"]),
        "fragments": int(total["clear"]["Frag"]),
    }
