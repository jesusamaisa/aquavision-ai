"""Multi-object tracking by detection.

Two association strategies are implemented on the same Kalman filter:

* ``two_stage=False`` is a SORT-style tracker: only confident detections are matched.
* ``two_stage=True`` is ByteTrack (Zhang et al., 2022): tracks that found no confident detection
  get a second chance with the weak ones. A fish that fades behind murky water keeps its identity
  instead of being counted twice.
"""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from aquavision.boxes import cxcywh_to_xyxy, iou_matrix, xyxy_to_cxcywh


@dataclass(frozen=True)
class TrackerConfig:
    """Thresholds of the association step."""

    high_threshold: float = 0.5
    low_threshold: float = 0.1
    new_track_threshold: float = 0.6
    match_iou: float = 0.2
    second_match_iou: float = 0.5
    max_lost_frames: int = 30
    min_hits: int = 2
    two_stage: bool = True


class KalmanBox:
    """Constant-velocity Kalman filter on box centre, width and height.

    Noise grows with the box size: a large fish moves more pixels per frame than a small one.
    """

    POSITION_WEIGHT = 1 / 20
    VELOCITY_WEIGHT = 1 / 160

    def __init__(self, measurement: np.ndarray) -> None:
        """Start at the measured box with zero velocity."""
        self.mean = np.concatenate([measurement, np.zeros(4)])
        position, velocity = self._noise(measurement)
        self.covariance = np.diag(np.concatenate([2 * position, 10 * velocity]) ** 2)
        self._transition = np.eye(8)
        self._transition[:4, 4:] = np.eye(4)

    def _noise(self, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        size = np.maximum(np.array([box[2], box[3], box[2], box[3]]), 1.0)
        return self.POSITION_WEIGHT * size, self.VELOCITY_WEIGHT * size

    def predict(self) -> None:
        """Advance the state by one frame."""
        position, velocity = self._noise(self.mean[:4])
        process = np.diag(np.concatenate([position, velocity]) ** 2)
        self.mean = self._transition @ self.mean
        self.mean[2:4] = np.maximum(self.mean[2:4], 1.0)
        self.covariance = self._transition @ self.covariance @ self._transition.T + process

    def update(self, measurement: np.ndarray) -> None:
        """Correct the state with a matched detection."""
        position, _ = self._noise(self.mean[:4])
        innovation_covariance = self.covariance[:4, :4] + np.diag(position**2)
        gain = np.linalg.solve(innovation_covariance, self.covariance[:4, :]).T
        self.mean = self.mean + gain @ (measurement - self.mean[:4])
        self.covariance = self.covariance - gain @ innovation_covariance @ gain.T


@dataclass
class Track:
    """One tracked object."""

    track_id: int
    kalman: KalmanBox
    score: float
    first_frame: int
    last_frame: int
    hits: int = 1
    confirmed: bool = False
    votes: Counter = field(default_factory=Counter)

    @property
    def box(self) -> np.ndarray:
        """Current box estimate as ``x1, y1, x2, y2``."""
        return cxcywh_to_xyxy(self.kalman.mean[:4])[0]

    @property
    def class_id(self) -> int:
        """Class with the highest summed confidence over the track's life."""
        return self.votes.most_common(1)[0][0]


@dataclass(frozen=True)
class TrackedObject:
    """What the tracker reports for one object in one frame."""

    track_id: int
    box: np.ndarray
    score: float
    class_id: int


class Tracker:
    """Assigns a stable identity to detections across the frames of one video."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        """Start with no tracks."""
        self.config = config or TrackerConfig()
        self.frame = 0
        self.tracks: list[Track] = []
        self.finished: list[Track] = []
        self._next_id = 1

    def update(
        self, boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray
    ) -> list[TrackedObject]:
        """Process the detections of the next frame and return the visible confirmed tracks."""
        cfg = self.config
        self.frame += 1
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        classes = np.asarray(classes, dtype=int).reshape(-1)

        for track in self.tracks:
            track.kalman.predict()

        high = np.flatnonzero(scores >= cfg.high_threshold)
        unmatched, free = self._associate(self.tracks, high, boxes, scores, classes, cfg.match_iou)

        if cfg.two_stage:
            low = np.flatnonzero((scores >= cfg.low_threshold) & (scores < cfg.high_threshold))
            # Only tracks seen in the previous frame: a weak detection is not enough evidence to
            # revive an object that has been missing for a while.
            recent = [t for t in unmatched if t.last_frame == self.frame - 1]
            self._associate(recent, low, boxes, scores, classes, cfg.second_match_iou)

        for index in free:
            if scores[index] >= cfg.new_track_threshold:
                self._start(boxes[index], scores[index], classes[index])

        self._drop_stale()
        return [
            TrackedObject(t.track_id, t.box, t.score, t.class_id)
            for t in self.tracks
            if t.confirmed and t.last_frame == self.frame
        ]

    def _associate(
        self,
        tracks: list[Track],
        candidates: np.ndarray,
        boxes: np.ndarray,
        scores: np.ndarray,
        classes: np.ndarray,
        min_iou: float,
    ) -> tuple[list[Track], list[int]]:
        """Match tracks to detections with the Hungarian algorithm on IoU."""
        if not tracks or not len(candidates):
            return list(tracks), list(candidates)
        overlap = iou_matrix(np.stack([t.box for t in tracks]), boxes[candidates])
        rows, columns = linear_sum_assignment(-overlap)
        matched_tracks, matched_detections = set(), set()
        for row, column in zip(rows, columns, strict=True):
            if overlap[row, column] < min_iou:
                continue
            index = candidates[column]
            track = tracks[row]
            track.kalman.update(xyxy_to_cxcywh(boxes[index])[0])
            track.score = float(scores[index])
            track.votes[int(classes[index])] += float(scores[index])
            track.last_frame = self.frame
            track.hits += 1
            track.confirmed = track.confirmed or track.hits >= self.config.min_hits
            matched_tracks.add(row)
            matched_detections.add(column)
        return (
            [t for i, t in enumerate(tracks) if i not in matched_tracks],
            [int(c) for i, c in enumerate(candidates) if i not in matched_detections],
        )

    def _start(self, box: np.ndarray, score: float, class_id: int) -> None:
        track = Track(
            self._next_id,
            KalmanBox(xyxy_to_cxcywh(box)[0]),
            float(score),
            first_frame=self.frame,
            last_frame=self.frame,
            votes=Counter({int(class_id): float(score)}),
        )
        # Objects already present in the first frame need no second look.
        track.confirmed = self.frame == 1 or self.config.min_hits <= 1
        self.tracks.append(track)
        self._next_id += 1

    def _drop_stale(self) -> None:
        kept = []
        for track in self.tracks:
            missing = self.frame - track.last_frame
            if missing > self.config.max_lost_frames or (missing and not track.confirmed):
                if track.confirmed:
                    self.finished.append(track)
            else:
                kept.append(track)
        self.tracks = kept

    def confirmed_tracks(self) -> list[Track]:
        """Every confirmed track seen so far, including finished ones."""
        return self.finished + [t for t in self.tracks if t.confirmed]
