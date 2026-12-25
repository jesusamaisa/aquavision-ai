"""Split the videos so that no scene appears on both sides.

Two properties of the data make a naive split misleading:

* The original Brackish detection split was drawn frame by frame, so frames of the same video are
  in training and test.
* BrackishMOT splits by video, but some videos were recorded seconds apart and show the same
  starfish at the same place.

Videos are therefore grouped into recording sessions first, and whole sessions are assigned to
training, validation or test. BrackishMOT replaced the original file names by numbers; the recording
times are recovered by matching the boxes with the original annotations. Nine sequences are new and
have no known time. The camera never moves, so the slowly changing sea bed in the background shows
which session they are closest to.
"""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from aquavision.config import CLASSES
from aquavision.dataset import Sequence

SPLITS = ("train", "val", "test")
TARGET_SHARE = {"train": 0.65, "val": 0.15, "test": 0.20}
SESSION_GAP = timedelta(minutes=30)


def original_annotations(folder: Path) -> tuple[dict[str, set], dict[str, set[str]]]:
    """Read box centres and official splits of every original video."""
    centres: dict[str, set] = defaultdict(set)
    official: dict[str, set[str]] = defaultdict(set)
    for split in ("train", "valid", "test"):
        data = json.loads((folder / f"{split}_groundtruth.json").read_text())
        files = {}
        for image in data["images"]:
            video, frame = Path(image["file_name"]).stem.rsplit("-", 1)
            files[image["id"]] = video, int(frame)
            official[video].add(split)
        for annotation in data["annotations"]:
            video, frame = files[annotation["image_id"]]
            x, y, w, h = annotation["bbox"]
            # The original annotations use half-size frames: doubling x + w/2 gives 2x + w.
            centres[video].add((frame, round((2 * x + w) / 10), round((2 * y + h) / 10)))
    return dict(centres), dict(official)


def match_recording(sequence: Sequence, centres: dict[str, set]) -> tuple[str | None, float]:
    """Find the original video whose boxes coincide with those of ``sequence``."""
    truth = sequence.ground_truth
    middle = (truth[:, 2:4] + truth[:, 4:6]) / 2
    own = {
        (int(f), round(x / 10), round(y / 10))
        for f, (x, y) in zip(truth[:, 0], middle, strict=True)
    }
    scores = {video: len(own & boxes) / len(own) for video, boxes in centres.items()}
    best = max(scores, key=scores.get)
    # True matches share at least a fifth of the boxes; unrelated videos share below one percent.
    return (best, scores[best]) if scores[best] > 0.2 else (None, scores[best])


def recording_times(video: str) -> tuple[datetime, datetime]:
    """Parse start and end from ``2019-02-20_19-01-02to2019-02-20_19-01-13_1``."""
    start, end = video.rsplit("_", 1)[0].split("to")
    return tuple(datetime.strptime(t, "%Y-%m-%d_%H-%M-%S") for t in (start, end))


def assign_sessions(recordings: dict[str, str | None]) -> dict[str, str]:
    """Group sequences with a known recording time that are less than ``SESSION_GAP`` apart."""
    timed = sorted((recording_times(v), name) for name, v in recordings.items() if v)
    sessions, previous_end, current = {}, None, ""
    for (start, end), name in timed:
        if previous_end is None or start - previous_end > SESSION_GAP:
            current = start.strftime("%Y-%m-%d_%H-%M")
        sessions[name] = current
        previous_end = max(end, previous_end) if previous_end else end
    return sessions


def background_fingerprint(sequence: Sequence) -> np.ndarray:
    """Describe the static sea bed of a sequence as a unit vector.

    The median over time removes the animals, subtracting a blurred copy removes the lighting.
    """
    frames = sequence.frames
    chosen = np.linspace(0, len(frames) - 1, 9).astype(int)
    stack = [cv2.imread(str(frames[i]), cv2.IMREAD_REDUCED_GRAYSCALE_4) for i in chosen]
    median = np.median(stack, axis=0).astype(np.float32)
    texture = median - cv2.GaussianBlur(median, (0, 0), 12)
    texture = texture[texture.shape[0] // 2 :].ravel()
    texture -= texture.mean()
    return texture / np.linalg.norm(texture)


def place_untimed(sequences: list[Sequence], sessions: dict[str, str]) -> tuple[dict, float]:
    """Add sequences without a recording time to the session with the most similar background.

    Also returns how often this rule finds the right session for sequences whose time is known.
    """
    with ProcessPoolExecutor(8) as pool:
        prints = np.stack(list(pool.map(background_fingerprint, sequences)))
    names = [s.name for s in sequences]
    timed = np.array([n in sessions for n in names])
    similarity = prints @ prints.T
    np.fill_diagonal(similarity, -1)
    similarity[:, ~timed] = -1
    nearest = [sessions[names[i]] for i in similarity.argmax(axis=1)]
    in_group = list(sessions.values())
    checks = [
        nearest[i] == sessions[n]
        for i, n in enumerate(names)
        if n in sessions and in_group.count(sessions[n]) > 1
    ]
    placed = {n: nearest[i] for i, n in enumerate(names) if n not in sessions}
    return sessions | placed, float(np.mean(checks))


def assign_splits(counts: dict[str, np.ndarray], trials: int = 20_000, seed: int = 0) -> dict:
    """Distribute sessions so that frames and every class come close to ``TARGET_SHARE``.

    ``counts`` holds ``[frames, boxes of class 0, boxes of class 1, ...]`` per session. Random
    assignments are drawn and the best balanced one is kept; model results are never used here.
    """
    names = sorted(counts)
    table = np.stack([counts[n] for n in names]).astype(float)
    table /= table.sum(axis=0)
    target = np.array([TARGET_SHARE[s] for s in SPLITS])
    rng = np.random.default_rng(seed)
    draws = rng.choice(len(SPLITS), size=(trials, len(names)), p=target)
    best, best_error = None, np.inf
    for draw in draws:
        shares = np.stack([table[draw == i].sum(axis=0) for i in range(len(SPLITS))])
        error = (((shares - target[:, None]) / target[:, None]) ** 2).sum()
        if error < best_error:
            best, best_error = draw, error
    return {name: SPLITS[i] for name, i in zip(names, best, strict=True)}


def build_split(sequences: list[Sequence], annotation_folder: Path) -> dict:
    """Recover recordings, group them into sessions and assign each session to a split."""
    centres, official = original_annotations(annotation_folder)
    recordings = {s.name: match_recording(s, centres)[0] for s in sequences}
    known = [v for v in recordings.values() if v]
    if len(set(known)) != len(known):
        raise ValueError("two sequences were matched to the same recording")
    sessions, accuracy = place_untimed(sequences, assign_sessions(recordings))
    counts: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(1 + len(CLASSES)))
    for s in sequences:
        per_class = np.bincount(s.ground_truth[:, 6].astype(int), minlength=len(CLASSES))
        counts[sessions[s.name]] += np.concatenate([[len(s.frames)], per_class])
    splits = assign_splits(counts)
    return {
        "session_gap_minutes": SESSION_GAP.total_seconds() / 60,
        "original_videos": len(official),
        "original_videos_in_several_splits": sum(len(s) > 1 for s in official.values()),
        "background_match_accuracy": round(accuracy, 3),
        "sequences": {
            s.name: {
                "recording": recordings[s.name],
                "session": sessions[s.name],
                "split": splits[sessions[s.name]],
                "official_split": s.official_split,
            }
            for s in sequences
        },
    }
