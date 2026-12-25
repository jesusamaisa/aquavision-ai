"""Read BrackishMOT sequences and write them in the YOLO training format."""

import configparser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from aquavision.config import CLASSES
from aquavision.enhance import Enhancer, to_working_size


@dataclass(frozen=True)
class Sequence:
    """One video, stored as numbered frames plus MOTChallenge ground truth."""

    path: Path
    official_split: str
    width: int
    height: int

    @property
    def name(self) -> str:
        """Folder name, for example ``brackishMOT-07``."""
        return self.path.name

    @cached_property
    def frames(self) -> list[Path]:
        """Frame files in order; frame numbers start at 1."""
        return sorted((self.path / "img1").glob("*.jpg"))

    @cached_property
    def ground_truth(self) -> np.ndarray:
        """Rows of ``frame, track, x1, y1, x2, y2, class`` with zero-based classes."""
        rows = np.loadtxt(self.path / "gt" / "gt.txt", delimiter=",", ndmin=2)
        x1, y1 = rows[:, 2], rows[:, 3]
        columns = [rows[:, 0], rows[:, 1], x1, y1, x1 + rows[:, 4], y1 + rows[:, 5], rows[:, 7] - 1]
        return np.stack(columns, axis=1)

    def boxes(self, frame: int) -> np.ndarray:
        """Ground-truth rows of one frame."""
        return self.ground_truth[self.ground_truth[:, 0] == frame]


def load_sequences(raw: Path) -> list[Sequence]:
    """Load all sequences in numeric order."""
    root = raw / "brackishmot" / "BrackishMOT"
    sequences = []
    for split in ("train", "test"):
        for path in (root / split).iterdir():
            parser = configparser.ConfigParser()
            parser.read(path / "seqinfo.ini")
            info = parser["Sequence"]
            sequences.append(Sequence(path, split, int(info["imWidth"]), int(info["imHeight"])))
    return sorted(sequences, key=lambda s: int(s.name.rsplit("-", 1)[1]))


def sampled_frames(sequence: Sequence, stride: int, offset: int = 0) -> range:
    """Frame numbers kept for detection.

    At 15 frames per second neighbouring frames are almost identical, so they add training time
    but hardly any information.
    """
    return range(1 + offset, len(sequence.frames) + 1, stride)


def yolo_labels(sequence: Sequence, frame: int) -> str:
    """Ground truth of one frame as normalised ``class cx cy w h`` lines."""
    size = np.array([sequence.width, sequence.height])
    lines = []
    for _, _, x1, y1, x2, y2, class_id in sequence.boxes(frame):
        low = np.clip([x1, y1], 0, size) / size
        high = np.clip([x2, y2], 0, size) / size
        if (high <= low).any():
            continue
        cx, cy = (low + high) / 2
        w, h = high - low
        lines.append(f"{int(class_id)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines)


def _write_sequence(
    sequence: Sequence, destination: Path, enhance: Enhancer, stride: int, offset: int
) -> None:
    images = destination / "images" / sequence.name
    labels = destination / "labels" / sequence.name
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    for frame in sampled_frames(sequence, stride, offset):
        image = enhance(to_working_size(cv2.imread(str(sequence.frames[frame - 1]))))
        cv2.imwrite(str(images / f"{frame:06d}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (labels / f"{frame:06d}.txt").write_text(yolo_labels(sequence, frame))


def build_variant(
    sequences: list[Sequence],
    destination: Path,
    enhance: Enhancer,
    stride: int,
    offset: int = 0,
    workers: int = 0,
) -> None:
    """Write the sampled frames of every sequence, enhanced with ``enhance``.

    ``workers=0`` stays in this process, which is needed when ``enhance`` holds a GPU model.
    """
    if not workers:
        for sequence in sequences:
            _write_sequence(sequence, destination, enhance, stride, offset)
        return
    with ProcessPoolExecutor(workers, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        jobs = [
            pool.submit(_write_sequence, s, destination, enhance, stride, offset) for s in sequences
        ]
        for job in jobs:
            job.result()


def write_data_yaml(variant: Path, name: str, lists: dict[str, list[Path]]) -> Path:
    """Write image lists and the dataset description that Ultralytics expects."""
    folder = variant / "splits" / name
    folder.mkdir(parents=True, exist_ok=True)
    lines = [f"path: {variant.as_posix()}"]
    for split, images in lists.items():
        target = folder / f"{split}.txt"
        target.write_text("\n".join(p.as_posix() for p in images))
        lines.append(f"{split}: {target.as_posix()}")
    lines.append("names:")
    lines += [f"  {i}: {c}" for i, c in enumerate(CLASSES)]
    path = folder / "data.yaml"
    path.write_text("\n".join(lines) + "\n")
    return path
