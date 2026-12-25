import cv2
import numpy as np
import pytest

from aquavision.dataset import Sequence, build_variant, load_sequences, sampled_frames, yolo_labels
from aquavision.enhance import clahe


@pytest.fixture
def raw(tmp_path):
    folder = tmp_path / "brackishmot" / "BrackishMOT" / "train" / "brackishMOT-01"
    (folder / "img1").mkdir(parents=True)
    (folder / "gt").mkdir()
    (tmp_path / "brackishmot" / "BrackishMOT" / "test").mkdir()
    (folder / "seqinfo.ini").write_text("[Sequence]\nimWidth=200\nimHeight=100\n")
    # frame, id, left, top, width, height, confidence, class, visibility
    (folder / "gt" / "gt.txt").write_text(
        "1,7,20,10,40,20,1,2,1\n1,8,180,90,40,20,1,5,1\n6,7,300,10,40,20,1,2,1\n"
    )
    for frame in range(1, 12):
        cv2.imwrite(str(folder / "img1" / f"{frame:06d}.jpg"), np.full((100, 200, 3), 90, np.uint8))
    return tmp_path


def test_ground_truth_is_converted_to_corners_and_zero_based_classes(raw):
    sequence = load_sequences(raw)[0]
    assert sequence.name == "brackishMOT-01"
    assert sequence.boxes(1).tolist() == [[1, 7, 20, 10, 60, 30, 1], [1, 8, 180, 90, 220, 110, 4]]


def test_yolo_labels_are_normalised_and_clipped(raw):
    sequence = load_sequences(raw)[0]
    first, second = yolo_labels(sequence, 1).splitlines()
    assert first == "1 0.200000 0.200000 0.200000 0.200000"
    assert second == "4 0.950000 0.950000 0.100000 0.100000", "the part outside is cut off"
    assert yolo_labels(sequence, 6) == "", "a box completely outside is dropped"
    assert yolo_labels(sequence, 2) == ""


def test_sampled_frames(raw):
    sequence: Sequence = load_sequences(raw)[0]
    assert list(sampled_frames(sequence, 5)) == [1, 6, 11]
    assert list(sampled_frames(sequence, 5, offset=2)) == [3, 8]


def test_build_variant_writes_pairs(raw, tmp_path):
    build_variant(load_sequences(raw), tmp_path / "out", clahe, stride=5)
    images = sorted(p.stem for p in (tmp_path / "out" / "images").rglob("*.jpg"))
    labels = sorted(p.stem for p in (tmp_path / "out" / "labels").rglob("*.txt"))
    assert images == labels == ["000001", "000006", "000011"]
