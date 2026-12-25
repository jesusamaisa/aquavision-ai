import cv2
import numpy as np
import pytest

from aquavision.config import CLASSES, Settings
from aquavision.detector import Detector, Letterbox, decode, letterbox


def raw_output(*objects, classes=3):
    """Build a YOLO output from ``(cx, cy, w, h, class, score)`` tuples."""
    output = np.zeros((4 + classes, len(objects)), dtype=np.float32)
    for i, (cx, cy, w, h, class_id, score) in enumerate(objects):
        output[:4, i] = cx, cy, w, h
        output[4 + class_id, i] = score
    return output


def test_letterbox_keeps_the_aspect_ratio_and_centres_the_image():
    padded, box = letterbox(np.zeros((100, 400, 3), np.uint8), (384, 640))
    assert padded.shape == (384, 640, 3)
    assert box == Letterbox(scale=1.6, left=0, top=112)
    assert (padded[0] == 114).all()
    assert (padded[192] == 0).all()


def test_decode_maps_boxes_back_to_the_original_image():
    transform = Letterbox(scale=0.5, left=10, top=20)
    found = decode(raw_output((60, 70, 20, 10, 1, 0.8)), transform, (400, 400), 0.25, 0.7)
    assert np.allclose(found.boxes, [[80, 90, 120, 110]])
    assert found.classes.tolist() == [1]


def test_overlapping_boxes_are_merged_only_within_a_class():
    output = raw_output(
        (50, 50, 40, 40, 0, 0.9), (52, 50, 40, 40, 0, 0.6), (50, 50, 40, 40, 2, 0.7)
    )
    found = decode(output, Letterbox(1, 0, 0), (100, 100), 0.25, 0.7)
    assert found.classes.tolist() == [0, 2]
    assert np.allclose(found.scores, [0.9, 0.7])


def test_boxes_are_clipped_to_the_image_and_empty_output_is_fine():
    found = decode(raw_output((5, 5, 40, 40, 0, 0.9)), Letterbox(1, 0, 0), (100, 100), 0.25, 0.7)
    assert found.boxes.min() == 0
    nothing = decode(raw_output((5, 5, 40, 40, 0, 0.1)), Letterbox(1, 0, 0), (100, 100), 0.25, 0.7)
    assert len(nothing) == 0
    assert nothing.boxes.shape == (0, 4)


@pytest.fixture(scope="module")
def detector():
    return Detector(Settings(_env_file=None).model_path)


def test_shipped_model_knows_the_classes(detector):
    assert tuple(detector.names.values()) == CLASSES


def test_boxes_follow_the_image_scale(detector, frame_bytes):
    image = cv2.imdecode(np.frombuffer(frame_bytes, np.uint8), cv2.IMREAD_COLOR)
    small = detector(image)
    large = detector(cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    assert len(small) == len(large) > 0
    assert np.allclose(large.boxes, small.boxes * 2, atol=4)
