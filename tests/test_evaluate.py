import numpy as np
import pytest

pytest.importorskip("pycocotools")

from aquavision.detector import Detections
from aquavision.evaluate import evaluate_detections

TRUTH = {
    ("a", 1): np.array([[10, 10, 50, 50, 0], [100, 100, 160, 140, 1]], dtype=float),
    ("a", 2): np.empty((0, 5)),
    ("b", 1): np.array([[20, 20, 80, 90, 0]], dtype=float),
}


def predictions(drop=(), shift=0.0):
    result = {}
    for key, rows in TRUTH.items():
        rows = rows if key not in drop else rows[:0]
        result[key] = Detections(
            rows[:, :4] + shift, np.full(len(rows), 0.9), rows[:, 4].astype(int)
        )
    return result


def test_perfect_predictions():
    summary = evaluate_detections(TRUTH, predictions()).summary
    assert summary["map50"] == pytest.approx(1)
    assert summary["map50_95"] == pytest.approx(1)


def test_missed_object_lowers_only_its_class():
    result = evaluate_detections(TRUTH, predictions(drop=[("b", 1)]))
    assert result.per_class["crab"]["ap50"] == pytest.approx(1)
    assert result.per_class["fish"]["ap50"] == pytest.approx(0.5, abs=0.01)


def test_loose_boxes_pass_at_50_but_not_at_95():
    summary = evaluate_detections(TRUTH, predictions(shift=4.0)).summary
    assert summary["map50"] == pytest.approx(1)
    assert summary["map50_95"] < 0.8


def test_no_detection_at_all():
    empty = predictions(drop=list(TRUTH))
    assert evaluate_detections(TRUTH, empty).summary["map50"] == 0


def test_missing_image_is_an_error():
    incomplete = predictions()
    del incomplete["a", 2]
    with pytest.raises(ValueError, match="no predictions for 1 images"):
        evaluate_detections(TRUTH, incomplete)


def test_bootstrap_resamples_groups():
    result = evaluate_detections(TRUTH, predictions(drop=[("b", 1)]))
    full = result.bootstrap({"a": "a", "b": "a"}, repeats=3)
    assert np.allclose(full[:, 0], result.summary["map50"]), "one group: always the full set"
    spread = result.bootstrap({"a": "a", "b": "b"}, repeats=40)
    assert spread[:, 0].min() == pytest.approx(0)
    assert spread[:, 0].max() == pytest.approx(1)
