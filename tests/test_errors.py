import numpy as np
import pytest

from aquavision.detector import Detections
from aquavision.errors import explain, match, summarise


def found(*rows):
    rows = np.array(rows, dtype=float).reshape(-1, 6)
    return Detections(rows[:, :4], rows[:, 4], rows[:, 5].astype(int))


ANIMAL = np.array([[0, 0, 100, 100, 0]], dtype=float)


def test_the_most_confident_detection_gets_the_animal():
    weak, strong = (0, 0, 100, 100, 0.4, 0), (0, 0, 100, 90, 0.9, 0)
    assert match(ANIMAL, found(weak, strong)).tolist() == [-1, 0]
    assert explain(ANIMAL, found(weak, strong)) == (["found"], ["duplicate", None])


@pytest.mark.parametrize(
    ("detection", "outcome", "reason"),
    [
        ((0, 0, 100, 100, 0.9, 1), "wrong class", "wrong class"),
        ((70, 0, 170, 100, 0.9, 0), "poor box", "poor box"),
        ((500, 500, 600, 600, 0.9, 0), "missed", "nothing there"),
    ],
)
def test_mistakes_are_told_apart(detection, outcome, reason):
    assert explain(ANIMAL, found(detection)) == ([outcome], [reason])


def test_empty_images():
    nobody = np.zeros((0, 5))
    assert explain(ANIMAL, found()) == (["missed"], [])
    assert explain(nobody, found((0, 0, 9, 9, 0.9, 0))) == ([], ["nothing there"])


def test_summary_counts_over_all_images():
    hit, alarm = (0, 0, 100, 100, 0.9, 0), (500, 500, 600, 600, 0.5, 0)
    pairs = [(ANIMAL, found(hit, alarm)), (ANIMAL, found())]
    total = summarise(pairs, ("fish", "crab"))["total"]
    assert (total["precision"], total["recall"], total["f1"]) == (0.5, 0.5, 0.5)
    assert total["animals"]["missed"] == total["false_alarms"]["nothing there"] == 1
