import numpy as np
import pytest

pytest.importorskip("trackeval")

from aquavision.tracking_eval import score_tracks


def rows(frames, track, x, class_id=0):
    return [[f, track, x + f, 10, x + f + 30, 30, class_id] for f in frames]


TRUTH = np.array(rows(range(1, 21), 1, 0) + rows(range(1, 21), 2, 200, 1), dtype=float)


def score(tracks):
    return score_tracks({"video": (TRUTH, np.array(tracks, dtype=float).reshape(-1, 7), 20)})


def test_perfect_tracks_score_one():
    result = score(TRUTH)
    assert result["hota"] == result["mota"] == result["idf1"] == pytest.approx(1)
    assert result["id_switches"] == 0


def test_identity_switch_hurts_association_but_not_detection():
    split = rows(range(1, 11), 1, 0) + rows(range(11, 21), 3, 0) + rows(range(1, 21), 2, 200, 1)
    result = score(split)
    assert result["id_switches"] == 1
    assert result["det_a"] == pytest.approx(1)
    assert result["idf1"] == pytest.approx(0.75)


def test_wrong_class_is_not_a_match():
    result = score(rows(range(1, 21), 1, 0, class_id=4) + rows(range(1, 21), 2, 200, 1))
    assert result["idf1"] == pytest.approx(0.5)


def test_no_tracks_score_zero():
    assert score([])["hota"] == 0
