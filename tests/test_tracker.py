import numpy as np

from aquavision.tracker import Tracker, TrackerConfig


def run(tracker, frames):
    """Feed ``frames`` (lists of ``(x, y, score[, class])``) and collect ids per frame."""
    ids = []
    for objects in frames:
        boxes = np.array([[o[0], o[1], o[0] + 40, o[1] + 20] for o in objects]).reshape(-1, 4)
        scores = np.array([o[2] for o in objects])
        classes = np.array([o[3] if len(o) > 3 else 0 for o in objects])
        ids.append([t.track_id for t in tracker.update(boxes, scores, classes)])
    return ids


def test_moving_object_keeps_its_id():
    assert run(Tracker(), [[(10 + 5 * t, 50, 0.9)] for t in range(20)]) == [[1]] * 20


def test_two_crossing_objects_keep_their_ids():
    tracker = Tracker()
    for t in range(41):
        boxes = [[10 + 6 * t, 50, 50 + 6 * t, 70], [250 - 6 * t, 60, 290 - 6 * t, 80]]
        result = tracker.update(boxes, [0.9, 0.9], [0, 0])
    final = {t.track_id: t.box[0] for t in result}
    assert set(final) == {1, 2}
    assert final[1] > final[2], "the velocity model should carry each object through the crossing"


def test_short_gap_is_bridged_and_long_gap_is_not():
    config = TrackerConfig(max_lost_frames=5)

    def ids(gap):
        frames = [[(50, 50, 0.9)]] * 5 + [[]] * gap + [[(50, 50, 0.9)]] * 3
        return run(Tracker(config), frames)[-1]

    assert ids(4) == [1]
    assert ids(8) == [2]


def test_weak_detections_extend_tracks_only_in_two_stage_mode():
    frames = [[(50, 50, 0.9)]] * 5 + [[(50, 50, 0.3)]] * 5
    assert run(Tracker(TrackerConfig(two_stage=True)), frames)[-1] == [1]
    assert run(Tracker(TrackerConfig(two_stage=False)), frames)[-1] == []


def test_weak_detections_never_start_a_track():
    assert run(Tracker(), [[(50, 50, 0.3)]] * 10) == [[]] * 10


def test_single_frame_flicker_is_not_reported():
    frames = [[(50, 50, 0.9)]] * 3 + [[(50, 50, 0.9), (300, 200, 0.9)]] + [[(50, 50, 0.9)]] * 3
    tracker = Tracker()
    assert all(ids == [1] for ids in run(tracker, frames))
    assert len(tracker.confirmed_tracks()) == 1


def test_class_is_decided_by_confidence_weighted_vote():
    frames = [[(50, 50, 0.9, 1)], [(50, 50, 0.9, 1)], [(50, 50, 0.95, 2)]]
    tracker = Tracker()
    run(tracker, frames)
    assert tracker.confirmed_tracks()[0].class_id == 1


def test_covariance_stays_symmetric_and_positive():
    tracker = Tracker()
    run(tracker, [[(10 + 3 * t, 50, 0.9)] for t in range(200)])
    covariance = tracker.tracks[0].kalman.covariance
    assert np.allclose(covariance, covariance.T)
    assert np.linalg.eigvalsh(covariance).min() > 0
