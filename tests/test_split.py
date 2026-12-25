import json
from collections import defaultdict

import numpy as np

from aquavision.config import CLASSES, SPLIT_FILE
from aquavision.split import (
    SPLITS,
    assign_sessions,
    assign_splits,
    match_recording,
    recording_times,
)


def name(start, end):
    return f"{start}to{end}_1"


def test_recording_times():
    start, end = recording_times("2019-02-20_19-01-02to2019-02-20_19-01-13_1")
    assert (end - start).total_seconds() == 11


def test_videos_close_in_time_share_a_session():
    recordings = {
        "a": name("2019-02-20_19-00-00", "2019-02-20_19-00-10"),
        "b": name("2019-02-20_19-20-00", "2019-02-20_19-20-10"),
        "c": name("2019-02-20_19-45-00", "2019-02-20_19-45-10"),  # near b, 45 minutes after a
        "d": name("2019-02-20_20-30-00", "2019-02-20_20-30-10"),
        "new": None,
    }
    sessions = assign_sessions(recordings)
    assert sessions["a"] == sessions["b"] == sessions["c"] != sessions["d"]
    assert "new" not in sessions


def test_splits_cover_everything_and_are_reproducible():
    rng = np.random.default_rng(1)
    counts = {f"s{i}": rng.integers(1, 50, 1 + len(CLASSES)).astype(float) for i in range(20)}
    first = assign_splits(counts, trials=2000)
    assert first == assign_splits(counts, trials=2000)
    assert set(first) == set(counts)
    assert set(first.values()) == set(SPLITS)
    total = sum(counts.values())
    train = sum(c for s, c in counts.items() if first[s] == "train")
    assert np.allclose(train / total, 0.65, atol=0.12)


def test_recording_is_found_by_its_boxes():
    class Fake:
        ground_truth = np.array([[f, 1, 100 + f, 50, 140 + f, 90, 0] for f in range(1, 31)], float)

    own = {(f, round((120 + f) / 10), 7) for f in range(1, 31)}
    other = {(f, 90, 90) for f in range(1, 31)}
    assert match_recording(Fake(), {"other": other, "own": own}) == ("own", 1.0)
    assert match_recording(Fake(), {"other": other})[0] is None


def test_committed_split_keeps_sessions_together():
    data = json.loads(SPLIT_FILE.read_text())
    splits_of = defaultdict(set)
    for info in data["sequences"].values():
        splits_of[info["session"]].add(info["split"])
    assert len(data["sequences"]) == 98
    assert all(len(splits) == 1 for splits in splits_of.values())


def test_committed_split_has_no_neighbours_across_the_test_border():
    sequences = json.loads(SPLIT_FILE.read_text())["sequences"].values()
    timed = [(*recording_times(i["recording"]), i["split"]) for i in sequences if i["recording"]]
    test = [t for t in timed if t[2] == "test"]
    rest = [t for t in timed if t[2] != "test"]
    gaps = [max(a[0] - b[1], b[0] - a[1]).total_seconds() / 60 for a in test for b in rest]
    assert min(gaps) > 30
