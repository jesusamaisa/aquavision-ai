"""Detect, track and count animals in a video file."""

import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import cv2

from aquavision.detector import Detector
from aquavision.jobs import InvalidVideo
from aquavision.tracker import Tracker, TrackerConfig


def process_video(
    path: Path,
    detector: Detector,
    config: TrackerConfig,
    max_frames: int,
    report: Callable[[float], None] = lambda share: None,
) -> dict:
    """Run the pipeline on a file and return counts, tracks and boxes per frame."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise InvalidVideo("the file is not a readable video")
        fps = capture.get(cv2.CAP_PROP_FPS)
        # Some containers do not store a usable frame rate.
        fps = fps if 1 <= fps <= 240 else 25.0
        expected = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if expected > max_frames:
            raise InvalidVideo(f"the video has {expected} frames, the limit is {max_frames}")
        tracker, frames, size = Tracker(config), [], None
        start = time.perf_counter()
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if len(frames) >= max_frames:
                raise InvalidVideo(f"the video is longer than {max_frames} frames")
            size = size or (image.shape[1], image.shape[0])
            found = detector(image, confidence=config.low_threshold)
            objects = tracker.update(found.boxes, found.scores, found.classes)
            frames.append(
                [
                    {
                        "track_id": o.track_id,
                        "box": [round(float(v), 1) for v in o.box],
                        "score": round(o.score, 3),
                    }
                    for o in objects
                ]
            )
            if len(frames) % 15 == 0:
                report(min(len(frames) / expected, 0.99) if expected > 0 else 0.0)
    finally:
        capture.release()
    if not frames:
        raise InvalidVideo("the video contains no frames")
    elapsed = time.perf_counter() - start
    tracks = [
        {
            "track_id": t.track_id,
            "class_name": detector.names[t.class_id],
            "first_second": round((t.first_frame - 1) / fps, 3),
            "last_second": round((t.last_frame - 1) / fps, 3),
        }
        for t in sorted(tracker.confirmed_tracks(), key=lambda t: t.track_id)
    ]
    return {
        "fps": round(fps, 3),
        "width": size[0],
        "height": size[1],
        "frame_count": len(frames),
        "frames_per_second": round(len(frames) / elapsed, 1),
        "counts": dict(Counter(t["class_name"] for t in tracks).most_common()),
        "tracks": tracks,
        "frames": frames,
    }
