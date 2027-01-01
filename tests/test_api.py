import csv
import struct
import time
import zlib

import cv2
import numpy as np
import pytest

from aquavision.jobs import JobRunner, JobStore, QueueFull


def upload(client, url, data, name="file.bin"):
    return client.post(url, files={"file": (name, data)})


def wait_for(client, job_id, seconds=60):
    deadline = time.time() + seconds
    while time.time() < deadline:
        job = client.get(f"/api/v1/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.1)
    raise AssertionError("the job did not finish in time")


def test_detects_animals_in_the_sample(make_client, frame_bytes):
    response = upload(make_client(), "/api/v1/detect", frame_bytes)
    assert response.status_code == 200
    body = response.json()
    assert (body["width"], body["height"]) == (960, 540)
    assert body["objects"]
    assert sum(body["counts"].values()) == len(body["objects"])
    for o in body["objects"]:
        x1, y1, x2, y2 = o["box"]
        assert 0 <= x1 < x2 <= 960
        assert 0 <= y1 < y2 <= 540


def test_higher_confidence_returns_fewer_objects(make_client, frame_bytes):
    client = make_client()
    low = upload(client, "/api/v1/detect?confidence=0.05", frame_bytes).json()["objects"]
    high = upload(client, "/api/v1/detect?confidence=0.8", frame_bytes).json()["objects"]
    assert len(low) > len(high)
    assert upload(client, "/api/v1/detect?confidence=2", frame_bytes).status_code == 422


def huge_png():
    """A valid header that announces 40,000 x 40,000 pixels in a few bytes."""

    def chunk(kind, data):
        checksum = struct.pack(">I", zlib.crc32(kind + data))
        return struct.pack(">I", len(data)) + kind + data + checksum

    header = struct.pack(">IIBBBBB", 40_000, 40_000, 8, 2, 0, 0, 0)
    body = (
        chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"\0" * 1000)) + chunk(b"IEND", b"")
    )
    return b"\x89PNG\r\n\x1a\n" + body


@pytest.mark.parametrize("data", [b"", b"not an image", huge_png()])
def test_unreadable_images_are_rejected(make_client, data):
    assert upload(make_client(), "/api/v1/detect", data).status_code == 422


def test_large_uploads_are_rejected(make_client, tmp_path):
    client = make_client(max_image_mb=1, max_video_mb=1)
    data = b"\0" * (2**20 + 1)
    assert upload(client, "/api/v1/detect", data).status_code == 413
    assert upload(client, "/api/v1/videos", data).status_code == 413
    assert not list(tmp_path.glob("uploads/*"))


def test_enhance_returns_a_picture_of_the_same_size(make_client, frame_bytes):
    client = make_client()
    response = upload(client, "/api/v1/enhance?method=clahe", frame_bytes)
    assert response.headers["content-type"] == "image/jpeg"
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (540, 960, 3)
    assert upload(client, "/api/v1/enhance?method=magic", frame_bytes).status_code == 422


def test_video_is_tracked_and_counted(make_client, clip_bytes, tmp_path):
    client = make_client()
    accepted = upload(client, "/api/v1/videos", clip_bytes)
    assert accepted.status_code == 202
    job = wait_for(client, accepted.json()["id"])
    assert accepted.headers["location"].endswith(job["id"])
    assert job["status"] == "done"
    result = job["result"]
    assert result["frame_count"] == len(result["frames"]) == 90
    assert sum(result["counts"].values()) == len(result["tracks"]) > 0
    known = {t["track_id"] for t in result["tracks"]}
    assert {o["track_id"] for frame in result["frames"] for o in frame} <= known
    table = client.get(f"/api/v1/jobs/{job['id']}/tracks.csv")
    assert table.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(table.text.splitlines()))
    assert [(int(r["track_id"]), r["class_name"]) for r in rows] == [
        (t["track_id"], t["class_name"]) for t in result["tracks"]
    ]
    totals = client.get("/api/v1/statistics").json()
    assert {c["class_name"]: c["animals"] for c in totals["classes"]} == result["counts"]
    assert not list(tmp_path.glob("uploads/*")), "uploads must be deleted after processing"


def test_bad_videos_fail_with_a_reason(make_client, clip_bytes):
    client = make_client(max_video_frames=10)
    broken = wait_for(client, upload(client, "/api/v1/videos", b"not a video").json()["id"])
    assert (broken["status"], broken["error"]) == ("failed", "the file is not a readable video")
    assert client.get(f"/api/v1/jobs/{broken['id']}/tracks.csv").status_code == 409
    long = wait_for(client, upload(client, "/api/v1/videos", clip_bytes).json()["id"])
    assert long["error"] == "the video has 90 frames, the limit is 10"


def test_unknown_job(make_client):
    client = make_client()
    assert client.get("/api/v1/jobs/nope").status_code == 404
    assert client.get("/api/v1/jobs/nope/tracks.csv").status_code == 404


def test_metrics_and_pages(make_client, frame_bytes):
    client = make_client()
    upload(client, "/api/v1/detect", frame_bytes)
    client.get("/some/random/path")
    text = client.get("/metrics").text
    assert 'aquavision_requests_total{route="/api/v1/detect",status="200"}' in text
    assert 'route="unknown"' in text
    assert "/some/random/path" not in text
    assert "aquavision_image_brightness_count" in text
    assert "<title>AquaVision</title>" in client.get("/").text
    assert client.get("/api/v1/health").json() == {"status": "ok"}


def test_restart_closes_unfinished_jobs(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    waiting, done = store.create(), store.create()
    store.finish(done, {"tracks": []})
    reopened = JobStore(tmp_path / "jobs.db")
    assert reopened.get(waiting)["status"] == "failed"
    assert reopened.get(done)["status"] == "done"


def test_unexpected_errors_stay_internal(tmp_path):
    store = JobStore(tmp_path / "jobs.db")
    runner = JobRunner(store)

    def explode(video, report):
        raise RuntimeError("secret path C:/x")

    job_id = runner.submit(tmp_path / "gone.upload", explode)
    runner.close()
    assert store.get(job_id)["error"] == "internal error while processing the video"


def test_queue_is_bounded(tmp_path):
    runner = JobRunner(JobStore(tmp_path / "jobs.db"), max_waiting=1)
    runner.submit(tmp_path / "a", lambda video, report: time.sleep(0.5) or {"tracks": []})
    with pytest.raises(QueueFull):
        runner.submit(tmp_path / "b", lambda video, report: {"tracks": []})
    runner.close()
