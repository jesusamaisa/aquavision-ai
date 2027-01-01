"""HTTP API and demo page."""

import csv
import io
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from aquavision import monitoring
from aquavision.config import Settings
from aquavision.detector import Detector
from aquavision.enhance import CLASSICAL, ENHANCERS
from aquavision.jobs import JobRunner, JobStore, QueueFull
from aquavision.tracker import TrackerConfig
from aquavision.video import process_video

STATIC = Path(__file__).parent / "static"
Method = Literal[CLASSICAL]


class DetectedObject(BaseModel):
    """One detection in pixel coordinates of the uploaded image."""

    class_name: str
    confidence: float
    box: tuple[float, float, float, float]


class DetectionResponse(BaseModel):
    """Detections of one image."""

    width: int
    height: int
    inference_ms: float
    counts: dict[str, int]
    objects: list[DetectedObject]


class JobResponse(BaseModel):
    """State of a video job; ``result`` is filled once ``status`` is ``done``."""

    id: str
    status: Literal["queued", "running", "done", "failed"]
    progress: float
    error: str | None = None
    result: dict | None = None


async def _read_image(upload: UploadFile, limit_mb: int) -> np.ndarray:
    data = await upload.read(limit_mb * 2**20 + 1)
    if len(data) > limit_mb * 2**20:
        raise HTTPException(413, f"the image is larger than {limit_mb} MB")
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    except cv2.error:  # raised for images with too many pixels
        image = None
    if image is None:
        raise HTTPException(422, "the file is not a readable image or has too many pixels")
    return image


async def _store_upload(upload: UploadFile, folder: Path, limit_mb: int) -> Path:
    """Copy an upload to disk in pieces; the client's file name is never used."""
    folder.mkdir(parents=True, exist_ok=True)
    written = 0
    with tempfile.NamedTemporaryFile(dir=folder, suffix=".upload", delete=False) as target:
        path = Path(target.name)
        while piece := await upload.read(2**20):
            written += len(piece)
            if written > limit_mb * 2**20:
                break
            target.write(piece)
    if written > limit_mb * 2**20:
        path.unlink()
        raise HTTPException(413, f"the video is larger than {limit_mb} MB")
    return path


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application; tests pass their own settings."""
    settings = settings or Settings()
    tracker_config = TrackerConfig()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.detector = Detector(
            settings.model_path, enhancer=settings.enhancer, threads=settings.threads or None
        )
        app.state.store = JobStore(settings.storage_dir / "jobs.db")
        app.state.runner = JobRunner(app.state.store)
        yield
        app.state.runner.close()

    app = FastAPI(title="AquaVision", version="0.1.0", lifespan=lifespan)

    def detect(image: np.ndarray, confidence: float):
        monitoring.observe_image(image)
        start = time.perf_counter()
        found = app.state.detector(image, confidence=confidence)
        elapsed = time.perf_counter() - start
        monitoring.INFERENCE_SECONDS.observe(elapsed)
        return found, elapsed

    @app.middleware("http")
    async def measure(request: Request, call_next) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        # The route template keeps ids out of the labels; unknown paths share one label.
        route = getattr(request.scope.get("route"), "path", "unknown")
        monitoring.REQUESTS.labels(route, response.status_code).inc()
        monitoring.REQUEST_SECONDS.labels(route).observe(time.perf_counter() - start)
        return response

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/api/v1/health")
    def health() -> dict[str, str]:
        """Report that the model is loaded."""
        return {"status": "ok"}

    @app.get("/api/v1/model")
    def model() -> dict:
        """Describe the served model."""
        detector = app.state.detector
        return {
            "file": settings.model_path.name,
            "input_size": detector.size,
            "enhancer": detector.enhancer_name,
            "classes": list(detector.names.values()),
        }

    @app.post("/api/v1/detect")
    async def detect_image(
        file: Annotated[UploadFile, File(description="JPEG or PNG image")],
        confidence: Annotated[float, Query(ge=0.01, le=1)] = 0.25,
    ) -> DetectionResponse:
        """Detect animals in one image."""
        image = await _read_image(file, settings.max_image_mb)
        found, elapsed = await run_in_threadpool(detect, image, confidence)
        names = [app.state.detector.names[c] for c in found.classes]
        for name, score in zip(names, found.scores, strict=True):
            monitoring.DETECTIONS.labels(name).inc()
            monitoring.CONFIDENCE.observe(float(score))
        return DetectionResponse(
            width=image.shape[1],
            height=image.shape[0],
            inference_ms=round(elapsed * 1000, 1),
            counts={n: names.count(n) for n in sorted(set(names))},
            objects=[
                DetectedObject(class_name=n, confidence=float(s), box=tuple(map(float, b)))
                for n, s, b in zip(names, found.scores, found.boxes, strict=True)
            ],
        )

    @app.post("/api/v1/enhance", response_class=Response)
    async def enhance_image(
        file: Annotated[UploadFile, File(description="JPEG or PNG image")],
        method: Annotated[Method, Query()] = "clahe",
    ) -> Response:
        """Return the image after one of the classical enhancement methods, as JPEG."""
        image = await _read_image(file, settings.max_image_mb)
        enhanced = await run_in_threadpool(ENHANCERS[method], image)
        return Response(cv2.imencode(".jpg", enhanced)[1].tobytes(), media_type="image/jpeg")

    @app.post("/api/v1/videos", status_code=202)
    async def submit_video(file: Annotated[UploadFile, File()], response: Response) -> JobResponse:
        """Queue a video for detection, tracking and counting."""
        path = await _store_upload(file, settings.storage_dir / "uploads", settings.max_video_mb)

        def process(video: Path, report) -> dict:
            limit = settings.max_video_frames
            return process_video(video, app.state.detector, tracker_config, limit, report)

        try:
            job_id = app.state.runner.submit(path, process)
        except QueueFull as error:
            path.unlink(missing_ok=True)
            raise HTTPException(503, str(error), {"Retry-After": "60"}) from None
        monitoring.JOBS.inc()
        response.headers["Location"] = f"/api/v1/jobs/{job_id}"
        return JobResponse(id=job_id, status="queued", progress=0)

    @app.get("/api/v1/jobs/{job_id}")
    def job(job_id: str) -> JobResponse:
        """Read the state and, once finished, the result of a video job."""
        found = app.state.store.get(job_id)
        if found is None:
            raise HTTPException(404, "unknown job")
        return JobResponse(**{k: found[k] for k in JobResponse.model_fields})

    @app.get("/api/v1/jobs/{job_id}/tracks.csv", response_class=Response)
    def tracks_csv(job_id: str) -> Response:
        """Return the animals of a finished video as a table, one row per animal."""
        found = app.state.store.get(job_id)
        if found is None:
            raise HTTPException(404, "unknown job")
        if found["status"] != "done":
            raise HTTPException(409, f"the job is {found['status']}")
        table = io.StringIO()
        columns = ["track_id", "class_name", "first_second", "last_second"]
        writer = csv.DictWriter(table, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(found["result"]["tracks"])
        name = f'attachment; filename="tracks-{job_id[:8]}.csv"'
        return Response(
            table.getvalue(), media_type="text/csv", headers={"Content-Disposition": name}
        )

    @app.get("/api/v1/statistics")
    def statistics() -> dict:
        """Animals counted per class over all finished videos."""
        return app.state.store.statistics()

    return app
