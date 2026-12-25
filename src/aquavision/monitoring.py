"""Prometheus metrics of the service and of its input data."""

import cv2
import numpy as np
from prometheus_client import Counter, Histogram

REQUESTS = Counter("aquavision_requests_total", "HTTP requests", ["route", "status"])
REQUEST_SECONDS = Histogram("aquavision_request_seconds", "Time per HTTP request", ["route"])
INFERENCE_SECONDS = Histogram(
    "aquavision_inference_seconds",
    "Time to detect objects in one image, including enhancement",
    buckets=(0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.2, 0.5, 1, 2),
)
DETECTIONS = Counter("aquavision_detections_total", "Detected objects", ["class_name"])
CONFIDENCE = Histogram(
    "aquavision_detection_confidence", "Confidence", buckets=np.arange(0.1, 1.01, 0.1).tolist()
)
JOBS = Counter("aquavision_video_jobs_total", "Accepted video jobs")

# There are no labels in production, so accuracy cannot be watched directly. A camera that moved,
# a failing lamp or murkier water shows up first in these simple properties of the images.
BRIGHTNESS = Histogram(
    "aquavision_image_brightness", "Mean gray value", buckets=list(range(20, 241, 20))
)
CONTRAST = Histogram(
    "aquavision_image_contrast", "Standard deviation of gray", buckets=list(range(5, 81, 5))
)


def observe_image(image: np.ndarray) -> None:
    """Record brightness and contrast of an input image."""
    mean, deviation = cv2.meanStdDev(cv2.cvtColor(image[::4, ::4], cv2.COLOR_BGR2GRAY))
    BRIGHTNESS.observe(float(mean[0, 0]))
    CONTRAST.observe(float(deviation[0, 0]))
