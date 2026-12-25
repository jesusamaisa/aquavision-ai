"""YOLO inference on ONNX Runtime, without PyTorch or Ultralytics."""

import ast
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from aquavision.boxes import cxcywh_to_xyxy
from aquavision.enhance import get_enhancer, to_working_size


@dataclass(frozen=True)
class Detections:
    """Boxes (pixel ``x1, y1, x2, y2``), confidences and class ids for one image."""

    boxes: np.ndarray
    scores: np.ndarray
    classes: np.ndarray

    def __len__(self) -> int:
        """Return the number of detections."""
        return len(self.scores)

    def above(self, threshold: float) -> "Detections":
        """Keep the detections whose confidence reaches ``threshold``."""
        keep = self.scores >= threshold
        return Detections(self.boxes[keep], self.scores[keep], self.classes[keep])


@dataclass(frozen=True)
class Letterbox:
    """The resize and padding applied to an image, needed to map boxes back."""

    scale: float
    left: int
    top: int


def letterbox(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, Letterbox]:
    """Resize to ``size`` (height, width) without distortion and pad the rest with gray."""
    height, width = image.shape[:2]
    scale = min(size[0] / height, size[1] / width)
    new_w, new_h = round(width * scale), round(height * scale)
    if (new_w, new_h) != (width, height):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = (size[1] - new_w) / 2, (size[0] - new_h) / 2
    top, bottom = round(pad_h - 0.1), round(pad_h + 0.1)
    left, right = round(pad_w - 0.1), round(pad_w + 0.1)
    padded = cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return padded, Letterbox(scale, left, top)


def decode(
    output: np.ndarray,
    transform: Letterbox,
    image_size: tuple[int, int],
    confidence: float,
    iou: float,
    max_detections: int = 300,
) -> Detections:
    """Turn the raw ``(4 + classes, anchors)`` YOLO output into detections in image pixels."""
    predictions = output.T
    class_scores = predictions[:, 4:]
    classes = class_scores.argmax(axis=1)
    scores = class_scores[np.arange(len(classes)), classes]
    keep = scores > confidence
    boxes = cxcywh_to_xyxy(predictions[keep, :4])
    scores, classes = scores[keep], classes[keep]
    if len(scores):
        # Shifting every class to its own region makes one NMS call behave like one per class.
        shifted = boxes + classes[:, None] * 10_000.0
        xywh = np.concatenate([shifted[:, :2], shifted[:, 2:] - shifted[:, :2]], axis=1)
        order = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), confidence, iou))
        order = order.reshape(-1).astype(int)[:max_detections]
        boxes, scores, classes = boxes[order], scores[order], classes[order]
    boxes = (boxes - [transform.left, transform.top] * 2) / transform.scale
    height, width = image_size
    boxes = np.clip(boxes, 0, [width, height, width, height])
    return Detections(boxes.astype(np.float32), scores.astype(np.float32), classes.astype(int))


class Detector:
    """A YOLO model exported to ONNX, with its class names and optional enhancement step."""

    def __init__(
        self,
        path: Path | str,
        *,
        enhancer: str = "none",
        providers: list[str] | None = None,
        threads: int | None = None,
    ) -> None:
        """Load the model; image size and class names are read from the file's metadata."""
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(path), options, providers=providers or ["CPUExecutionProvider"]
        )
        self.enhancer_name = enhancer
        self._enhance = get_enhancer(enhancer)
        model_input = self.session.get_inputs()[0]
        self._input_name = model_input.name
        self.size: tuple[int, int] = (int(model_input.shape[2]), int(model_input.shape[3]))
        metadata = self.session.get_modelmeta().custom_metadata_map
        names = ast.literal_eval(metadata.get("names", "{}"))
        self.names: dict[int, str] = {int(k): str(v) for k, v in names.items()}

    def __call__(self, image: np.ndarray, confidence: float = 0.25, iou: float = 0.7) -> Detections:
        """Detect objects in one BGR image."""
        small = to_working_size(image)
        padded, box = letterbox(self._enhance(small), self.size)
        # Boxes go straight from network pixels to pixels of the original image.
        transform = Letterbox(box.scale * small.shape[1] / image.shape[1], box.left, box.top)
        blob = cv2.dnn.blobFromImage(padded, 1 / 255.0, swapRB=True)
        output = self.session.run(None, {self._input_name: blob})[0][0]
        return decode(output, transform, image.shape[:2], confidence, iou)
