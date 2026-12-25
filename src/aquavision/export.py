"""Export trained detectors to ONNX and quantise them to 8-bit integers."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from aquavision.config import PROCESSED, WEIGHTS
from aquavision.detector import letterbox


def export_onnx(name: str, height_ratio: float = 9 / 16) -> Path:
    """Convert a checkpoint to ONNX with an input shape that fits 16:9 video.

    A square input would spend 40 % of the computation on gray padding.
    """
    from aquavision.train import _ultralytics

    size = json.loads((WEIGHTS / f"{name}.json").read_text())["image_size"]
    height = int(np.ceil(size * height_ratio / 32) * 32)
    model = _ultralytics().YOLO(str(WEIGHTS / f"{name}.pt"))
    exported = model.export(
        format="onnx", imgsz=(height, size), opset=17, simplify=True, device="cpu", verbose=False
    )
    target = WEIGHTS / f"{name}.onnx"
    if Path(exported) != target:
        shutil.move(exported, target)
    return target


class _Calibration(CalibrationDataReader):
    """Feeds training images, so that no evaluation image influences the quantisation."""

    def __init__(self, images: list[Path], input_name: str, size: tuple[int, int]) -> None:
        self._images, self._name, self._size = iter(images), input_name, size

    def get_next(self) -> dict | None:
        path = next(self._images, None)
        if path is None:
            return None
        padded, _ = letterbox(cv2.imread(str(path)), self._size)
        return {self._name: cv2.dnn.blobFromImage(padded, 1 / 255.0, swapRB=True)}


def quantise(source: Path, variant: str = "none", images: int = 120) -> Path:
    """Write an INT8 version of ``source``, calibrated on training images."""
    listing = (PROCESSED / variant / "splits" / "session" / "train.txt").read_text().splitlines()
    chosen = np.random.default_rng(0).choice(listing, images, replace=False)
    prepared = source.with_name(source.stem + "_prepared.onnx")
    quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)
    graph = onnx.load(prepared).graph
    size = [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim][2:]
    # The head puts box coordinates (up to 640) and scores (0 to 1) into one tensor. One 8-bit
    # scale for both would round every score to zero, so the head stays in floating point.
    last = max(
        int(n.name.split("/model.")[1].split("/")[0]) for n in graph.node if "/model." in n.name
    )
    head = [n.name for n in graph.node if f"/model.{last}/" in n.name]
    target = source.with_name(source.stem + "_int8.onnx")
    quantize_static(
        str(prepared),
        str(target),
        _Calibration([Path(p) for p in chosen], graph.input[0].name, tuple(size)),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=head,
    )
    prepared.unlink()
    return target
