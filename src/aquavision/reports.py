"""Produce every number and table the README quotes."""

import json
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from aquavision.config import CLASSES, RAW, REPORTS, WEIGHTS
from aquavision.dataset import Sequence, load_sequences, sampled_frames
from aquavision.detector import Detector
from aquavision.enhance import ENHANCERS, to_working_size
from aquavision.evaluate import SCORES, DetectionResult, collect_truth, evaluate_detections
from aquavision.quality import uciqe
from aquavision.tracker import TrackerConfig
from aquavision.train import STRIDE, load_split, predict_torch


def save(name: str, data: dict) -> None:
    """Write a report with rounded numbers, so that reruns give identical files."""

    def tidy(value):
        if isinstance(value, dict):
            return {str(k): tidy(v) for k, v in value.items()}
        if isinstance(value, list | tuple | np.ndarray):
            return [tidy(v) for v in value]
        if isinstance(value, float | np.floating):
            return None if np.isnan(value) else round(float(value), 4)
        return int(value) if isinstance(value, np.integer) else value

    REPORTS.mkdir(exist_ok=True)
    text = json.dumps(tidy(data), indent=2) + "\n"
    (REPORTS / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")


def load(name: str) -> dict:
    """Read a report."""
    return json.loads((REPORTS / f"{name}.json").read_text())


def sequences_of(split: str) -> list[Sequence]:
    """Sequences assigned to ``split``."""
    assigned = load_split()
    return [s for s in load_sequences(RAW) if assigned[s.name]["split"] == split]


def sessions() -> dict[str, str]:
    """Session of every sequence, the unit of all confidence intervals."""
    return {name: info["session"] for name, info in load_split().items()}


def _score(name: str, split: str, variant: str) -> DetectionResult:
    sequences = sequences_of(split)
    size = json.loads((WEIGHTS / f"{name}.json").read_text())["image_size"]
    truth = collect_truth(sequences, lambda s: sampled_frames(s, STRIDE))
    return evaluate_detections(truth, predict_torch(name, sequences, variant, size))


def _interval(values: np.ndarray) -> list[float]:
    return np.nanpercentile(values, [2.5, 97.5]).tolist()


def detection_report() -> None:
    """Score all trained models on validation and test, with intervals over sessions."""
    from aquavision.experiments import EXPERIMENTS

    groups, rows, draws = sessions(), {}, {}
    for e in EXPERIMENTS:
        if not (WEIGHTS / f"{e.name}.json").exists():
            continue
        validation, test = _score(e.name, "val", e.variant), _score(e.name, "test", e.variant)
        draws[e.name] = test.bootstrap(groups)
        # Both models are scored on the same resampled sessions, so shared difficulty cancels out.
        gap = draws[e.name] - draws["yolo11n"]
        rows[e.name] = {
            "variant": e.variant,
            "seed": e.seed,
            "leaky": e.leaky,
            "val": validation.summary,
            "test": test.summary,
            "test_interval": dict(zip(SCORES, map(_interval, draws[e.name].T), strict=True)),
            "minus_baseline_interval": dict(zip(SCORES, map(_interval, gap.T), strict=True)),
            "test_per_class": test.per_class,
            "training_minutes": json.loads((WEIGHTS / f"{e.name}.json").read_text())["minutes"],
        }
    save("detection", rows)


def enhancement_report() -> None:
    """Compare enhancing only at test time with training on enhanced images."""
    trained = load("detection")
    samples = [to_working_size(cv2.imread(str(s.frames[0]))) for s in sequences_of("test")]
    rows = {}
    for name, enhance in ENHANCERS.items():
        frozen = _score("yolo11n", "test", name)
        enhance(samples[0])
        times = []
        for image in samples:
            start = time.perf_counter()
            enhance(image)
            times.append(time.perf_counter() - start)
        own = "yolo11n" if name == "none" else f"yolo11n_{name}"
        rows[name] = {
            "cpu_ms": float(np.median(times) * 1000),
            "test_time_only": frozen.summary,
            "trained_on_it": trained[own]["test"] if own in trained else None,
        }
    save("enhancement", rows)


def quality_report(step: int = 60) -> None:
    """Look up whether pictures that score better also lead to better detections."""
    frames = [p for s in sequences_of("test") for p in s.frames[::step]]
    scores = {name: [] for name in ENHANCERS}
    for path in frames:
        image = to_working_size(cv2.imread(str(path)))
        for name, enhance in ENHANCERS.items():
            scores[name].append(uciqe(enhance(image)))
    rows = {name: {"uciqe": float(np.mean(v)), "images": len(v)} for name, v in scores.items()}
    save("quality", rows)


def dataset_report() -> None:
    """Describe the recordings."""
    from aquavision.explore import describe

    save("dataset", describe())


def error_report(model: str, confidence: float = 0.25) -> None:
    """Explain what the exported model misses at the confidence of the service."""
    from aquavision.errors import summarise

    test = sequences_of("test")
    truth = collect_truth(test, lambda s: sampled_frames(s, STRIDE))
    detector, files = Detector(WEIGHTS / f"{model}.onnx"), {s.name: s.frames for s in test}
    pairs = [
        (boxes, detector(cv2.imread(str(files[name][frame - 1])), confidence))
        for (name, frame), boxes in truth.items()
    ]
    save("errors", {"model": model, "confidence": confidence, **summarise(pairs, CLASSES)})


def _track(task: tuple) -> tuple:
    from aquavision.tracking_eval import track_sequence

    name, detections, config = task
    return name, *track_sequence(detections, config)


def tracking_report(model: str) -> None:
    """Choose tracker settings on validation videos and score them once on the test videos."""
    from aquavision.tracking_eval import (
        detect_sequence,
        reference_tracks,
        score_tracks,
        true_counts,
    )

    detector = Detector(WEIGHTS / f"{model}.onnx")
    found = {
        split: {s.name: (s, detect_sequence(detector, s)) for s in sequences_of(split)}
        for split in ("val", "test")
    }

    def run(pool, split: str, config: TrackerConfig) -> tuple[dict, dict]:
        tasks = [(n, d, config) for n, (_, d) in found[split].items()]
        results = list(pool.map(_track, tasks))
        items = {
            n: (found[split][n][0].ground_truth, tracks, len(found[split][n][1]))
            for n, tracks, _ in results
        }
        counts = {n: c for n, _, c in results}
        return score_tracks(items), counts

    grid = list(product((0.25, 0.4, 0.5), (0.1, 0.2, 0.3), (15, 30, 60), (2, 3, 5)))
    report: dict = {"model": model}
    with ProcessPoolExecutor(8) as pool:
        for label, two_stage in (("one_stage", False), ("two_stage", True)):
            candidates = [
                TrackerConfig(
                    high_threshold=high,
                    new_track_threshold=min(high + 0.1, 0.9),
                    match_iou=iou,
                    max_lost_frames=lost,
                    min_hits=hits,
                    two_stage=two_stage,
                )
                for high, iou, lost, hits in grid
            ]
            scored = [(run(pool, "val", c)[0]["hota"], i) for i, c in enumerate(candidates)]
            best = candidates[max(scored)[1]]
            metrics, counts = run(pool, "test", best)
            truth = {n: true_counts(s) for n, (s, _) in found["test"].items()}
            report[label] = {
                "config": asdict(best),
                "val_hota": max(scored)[0],
                "test": metrics,
                "counted": dict(zip(CLASSES, sum(counts.values()).tolist(), strict=True)),
                "count_error_per_video": float(
                    np.mean([np.abs(counts[n] - truth[n]).sum() for n in truth])
                ),
            }
            default, _ = run(pool, "test", replace(TrackerConfig(), two_stage=two_stage))
            report[label]["test_with_default_settings"] = default
        reference = {
            n: (s.ground_truth, reference_tracks(d), len(d)) for n, (s, d) in found["test"].items()
        }
        report["ultralytics_bytetrack"] = {"test_with_default_settings": score_tracks(reference)}
    report["annotated"] = dict(zip(CLASSES, sum(truth.values()).tolist(), strict=True))
    save("tracking", report)


def _milliseconds(path: Path, threads: int, image: np.ndarray, repeats: int = 100) -> dict:
    detector, times = Detector(path, threads=threads), []
    for i in range(repeats + 10):
        start = time.perf_counter()
        detector(image)
        if i >= 10:
            times.append((time.perf_counter() - start) * 1000)
    return {"median": float(np.median(times)), "p95": float(np.percentile(times, 95))}


def runtime_report(models: list[str]) -> None:
    """Accuracy, size and latency of each exported model through the serving code path."""
    test = sequences_of("test")
    truth = collect_truth(test, lambda s: sampled_frames(s, STRIDE))
    image, rows = cv2.imread(str(test[0].frames[0])), {}
    for name in models:
        path = WEIGHTS / f"{name}.onnx"
        detector = Detector(path, threads=4)
        predictions = {
            (s.name, f): detector(cv2.imread(str(s.frames[f - 1])), confidence=0.001)
            for s in test
            for f in sampled_frames(s, STRIDE)
        }
        rows[name] = {
            "file_mb": path.stat().st_size / 1e6,
            "test": evaluate_detections(truth, predictions).summary,
            "cpu_ms_by_threads": {
                n: _milliseconds(path, n, image) for n in (1, 2, 4, 8, os.cpu_count())
            },
        }
    save("runtime", {"cpu": platform.processor(), "cores": os.cpu_count(), "models": rows})
