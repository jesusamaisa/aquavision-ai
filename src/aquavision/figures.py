"""Figures of the README, drawn from the JSON reports."""

import cv2
import matplotlib.pyplot as plt
import numpy as np

from aquavision.config import CLASSES, RAW, REPORTS
from aquavision.dataset import Sequence, load_sequences
from aquavision.enhance import ENHANCERS, to_working_size
from aquavision.reports import load

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
LABELS = {
    "none": "no enhancement",
    "gray_world": "gray world",
    "white_balance": "white balance",
    "clahe": "CLAHE",
    "gamma": "gamma",
    "retinex": "Retinex",
    "funie_gan": "FUnIE-GAN",
}
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": MUTED,
    "axes.titlecolor": INK,
    "axes.titlesize": 11,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
}
SEED_RUNS = ("yolo11n", "yolo11n_s1", "yolo11n_s2")
LEAKY_RUNS = ("yolo11n_leaky", "yolo11n_leaky_s1")
OUTCOME_COLORS = {
    "found": BLUE,
    "wrong class": ORANGE,
    "poor box": "#8a63d2",
    "missed": "#8a8f94",
}
# BGR versions of the class colours used in the demo page.
CLASS_BGR = (
    (237, 140, 51),
    (36, 102, 230),
    (136, 168, 0),
    (5, 142, 210),
    (139, 77, 226),
    (35, 172, 10),
)


def _save(figure: plt.Figure, name: str) -> None:
    folder = REPORTS / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / f"{name}.png")
    plt.close(figure)


def _annotated(sequence: Sequence, frame: int) -> np.ndarray:
    image = to_working_size(cv2.imread(str(sequence.frames[frame - 1])))
    scale = image.shape[1] / sequence.width
    for row in sequence.boxes(frame):
        x1, y1, x2, y2 = (row[2:6] * scale).astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), CLASS_BGR[int(row[6])], 3)
    return image[:, :, ::-1]


def leakage() -> None:
    """Two nearly identical frames from both sides of the official split, and what that costs."""
    videos = {s.name: s for s in load_sequences(RAW)}
    rows = load("detection")
    figure = plt.figure(figsize=(11, 4.6))
    grid = figure.add_gridspec(2, 2, height_ratios=(1.7, 1), hspace=0.32, wspace=0.04)
    for i, (name, title) in enumerate(
        [
            ("brackishMOT-26", "Official test set, last frame of video 26"),
            ("brackishMOT-27", "Official training set, first frame of video 27, 2 seconds later"),
        ]
    ):
        axis = figure.add_subplot(grid[0, i])
        axis.imshow(_annotated(videos[name], len(videos[name].frames) if i == 0 else 1))
        axis.set_title(title)
        axis.axis("off")
    axis = figure.add_subplot(grid[1, :])
    groups = [("Split by session", SEED_RUNS, BLUE), ("Random frames", LEAKY_RUNS, ORANGE)]
    for y, (_, runs, color) in enumerate(groups):
        values = [rows[n]["test"]["map50"] for n in runs]
        axis.barh(y, np.mean(values), height=0.56, color=color)
        axis.plot(values, [y] * len(values), "o", ms=6, color=INK, mec="white", mew=1)
        axis.text(max(values) + 0.012, y, f"{np.mean(values):.2f}", va="center", color=INK)
    axis.set_yticks(range(2), [g[0] for g in groups])
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.set_xlabel("mAP50 on the same test frames (dots: training runs with different seeds)")
    axis.grid(axis="x")
    axis.tick_params(length=0)
    _save(figure, "leakage")


def enhancement() -> None:
    """Accuracy of every enhancement method, before and after retraining."""
    rows, detection = load("enhancement"), load("detection")
    seeds = [r["test"]["map50_core"] for n, r in detection.items() if n in SEED_RUNS]
    order = sorted(rows, key=lambda n: rows[n]["trained_on_it"]["map50_core"], reverse=True)
    figure, axis = plt.subplots(figsize=(8.2, 3.9))
    axis.axvspan(min(seeds), max(seeds), color="#ececec", lw=0)
    for y, name in enumerate(order):
        only, trained = (rows[name][k]["map50_core"] for k in ("test_time_only", "trained_on_it"))
        axis.plot([only, trained], [y, y], color="#c2c2c2", lw=2, zorder=1)
        axis.scatter(only, y, s=70, color=ORANGE, ec="white", zorder=3, label="only at test time")
        axis.scatter(trained, y, s=70, color=BLUE, ec="white", zorder=3, label="also in training")
    axis.set_yticks(range(len(order)), [LABELS[n] for n in order])
    axis.invert_yaxis()
    axis.set_xlabel("mAP50 over the four common classes; gray band: same model, three random seeds")
    axis.grid(axis="x")
    axis.tick_params(length=0)
    handles, labels = axis.get_legend_handles_labels()
    axis.legend(
        handles[:2], labels[:2], frameon=False, loc="lower left", ncols=2, bbox_to_anchor=(0, 1)
    )
    _save(figure, "enhancement")


def enhancement_examples() -> None:
    """One frame after every enhancement method."""
    video = next(s for s in load_sequences(RAW) if s.name == "brackishMOT-54")
    image = to_working_size(cv2.imread(str(video.frames[144])))
    figure, axes = plt.subplots(2, 4, figsize=(12, 3.7))
    for axis, name in zip(axes.flat, ENHANCERS, strict=False):
        axis.imshow(ENHANCERS[name](image)[:, :, ::-1])
        axis.set_title(LABELS[name], fontsize=10)
    for axis in axes.flat:
        axis.axis("off")
    figure.subplots_adjust(wspace=0.03, hspace=0.16)
    _save(figure, "enhancement_examples")


def per_class(model: str) -> None:
    """Average precision per class, next to the size of the animals."""
    row, data = load("detection")[model], load("dataset")
    animals, sizes = data["splits"]["test"]["animals"], data["box_size"]
    names = sorted(CLASSES, key=lambda c: -(row["test_per_class"][c]["ap50"] or 0))
    values = [row["test_per_class"][c]["ap50"] for c in names]
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(10.5, 3.1), sharey=True, width_ratios=(1.25, 1), gridspec_kw={"wspace": 0.08}
    )
    left.barh(range(len(names)), values, height=0.6, color=BLUE)
    for y, v in enumerate(values):
        left.text(v + 0.01, y, f"{v:.2f}", va="center", color=INK)
    left.set_yticks(range(len(names)), [f"{c.replace('_', ' ')} ({animals[c]})" for c in names])
    left.invert_yaxis()
    left.set_xlim(0, 1)
    left.set_title("How well it is found")
    left.set_xlabel("AP50 on the test videos (in brackets: animals in them)")
    for y, name in enumerate(names):
        size = sizes[name]
        right.plot(
            [size["p10"], size["p90"]], [y, y], color="#b9d3f2", lw=6, solid_capstyle="round"
        )
        right.plot(size["median"], y, "o", ms=8, color=BLUE, mec="white", mew=1.5)
        right.text(size["p90"] + 5, y, f"{size['median']:.0f}", va="center", color=INK)
    right.set_xlim(0, 150)
    right.set_title("How large it is")
    right.set_xlabel("box size in network pixels (dot: median, bar: middle 80%)")
    for axis in (left, right):
        axis.grid(axis="x")
        axis.tick_params(length=0)
    _save(figure, "per_class")


def mistakes() -> None:
    """What happens to the animals of every class at the confidence of the service."""
    rows = load("errors")["classes"]
    names = sorted(CLASSES, key=lambda c: -(rows[c]["recall"] or 0))
    figure, axis = plt.subplots(figsize=(8.6, 3.1))
    left = np.zeros(len(names))
    for outcome, color in OUTCOME_COLORS.items():
        counts = np.array([rows[c]["animals"][outcome] for c in names], dtype=float)
        share = counts / np.array([sum(rows[c]["animals"].values()) for c in names])
        axis.barh(range(len(names)), share, 0.62, left, color=color, ec="white", lw=1.5)
        for y, v in enumerate(share):
            if v >= 0.07:
                ink = INK if outcome == "wrong class" else "white"
                axis.text(left[y] + v / 2, y, f"{v:.0%}", ha="center", va="center", color=ink)
        left += share
    axis.set_yticks(range(len(names)), [c.replace("_", " ") for c in names])
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axis.set_xlabel("share of the annotated boxes in the test frames")
    axis.tick_params(length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in OUTCOME_COLORS.values()]
    axis.legend(
        handles, OUTCOME_COLORS, frameon=False, ncols=4, loc="lower left", bbox_to_anchor=(0, 1)
    )
    _save(figure, "mistakes")


def draw_all(model: str = "yolo11n") -> None:
    """Draw every figure."""
    with plt.rc_context(STYLE):
        leakage()
        enhancement_examples()
        enhancement()
        per_class(model)
        mistakes()
