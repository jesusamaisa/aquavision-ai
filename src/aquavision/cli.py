"""Command line entry point."""

import json
import shutil
from pathlib import Path

import typer

from aquavision.config import RAW, SPLIT_FILE, WEIGHTS, Settings

app = typer.Typer(no_args_is_help=True, help="Underwater detection and tracking.")


@app.command()
def download() -> None:
    """Download the recordings and the original annotations (about 1 GB)."""
    from aquavision.download import download_all

    download_all(RAW)


@app.command()
def split() -> None:
    """Group the videos into sessions and write the train/val/test assignment."""
    from aquavision.dataset import load_sequences
    from aquavision.split import build_split

    folder = RAW / "brackish" / "annotations" / "annotations_COCO"
    result = build_split(load_sequences(RAW), folder)
    SPLIT_FILE.write_text(json.dumps(result, indent=2) + "\n")
    typer.echo(f"wrote {SPLIT_FILE}")


@app.command()
def explore() -> None:
    """Describe the recordings: animals, box sizes and light per part."""
    from aquavision.reports import dataset_report

    dataset_report()


@app.command()
def prepare() -> None:
    """Write the training images of every enhancement variant."""
    from aquavision.experiments import build_datasets

    build_datasets()


@app.command()
def train(name: str) -> None:
    """Train one experiment of the plan."""
    from aquavision.experiments import run_experiment

    typer.echo(json.dumps(run_experiment(name)))


@app.command()
def train_all(parallel: int = 2) -> None:
    """Train every experiment that has no result yet."""
    from aquavision.experiments import run_all

    failed = run_all(parallel)
    if failed:
        typer.echo(f"failed: {', '.join(failed)}", err=True)
        raise typer.Exit(1)


@app.command()
def export_funie() -> None:
    """Convert the pretrained FUnIE-GAN enhancer to ONNX."""
    from aquavision.funie import export_generator

    typer.echo(export_generator(WEIGHTS))


@app.command()
def report_models() -> None:
    """Score every trained model and compare the enhancement methods."""
    from aquavision.reports import detection_report, enhancement_report, quality_report

    detection_report()
    enhancement_report()
    quality_report()


@app.command()
def export(name: str, serve: bool = True) -> None:
    """Convert a trained model to ONNX and INT8; ``--serve`` makes it the model of the API."""
    from aquavision.export import export_onnx, quantise

    path = export_onnx(name)
    quantise(path)
    if serve:
        target = Settings().model_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, target)
        typer.echo(f"{target} is now {name}")


@app.command()
def report_serving(name: str) -> None:
    """Measure mistakes, speed and tracking quality of an exported model."""
    from aquavision.reports import error_report, runtime_report, tracking_report

    error_report(name)
    runtime_report([name, f"{name}_int8"])
    tracking_report(name)


@app.command()
def figures() -> None:
    """Draw the figures of the README from the reports."""
    from aquavision.figures import draw_all

    draw_all()


@app.command()
def track(video: Path, output: Path = Path("tracks.json")) -> None:
    """Track and count the animals in a video file."""
    from aquavision.detector import Detector
    from aquavision.tracker import TrackerConfig
    from aquavision.video import process_video

    settings = Settings()
    detector = Detector(settings.model_path, enhancer=settings.enhancer)
    result = process_video(video, detector, TrackerConfig(), settings.max_video_frames)
    output.write_text(json.dumps(result))
    typer.echo(json.dumps(result["counts"]))


if __name__ == "__main__":
    app()
