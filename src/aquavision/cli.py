"""Command line entry point."""

import json

import typer

from aquavision.config import RAW, SPLIT_FILE, WEIGHTS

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


if __name__ == "__main__":
    app()
