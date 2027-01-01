"""Paths and runtime settings."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
WEIGHTS = ROOT / "weights"
REPORTS = ROOT / "reports"
SPLIT_FILE = ROOT / "configs" / "split.json"

# MOTChallenge class ids start at 1; everything after loading uses the position in this tuple.
CLASSES = ("fish", "crab", "shrimp", "starfish", "small_fish", "jellyfish")
# Classes with at least five different animals in the test videos. The test set shows one shrimp and
# three jellyfish, so their scores describe single animals rather than a class.
CORE_CLASSES = ("fish", "crab", "starfish", "small_fish")


class Settings(BaseSettings):
    """Settings of the API, read from ``AQUAVISION_*`` environment variables."""

    model_config = SettingsConfigDict(env_prefix="AQUAVISION_", env_file=".env", extra="ignore")

    model_path: Path = ROOT / "models" / "detector.onnx"
    storage_dir: Path = ROOT / "data" / "service"
    enhancer: str = "none"
    # More threads are slower as soon as the processor has other work; 0 uses every core.
    threads: int = 4
    max_image_mb: int = 20
    max_video_mb: int = 200
    max_video_frames: int = 3000
