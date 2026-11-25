"""Model code with its weights: one package per model, its weights under ``<model>/weights/``."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def weights_path(model: str, filename: str) -> Path:
    """``app/models/<model>/weights/<filename>``: bundled, or mounted there for the optional models."""
    return ROOT / model / "weights" / filename
