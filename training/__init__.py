"""Training and evaluation pipeline for HTI transcription models."""

from training.config import TrainingConfig
from training.schema import ManifestEntry, NoteLabel

__all__ = ["ManifestEntry", "NoteLabel", "TrainingConfig"]
