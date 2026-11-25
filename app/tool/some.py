"""SOME singing-to-MIDI extractor; runs only when ``app/models/some/weights/model.ckpt`` is mounted."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from app.models import weights_path

_DEFAULT_SOME_CHECKPOINT = weights_path("some", "model.ckpt")


def default_some_checkpoint_path() -> Path:
    """Return the default SOME checkpoint path."""
    return _DEFAULT_SOME_CHECKPOINT


@lru_cache(maxsize=2)
def _load_cached_some_model(checkpoint_path: str, device: str) -> Any:
    from app.models.some import SOMEMidiExtractor

    return SOMEMidiExtractor(checkpoint_path, device=device)


def extract_some_track(
    samples: np.ndarray,
    sample_rate: int,
    frame_count: int,
    hop_length: int,
    device: str = "cpu",
    checkpoint_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run openvpi/SOME on mono audio and return aligned (midi, conf, bounds)."""
    if frame_count <= 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty, empty

    arr = np.asarray(samples, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) > 0 else 0.0
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else _DEFAULT_SOME_CHECKPOINT
    if peak < 5e-4 or len(arr) < 1_024 or not ckpt.is_file():
        nan_track = np.full(frame_count, np.nan, dtype=np.float32)
        zero_track = np.zeros(frame_count, dtype=np.float32)
        return nan_track, zero_track, zero_track.copy()

    some_device = "cpu" if device == "auto" else device
    model = _load_cached_some_model(str(ckpt.resolve()), some_device)
    return model.extract(arr, int(sample_rate), frame_count, int(hop_length))
