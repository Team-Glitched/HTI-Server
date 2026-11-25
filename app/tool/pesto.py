"""PESTO pitch estimator (bundled ``app/models/pesto/weights/mir-1k_g7.ckpt``)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from app.models import weights_path

_DEFAULT_PESTO_CHECKPOINT = weights_path("pesto", "mir-1k_g7.ckpt")


def default_pesto_checkpoint_path() -> Path:
    """Return the default bundled PESTO checkpoint path."""
    return _DEFAULT_PESTO_CHECKPOINT


@lru_cache(maxsize=4)
def _load_cached_pesto_model(
    checkpoint_path: str,
    step_size_ms: float,
    sample_rate: int,
    device: str,
) -> Any:
    from app.models.pesto.loader import load_model as load_pesto_model

    model = load_pesto_model(
        checkpoint_path,
        step_size=step_size_ms,
        sampling_rate=sample_rate,
        streaming=False,
    )
    return model.to(device).eval()


def extract_pesto_track(
    samples: np.ndarray,
    sample_rate: int,
    frame_count: int,
    hop_length: int,
    device: str = "cpu",
    checkpoint_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run bundled PESTO on a mono waveform and align predictions to frame_count."""
    if frame_count <= 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    arr = np.asarray(samples, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) > 0 else 0.0
    if peak < 5e-4 or len(arr) <= 2_048:
        return np.full(frame_count, np.nan, dtype=np.float32), np.zeros(frame_count, dtype=np.float32)

    ckpt = Path(checkpoint_path) if checkpoint_path is not None else _DEFAULT_PESTO_CHECKPOINT
    if not ckpt.is_file():
        return np.full(frame_count, np.nan, dtype=np.float32), np.zeros(frame_count, dtype=np.float32)

    import torch

    step_size_ms = float(hop_length) * 1000.0 / float(sample_rate)
    pesto_device = "cpu" if device == "auto" else device
    model = _load_cached_pesto_model(str(ckpt.resolve()), step_size_ms, int(sample_rate), pesto_device)
    max_pad = max(
        (
            cqt.conv.padding[0]
            for cqt in model.preprocessor.hcqt_kernels.cqt_kernels
            if hasattr(cqt, "conv") and hasattr(cqt.conv, "padding")
        ),
        default=2_048,
    )
    if len(arr) <= max_pad:
        return np.full(frame_count, np.nan, dtype=np.float32), np.zeros(frame_count, dtype=np.float32)

    tensor = torch.from_numpy(arr).float().unsqueeze(0).to(pesto_device)
    with torch.inference_mode():
        preds, conf, _ = model(tensor, sr=int(sample_rate), convert_to_freq=True, return_activations=False)

    freqs = np.asarray(preds.detach().cpu(), dtype=np.float32).reshape(-1)
    confs = np.asarray(conf.detach().cpu(), dtype=np.float32).reshape(-1)
    midi = np.full_like(freqs, np.nan)
    pos = freqs > 0
    midi[pos] = 69.0 + 12.0 * np.log2(np.maximum(freqs[pos], 1e-5) / 440.0)
    if len(midi) != frame_count:
        idx = np.clip(
            np.round(np.linspace(0, len(midi) - 1, frame_count)).astype(int),
            0,
            max(0, len(midi) - 1),
        )
        midi = midi[idx]
        confs = confs[idx]
    return midi.astype(np.float32), confs.astype(np.float32)
