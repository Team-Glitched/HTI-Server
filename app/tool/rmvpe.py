"""RMVPE vocal pitch estimator; runs only when ``app/models/rmvpe/weights/rmvpe.pt`` is mounted."""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
from typing import Any

import numpy as np

from app.models import weights_path

_DEFAULT_RMVPE_CHECKPOINT = weights_path("rmvpe", "rmvpe.pt")


def default_rmvpe_checkpoint_path() -> Path:
    """Return the default RMVPE checkpoint path."""
    return _DEFAULT_RMVPE_CHECKPOINT


@lru_cache(maxsize=2)
def _load_cached_rmvpe_model(checkpoint_path: str, device: str) -> Any:
    from app.models.rmvpe.rvc import RMVPE

    return RMVPE(checkpoint_path, is_half=False, device=device)


def extract_rmvpe_track(
    samples: np.ndarray,
    sample_rate: int,
    frame_count: int,
    hop_length: int,
    device: str = "cpu",
    checkpoint_path: str | Path | None = None,
    threshold: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run RMVPE on a mono waveform and return aligned (midi, conf, salience_flux)."""
    if frame_count <= 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty, empty

    arr = np.asarray(samples, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) > 0 else 0.0
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else _DEFAULT_RMVPE_CHECKPOINT
    if peak < 5e-4 or len(arr) < 1_024 or not ckpt.is_file():
        nan_track = np.full(frame_count, np.nan, dtype=np.float32)
        zero_track = np.zeros(frame_count, dtype=np.float32)
        return nan_track, zero_track, zero_track.copy()

    import torch
    from scipy.signal import resample_poly

    norm_arr = arr * (0.5 / peak)
    sr = int(sample_rate)
    if sr != 16_000:
        divisor = math.gcd(sr, 16_000)
        arr_16k = resample_poly(norm_arr, 16_000 // divisor, sr // divisor).astype(np.float32)
    else:
        arr_16k = norm_arr.astype(np.float32)

    rmvpe_device = "cpu" if device == "auto" else device
    model = _load_cached_rmvpe_model(str(ckpt.resolve()), rmvpe_device)
    with torch.inference_mode():
        mel = model.extract_mel(arr_16k, center=True)
        hidden = model.mel2hidden(mel)
    salience = hidden.squeeze(0).detach().cpu().numpy().astype(np.float32)
    if len(salience) == 0:
        nan_track = np.full(frame_count, np.nan, dtype=np.float32)
        zero_track = np.zeros(frame_count, dtype=np.float32)
        return nan_track, zero_track, zero_track.copy()

    f0_hz = np.asarray(model.decode(salience, thred=threshold), dtype=np.float32).reshape(-1)
    midi_10ms = np.full(len(f0_hz), np.nan, dtype=np.float32)
    pos = f0_hz > 0
    midi_10ms[pos] = 69.0 + 12.0 * np.log2(np.maximum(f0_hz[pos], 1e-5) / 440.0)
    conf_10ms = np.where(pos, np.max(salience, axis=1), 0.0).astype(np.float32)
    flux_10ms = np.sum(
        np.maximum(0.0, np.diff(salience, axis=0, prepend=salience[:1])), axis=1
    ).astype(np.float32)

    t_target = np.arange(frame_count, dtype=np.float32) * (float(hop_length) / float(sr))
    idx = np.clip(np.round(t_target / 0.01).astype(int), 0, max(0, len(f0_hz) - 1))
    return (
        midi_10ms[idx].astype(np.float32),
        conf_10ms[idx].astype(np.float32),
        flux_10ms[idx].astype(np.float32),
    )
