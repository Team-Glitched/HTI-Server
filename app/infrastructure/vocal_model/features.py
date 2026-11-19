from __future__ import annotations

import numpy as np

from app.infrastructure.vocal_model.config import TrainingConfig


def _hz_to_mel(frequency: np.ndarray | float) -> np.ndarray:
    return 2_595.0 * np.log10(1.0 + np.asarray(frequency) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2_595.0) - 1.0)


def mel_filterbank(config: TrainingConfig) -> np.ndarray:
    frequency_bins = config.n_fft // 2 + 1
    mel_edges = np.linspace(_hz_to_mel(config.fmin), _hz_to_mel(config.fmax), config.n_mels + 2)
    hz_edges = _mel_to_hz(mel_edges)
    fft_frequencies = np.linspace(0.0, config.sample_rate / 2.0, frequency_bins)
    filters = np.zeros((config.n_mels, frequency_bins), dtype=np.float32)

    for index in range(config.n_mels):
        left, center, right = hz_edges[index : index + 3]
        rising = (fft_frequencies - left) / max(center - left, 1e-12)
        falling = (right - fft_frequencies) / max(right - center, 1e-12)
        filters[index] = np.maximum(0.0, np.minimum(rising, falling))
        area = float(filters[index].sum())
        if area > 0:
            filters[index] /= area
    return filters


def log_mel_spectrogram(samples: np.ndarray, config: TrainingConfig) -> np.ndarray:
    signal = np.asarray(samples, dtype=np.float32)
    if signal.ndim != 1:
        raise ValueError("audio samples must be mono")
    if signal.size == 0:
        raise ValueError("audio samples must not be empty")

    pad = config.n_fft // 2
    mode = "reflect" if signal.size > 1 else "constant"
    padded = np.pad(signal, (pad, pad), mode=mode)
    frame_count = 1 + max(0, (padded.size - config.n_fft) // config.hop_length)
    shape = (frame_count, config.n_fft)
    strides = (padded.strides[0] * config.hop_length, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides, writeable=False)
    window = np.hanning(config.n_fft).astype(np.float32)
    spectrum = np.fft.rfft(frames * window, axis=1)
    power = np.square(np.abs(spectrum), dtype=np.float64).astype(np.float32)
    mel_power = power @ mel_filterbank(config).T
    max_power = float(mel_power.max()) if mel_power.size else 0.0
    if max_power <= 1e-10:
        return np.zeros_like(mel_power, dtype=np.float32)

    decibels = 10.0 * np.log10(np.maximum(mel_power, 1e-10) / max_power)
    normalized = (np.clip(decibels, -80.0, 0.0) + 80.0) / 80.0
    return normalized.astype(np.float32)
