from __future__ import annotations

import numpy as np


def yin_periodicity(
    frame: np.ndarray,
    sample_rate: int,
    fmin: float = 65.0,
    fmax: float = 1_200.0,
) -> float:
    """Return YIN periodicity confidence without using YIN's pitch estimate."""

    centered = np.asarray(frame, dtype=np.float64) - float(np.mean(frame))
    size = len(centered)
    if size == 0 or float(np.mean(np.square(centered))) < 1e-10:
        return 0.0
    max_tau = min(size // 2, int(sample_rate / fmin))
    min_tau = max(2, int(sample_rate / fmax))
    if max_tau <= min_tau:
        return 0.0

    fft_size = 1 << (2 * size - 1).bit_length()
    spectrum = np.fft.rfft(centered, n=fft_size)
    autocorrelation = np.fft.irfft(
        spectrum * np.conjugate(spectrum), n=fft_size
    )[: max_tau + 1]
    squared = centered * centered
    prefix = np.concatenate(([0.0], np.cumsum(squared)))
    taus = np.arange(max_tau + 1)
    left_energy = prefix[size - taus]
    right_energy = prefix[size] - prefix[taus]
    difference = np.maximum(
        0.0, left_energy + right_energy - 2.0 * autocorrelation
    )
    cumulative = np.cumsum(difference[1:])
    cmnd = np.ones(max_tau + 1, dtype=np.float64)
    cmnd[1:] = (
        difference[1:]
        * np.arange(1, max_tau + 1)
        / np.maximum(cumulative, 1e-12)
    )
    minimum = float(np.min(cmnd[min_tau : max_tau + 1]))
    return max(0.0, min(1.0, 1.0 - minimum))


def yin_periodicity_track(
    samples: np.ndarray,
    sample_rate: int,
    frame_count: int,
    hop_length: int,
    frame_length: int = 2_048,
    fmin: float = 65.0,
    fmax: float = 1_200.0,
) -> np.ndarray:
    """Compute centered YIN periodicity aligned to neural spectrogram frames."""

    signal = np.asarray(samples, dtype=np.float32)
    if signal.ndim != 1:
        raise ValueError("audio samples must be mono")
    if frame_count < 0:
        raise ValueError("frame_count must not be negative")
    radius = frame_length // 2
    mode = "reflect" if len(signal) > 1 else "constant"
    padded = np.pad(signal, (radius, radius), mode=mode)
    result = np.empty(frame_count, dtype=np.float32)
    for index in range(frame_count):
        start = index * hop_length
        frame = padded[start : start + frame_length]
        if len(frame) < frame_length:
            frame = np.pad(frame, (0, frame_length - len(frame)))
        result[index] = yin_periodicity(frame, sample_rate, fmin=fmin, fmax=fmax)
    return result


def centered_rms(
    samples: np.ndarray,
    frame_count: int,
    hop_length: int,
    frame_length: int,
) -> np.ndarray:
    signal = np.asarray(samples, dtype=np.float32)
    radius = frame_length // 2
    mode = "reflect" if len(signal) > 1 else "constant"
    padded = np.pad(signal, (radius, radius), mode=mode)
    result = np.empty(frame_count, dtype=np.float32)
    for index in range(frame_count):
        start = index * hop_length
        frame = padded[start : start + frame_length]
        if len(frame) < frame_length:
            frame = np.pad(frame, (0, frame_length - len(frame)))
        result[index] = np.sqrt(np.mean(np.square(frame), dtype=np.float64))
    return result
