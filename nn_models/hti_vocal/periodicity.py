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


def centered_frame_matrix(
    samples: np.ndarray,
    frame_count: int,
    hop_length: int,
    frame_length: int,
) -> np.ndarray:
    """Return a strided (frame_count, frame_length) view of centered audio frames."""
    signal = np.asarray(samples, dtype=np.float32)
    if frame_count <= 0:
        return np.empty((0, frame_length), dtype=np.float32)
    radius = frame_length // 2
    mode = "reflect" if len(signal) > 1 else "constant"
    padded = np.pad(signal, (radius, radius), mode=mode)
    needed = (frame_count - 1) * hop_length + frame_length
    if len(padded) < needed:
        padded = np.pad(padded, (0, needed - len(padded)))
    return np.lib.stride_tricks.sliding_window_view(padded, frame_length)[::hop_length][:frame_count]


def batched_cmnd(centered_frames: np.ndarray, max_tau: int) -> np.ndarray:
    """Vectorized YIN cumulative mean normalized difference across a batch of centered frames."""
    frame_count, size = centered_frames.shape
    fft_size = 1 << (2 * size - 1).bit_length()
    spectrum = np.fft.rfft(centered_frames, n=fft_size, axis=1)
    autocorrelation = np.fft.irfft(
        spectrum * np.conjugate(spectrum), n=fft_size, axis=1
    )[:, : max_tau + 1]
    squared = centered_frames * centered_frames
    prefix = np.concatenate(
        (np.zeros((frame_count, 1), dtype=np.float64), np.cumsum(squared, axis=1)),
        axis=1,
    )
    taus = np.arange(max_tau + 1)
    left_energy = prefix[:, size - taus]
    right_energy = prefix[:, [size]] - prefix[:, taus]
    difference = np.maximum(0.0, left_energy + right_energy - 2.0 * autocorrelation)
    cumulative = np.cumsum(difference[:, 1:], axis=1)
    cmnd = np.ones((frame_count, max_tau + 1), dtype=np.float64)
    cmnd[:, 1:] = (
        difference[:, 1:]
        * np.arange(1, max_tau + 1)
        / np.maximum(cumulative, 1e-12)
    )
    return cmnd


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
    result = np.zeros(frame_count, dtype=np.float32)
    if frame_count == 0:
        return result
    max_tau = min(frame_length // 2, int(sample_rate / fmin))
    min_tau = max(2, int(sample_rate / fmax))
    if max_tau <= min_tau:
        return result
    mat = centered_frame_matrix(signal, frame_count, hop_length, frame_length)
    for start in range(0, frame_count, 256):
        chunk = np.asarray(mat[start : start + 256], dtype=np.float64)
        centered = chunk - np.mean(chunk, axis=1, keepdims=True)
        energy = np.mean(centered * centered, axis=1)
        active = np.flatnonzero(energy >= 1e-10)
        if active.size == 0:
            continue
        cmnd = batched_cmnd(centered[active], max_tau)
        scores = np.clip(1.0 - np.min(cmnd[:, min_tau : max_tau + 1], axis=1), 0.0, 1.0)
        result[start + active] = scores.astype(np.float32)
    return result


def centered_rms(
    samples: np.ndarray,
    frame_count: int,
    hop_length: int,
    frame_length: int,
) -> np.ndarray:
    signal = np.asarray(samples, dtype=np.float32)
    if frame_count <= 0:
        return np.zeros(0, dtype=np.float32)
    radius = frame_length // 2
    mode = "reflect" if len(signal) > 1 else "constant"
    padded = np.pad(signal, (radius, radius), mode=mode)
    needed = (frame_count - 1) * hop_length + frame_length
    if len(padded) < needed:
        padded = np.pad(padded, (0, needed - len(padded)))
    prefix = np.concatenate(([0.0], np.cumsum(np.square(padded, dtype=np.float64))))
    starts = np.arange(frame_count) * hop_length
    mean_sq = np.maximum(0.0, (prefix[starts + frame_length] - prefix[starts]) / float(frame_length))
    return np.sqrt(mean_sq).astype(np.float32)
