"""Bounded gain for quiet periodic humming; never normalize arbitrary noise."""
from __future__ import annotations
import numpy as np
from app.convert.infrastructure.yin_pitch_extractor import YinPitchExtractor


def _moving_mean_same(values: np.ndarray, window: int) -> np.ndarray:
    """Exact O(N) equivalent of np.convolve(values, np.ones(window)/window, mode='same')."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or window <= 1:
        return arr.copy()
    if arr.size < window:
        kernel = np.ones(window, dtype=np.float64) / float(window)
        return np.convolve(arr, kernel, mode="same")
    prefix = np.concatenate(([0.0], np.cumsum(arr, dtype=np.float64)))
    left_pad = (window - 1) // 2
    idx = np.arange(arr.size)
    hi = np.minimum(arr.size, idx + left_pad + 1)
    lo = np.maximum(0, idx + left_pad + 1 - window)
    return (prefix[hi] - prefix[lo]) / float(window)


def _level_agc_dynamic_drop(
    signal: np.ndarray,
    sample_rate: int,
    *,
    peak_limit: float = 0.85,
) -> np.ndarray:
    """Level recordings whose amplitude drops sharply mid-take (e.g., browser WebRTC AGC)."""
    win = max(640, int(round(0.12 * sample_rate)))
    if signal.size < win * 4:
        return signal
    sq = np.square(signal, dtype=np.float64)
    local_rms = np.sqrt(np.maximum(0.0, _moving_mean_same(sq, win)) + 1e-12).astype(np.float32)
    p95 = float(np.percentile(local_rms, 95))
    rms_thresh = max(0.008, p95 * 0.07)
    voiced_mask = local_rms >= rms_thresh
    if int(np.sum(voiced_mask)) < win * 2:
        return signal

    v_rms = local_rms[voiced_mask]
    v_p95 = float(np.percentile(v_rms, 95))
    v_p50 = float(np.percentile(v_rms, 50))
    if v_p50 <= 1e-4 or (v_p95 / v_p50) < 2.4:
        return signal

    step = max(160, int(round(0.02 * sample_rate)))
    lag_min = max(16, int(round(sample_rate / 500.0)))
    lag_max = max(lag_min + 8, int(round(sample_rate / 55.0)))
    n_frames = (signal.size - win) // step + 1
    periodic_frames = 0
    checked_frames = 0
    ds = max(1, sample_rate // 8000)
    l_lo = max(1, lag_min // ds)

    for fi in range(0, n_frames, 3):
        s = fi * step
        if local_rms[s + win // 2] < rms_thresh:
            continue
        checked_frames += 1
        frame = signal[s : s + win : ds].astype(np.float64)
        frame = frame - np.mean(frame)
        e0 = float(np.sum(frame * frame))
        if e0 <= 1e-8:
            continue
        acf = np.correlate(frame, frame, mode="full")[frame.size - 1 :]
        l_hi = min(acf.size, max(l_lo + 1, lag_max // ds))
        if l_hi <= l_lo:
            continue
        peak_acf = float(np.max(acf[l_lo:l_hi]))
        if peak_acf / e0 >= 0.55:
            periodic_frames += 1

    if checked_frames < 6 or (periodic_frames / checked_frames) < 0.45:
        return signal

    target_env = max(0.12, min(0.22, v_p95 * 0.55))
    raw_gain = np.where(
        local_rms >= max(0.006, p95 * 0.05),
        np.clip(target_env / np.maximum(local_rms, 1e-4), 0.45, 6.0),
        1.0,
    ).astype(np.float32)
    smooth_win = max(320, int(round(0.10 * sample_rate)))
    smooth_gain = _moving_mean_same(raw_gain, smooth_win).astype(np.float32)
    leveled = signal * smooth_gain
    l_peak = float(np.max(np.abs(leveled)))
    if l_peak > peak_limit:
        leveled = leveled * (peak_limit / l_peak)
    return np.clip(leveled, -peak_limit, peak_limit).astype(np.float32)


def normalize_quiet_humming(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    signal = np.asarray(samples, dtype=np.float32)
    size = 2048
    if len(signal) < size or not np.isfinite(signal).all():
        return signal
    frames = np.lib.stride_tricks.sliding_window_view(signal, size)[::1024]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    level = float(np.percentile(rms, 90))
    # Boost uniformly quiet periodic recordings without amplifying background noise.
    if 0.0002 <= level < 0.01:
        candidates = np.flatnonzero(rms >= level * 0.7)
        if len(candidates) >= 3:
            indices = candidates[
                np.unique(
                    np.linspace(0, len(candidates) - 1, min(12, len(candidates))).astype(int)
                )
            ]
            yin = YinPitchExtractor(fmin=65.0, fmax=1200.0)
            supported = 0
            for index in indices:
                frequency, confidence = yin._yin_frequency(frames[index], sample_rate)
                supported += frequency is not None and confidence >= 0.9
            if supported >= max(3, int(np.ceil(len(indices) * 0.5))):
                peak = float(np.max(np.abs(signal)))
                gain = min(16.0, 0.02 / level, 0.95 / max(peak, 1e-9))
                if gain > 1.0:
                    signal = (signal * gain).astype(np.float32)
    return _level_agc_dynamic_drop(signal, sample_rate)
