from __future__ import annotations

import math

import numpy as np

from app.infrastructure.vocal_model.config import TrainingConfig
from app.infrastructure.vocal_model.periodicity import batched_cmnd, centered_frame_matrix
from app.infrastructure.yin_pitch_extractor import YinPitchExtractor


def centered_yin_track(
    samples: np.ndarray,
    sample_rate: int,
    frame_count: int,
    config: TrainingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """YIN MIDI pitch and confidence aligned to the model's centered frames."""
    extractor = YinPitchExtractor(
        frame_length=2_048,
        hop_length=config.hop_length,
        fmin=max(40.0, 440.0 * 2 ** ((config.midi_min - 69) / 12)),
        fmax=min(sample_rate / 2 - 1, 440.0 * 2 ** ((config.midi_max - 69) / 12)),
    )
    midi = np.full(frame_count, np.nan, dtype=np.float32)
    confidence = np.zeros(frame_count, dtype=np.float32)
    if frame_count <= 0:
        return midi, confidence
    size = extractor.frame_length
    max_tau = min(size // 2, int(sample_rate / extractor.fmin))
    min_tau = max(2, int(sample_rate / extractor.fmax))
    if max_tau <= min_tau:
        return midi, confidence
    mat = centered_frame_matrix(samples, frame_count, config.hop_length, size)
    for start in range(0, frame_count, 256):
        chunk = np.asarray(mat[start : start + 256], dtype=np.float64)
        rms = np.sqrt(np.mean(np.square(chunk), axis=1))
        active = np.flatnonzero(rms >= extractor.silence_rms)
        if active.size == 0:
            continue
        sub = chunk[active]
        centered = sub - np.mean(sub, axis=1, keepdims=True)
        cmnd_mat = batched_cmnd(centered, max_tau)
        for row_i, abs_i in enumerate(start + active):
            cmnd = cmnd_mat[row_i]
            candidates = np.flatnonzero(cmnd[min_tau : max_tau + 1] < extractor.yin_threshold)
            if candidates.size:
                tau = int(candidates[0] + min_tau)
                while tau + 1 <= max_tau and cmnd[tau + 1] < cmnd[tau]:
                    tau += 1
            else:
                tau = int(np.argmin(cmnd[min_tau : max_tau + 1]) + min_tau)
                if cmnd[tau] > 0.32:
                    continue
            refined_tau = float(tau)
            if 1 <= tau < max_tau:
                left, center, right = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
                denominator = left - 2 * center + right
                if abs(denominator) > 1e-12:
                    refined_tau += 0.5 * (left - right) / denominator
            frequency = sample_rate / refined_tau
            if extractor.fmin <= frequency <= extractor.fmax:
                midi[abs_i] = 69.0 + 12.0 * math.log2(frequency / 440.0)
                confidence[abs_i] = max(0.0, min(1.0, 1.0 - float(cmnd[tau])))
    return midi, confidence
