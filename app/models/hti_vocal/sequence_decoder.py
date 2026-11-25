from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class SequenceDecoderConfig:
    pitch_smoothing_frames: int = 3
    voicing_smoothing_frames: int = 3
    voicing_threshold: float = 0.05
    voicing_off_threshold: float | None = None
    periodicity_threshold: float = 0.0
    periodicity_bypass_threshold: float = 1.01
    rms_db_margin: float = 0.0
    noise_floor_percentile: float = 20.0
    min_voiced_frames: int = 1
    min_rms: float = 0.0
    min_periodicity: float = 0.0

    def __post_init__(self) -> None:
        for value in (self.pitch_smoothing_frames, self.voicing_smoothing_frames):
            if value <= 0 or value % 2 == 0:
                raise ValueError("smoothing windows must be positive odd numbers")
        if not 0 <= self.voicing_threshold <= 1:
            raise ValueError("voicing_threshold must be between 0 and 1")
        off_threshold = (
            self.voicing_threshold
            if self.voicing_off_threshold is None
            else self.voicing_off_threshold
        )
        if not 0 <= off_threshold <= self.voicing_threshold:
            raise ValueError("voicing_off_threshold must be between 0 and voicing_threshold")
        if not 0 <= self.periodicity_threshold <= 1:
            raise ValueError("periodicity_threshold must be between 0 and 1")
        if not 0 <= self.periodicity_bypass_threshold <= 1.01:
            raise ValueError("periodicity_bypass_threshold must be between 0 and 1.01")
        if not 0 <= self.noise_floor_percentile <= 100:
            raise ValueError("noise_floor_percentile must be between 0 and 100")
        if self.rms_db_margin < 0:
            raise ValueError("rms_db_margin must not be negative")
        if self.min_voiced_frames <= 0:
            raise ValueError("min_voiced_frames must be positive")
        if self.min_rms < 0:
            raise ValueError("min_rms must not be negative")
        if not 0 <= self.min_periodicity <= 1:
            raise ValueError("min_periodicity must be between 0 and 1")

    def as_dict(self) -> dict[str, int | float]:
        return asdict(self)


def centered_mean(values: np.ndarray, window: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if window == 1:
        return values.copy()
    radius = window // 2
    padding = [(0, 0)] * values.ndim
    padding[0] = (radius, radius)
    padded = np.pad(values, padding, mode="edge")
    cumulative = np.cumsum(padded, axis=0, dtype=np.float64)
    zero = np.zeros((1, *values.shape[1:]), dtype=np.float64)
    cumulative = np.concatenate((zero, cumulative), axis=0)
    return ((cumulative[window:] - cumulative[:-window]) / window).astype(np.float32)


def decode_sequence(
    pitch_logits: np.ndarray,
    voicing_logits: np.ndarray,
    config: SequenceDecoderConfig,
    periodicity: np.ndarray | None = None,
    rms: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pitch_logits = np.asarray(pitch_logits, dtype=np.float32)
    voicing_logits = np.asarray(voicing_logits, dtype=np.float32)
    if pitch_logits.ndim != 2 or voicing_logits.ndim != 1:
        raise ValueError("expected [frames, pitch_classes] and [frames] logits")
    if len(pitch_logits) != len(voicing_logits):
        raise ValueError("pitch and voicing frame counts must match")
    smoothed_pitch = centered_mean(pitch_logits, config.pitch_smoothing_frames)
    clipped_voicing = np.clip(voicing_logits, -30.0, 30.0)
    voicing_probability = 1.0 / (1.0 + np.exp(-clipped_voicing))
    smoothed_voicing = centered_mean(
        voicing_probability, config.voicing_smoothing_frames
    )
    voiced = decode_voicing(smoothed_voicing, config, periodicity=periodicity, rms=rms)
    return (
        smoothed_pitch.argmax(axis=-1).astype(np.int64),
        voiced,
        smoothed_voicing,
    )


def decode_voicing(
    probability: np.ndarray,
    config: SequenceDecoderConfig,
    periodicity: np.ndarray | None = None,
    rms: np.ndarray | None = None,
) -> np.ndarray:
    """Decode calibrated voicing with optional acoustic gates and hysteresis."""

    probability = np.asarray(probability, dtype=np.float32)
    if probability.ndim != 1:
        raise ValueError("expected one-dimensional voicing probabilities")
    eligible = np.ones(len(probability), dtype=bool)

    if config.periodicity_threshold > 0:
        if periodicity is None:
            raise ValueError("periodicity is required when its gate is enabled")
        periodicity = np.asarray(periodicity, dtype=np.float32)
        if periodicity.shape != probability.shape:
            raise ValueError("periodicity must match voicing probabilities")
        eligible &= periodicity >= config.periodicity_threshold

    if config.rms_db_margin > 0:
        if rms is None:
            raise ValueError("rms is required when its gate is enabled")
        rms = np.asarray(rms, dtype=np.float32)
        if rms.shape != probability.shape:
            raise ValueError("rms must match voicing probabilities")
        rms_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
        noise_floor = float(np.percentile(rms_db, config.noise_floor_percentile))
        eligible &= rms_db >= noise_floor + config.rms_db_margin

    eligible |= probability >= config.periodicity_bypass_threshold

    if config.min_rms > 0:
        if rms is None:
            raise ValueError("rms is required when min_rms gate is enabled")
        rms_values = np.asarray(rms, dtype=np.float32)
        if rms_values.shape != probability.shape:
            raise ValueError("rms must match voicing probabilities")
        eligible &= rms_values >= config.min_rms

    if config.min_periodicity > 0:
        if periodicity is None:
            raise ValueError("periodicity is required when min_periodicity gate is enabled")
        periodicity_values = np.asarray(periodicity, dtype=np.float32)
        if periodicity_values.shape != probability.shape:
            raise ValueError("periodicity must match voicing probabilities")
        eligible &= periodicity_values >= config.min_periodicity

    off_threshold = (
        config.voicing_threshold
        if config.voicing_off_threshold is None
        else config.voicing_off_threshold
    )
    voiced = np.zeros(len(probability), dtype=bool)
    active = False
    for index, value in enumerate(probability):
        if active:
            active = bool(value >= off_threshold and eligible[index])
        else:
            active = bool(value >= config.voicing_threshold and eligible[index])
        voiced[index] = active

    if config.min_voiced_frames > 1:
        start = 0
        while start < len(voiced):
            if not voiced[start]:
                start += 1
                continue
            end = start + 1
            while end < len(voiced) and voiced[end]:
                end += 1
            if end - start < config.min_voiced_frames:
                voiced[start:end] = False
            start = end
    return voiced
