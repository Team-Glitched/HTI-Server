from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from app.infrastructure.vocal_model.sequence_decoder import centered_mean


@dataclass(frozen=True)
class OctaveFusionConfig:
    yin_confidence_threshold: float = 0.9
    maximum_neural_confidence: float = 1.01
    chroma_tolerance_semitones: float = 0.5
    minimum_consensus_frames: int = 5
    maximum_octave_shift: int = 24
    pitch_smoothing_frames: int = 3

    def __post_init__(self) -> None:
        if not 0 <= self.yin_confidence_threshold <= 1:
            raise ValueError("yin_confidence_threshold must be between 0 and 1")
        if not 0 <= self.maximum_neural_confidence <= 1.01:
            raise ValueError("maximum_neural_confidence must be between 0 and 1.01")
        if not 0 <= self.chroma_tolerance_semitones <= 2:
            raise ValueError("chroma_tolerance_semitones must be between 0 and 2")
        if self.minimum_consensus_frames <= 0:
            raise ValueError("minimum_consensus_frames must be positive")
        if self.maximum_octave_shift not in {12, 24}:
            raise ValueError("maximum_octave_shift must be 12 or 24")
        if self.pitch_smoothing_frames <= 0 or self.pitch_smoothing_frames % 2 == 0:
            raise ValueError("pitch_smoothing_frames must be a positive odd number")

    def as_payload(self) -> dict[str, int | float]:
        return asdict(self)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "OctaveFusionConfig":
        return cls(**payload)


def softmax_confidence(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exponent = np.exp(np.clip(shifted, -30.0, 0.0))
    return exponent.max(axis=-1) / np.maximum(exponent.sum(axis=-1), 1e-12)


def apply_octave_fusion(
    pitch_logits: np.ndarray,
    yin_midi: np.ndarray,
    yin_confidence: np.ndarray,
    midi_min: int,
    midi_max: int,
    config: OctaveFusionConfig,
) -> np.ndarray:
    """Correct only persistent, same-chroma neural/YIN octave disagreements."""

    smoothed = centered_mean(
        np.asarray(pitch_logits, dtype=np.float32), config.pitch_smoothing_frames
    )
    predicted = smoothed.argmax(axis=-1).astype(np.int64)
    neural_midi = predicted + midi_min
    neural_confidence = softmax_confidence(smoothed)
    yin_midi = np.asarray(yin_midi, dtype=np.float32)
    yin_confidence = np.asarray(yin_confidence, dtype=np.float32)
    if yin_midi.shape != predicted.shape or yin_confidence.shape != predicted.shape:
        raise ValueError("YIN tracks must match pitch frame count")

    finite = np.isfinite(yin_midi)
    delta = np.zeros_like(yin_midi, dtype=np.float32)
    delta[finite] = yin_midi[finite] - neural_midi[finite]
    octave_shift = np.rint(delta / 12.0).astype(np.int64) * 12
    candidate = neural_midi + octave_shift
    eligible = (
        finite
        & (yin_confidence >= config.yin_confidence_threshold)
        & (neural_confidence <= config.maximum_neural_confidence)
        & (octave_shift != 0)
        & (np.abs(octave_shift) <= config.maximum_octave_shift)
        & (np.abs(delta - octave_shift) <= config.chroma_tolerance_semitones)
        & (candidate >= midi_min)
        & (candidate <= midi_max)
    )

    corrected = neural_midi.copy()
    start = 0
    while start < len(corrected):
        if not eligible[start]:
            start += 1
            continue
        shift = octave_shift[start]
        end = start + 1
        while end < len(corrected) and eligible[end] and octave_shift[end] == shift:
            end += 1
        if end - start >= config.minimum_consensus_frames:
            corrected[start:end] += shift
        start = end
    return corrected.astype(np.int64) - midi_min
