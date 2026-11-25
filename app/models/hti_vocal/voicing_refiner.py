from __future__ import annotations

from typing import Any

import numpy as np

from app.models.hti_vocal.sequence_decoder import centered_mean


def build_refiner_features(
    pitch_logits: np.ndarray,
    voicing_probability: np.ndarray,
    periodicity: np.ndarray,
    rms: np.ndarray,
) -> np.ndarray:
    pitch_logits = np.asarray(pitch_logits, dtype=np.float32)
    probability = np.asarray(voicing_probability, dtype=np.float32)
    periodicity = np.asarray(periodicity, dtype=np.float32)
    rms = np.asarray(rms, dtype=np.float32)
    if pitch_logits.ndim != 2:
        raise ValueError("pitch logits must have shape [frames, classes]")
    if not (len(pitch_logits) == len(probability) == len(periodicity) == len(rms)):
        raise ValueError("voicing refiner inputs must have matching frame counts")

    stabilized = pitch_logits - pitch_logits.max(axis=1, keepdims=True)
    pitch_probability = np.exp(stabilized)
    pitch_probability /= np.maximum(pitch_probability.sum(axis=1, keepdims=True), 1e-12)
    ordered = np.partition(pitch_probability, -2, axis=1)
    maximum = ordered[:, -1]
    margin = ordered[:, -1] - ordered[:, -2]
    entropy = -np.sum(
        pitch_probability * np.log(np.maximum(pitch_probability, 1e-12)), axis=1
    ) / np.log(pitch_probability.shape[1])
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    # Clamp digital-silence 20th percentile (-160 dB) to avoid extreme outliers suppressing quiet notes.
    noise_floor_db = max(float(np.percentile(rms_db, 20.0)), -65.0)
    relative_rms = rms_db - noise_floor_db
    probability_delta = np.abs(np.gradient(probability))
    periodicity_delta = np.abs(np.gradient(periodicity))
    return np.column_stack(
        (
            probability,
            centered_mean(probability, 3),
            centered_mean(probability, 7),
            periodicity,
            centered_mean(periodicity, 3),
            relative_rms,
            maximum,
            margin,
            entropy,
            probability_delta,
            periodicity_delta,
        )
    ).astype(np.float32)


def build_voicing_refiner(payload: dict[str, Any], device: str):
    """The checkpoint's `voicingRefiner` MLP payload as a torch module resident on ``device``.

    It maps `build_refiner_features` rows to refined voicing probabilities.
    """
    import torch
    from torch import nn

    def tensor(key: str) -> torch.Tensor:
        return torch.as_tensor(payload[key], dtype=torch.float32)

    class VoicingRefiner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("mean", tensor("featureMean"))
            self.register_buffer("scale", tensor("featureScale").clamp_min(1e-6))
            self.register_buffer("first_weight", tensor("firstWeight"))
            self.register_buffer("first_bias", tensor("firstBias"))
            self.register_buffer("output_weight", tensor("outputWeight").reshape(-1))
            self.register_buffer("output_bias", torch.tensor(float(payload["outputBias"])))

        def forward(self, features: torch.Tensor) -> torch.Tensor:
            normalized = (features - self.mean) / self.scale
            hidden = torch.relu(normalized @ self.first_weight.T + self.first_bias)
            logits = hidden @ self.output_weight + self.output_bias
            return torch.sigmoid(logits.clamp(-30.0, 30.0))

    return VoicingRefiner().to(device).eval()
