from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrainingConfig:
    sample_rate: int = 22_050
    n_fft: int = 2_048
    hop_length: int = 256
    n_mels: int = 128
    fmin: float = 55.0
    fmax: float = 4_000.0
    midi_min: int = 36
    midi_max: int = 96
    chunk_seconds: float = 8.0
    batch_size: int = 4
    epochs: int = 30
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    voicing_threshold: float = 0.5
    onset_threshold: float = 0.5
    onset_tolerance_ms: float = 50.0
    seed: int = 20_260_927
    model_version: str = "v1"
    balanced_performer_sampling: bool = False
    performer_sampling_exponent: float = 1.0
    augmentation: bool = False
    early_stopping_patience: int = 0
    pitch_label_smoothing: float = 0.0
    chroma_loss_weight: float = 0.0
    octave_loss_weight: float = 0.0
    octave_margin_weight: float = 0.0
    octave_margin: float = 0.5
    low_pitch_loss_boost: float = 0.0
    low_pitch_pivot_midi: int = 64
    pitch_class_weight_power: float = 0.0
    pitch_shift_probability: float = 0.0
    pitch_shift_semitones: int = 0
    trainable_modules: str = ""
    distillation_loss_weight: float = 0.0
    distillation_temperature: float = 2.0

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.n_fft <= 0 or self.n_fft & (self.n_fft - 1):
            raise ValueError("n_fft must be a positive power of two")
        if not 0 < self.hop_length <= self.n_fft:
            raise ValueError("hop_length must be between 1 and n_fft")
        if not 8 <= self.n_mels <= 512:
            raise ValueError("n_mels must be between 8 and 512")
        if not 0 < self.fmin < self.fmax <= self.sample_rate / 2:
            raise ValueError("fmin/fmax must fit inside the Nyquist frequency")
        if not 0 <= self.midi_min <= self.midi_max <= 127:
            raise ValueError("invalid MIDI range")
        if self.chunk_seconds <= 0:
            raise ValueError("chunk_seconds must be positive")
        if self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("batch_size and epochs must be positive")
        if not 0 < self.learning_rate:
            raise ValueError("learning_rate must be positive")
        if not 0 <= self.weight_decay:
            raise ValueError("weight_decay must not be negative")
        if not 0 <= self.voicing_threshold <= 1:
            raise ValueError("voicing_threshold must be between 0 and 1")
        if not 0 <= self.onset_threshold <= 1:
            raise ValueError("onset_threshold must be between 0 and 1")
        if self.onset_tolerance_ms < 0:
            raise ValueError("onset_tolerance_ms must not be negative")
        if self.model_version not in {"v1", "v2", "v3", "v4"}:
            raise ValueError("model_version must be v1, v2, v3, or v4")
        if self.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience must not be negative")
        if not 0 <= self.performer_sampling_exponent <= 1:
            raise ValueError("performer_sampling_exponent must be between 0 and 1")
        if not 0 <= self.pitch_label_smoothing < 1:
            raise ValueError("pitch_label_smoothing must be in [0, 1)")
        if self.chroma_loss_weight < 0 or self.octave_loss_weight < 0:
            raise ValueError("auxiliary loss weights must not be negative")
        if self.octave_margin_weight < 0 or self.octave_margin < 0:
            raise ValueError("octave margin settings must not be negative")
        if self.low_pitch_loss_boost < 0:
            raise ValueError("low_pitch_loss_boost must not be negative")
        if not self.midi_min <= self.low_pitch_pivot_midi <= self.midi_max:
            raise ValueError("low_pitch_pivot_midi must fit inside the MIDI range")
        if not 0 <= self.pitch_class_weight_power <= 1:
            raise ValueError("pitch_class_weight_power must be between 0 and 1")
        if not 0 <= self.pitch_shift_probability <= 1:
            raise ValueError("pitch_shift_probability must be between 0 and 1")
        if not 0 <= self.pitch_shift_semitones <= 24:
            raise ValueError("pitch_shift_semitones must be between 0 and 24")
        if any(not part.strip() for part in self.trainable_modules.split(",") if part):
            raise ValueError("trainable_modules must be comma-separated module names")
        if self.distillation_loss_weight < 0:
            raise ValueError("distillation_loss_weight must not be negative")
        if self.distillation_temperature <= 0:
            raise ValueError("distillation_temperature must be positive")

    @property
    def pitch_classes(self) -> int:
        return self.midi_max - self.midi_min + 1

    @property
    def frames_per_chunk(self) -> int:
        return max(1, round(self.chunk_seconds * self.sample_rate / self.hop_length))

    @classmethod
    def load(cls, path: str | Path) -> "TrainingConfig":
        payload: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**payload)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
