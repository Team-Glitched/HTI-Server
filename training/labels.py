from __future__ import annotations

import numpy as np

from training.config import TrainingConfig
from training.schema import NoteLabel


def build_frame_targets(
    notes: list[NoteLabel], frame_count: int, config: TrainingConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    pitch = np.full(frame_count, -100, dtype=np.int64)
    voiced = np.zeros(frame_count, dtype=np.float32)
    onset = np.zeros(frame_count, dtype=np.float32)
    frame_seconds = config.hop_length / config.sample_rate

    for note in sorted(notes, key=lambda item: (item.start_seconds, item.pitch)):
        if not config.midi_min <= note.pitch <= config.midi_max:
            raise ValueError(
                f"pitch {note.pitch} is outside configured range "
                f"{config.midi_min}..{config.midi_max}"
            )
        start = max(0, int(round(note.start_seconds / frame_seconds)))
        end = min(frame_count, max(start + 1, int(round(note.end_seconds / frame_seconds))))
        if start >= frame_count:
            continue
        if np.any(voiced[start:end] > 0.5):
            raise ValueError("overlapping notes are not allowed in the vocal pipeline")
        pitch[start:end] = note.pitch - config.midi_min
        voiced[start:end] = 1.0
        onset[start] = 1.0
    return pitch, voiced, onset
