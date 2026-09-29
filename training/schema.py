from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


VALID_SPLITS = {"train", "validation", "test"}
VALID_SOURCE_TYPES = {"vocal", "instrument"}


@dataclass(frozen=True)
class NoteLabel:
    pitch: int
    start_seconds: float
    end_seconds: float
    velocity: int = 100

    def __post_init__(self) -> None:
        if not 0 <= self.pitch <= 127:
            raise ValueError("pitch must be between 0 and 127")
        if self.start_seconds < 0 or self.end_seconds <= self.start_seconds:
            raise ValueError("note times must satisfy 0 <= start < end")
        if not 0 <= self.velocity <= 127:
            raise ValueError("velocity must be between 0 and 127")


@dataclass(frozen=True)
class ManifestEntry:
    id: str
    audio_path: Path
    annotation_path: Path
    split: str
    source_type: str
    performer_id: str
    license: str
    instrument: str | None = None

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("manifest id must not be empty")
        if self.split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {sorted(VALID_SPLITS)}")
        if self.source_type not in VALID_SOURCE_TYPES:
            raise ValueError(f"sourceType must be one of {sorted(VALID_SOURCE_TYPES)}")
        if not self.performer_id.strip():
            raise ValueError("performerId is required to prevent split leakage")
        if not self.license.strip():
            raise ValueError("license/usage-rights metadata is required")
        if self.source_type == "instrument" and not self.instrument:
            raise ValueError("instrument is required for instrument entries")

    @classmethod
    def from_dict(cls, payload: dict[str, Any], base_dir: Path) -> "ManifestEntry":
        return cls(
            id=str(payload["id"]),
            audio_path=(base_dir / str(payload["audioPath"])).resolve(),
            annotation_path=(base_dir / str(payload["annotationPath"])).resolve(),
            split=str(payload["split"]),
            source_type=str(payload["sourceType"]),
            performer_id=str(payload["performerId"]),
            license=str(payload["license"]),
            instrument=None if payload.get("instrument") is None else str(payload["instrument"]),
        )


def load_notes(path: str | Path) -> tuple[list[NoteLabel], float | None]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "notes" in payload:
        notes = [
            NoteLabel(
                pitch=int(note["pitch"]),
                start_seconds=float(note["startSeconds"]),
                end_seconds=float(note["endSeconds"]),
                velocity=int(note.get("velocity", 100)),
            )
            for note in payload["notes"]
        ]
        duration = payload.get("durationSeconds")
        return notes, None if duration is None else float(duration)

    if "midiNotes" in payload:
        bpm = float(payload["bpm"])
        ppq = int(payload["ppq"])
        if bpm <= 0 or ppq <= 0:
            raise ValueError("bpm and ppq must be positive")
        seconds_per_tick = 60.0 / (bpm * ppq)
        notes = [
            NoteLabel(
                pitch=int(note["pitch"]),
                start_seconds=float(note["startTick"]) * seconds_per_tick,
                end_seconds=(float(note["startTick"]) + float(note["durationTick"]))
                * seconds_per_tick,
                velocity=int(note.get("velocity", 100)),
            )
            for note in payload["midiNotes"]
        ]
        duration_ms = payload.get("durationMs")
        return notes, None if duration_ms is None else float(duration_ms) / 1_000.0

    raise ValueError("annotation must contain either notes or midiNotes")
