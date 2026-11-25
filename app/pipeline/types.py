"""Data passed between pipeline stages, and the contracts the stages' tools fulfil."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence


@dataclass(frozen=True)
class AudioBuffer:
    samples: Sequence[float]
    sample_rate: int
    duration_seconds: float

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.duration_seconds <= 0:
            raise ValueError("audio duration must be positive")


@dataclass(frozen=True)
class PitchFrame:
    time_seconds: float
    midi_pitch: float | None
    confidence: float
    rms: float
    onset: bool = False


@dataclass(frozen=True)
class PitchTrack:
    frames: tuple[PitchFrame, ...]
    duration_seconds: float
    engine: str
    calibrated_note_ends: tuple[float, ...] | None = None
    calibrated_notes: tuple[tuple[int, float, float], ...] | None = None
    calibrated_min_note_seconds: float | None = None


_VALID_ENHANCE_MODES = frozenset({"auto", "off", "denoise", "vocal", "speaker"})


@dataclass(frozen=True)
class TranscriptionOptions:
    bpm: float = 120.0
    ppq: int = 480
    velocity: int = 100
    quantize: int = 0
    min_note_ms: int = 80
    enhance: str = "auto"

    def __post_init__(self) -> None:
        if not 20 <= self.bpm <= 300:
            raise ValueError("bpm must be between 20 and 300")
        if not 24 <= self.ppq <= 9_600:
            raise ValueError("ppq must be between 24 and 9600")
        if not 1 <= self.velocity <= 127:
            raise ValueError("velocity must be between 1 and 127")
        if self.quantize not in {0, 4, 8, 16, 32}:
            raise ValueError("quantize must be one of 0, 4, 8, 16, 32")
        if not 30 <= self.min_note_ms <= 1_000:
            raise ValueError("min_note_ms must be between 30 and 1000")
        normalized_enhance = str(self.enhance).strip().lower()
        if normalized_enhance not in _VALID_ENHANCE_MODES:
            raise ValueError(
                f"enhance must be one of {sorted(_VALID_ENHANCE_MODES)}"
            )
        if normalized_enhance != self.enhance:
            object.__setattr__(self, "enhance", normalized_enhance)


@dataclass(frozen=True)
class MidiNote:
    pitch: int
    start_tick: int
    duration_tick: int
    velocity: int
    effect_type: str | None = None
    effect_params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0 <= self.pitch <= 127:
            raise ValueError("pitch must be between 0 and 127")
        if self.start_tick < 0:
            raise ValueError("start_tick must not be negative")
        if self.duration_tick <= 0:
            raise ValueError("duration_tick must be positive")
        if not 0 <= self.velocity <= 127:
            raise ValueError("velocity must be between 0 and 127")

    def as_dict(self) -> dict[str, Any]:
        return {
            "pitch": self.pitch,
            "startTick": self.start_tick,
            "durationTick": self.duration_tick,
            "velocity": self.velocity,
            "effectType": self.effect_type,
            "effectParams": self.effect_params,
        }


@dataclass(frozen=True)
class TranscriptionResult:
    bpm: float
    ppq: int
    duration_ms: int
    midi_notes: tuple[MidiNote, ...]
    engine: str
    enhancement_applied: str | None = None

    def as_dict(self) -> dict[str, Any]:
        diagnostics: dict[str, Any] = {
            "engine": self.engine,
            "noteCount": len(self.midi_notes),
        }
        if self.enhancement_applied is not None:
            diagnostics["enhancement"] = self.enhancement_applied
        return {
            "bpm": self.bpm,
            "ppq": self.ppq,
            "durationMs": self.duration_ms,
            "midiNotes": [note.as_dict() for note in self.midi_notes],
            "diagnostics": diagnostics,
        }


class AudioDecoder(Protocol):
    def decode(self, content: bytes, filename: str | None) -> AudioBuffer: ...

    def decode_region(
        self, content: bytes, filename: str | None, offset_ms: int, duration_ms: int
    ) -> AudioBuffer: ...


class PitchExtractor(Protocol):
    """Frame pitch of monophonic audio: the HTI v4 network, or YIN."""

    name: str

    def extract(self, audio: AudioBuffer, *, min_note_seconds: float = 0.08) -> PitchTrack: ...


class Transcriber(Protocol):
    """A processing tool the pipeline branches to: audio in, MIDI notes out."""

    def execute(self, audio: AudioBuffer, options: TranscriptionOptions) -> TranscriptionResult: ...

