from __future__ import annotations

from typing import Protocol

from app.convert.domain.models import AudioBuffer, PitchTrack


class AudioDecoder(Protocol):
    def decode(self, content: bytes, filename: str | None) -> AudioBuffer: ...


class PitchExtractor(Protocol):
    name: str

    def extract(
        self,
        audio: AudioBuffer,
        *,
        min_note_seconds: float = 0.08,
        enhance: str | None = None,
    ) -> PitchTrack: ...

