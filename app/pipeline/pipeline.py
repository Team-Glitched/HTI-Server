"""The conversion pipeline, assembled from the tools:

decode → remove noise → choose the model → run it → result JSON.

Every stage after noise removal works on the denoised audio.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Literal

from app.pipeline.types import AudioBuffer, AudioDecoder, Transcriber, TranscriptionOptions, TranscriptionResult
from app.tool.basic_pitch import BasicPitchUnavailable
from app.tool.denoiser import Denoiser
from app.tool.model_selector import RoutingDecision, route_audio

SoundKind = Literal["AUTO", "HUMMING", "INSTRUMENT"]


class ConversionPipeline:
    def __init__(
        self,
        *,
        decoder: AudioDecoder,
        denoiser: Denoiser,
        hti: Transcriber,
        basic_pitch: Transcriber | None = None,
    ) -> None:
        self.decoder = decoder
        self.denoiser = denoiser
        self.hti = hti
        self.basic_pitch = basic_pitch

    def convert(
        self, content: bytes, filename: str | None, options: TranscriptionOptions, sound_kind: SoundKind
    ) -> tuple[TranscriptionResult, RoutingDecision]:
        """A whole upload."""
        if not content:
            raise ValueError("audio file is empty")
        return self.run(self.decoder.decode(content, filename), options, sound_kind)

    def convert_region(
        self,
        content: bytes,
        filename: str | None,
        offset_ms: int,
        duration_ms: int,
        options: TranscriptionOptions,
        sound_kind: SoundKind,
    ) -> tuple[TranscriptionResult, RoutingDecision]:
        """One region of an upload (a clip of a longer source)."""
        return self.run(
            self.decoder.decode_region(content, filename, offset_ms, duration_ms), options, sound_kind
        )

    def run(
        self, audio: AudioBuffer, options: TranscriptionOptions, sound_kind: SoundKind
    ) -> tuple[TranscriptionResult, RoutingDecision]:
        """Every stage after decoding."""
        denoised = self.denoiser.run(audio, options.enhance)
        decision = self.choose_model(denoised.audio, sound_kind)
        if decision.engine == "HTI":
            result = self.hti.execute(denoised.audio, options)
        elif self.basic_pitch is None:
            raise BasicPitchUnavailable("악기 변환 환경이 설정되지 않았습니다.")
        else:
            result = self.basic_pitch.execute(denoised.audio, options)
        return replace(result, enhancement_applied=denoised.applied), decision

    @staticmethod
    def choose_model(audio: AudioBuffer, sound_kind: SoundKind) -> RoutingDecision:
        if sound_kind == "HUMMING":
            return RoutingDecision("HTI", "USER_SELECTED", "단선율 변환을 선택했습니다.", {})
        if sound_kind == "INSTRUMENT":
            return RoutingDecision("BASIC_PITCH", "USER_SELECTED", "악기용 변환을 선택했습니다.", {})
        return route_audio(audio)
