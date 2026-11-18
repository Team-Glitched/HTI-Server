from __future__ import annotations

from dataclasses import dataclass
from statistics import median

from app.application.ports import AudioDecoder, PitchExtractor
from app.domain.models import AudioBuffer, MidiNote, PitchFrame, TranscriptionOptions, TranscriptionResult


@dataclass
class _Segment:
    start_seconds: float
    end_seconds: float
    pitches: list[float]


class TranscribeAudio:
    """Turn a monophonic pitch track into the JSON note contract used by adlips."""

    def __init__(self, decoder: AudioDecoder, pitch_extractor: PitchExtractor) -> None:
        self._decoder = decoder
        self._pitch_extractor = pitch_extractor

    def execute(
        self,
        content: bytes,
        filename: str | None,
        options: TranscriptionOptions,
    ) -> TranscriptionResult:
        if not content:
            raise ValueError("audio file is empty")
        return self.from_audio(self._decoder.decode(content, filename), options)

    def from_audio(self, audio: AudioBuffer, options: TranscriptionOptions) -> TranscriptionResult:
        track = self._pitch_extractor.extract(audio)
        segments = self._segment(track.frames, track.duration_seconds, options.min_note_ms / 1_000)
        notes = tuple(self._to_midi_note(segment, options) for segment in segments)
        return TranscriptionResult(
            bpm=options.bpm,
            ppq=options.ppq,
            duration_ms=round(track.duration_seconds * 1_000),
            midi_notes=notes,
            engine=track.engine,
        )

    @staticmethod
    def _segment(
        frames: tuple[PitchFrame, ...], duration_seconds: float, min_note_seconds: float
    ) -> list[_Segment]:
        confidence_threshold = 0.55
        pitch_change_threshold = 0.65
        max_unvoiced_gap = 0.07
        segments: list[_Segment] = []
        active: _Segment | None = None
        gap_started: float | None = None

        def finish(end_seconds: float) -> None:
            nonlocal active, gap_started
            if active is not None:
                active.end_seconds = max(active.start_seconds, end_seconds)
                if active.pitches and active.end_seconds - active.start_seconds >= min_note_seconds:
                    segments.append(active)
            active = None
            gap_started = None

        for frame in frames:
            voiced = frame.midi_pitch is not None and frame.confidence >= confidence_threshold
            if not voiced:
                if active is not None:
                    gap_started = frame.time_seconds if gap_started is None else gap_started
                    if frame.time_seconds - gap_started >= max_unvoiced_gap:
                        finish(gap_started)
                continue

            pitch = float(frame.midi_pitch)
            if active is None:
                active = _Segment(frame.time_seconds, frame.time_seconds, [pitch])
                gap_started = None
                continue

            current_pitch = median(active.pitches[-9:])
            rearticulated = frame.onset and frame.time_seconds - active.start_seconds >= min_note_seconds
            changed_pitch = abs(pitch - current_pitch) >= pitch_change_threshold
            returned_after_gap = gap_started is not None and changed_pitch
            if rearticulated or changed_pitch or returned_after_gap:
                finish(gap_started if gap_started is not None else frame.time_seconds)
                active = _Segment(frame.time_seconds, frame.time_seconds, [pitch])
            else:
                active.pitches.append(pitch)
                active.end_seconds = frame.time_seconds
            gap_started = None

        finish(gap_started if gap_started is not None else duration_seconds)
        return segments

    @staticmethod
    def _to_midi_note(segment: _Segment, options: TranscriptionOptions) -> MidiNote:
        ticks_per_second = options.bpm * options.ppq / 60
        start_tick = round(segment.start_seconds * ticks_per_second)
        end_tick = round(segment.end_seconds * ticks_per_second)
        if options.quantize:
            grid = options.ppq * 4 / options.quantize
            start_tick = round(round(start_tick / grid) * grid)
            end_tick = round(round(end_tick / grid) * grid)
        return MidiNote(
            pitch=max(0, min(127, round(median(segment.pitches)))),
            start_tick=max(0, start_tick),
            duration_tick=max(1, end_tick - start_tick),
            velocity=options.velocity,
        )
