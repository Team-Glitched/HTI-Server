from __future__ import annotations

from dataclasses import dataclass
import os
from statistics import median

from convert.application.ports import AudioDecoder, PitchExtractor
from convert.domain.models import AudioBuffer, MidiNote, PitchFrame, TranscriptionOptions, TranscriptionResult


@dataclass
class _Segment:
    start_seconds: float
    end_seconds: float
    pitches: list[float]


@dataclass
class _RawSegment:
    start_seconds: float
    end_seconds: float
    pitches: list[float]
    onset: bool = False


class TranscribeAudio:
    """Turn a monophonic pitch track into the JSON note contract used by adlips."""

    def __init__(
        self,
        decoder: AudioDecoder,
        pitch_extractor: PitchExtractor,
        *,
        preserve_short_repeats: bool | None = None,
    ) -> None:
        self._decoder = decoder
        self._pitch_extractor = pitch_extractor
        self._preserve_short_repeats = preserve_short_repeats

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
        min_note_seconds = options.min_note_ms / 1_000
        try:
            track = self._pitch_extractor.extract(
                audio,
                min_note_seconds=min_note_seconds,
                enhance=options.enhance,
            )
        except TypeError:
            try:
                track = self._pitch_extractor.extract(
                    audio, min_note_seconds=min_note_seconds
                )
            except TypeError:
                track = self._pitch_extractor.extract(audio)
        calibration_matches_min_note = (
            track.calibrated_min_note_seconds is None
            or abs(track.calibrated_min_note_seconds - min_note_seconds) <= 1e-4
        )
        if track.calibrated_notes is not None and calibration_matches_min_note:
            segments = []
            cal_notes = track.calibrated_notes
            for idx, (pitch_int, start_seconds, end_seconds) in enumerate(cal_notes):
                upper = (
                    float(cal_notes[idx + 1][1])
                    if idx + 1 < len(cal_notes)
                    else track.duration_seconds
                )
                s_val = float(start_seconds)
                e_val = max(s_val + min_note_seconds, min(upper, float(end_seconds)))
                segments.append(_Segment(s_val, e_val, [float(pitch_int)]))
        else:
            segments = self._segment(
                track.frames,
                track.duration_seconds,
                min_note_seconds,
                preserve_short_repeats=self._preserve_short_repeats,
            )
            if (
                track.calibrated_note_ends is not None
                and calibration_matches_min_note
                and len(track.calibrated_note_ends) == len(segments)
            ):
                for idx, segment in enumerate(segments):
                    upper = (
                        segments[idx + 1].start_seconds
                        if idx + 1 < len(segments)
                        else track.duration_seconds
                    )
                    calibrated = float(track.calibrated_note_ends[idx])
                    segment.end_seconds = max(segment.start_seconds + min_note_seconds, min(upper, calibrated))
        notes = tuple(self._to_midi_note(segment, options) for segment in segments)
        return TranscriptionResult(
            bpm=options.bpm,
            ppq=options.ppq,
            duration_ms=round(track.duration_seconds * 1_000),
            midi_notes=notes,
            engine=track.engine,
            enhancement_applied=track.enhancement_applied,
        )

    @staticmethod
    def _segment(
        frames: tuple[PitchFrame, ...],
        duration_seconds: float,
        min_note_seconds: float,
        *,
        preserve_short_repeats: bool | None = None,
    ) -> list[_Segment]:
        confidence_threshold = 0.55
        pitch_change_threshold = 0.65
        max_unvoiced_gap = 0.07
        preserve_repeats = (
            preserve_short_repeats
            if preserve_short_repeats is not None
            else os.getenv("HTI_PRESERVE_SHORT_REPEATS", "true").lower() == "true"
        )
        raw: list[_RawSegment] = []
        active: _RawSegment | None = None
        gap_started: float | None = None

        def finish(end_seconds: float) -> None:
            nonlocal active, gap_started
            if active is not None:
                active.end_seconds = max(active.start_seconds, end_seconds)
                if active.pitches and active.end_seconds > active.start_seconds:
                    raw.append(active)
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
                active = _RawSegment(frame.time_seconds, frame.time_seconds, [pitch], True)
                gap_started = None
                continue

            current_pitch = median(active.pitches[-9:])
            rearticulated = frame.onset and frame.time_seconds - active.start_seconds >= min_note_seconds
            changed_pitch = abs(pitch - current_pitch) >= pitch_change_threshold
            returned_after_gap = gap_started is not None and changed_pitch
            if rearticulated or changed_pitch or returned_after_gap:
                finish(gap_started if gap_started is not None else frame.time_seconds)
                active = _RawSegment(frame.time_seconds, frame.time_seconds, [pitch], bool(frame.onset))
            else:
                if preserve_repeats and frame.onset and frame.time_seconds - active.start_seconds <= 0.045:
                    active.onset = True
                active.pitches.append(pitch)
                active.end_seconds = frame.time_seconds
            gap_started = None

        finish(gap_started if gap_started is not None else duration_seconds)
        groups = TranscribeAudio._group_contiguous_segments(raw, max_unvoiced_gap)
        segments: list[_Segment] = []
        for group in groups:
            TranscribeAudio._absorb_short_fragments(group, min_note_seconds)
            merged = TranscribeAudio._merge_unarticulated_segments(
                group, preserve_short_repeats=preserve_repeats
            )
            for seg in merged:
                if seg.end_seconds - seg.start_seconds >= min_note_seconds:
                    segments.append(_Segment(seg.start_seconds, seg.end_seconds, seg.pitches))
        return segments

    @staticmethod
    def _group_contiguous_segments(
        raw: list[_RawSegment], max_unvoiced_gap: float
    ) -> list[list[_RawSegment]]:
        groups: list[list[_RawSegment]] = []
        for seg in raw:
            if not groups or seg.start_seconds - groups[-1][-1].end_seconds >= max_unvoiced_gap:
                groups.append([seg])
            else:
                groups[-1].append(seg)
        return groups

    @staticmethod
    def _absorb_short_fragments(group: list[_RawSegment], min_note_seconds: float) -> None:
        """Absorb brief non-onset pitch wobbles or glitches into neighboring segments."""
        changed = True
        while changed and len(group) > 1:
            changed = False
            for idx, seg in enumerate(group):
                if seg.end_seconds - seg.start_seconds >= min_note_seconds:
                    continue
                if seg.onset and idx != 0:
                    continue
                seg_pitch = median(seg.pitches)
                candidates: list[tuple[float, float, int]] = []
                if idx > 0 and not seg.onset:
                    prev = group[idx - 1]
                    candidates.append(
                        (abs(seg_pitch - median(prev.pitches)), -(prev.end_seconds - prev.start_seconds), idx - 1)
                    )
                if idx + 1 < len(group) and not group[idx + 1].onset:
                    nxt = group[idx + 1]
                    candidates.append(
                        (abs(seg_pitch - median(nxt.pitches)), -(nxt.end_seconds - nxt.start_seconds), idx + 1)
                    )
                if not candidates:
                    continue
                _, _, target_idx = min(candidates)
                if target_idx < idx:
                    prev = group[target_idx]
                    prev.end_seconds = seg.end_seconds
                    prev.pitches.extend(seg.pitches)
                    group.pop(idx)
                else:
                    nxt = group[target_idx]
                    nxt.start_seconds = seg.start_seconds
                    nxt.pitches = seg.pitches + nxt.pitches
                    nxt.onset = seg.onset
                    group.pop(idx)
                changed = True
                break

    @staticmethod
    def _core_pitch(pitches: list[float]) -> float:
        """Compute median pitch over the stable interior of a segment, trimming edge transitions."""
        n = len(pitches)
        if n >= 6:
            trim_s = min(2, n // 4)
            trim_e = min(2, n // 5)
            core = pitches[trim_s : n - trim_e]
            if core:
                return float(median(core))
        return float(median(pitches))

    @staticmethod
    def _merge_unarticulated_segments(
        group: list[_RawSegment],
        *,
        preserve_short_repeats: bool | None = None,
    ) -> list[_RawSegment]:
        """Merge unarticulated same-pitch splits, vocal attack scoops, and brief wobbles."""
        preserve_repeats = (
            preserve_short_repeats
            if preserve_short_repeats is not None
            else os.getenv("HTI_PRESERVE_SHORT_REPEATS", "true").lower() == "true"
        )
        merged: list[_RawSegment] = []
        for idx_s, seg in enumerate(group):
            is_last = idx_s == len(group) - 1
            if merged:
                prev = merged[-1]
                prev_pitch = round(TranscribeAudio._core_pitch(prev.pitches))
                curr_pitch = round(TranscribeAudio._core_pitch(seg.pitches))
                prev_dur = prev.end_seconds - prev.start_seconds
                curr_dur = seg.end_seconds - seg.start_seconds
                if preserve_repeats:
                    nxt = group[idx_s + 1] if idx_s + 1 < len(group) else None
                    is_pre_transition = (
                        nxt is not None
                        and not nxt.onset
                        and round(TranscribeAudio._core_pitch(nxt.pitches)) != curr_pitch
                        and curr_dur <= 0.125
                        and prev_dur >= 0.20
                    )
                    if prev_pitch == curr_pitch and (
                        not seg.onset
                        or is_pre_transition
                        or (prev_dur <= 0.125 and curr_dur >= 0.24 and not prev.onset)
                    ):
                        if is_pre_transition and nxt is not None:
                            nxt.onset = True
                        prev.end_seconds = seg.end_seconds
                        prev.pitches.extend(seg.pitches)
                        continue
                    if (
                        not seg.onset
                        and is_last
                        and curr_dur <= 0.095
                        and prev_dur >= 0.135
                        and abs(curr_pitch - prev_pitch) <= 3
                    ):
                        prev.end_seconds = seg.end_seconds
                        prev.pitches.extend([float(prev_pitch)] * len(seg.pitches))
                        continue
                else:
                    if prev_pitch == curr_pitch and (
                        not seg.onset
                        or (curr_dur <= 0.125 and prev_dur >= 0.24)
                        or (prev_dur <= 0.125 and curr_dur >= 0.24)
                    ):
                        prev.end_seconds = seg.end_seconds
                        prev.pitches.extend(seg.pitches)
                        continue
                    if (
                        is_last
                        and curr_dur <= 0.095
                        and prev_dur >= 0.135
                        and abs(curr_pitch - prev_pitch) <= 3
                    ):
                        prev.end_seconds = seg.end_seconds
                        prev.pitches.extend([float(prev_pitch)] * len(seg.pitches))
                        continue
                if not seg.onset:
                    if abs(prev_pitch - curr_pitch) == 12 and min(prev_dur, curr_dur) < 0.25:
                        prev.end_seconds = seg.end_seconds
                        if prev_dur >= curr_dur:
                            prev.pitches.extend([float(prev_pitch)] * len(seg.pitches))
                        else:
                            prev.pitches = [float(curr_pitch)] * len(prev.pitches) + seg.pitches
                        continue
                    if (
                        prev_dur <= 0.14
                        and curr_dur >= max(0.15, prev_dur * 1.35)
                        and abs(curr_pitch - prev_pitch) <= 2
                    ):
                        prev.end_seconds = seg.end_seconds
                        prev.pitches = [float(curr_pitch)] * len(prev.pitches) + seg.pitches
                        continue
                    is_tail_wobble = (
                        (
                            curr_dur <= 0.11
                            and prev_dur >= max(0.20, curr_dur * 1.8)
                            and abs(curr_pitch - prev_pitch) <= 1
                        )
                        or (
                            curr_dur <= 0.09
                            and prev_dur >= 0.18
                            and abs(curr_pitch - prev_pitch) <= 2
                        )
                        or (
                            curr_pitch == prev_pitch - 1
                            and curr_dur <= 0.125
                            and prev_dur >= max(0.14, curr_dur * 1.4)
                        )
                    )
                    if is_tail_wobble:
                        prev.end_seconds = seg.end_seconds
                        prev.pitches.extend([float(prev_pitch)] * len(seg.pitches))
                        continue
            merged.append(seg)
        i = 1
        while i < len(merged) - 1:
            prev_s, mid_s, next_s = merged[i - 1], merged[i], merged[i + 1]
            p_prev = round(TranscribeAudio._core_pitch(prev_s.pitches))
            p_mid = round(TranscribeAudio._core_pitch(mid_s.pitches))
            p_next = round(TranscribeAudio._core_pitch(next_s.pitches))
            prev_dur = prev_s.end_seconds - prev_s.start_seconds
            mid_dur = mid_s.end_seconds - mid_s.start_seconds
            next_dur = next_s.end_seconds - next_s.start_seconds
            if (
                p_prev == p_next
                and abs(p_mid - p_prev) == 1
                and mid_dur <= 0.16
                and not mid_s.onset
                and not next_s.onset
            ):
                prev_s.end_seconds = next_s.end_seconds
                prev_s.pitches.extend([float(p_prev)] * len(mid_s.pitches) + next_s.pitches)
                merged.pop(i + 1)
                merged.pop(i)
                continue
            is_monotonic = (p_prev < p_mid < p_next) or (p_prev > p_mid > p_next)
            if (
                is_monotonic
                and abs(p_next - p_prev) <= 5
                and mid_dur <= 0.11
                and min(prev_dur, next_dur) >= 0.15
                and not mid_s.onset
                and not next_s.onset
            ):
                if prev_dur >= next_dur:
                    prev_s.end_seconds = mid_s.end_seconds
                    prev_s.pitches.extend([float(p_prev)] * len(mid_s.pitches))
                else:
                    next_s.start_seconds = mid_s.start_seconds
                    next_s.pitches = [float(p_next)] * len(mid_s.pitches) + next_s.pitches
                merged.pop(i)
                continue
            i += 1
        consolidated: list[_RawSegment] = []
        for seg in merged:
            if (
                consolidated
                and not seg.onset
                and round(TranscribeAudio._core_pitch(consolidated[-1].pitches))
                == round(TranscribeAudio._core_pitch(seg.pitches))
            ):
                consolidated[-1].end_seconds = seg.end_seconds
                consolidated[-1].pitches.extend(seg.pitches)
                continue
            consolidated.append(seg)
        return consolidated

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
            pitch=max(0, min(127, round(TranscribeAudio._core_pitch(segment.pitches)))),
            start_tick=max(0, start_tick),
            duration_tick=max(1, end_tick - start_tick),
            velocity=options.velocity,
        )
