import math
from statistics import median
import unittest

from app.convert.application.transcribe import TranscribeAudio
from app.convert.domain.models import AudioBuffer, PitchFrame, PitchTrack, TranscriptionOptions


class FakeDecoder:
    def decode(self, content: bytes, filename: str | None) -> AudioBuffer:
        return AudioBuffer(samples=(0.0,) * 100, sample_rate=100, duration_seconds=1.0)


class FakePitchExtractor:
    name = "fake-pitch"

    def extract(self, audio: AudioBuffer) -> PitchTrack:
        frames = []
        for index in range(100):
            time_seconds = index / 100
            if 0.10 <= time_seconds < 0.40:
                midi = 60.05
            elif 0.50 <= time_seconds < 0.90:
                midi = 64.02
            else:
                midi = None
            frames.append(
                PitchFrame(
                    time_seconds=time_seconds,
                    midi_pitch=midi,
                    confidence=0.95 if midi is not None else 0.0,
                    rms=0.2,
                    onset=index in {10, 50},
                )
            )
        return PitchTrack(tuple(frames), audio.duration_seconds, self.name)


class TranscribeAudioTest(unittest.TestCase):
    def test_converts_monophonic_segments_to_backend_compatible_ticks(self) -> None:
        use_case = TranscribeAudio(FakeDecoder(), FakePitchExtractor())

        result = use_case.execute(
            b"audio",
            "recording.wav",
            TranscriptionOptions(bpm=120, ppq=480, velocity=100),
        )

        self.assertEqual(2, len(result.midi_notes))
        first, second = result.midi_notes
        self.assertEqual(60, first.pitch)
        self.assertEqual(96, first.start_tick)
        self.assertEqual(288, first.duration_tick)
        self.assertEqual(100, first.velocity)
        self.assertIsNone(first.effect_type)
        self.assertEqual({}, first.effect_params)
        self.assertEqual(64, second.pitch)
        self.assertEqual(480, second.start_tick)
        self.assertEqual(384, second.duration_tick)

    def test_serialized_note_keys_match_existing_adlips_contract(self) -> None:
        use_case = TranscribeAudio(FakeDecoder(), FakePitchExtractor())
        result = use_case.execute(b"audio", "recording.wav", TranscriptionOptions())

        note = result.as_dict()["midiNotes"][0]

        self.assertEqual(
            {"pitch", "startTick", "durationTick", "velocity", "effectType", "effectParams"},
            set(note),
        )

    def test_options_reject_invalid_tempo_and_ppq(self) -> None:
        with self.assertRaises(ValueError):
            TranscriptionOptions(bpm=0)
        with self.assertRaises(ValueError):
            TranscriptionOptions(ppq=0)
        with self.assertRaises(ValueError):
            TranscriptionOptions(velocity=128)

    def test_quantization_snaps_note_boundaries_to_grid(self) -> None:
        use_case = TranscribeAudio(FakeDecoder(), FakePitchExtractor())

        result = use_case.execute(
            b"audio",
            "recording.wav",
            TranscriptionOptions(bpm=120, ppq=480, velocity=100, quantize=16),
        )

        first = result.midi_notes[0]
        self.assertEqual(120, first.start_tick)
        self.assertEqual(240, first.duration_tick)

    def test_segment_bridges_brief_mid_note_glitch_into_single_note(self) -> None:
        # 400 ms sustained MIDI 60 with a 30 ms pitch glitch (MIDI 67) at 180..210 ms
        frames = tuple(
            PitchFrame(
                time_seconds=index * 0.01,
                midi_pitch=67.0 if 18 <= index < 21 else 60.0,
                confidence=1.0,
                rms=0.1,
                onset=(index == 0),
            )
            for index in range(40)
        )
        segments = TranscribeAudio._segment(frames, duration_seconds=0.40, min_note_seconds=0.08)
        self.assertEqual(1, len(segments))
        self.assertEqual(60, round(median(segments[0].pitches)))
        self.assertAlmostEqual(0.0, segments[0].start_seconds, places=3)
        self.assertAlmostEqual(0.40, segments[0].end_seconds, places=3)

    def test_segment_preserves_wobbling_note_whose_sub_segments_are_short(self) -> None:
        # 140 ms note alternating 64 / 65 in 40 ms + 50 ms + 50 ms pieces
        pitches = [64.0] * 4 + [65.0] * 5 + [64.0] * 5
        frames = tuple(
            PitchFrame(
                time_seconds=index * 0.01,
                midi_pitch=pitch,
                confidence=1.0,
                rms=0.1,
                onset=(index == 0),
            )
            for index, pitch in enumerate(pitches)
        )
        segments = TranscribeAudio._segment(frames, duration_seconds=0.14, min_note_seconds=0.08)
        self.assertEqual(1, len(segments))
        self.assertEqual(64, round(sorted(segments[0].pitches)[len(segments[0].pitches) // 2]))

    def test_segment_keeps_rearticulated_repeated_notes_separate(self) -> None:
        # Two repeated MIDI 69 notes separated by an explicit onset at 0.25s
        frames = tuple(
            PitchFrame(
                time_seconds=index * 0.01,
                midi_pitch=69.0,
                confidence=1.0,
                rms=0.1,
                onset=(index in {0, 25}),
            )
            for index in range(50)
        )
        segments = TranscribeAudio._segment(frames, duration_seconds=0.50, min_note_seconds=0.08)
        self.assertEqual(2, len(segments))
        self.assertEqual([69, 69], [round(s.pitches[0]) for s in segments])

    def test_segment_absorbs_unarticulated_attack_scoop_and_aba_semitone_oscillation(self) -> None:
        # 100 ms attack scoop at MIDI 40 into 250 ms target MIDI 41 (unarticulated),
        # followed by an onset to MIDI 49 -> brief 100 ms MIDI 50 wobble -> MIDI 49.
        pitches = [40.0] * 10 + [41.0] * 25 + [49.0] * 15 + [50.0] * 10 + [49.0] * 15
        frames = tuple(
            PitchFrame(
                time_seconds=index * 0.01,
                midi_pitch=pitch,
                confidence=1.0,
                rms=0.1,
                onset=(index in {0, 35}),
            )
            for index, pitch in enumerate(pitches)
        )
        segments = TranscribeAudio._segment(frames, duration_seconds=0.75, min_note_seconds=0.08)
        self.assertEqual(2, len(segments))
        self.assertEqual([41, 49], [round(TranscribeAudio._core_pitch(s.pitches)) for s in segments])

    def test_segment_absorbs_trailing_release_drop_without_splitting(self) -> None:
        pitches = [53.0] * 30 + [52.0] * 9
        frames = tuple(
            PitchFrame(
                time_seconds=index * 0.01,
                midi_pitch=pitch,
                confidence=1.0,
                rms=0.1,
                onset=(index == 0),
            )
            for index, pitch in enumerate(pitches)
        )
        segments = TranscribeAudio._segment(frames, duration_seconds=0.39, min_note_seconds=0.08)
        self.assertEqual(1, len(segments))
        self.assertEqual(53, round(TranscribeAudio._core_pitch(segments[0].pitches)))

    def test_segment_absorbs_monotonic_glide_and_trailing_release_squeak(self) -> None:
        # 200 ms MIDI 49 -> unarticulated 90 ms passing glide MIDI 51 -> 200 ms MIDI 53 -> 85 ms MIDI 55 tail squeak
        pitches = [49.0] * 20 + [51.0] * 9 + [53.0] * 20 + [55.0] * 8
        frames = tuple(
            PitchFrame(
                time_seconds=index * 0.01,
                midi_pitch=pitch,
                confidence=1.0,
                rms=0.1,
                onset=(index == 0),
            )
            for index, pitch in enumerate(pitches)
        )
        segments = TranscribeAudio._segment(frames, duration_seconds=0.57, min_note_seconds=0.08)
        self.assertEqual(2, len(segments))
        self.assertEqual([49, 53], [round(TranscribeAudio._core_pitch(s.pitches)) for s in segments])

    def test_segment_preserves_articulated_short_repeated_notes_when_enabled(self) -> None:
        # Sustained 260 ms MIDI 50 -> explicitly re-articulated 100 ms MIDI 50 -> articulated next note MIDI 52
        frames = tuple(
            PitchFrame(
                time_seconds=index * 0.01,
                midi_pitch=52.0 if index >= 36 else 50.0,
                confidence=1.0,
                rms=0.1,
                onset=(index in {0, 26, 36}),
            )
            for index in range(56)
        )
        preserved = TranscribeAudio._segment(
            frames, duration_seconds=0.56, min_note_seconds=0.08, preserve_short_repeats=True
        )
        self.assertEqual(3, len(preserved))
        self.assertEqual([50, 50, 52], [round(TranscribeAudio._core_pitch(s.pitches)) for s in preserved])

        legacy = TranscribeAudio._segment(
            frames, duration_seconds=0.56, min_note_seconds=0.08, preserve_short_repeats=False
        )
        self.assertEqual(2, len(legacy))
        self.assertEqual([50, 52], [round(TranscribeAudio._core_pitch(s.pitches)) for s in legacy])

        # Pre-transition onset right before an unarticulated pitch step merges into prev and promotes nxt.onset
        frames_pre = tuple(
            PitchFrame(
                time_seconds=index * 0.01,
                midi_pitch=52.0 if index >= 36 else 50.0,
                confidence=1.0,
                rms=0.1,
                onset=(index in {0, 26}),
            )
            for index in range(56)
        )
        pre_segs = TranscribeAudio._segment(
            frames_pre, duration_seconds=0.56, min_note_seconds=0.08, preserve_short_repeats=True
        )
        self.assertEqual(2, len(pre_segs))
        self.assertEqual([50, 52], [round(TranscribeAudio._core_pitch(s.pitches)) for s in pre_segs])

    def test_segment_latches_late_onset_after_pitch_step_and_merges_unarticulated_landing(self) -> None:
        # Case A: pitch changes 59 -> 57 at t=0.25s, onset fires 20 ms later at t=0.27s;
        # the short 100 ms trailing MIDI 57 must be latched as onset=True and preserved.
        frames_late = tuple(
            PitchFrame(
                time_seconds=index * 0.01,
                midi_pitch=59.0 if index < 25 else 57.0,
                confidence=1.0,
                rms=0.1,
                onset=(index in {0, 27}),
            )
            for index in range(35)
        )
        segs_late = TranscribeAudio._segment(
            frames_late, duration_seconds=0.35, min_note_seconds=0.08, preserve_short_repeats=True
        )
        self.assertEqual(2, len(segs_late))
        self.assertEqual([59, 57], [round(TranscribeAudio._core_pitch(s.pitches)) for s in segs_late])

        # Case B: unarticulated 110 ms pitch-step landing (onset=False) followed by an articulated 280 ms note
        # on the same pitch merges cleanly so late onset peaks don't double-trigger.
        frames_landing = tuple(
            PitchFrame(
                time_seconds=index * 0.01,
                midi_pitch=55.0 if index < 25 else 53.0,
                confidence=1.0,
                rms=0.1,
                onset=(index in {0, 36}),
            )
            for index in range(64)
        )
        segs_landing = TranscribeAudio._segment(
            frames_landing, duration_seconds=0.64, min_note_seconds=0.08, preserve_short_repeats=True
        )
        self.assertEqual(2, len(segs_landing))
        self.assertEqual([55, 53], [round(TranscribeAudio._core_pitch(s.pitches)) for s in segs_landing])

    def test_execute_applies_calibrated_note_ends_from_pitch_track(self) -> None:
        class CalibratedExtractor(FakePitchExtractor):
            def extract(self, audio: AudioBuffer) -> PitchTrack:
                base = super().extract(audio)
                # Extend first note to legato connect (0.50s), shrink second note below min_note -> clamped
                return PitchTrack(
                    base.frames,
                    base.duration_seconds,
                    base.engine,
                    calibrated_note_ends=(0.50, 0.85),
                )

        use_case = TranscribeAudio(FakeDecoder(), CalibratedExtractor())
        result = use_case.execute(
            b"audio",
            "recording.wav",
            TranscriptionOptions(bpm=120, ppq=480, velocity=100),
        )
        self.assertEqual(2, len(result.midi_notes))
        first, second = result.midi_notes
        self.assertEqual(96, first.start_tick)
        self.assertEqual(480 - 96, first.duration_tick)
        self.assertEqual(480, second.start_tick)
        self.assertEqual(round(0.35 * 960), second.duration_tick)

    def test_execute_applies_calibrated_notes_from_pitch_track(self) -> None:
        class CalibratedNotesExtractor(FakePitchExtractor):
            def extract(self, audio: AudioBuffer) -> PitchTrack:
                return PitchTrack(
                    frames=(),
                    duration_seconds=audio.duration_seconds,
                    engine="hti-vocal-neural-v4",
                    calibrated_notes=((50, 0.00, 0.25), (54, 0.25, 0.60)),
                )

        result = TranscribeAudio(FakeDecoder(), CalibratedNotesExtractor()).execute(
            b"fake", "clip.wav", TranscriptionOptions(bpm=120, ppq=480, velocity=100)
        )
        self.assertEqual(2, len(result.midi_notes))
        self.assertEqual((50, 54), tuple(note.pitch for note in result.midi_notes))
        self.assertEqual(0, result.midi_notes[0].start_tick)
        self.assertEqual(round(0.25 * 960), result.midi_notes[0].duration_tick)
        self.assertEqual(round(0.25 * 960), result.midi_notes[1].start_tick)
        self.assertEqual(round(0.60 * 960) - round(0.25 * 960), result.midi_notes[1].duration_tick)

    def test_from_audio_applies_enhancement_and_calibration_like_execute(self) -> None:
        seen_enhance: list[str | None] = []

        class EnhancingExtractor(FakePitchExtractor):
            def extract(
                self, audio: AudioBuffer, *, min_note_seconds: float = 0.08, enhance: str | None = None
            ) -> PitchTrack:
                seen_enhance.append(enhance)
                return PitchTrack(
                    frames=(),
                    duration_seconds=audio.duration_seconds,
                    engine="hti-vocal-neural-v4",
                    calibrated_notes=((50, 0.00, 0.25), (54, 0.25, 0.60)),
                    enhancement_applied="gtcrn",
                )

        result = TranscribeAudio(FakeDecoder(), EnhancingExtractor()).from_audio(
            FakeDecoder().decode(b"", None),
            TranscriptionOptions(bpm=120, ppq=480, enhance="denoise"),
        )
        self.assertEqual(["denoise"], seen_enhance)
        self.assertEqual((50, 54), tuple(note.pitch for note in result.midi_notes))
        self.assertEqual("gtcrn", result.as_dict()["diagnostics"]["enhancement"])

    def test_execute_respects_arbitrary_min_note_ms_with_calibrated_notes(self) -> None:
        seen_min_notes: list[float] = []

        class DynamicCalibratedExtractor(FakePitchExtractor):
            def extract(self, audio: AudioBuffer, *, min_note_seconds: float = 0.08) -> PitchTrack:
                seen_min_notes.append(min_note_seconds)
                base = super().extract(audio)
                return PitchTrack(
                    frames=base.frames,
                    duration_seconds=audio.duration_seconds,
                    engine="hti-vocal-neural-v4",
                    calibrated_notes=((50, 0.00, 0.05), (54, 0.25, 0.60)),
                    calibrated_min_note_seconds=min_note_seconds,
                )

        use_case = TranscribeAudio(FakeDecoder(), DynamicCalibratedExtractor())
        for min_ms in (79, 80, 81, 120):
            res = use_case.execute(
                b"fake",
                "clip.wav",
                TranscriptionOptions(bpm=120, ppq=480, velocity=100, min_note_ms=min_ms),
            )
            self.assertEqual((50, 54), tuple(n.pitch for n in res.midi_notes))
            self.assertEqual(round(min_ms * 960 / 1000), res.midi_notes[0].duration_tick)
        self.assertEqual([0.079, 0.080, 0.081, 0.120], seen_min_notes)

        # If an extractor returns calibration stamped for a different min_note_seconds,
        # TranscribeAudio ignores the mismatched calibration and runs _segment directly.
        class MismatchedExtractor(FakePitchExtractor):
            def extract(self, audio: AudioBuffer, *, min_note_seconds: float = 0.08) -> PitchTrack:
                base = super().extract(audio)
                return PitchTrack(
                    frames=base.frames,
                    duration_seconds=audio.duration_seconds,
                    engine="hti-vocal-neural-v4",
                    calibrated_notes=((40, 0.00, 0.90),),
                    calibrated_min_note_seconds=0.08,
                )

        mismatch_res = TranscribeAudio(FakeDecoder(), MismatchedExtractor()).execute(
            b"fake",
            "clip.wav",
            TranscriptionOptions(bpm=120, ppq=480, min_note_ms=120),
        )
        self.assertEqual((60, 64), tuple(n.pitch for n in mismatch_res.midi_notes))


if __name__ == "__main__":
    unittest.main()
