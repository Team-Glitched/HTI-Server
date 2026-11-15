import math
from statistics import median
import unittest

from app.application.transcribe import TranscribeAudio
from app.domain.models import AudioBuffer, PitchFrame, PitchTrack, TranscriptionOptions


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


if __name__ == "__main__":
    unittest.main()
