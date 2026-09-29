import math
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


if __name__ == "__main__":
    unittest.main()
