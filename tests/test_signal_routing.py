import unittest
import numpy as np
from app.convert.domain.models import AudioBuffer
from app.convert.application.signal_routing import route_audio

RATE = 22050


def tone(pitches=(60,), seconds=1.5, harmonics=(1.0, 0.3, 0.15), decay=0):
    t = np.arange(round(seconds * RATE)) / RATE
    out = sum(
        a * np.sin(2 * np.pi * (440 * 2 ** ((p - 69) / 12)) * h * t)
        for p in pitches
        for h, a in enumerate(harmonics, 1)
    )
    out *= (
        np.minimum(t / 0.04, 1)
        * np.minimum((seconds - t) / 0.04, 1)
        * np.exp(-decay * t)
    )
    return out / max(1, np.max(np.abs(out))) * 0.6


def audio(samples):
    return AudioBuffer(samples, RATE, len(samples) / RATE)


class SignalRoutingTest(unittest.TestCase):
    def test_harmonics_are_one_pitch_not_a_chord(self):
        for harmonics in [(1.0, 0.5, 0.3), (0.2, 1.0, 0.5, 0.2), (1.0,)]:
            decision = route_audio(audio(tone(harmonics=harmonics)))
            self.assertEqual("HTI", decision.engine, decision)
            self.assertEqual("MONOPHONIC", decision.kind)

    def test_major_and_minor_chords_select_basic_pitch(self):
        for pitches in [(60, 64, 67), (57, 60, 64), (48, 55, 62), (60, 61)]:
            self.assertEqual("BASIC_PITCH", route_audio(audio(tone(pitches))).engine)

    def test_chord_after_long_single_note_intro_is_not_missed(self):
        samples = np.concatenate([tone(seconds=8), tone((60, 64, 67), seconds=1)])
        self.assertEqual("BASIC_PITCH", route_audio(audio(samples)).engine)

    def test_short_chord_at_the_end_is_not_collapsed_to_a_single_note(self):
        samples = np.concatenate([tone(seconds=3), tone((60, 64, 67), seconds=0.16)])
        self.assertEqual("BASIC_PITCH", route_audio(audio(samples)).engine)

    def test_sequential_notes_remain_monophonic(self):
        samples = np.concatenate([tone((p,), seconds=0.7) for p in [60, 64, 67, 62]])
        self.assertEqual("HTI", route_audio(audio(samples)).engine)

    def test_sharp_decaying_single_notes_use_instrument_path(self):
        samples = np.concatenate(
            [tone((p,), seconds=0.8, decay=5) for p in [60, 64, 67]]
        )
        self.assertEqual("BASIC_PITCH", route_audio(audio(samples)).engine)

    def test_single_decaying_instrument_note_uses_basic_pitch(self):
        self.assertEqual("BASIC_PITCH", route_audio(audio(tone(decay=5))).engine)

    def test_silence_and_nonfinite_input_are_rejected(self):
        for samples in [np.zeros(RATE), np.full(RATE, 0.1), np.full(RATE, np.nan)]:
            with self.assertRaises(ValueError):
                route_audio(audio(samples))

    def test_noise_does_not_get_a_confident_monophonic_label(self):
        samples = np.random.default_rng(42).normal(0, 0.12, RATE * 2)
        decision = route_audio(audio(samples))
        self.assertEqual("UNCERTAIN", decision.kind)
        self.assertEqual("BASIC_PITCH", decision.engine)
