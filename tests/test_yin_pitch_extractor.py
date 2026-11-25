import math
import unittest

import numpy as np

from app.convert.domain.models import AudioBuffer
from app.convert.infrastructure.yin_pitch_extractor import YinPitchExtractor


class YinPitchExtractorTest(unittest.TestCase):
    def test_tracks_a_clean_a4_tone(self) -> None:
        sample_rate = 22_050
        duration_seconds = 0.8
        times = np.arange(int(sample_rate * duration_seconds), dtype=np.float32) / sample_rate
        samples = (0.35 * np.sin(2 * math.pi * 440.0 * times)).astype(np.float32)
        extractor = YinPitchExtractor()

        track = extractor.extract(
            AudioBuffer(samples=samples, sample_rate=sample_rate, duration_seconds=duration_seconds)
        )

        voiced = [frame.midi_pitch for frame in track.frames if frame.midi_pitch is not None]
        self.assertGreater(len(voiced), 20)
        self.assertAlmostEqual(69.0, float(np.median(voiced)), delta=0.25)

    def test_silence_is_unvoiced(self) -> None:
        sample_rate = 22_050
        extractor = YinPitchExtractor()

        track = extractor.extract(
            AudioBuffer(
                samples=np.zeros(sample_rate // 2, dtype=np.float32),
                sample_rate=sample_rate,
                duration_seconds=0.5,
            )
        )

        self.assertTrue(all(frame.midi_pitch is None for frame in track.frames))


if __name__ == "__main__":
    unittest.main()
