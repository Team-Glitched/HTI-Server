import io
import math
import unittest

import numpy as np
from scipy.io import wavfile

from app.convert.infrastructure.ffmpeg_audio_decoder import FfmpegAudioDecoder


class FfmpegAudioDecoderTest(unittest.TestCase):
    def test_decodes_wav_to_expected_mono_sample_rate(self) -> None:
        source_rate = 44_100
        times = np.arange(source_rate // 4) / source_rate
        stereo = np.column_stack(
            [
                0.2 * np.sin(2 * math.pi * 440 * times),
                0.2 * np.sin(2 * math.pi * 440 * times),
            ]
        )
        output = io.BytesIO()
        wavfile.write(output, source_rate, (stereo * 32767).astype(np.int16))

        audio = FfmpegAudioDecoder().decode(output.getvalue(), "sample.wav")

        self.assertEqual(22_050, audio.sample_rate)
        self.assertAlmostEqual(0.25, audio.duration_seconds, delta=0.02)
        self.assertEqual(1, np.asarray(audio.samples).ndim)


if __name__ == "__main__":
    unittest.main()
