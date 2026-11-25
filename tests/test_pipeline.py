import unittest
from unittest.mock import Mock

from app.pipeline.pipeline import ConversionPipeline
from app.pipeline.types import MidiNote, TranscriptionOptions, TranscriptionResult
from app.tool.denoiser import Denoised
from tests.test_model_selector import audio, tone


def result(engine: str) -> TranscriptionResult:
    return TranscriptionResult(120, 480, 1500, (MidiNote(60, 0, 480, 100),), engine)


class FixedDenoiser:
    """Noise removal that always yields ``output`` and records the requested mode."""

    def __init__(self, output, applied="gtcrn"):
        self.output, self.applied, self.modes = output, applied, []

    def run(self, buffer, mode=None):
        self.modes.append(mode)
        return Denoised(self.output, self.applied)


class ConversionPipelineTest(unittest.TestCase):
    def test_stages_run_in_order_on_the_denoised_audio(self):
        decoded, denoised = audio(tone((60,))), audio(tone((60,)) * 0.5)
        decoder = Mock()
        decoder.decode.return_value = decoded
        denoiser = FixedDenoiser(denoised)
        hti = Mock()
        hti.execute.return_value = result("hti")
        pipeline = ConversionPipeline(decoder=decoder, denoiser=denoiser, hti=hti, basic_pitch=Mock())

        converted, decision = pipeline.convert(
            b"audio", "clip.wav", TranscriptionOptions(enhance="denoise"), "HUMMING"
        )

        decoder.decode.assert_called_once_with(b"audio", "clip.wav")
        self.assertEqual(["denoise"], denoiser.modes)
        self.assertIs(denoised, hti.execute.call_args.args[0])
        self.assertEqual("HTI", decision.engine)
        self.assertEqual("gtcrn", converted.as_dict()["diagnostics"]["enhancement"])

    def test_auto_model_choice_and_instrument_branch_see_the_denoised_audio(self):
        # A single note decoded, a chord after noise removal: the choice follows the denoised audio.
        decoder = Mock()
        decoder.decode.return_value = audio(tone((60,)))
        chord = audio(tone((60, 64, 67)))
        hti, basic_pitch = Mock(), Mock()
        basic_pitch.execute.return_value = result("basic-pitch")
        pipeline = ConversionPipeline(
            decoder=decoder, denoiser=FixedDenoiser(chord), hti=hti, basic_pitch=basic_pitch
        )

        converted, decision = pipeline.convert(b"audio", "clip.wav", TranscriptionOptions(), "AUTO")

        self.assertEqual("BASIC_PITCH", decision.engine)
        self.assertIs(chord, basic_pitch.execute.call_args.args[0])
        hti.execute.assert_not_called()
        self.assertEqual("gtcrn", converted.enhancement_applied)


if __name__ == "__main__":
    unittest.main()
