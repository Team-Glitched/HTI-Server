import io
import shutil
import tempfile
import wave
import unittest
from pathlib import Path
from unittest.mock import Mock

from fastapi.testclient import TestClient

from app.api import create_app
from convert.domain.models import AudioBuffer, MidiNote, TranscriptionOptions, TranscriptionResult
from convert.infrastructure.basic_pitch import event_notes
from convert.infrastructure.ffmpeg_audio_decoder import AudioDecodeError, FfmpegAudioDecoder
from convert.infrastructure.file_transcription_store import FileTranscriptionStore


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is required")
class AudioRegionTest(unittest.TestCase):
    def test_long_source_and_end_of_file(self):
        source = io.BytesIO()
        with wave.open(source, "wb") as audio:
            audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            audio.writeframes(b"\x00\x00" * (8000 * 80) + b"\x00\x40" * (8000 * 10))
        content = source.getvalue()
        decoder = FfmpegAudioDecoder()

        with self.assertRaisesRegex(AudioDecodeError, "60 seconds or shorter"):
            decoder.decode(content, "source.wav")
        region = decoder.decode_region(content, "source.wav", 80000, 10000)
        self.assertEqual(10.0, region.duration_seconds)
        self.assertAlmostEqual(0.5, float(region.samples[100]))

        with self.assertRaisesRegex(AudioDecodeError, "beyond the end"):
            decoder.decode_region(content, "source.wav", 89500, 1000)


class AudioAnalysisTest(unittest.TestCase):
    def test_simultaneous_notes_keep_their_pitch_and_duration(self):
        options = TranscriptionOptions(bpm=120, ppq=480)
        notes = event_notes([(0.0, 0.5, 60, 0.7), (0.0, 0.5, 64, 0.8), (0.0, 2.0, 67, 0.8),
                             (0.0, 0.5, 64, 0.7), (1.0, 1.2, 71, 0.8)], 1000, options)
        self.assertEqual([60, 64, 67], [note.pitch for note in notes])
        self.assertEqual([0, 0, 0], [note.start_tick for note in notes])
        self.assertEqual([480, 480, 960], [note.duration_tick for note in notes])
        self.assertEqual(102, notes[1].velocity)

    def test_selects_only_the_requested_engine_for_the_decoded_region(self):
        decoder = Mock()
        decoder.decode_region.return_value = AudioBuffer([0.1] * 500, 1000, 0.5)
        vocal = Mock()
        instrument = Mock()
        vocal.from_audio.return_value = TranscriptionResult(120, 480, 500, (), "vocal")
        instrument.execute.return_value = TranscriptionResult(
            120, 480, 500, (MidiNote(60, 0, 480, 100), MidiNote(64, 0, 480, 100)), "poly")
        with tempfile.TemporaryDirectory() as folder:
            store = FileTranscriptionStore(Path(folder))
            client = TestClient(create_app(vocal, store, analysis_decoder=decoder,
                                           basic_pitch=instrument, vocal_version="vocal-v1"))
            fields = {"bpm": "120", "ppq": "480", "offsetMs": "1000", "durationMs": "500"}
            files = {"audio": ("clip.wav", b"audio", "audio/wav")}
            response = client.post("/api/v1/audio-analysis", files=files,
                                   data={**fields, "soundKind": "INSTRUMENT"})
            self.assertEqual(200, response.status_code)
            self.assertEqual([60, 64], [item["pitch"] for item in response.json()["midiNotes"]])
            decoder.decode_region.assert_called_once_with(b"audio", "clip.wav", 1000, 500)
            vocal.from_audio.assert_not_called()
            buffer, _ = instrument.execute.call_args.args
            self.assertEqual(0.5, buffer.duration_seconds)
            self.assertEqual([0.1] * 500, buffer.samples)

            response = client.post("/api/v1/audio-analysis", files=files, data={**fields, "soundKind": "HUMMING"})
            self.assertEqual(200, response.status_code)
            self.assertEqual("vocal-v1", response.json()["engineVersion"])
            instrument.execute.assert_called_once()
            vocal.from_audio.assert_called_once()
            self.assertFalse(list(Path(folder).glob("*.json")))


if __name__ == "__main__":
    unittest.main()
