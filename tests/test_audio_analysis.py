import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from fastapi.testclient import TestClient

from app.api import create_app
from app.domain.models import AudioBuffer, MidiNote, TranscriptionOptions, TranscriptionResult
from app.infrastructure.basic_pitch import event_notes
from app.infrastructure.file_transcription_store import FileTranscriptionStore


class AudioAnalysisTest(unittest.TestCase):
    def test_simultaneous_notes_keep_their_pitch_and_duration(self):
        options = TranscriptionOptions(bpm=120, ppq=480)
        notes = event_notes([(0.0, 0.5, 60, 0.7), (0.0, 0.5, 64, 0.8), (0.0, 2.0, 67, 0.8),
                             (0.0, 0.5, 64, 0.7), (1.0, 1.2, 71, 0.8)], 1000, options)
        self.assertEqual([60, 64, 67], [note.pitch for note in notes])
        self.assertEqual([0, 0, 0], [note.start_tick for note in notes])
        self.assertEqual([480, 480, 960], [note.duration_tick for note in notes])
        self.assertEqual(102, notes[1].velocity)

    def test_selects_only_the_requested_engine_after_trimming_the_clip(self):
        decoder = Mock()
        decoder.decode.return_value = AudioBuffer([0.0] * 1000 + [0.1] * 1000, 1000, 2.0)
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
