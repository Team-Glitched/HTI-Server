import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from fastapi.testclient import TestClient
from app.api import create_app
from convert.domain.models import MidiNote, TranscriptionResult
from convert.infrastructure.file_transcription_store import FileTranscriptionStore
from convert.infrastructure.basic_pitch import BasicPitchUnavailable
from tests.test_signal_routing import tone, audio


class AutoTransformTest(unittest.TestCase):
    def test_auto_routes_once_and_preserves_chord_events_and_download_metadata(self):
        for pitches, expected in [((60,), "HTI"), ((60, 64, 67), "BASIC_PITCH")]:
            decoder = Mock()
            decoder.decode.return_value = audio(tone(pitches))
            vocal = Mock()
            instrument = Mock()
            result = TranscriptionResult(
                120, 480, 1500, tuple(MidiNote(p, 0, 1440, 90) for p in pitches), "test"
            )
            vocal.from_audio.return_value = result
            instrument.execute.return_value = result
            with tempfile.TemporaryDirectory() as folder:
                client = TestClient(
                    create_app(
                        vocal,
                        FileTranscriptionStore(Path(folder)),
                        analysis_decoder=decoder,
                        basic_pitch=instrument,
                    )
                )
                response = client.post(
                    "/api/v1/clips/1/hti-transform",
                    files={"audio": ("test.wav", b"audio", "audio/wav")},
                    data={"soundKind": "AUTO"},
                )
                self.assertEqual(200, response.status_code, response.text)
                payload = response.json()
                self.assertEqual(expected, payload["routing"]["engine"])
                self.assertEqual(
                    list(pitches), [n["pitch"] for n in payload["midiNotes"]]
                )
                decoder.decode.assert_called_once()
                (
                    instrument.execute if expected == "HTI" else vocal.from_audio
                ).assert_not_called()
                (
                    vocal.from_audio if expected == "HTI" else instrument.execute
                ).assert_called_once()
                self.assertEqual(payload, client.get(payload["jsonUrl"]).json())

    def test_missing_instrument_worker_does_not_fall_back_to_monophonic_model(self):
        decoder = Mock()
        decoder.decode.return_value = audio(tone((60, 64, 67)))
        vocal = Mock()
        instrument = Mock()
        instrument.execute.side_effect = BasicPitchUnavailable("unavailable")
        with tempfile.TemporaryDirectory() as folder:
            client = TestClient(
                create_app(
                    vocal,
                    FileTranscriptionStore(Path(folder)),
                    analysis_decoder=decoder,
                    basic_pitch=instrument,
                )
            )
            r = client.post(
                "/api/v1/clips/1/hti-transform",
                files={"audio": ("test.wav", b"audio")},
                data={"soundKind": "AUTO"},
            )
            self.assertEqual(503, r.status_code)
            vocal.from_audio.assert_not_called()
            vocal.execute.assert_not_called()
            self.assertFalse(list(Path(folder).glob("*.json")))

    def test_silence_and_invalid_modes_do_not_run_either_model(self):
        decoder = Mock()
        decoder.decode.return_value = audio(tone() * 0)
        vocal = Mock()
        instrument = Mock()
        with tempfile.TemporaryDirectory() as folder:
            client = TestClient(
                create_app(
                    vocal,
                    FileTranscriptionStore(Path(folder)),
                    analysis_decoder=decoder,
                    basic_pitch=instrument,
                )
            )
            for kind in ["AUTO", "INVALID"]:
                r = client.post(
                    "/api/v1/clips/1/hti-transform",
                    files={"audio": ("test.wav", b"audio")},
                    data={"soundKind": kind},
                )
                self.assertEqual(422, r.status_code)
            vocal.from_audio.assert_not_called()
            instrument.execute.assert_not_called()
