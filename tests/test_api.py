import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.api import create_app
from app.domain.models import MidiNote, TranscriptionResult
from app.infrastructure.file_transcription_store import FileTranscriptionStore


class FakeTranscriber:
    def execute(self, content, filename, options):
        return TranscriptionResult(
            bpm=options.bpm,
            ppq=options.ppq,
            duration_ms=500,
            midi_notes=(MidiNote(60, 0, 480, options.velocity),),
            engine="fake",
        )


class ApiTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.client = TestClient(
            create_app(
                FakeTranscriber(), FileTranscriptionStore(root / "results"), "fake"
            )
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_clip_transform_returns_backend_compatible_notes_and_download_url(self) -> None:
        response = self.client.post(
            "/api/v1/clips/42/hti-transform",
            files={"audio": ("recording.wav", b"wave", "audio/wav")},
            data={"bpm": "120", "ppq": "480", "velocity": "96"},
        )

        self.assertEqual(200, response.status_code)
        payload = response.json()
        self.assertEqual(42, payload["clipId"])
        self.assertEqual("COMPLETED", payload["status"])
        self.assertEqual(480, payload["durationTick"])
        self.assertEqual(60, payload["midiNotes"][0]["pitch"])
        self.assertEqual(96, payload["midiNotes"][0]["velocity"])
        self.assertEqual("/api/v1/clips/42/hti-transform", payload["jsonUrl"])
        download = self.client.get(payload["jsonUrl"])
        self.assertEqual(200, download.status_code)
        self.assertEqual(42, download.json()["clipId"])
        self.assertEqual(payload["midiNotes"], download.json()["midiNotes"])

    def test_empty_upload_is_rejected(self) -> None:
        response = self.client.post(
            "/api/v1/clips/42/hti-transform",
            files={"audio": ("recording.wav", b"", "audio/wav")},
        )

        self.assertEqual(422, response.status_code)

    def test_non_positive_clip_id_is_rejected(self) -> None:
        response = self.client.post(
            "/api/v1/clips/0/hti-transform",
            files={"audio": ("recording.wav", b"wave", "audio/wav")},
        )

        self.assertEqual(422, response.status_code)

    def test_missing_clip_result_returns_not_found(self) -> None:
        self.assertEqual(
            404, self.client.get("/api/v1/clips/999/hti-transform").status_code
        )

    def test_root_describes_api_without_serving_frontend(self) -> None:
        response = self.client.get("/")

        self.assertEqual(200, response.status_code)
        self.assertEqual("hti-midi-service", response.json()["service"])
        self.assertEqual("fake", response.json()["engine"])
        self.assertIn("{clipId}", response.json()["transformEndpoint"])


if __name__ == "__main__":
    unittest.main()
