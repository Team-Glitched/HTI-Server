import tempfile
import unittest
from pathlib import Path

from app.convert.infrastructure.file_transcription_store import FileTranscriptionStore


class FileTranscriptionStoreTest(unittest.TestCase):
    def test_saves_and_loads_json_by_generated_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = FileTranscriptionStore(Path(directory))
            payload = {"midiNotes": [{"pitch": 60}]}

            transcription_id = store.save(payload)

            self.assertEqual(payload, store.load(transcription_id))
            self.assertTrue(store.path_for(transcription_id).is_file())

    def test_rejects_invalid_id_instead_of_resolving_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = FileTranscriptionStore(Path(directory))

            self.assertIsNone(store.load("../../secret"))
            self.assertIsNone(store.path_for("../../secret"))

    def test_saves_and_replaces_json_by_clip_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = FileTranscriptionStore(Path(directory))

            store.save_for_clip(42, {"clipId": 42, "midiNotes": []})
            store.save_for_clip(42, {"clipId": 42, "midiNotes": [{"pitch": 60}]})

            self.assertEqual(60, store.load_for_clip(42)["midiNotes"][0]["pitch"])
            self.assertEqual("clip-42.json", store.path_for_clip(42).name)

    def test_rejects_non_positive_clip_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = FileTranscriptionStore(Path(directory))

            with self.assertRaisesRegex(ValueError, "positive"):
                store.save_for_clip(0, {})
            self.assertIsNone(store.path_for_clip(-1))


if __name__ == "__main__":
    unittest.main()
