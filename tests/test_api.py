import io
import shutil
import tempfile
import unittest
from unittest.mock import patch
import wave
from pathlib import Path

import numpy as np

from app.load_env import DEFAULT_MODEL_PATH, load_env
from app.model_manager import build_pitch_extractor
from app.models.hti_vocal import V4_CHECKPOINT
from app.pipeline.types import AudioBuffer, MidiNote, TranscriptionResult
from app.result_store import FileTranscriptionStore
from app.tool.decoder import FfmpegAudioDecoder
from app.tool.denoiser import Denoiser
from app.tool.hti_vocal import HtiVocal, NeuralPitchExtractor
from app.tool.notes import NoteBuilder
from tests.support import api_client


class FakeDecoder:
    def decode(self, content, filename):
        return AudioBuffer([0.0] * 500, 1_000, 0.5)


class FakeTranscriber:
    def execute(self, audio, options):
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
        self.client = api_client(
            decoder=FakeDecoder(),
            hti=FakeTranscriber(),
            store=FileTranscriptionStore(root / "results"),
            engine_name="fake",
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

    def test_short_60ms_wav_through_real_transcribe_pipeline_returns_200_never_500(self) -> None:
        ckpt = V4_CHECKPOINT
        if shutil.which("ffmpeg") is None or not ckpt.is_file():
            self.skipTest("ffmpeg and vocal-v4-final.pt required")

        sr = 22_050
        t = np.arange(int(0.06 * sr), dtype=np.float32) / float(sr)
        pcm = np.clip(np.round(0.25 * np.sin(2.0 * np.pi * 220.0 * t) * 32_767.0), -32_768, 32_767).astype("<i2")
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

        extractor = NeuralPitchExtractor(ckpt, device="cpu")
        client = api_client(
            decoder=FfmpegAudioDecoder(),
            denoiser=Denoiser(),
            hti=HtiVocal(extractor, NoteBuilder()),
            store=FileTranscriptionStore(Path(self.temporary.name) / "real_results"),
            engine_name=extractor.name,
        )
        response = client.post(
            "/api/v1/clips/77/hti-transform",
            files={"audio": ("short_60ms.wav", buf.getvalue(), "audio/wav")},
            data={"bpm": "120", "ppq": "480", "velocity": "100"},
        )
        self.assertEqual(200, response.status_code)
        payload = response.json()
        self.assertEqual("COMPLETED", payload["status"])
        self.assertEqual("hti-vocal-neural-v4", payload["diagnostics"]["engine"])
        self.assertEqual("none", payload["diagnostics"]["enhancement"])

    def test_enhance_form_field_validation_and_passthrough(self) -> None:
        for bad_mode in ("invalid_mode", "vocal"):
            bad = self.client.post(
                "/api/v1/clips/42/hti-transform",
                files={"audio": ("recording.wav", b"wave", "audio/wav")},
                data={"enhance": bad_mode},
            )
            self.assertEqual(422, bad.status_code)

        for mode in ("auto", "off", "denoise"):
            ok = self.client.post(
                "/api/v1/clips/42/hti-transform",
                files={"audio": ("recording.wav", b"wave", "audio/wav")},
                data={"enhance": mode},
            )
            self.assertEqual(200, ok.status_code)

    def test_build_pitch_extractor_respects_hti_model_path_and_yin_fallback(self) -> None:
        override = Path(self.temporary.name) / "vocal-v4-multicorpus.pt"
        override.write_bytes(b"stub")
        target = "app.tool.hti_vocal.NeuralPitchExtractor"
        with patch(target) as mock_extractor:
            build_pitch_extractor(load_env({"HTI_MODEL_PATH": str(override), "HTI_PITCH_ENGINE": "neural"}))
            mock_extractor.assert_called_once()
            self.assertEqual(override, mock_extractor.call_args.args[0])

        with patch(target) as mock_extractor:
            build_pitch_extractor(load_env({"HTI_PITCH_ENGINE": "neural"}))
            self.assertEqual(DEFAULT_MODEL_PATH, mock_extractor.call_args.args[0])
            self.assertTrue(DEFAULT_MODEL_PATH.is_file())

        missing = {"HTI_PITCH_ENGINE": "neural", "HTI_MODEL_PATH": "/nonexistent/missing.pt"}
        fallback = build_pitch_extractor(load_env({**missing, "HTI_ALLOW_YIN_FALLBACK": "true"}))
        self.assertEqual("yin-baseline-v1", fallback.name)
        with self.assertRaises(RuntimeError):
            build_pitch_extractor(load_env({**missing, "HTI_ALLOW_YIN_FALLBACK": "false"}))


if __name__ == "__main__":
    unittest.main()
