from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

from app.api import create_app
from app.application.transcribe import TranscribeAudio
from app.infrastructure.basic_pitch import BasicPitchTranscriber
from app.infrastructure.ffmpeg_audio_decoder import FfmpegAudioDecoder
from app.infrastructure.file_transcription_store import FileTranscriptionStore
from app.infrastructure.yin_pitch_extractor import YinPitchExtractor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGGER = logging.getLogger(__name__)


def _build_pitch_extractor():
    if os.getenv("HTI_PITCH_ENGINE", "neural").lower() == "yin":
        return YinPitchExtractor()
    checkpoint = Path(
        os.getenv(
            "HTI_MODEL_PATH",
            str(
                PROJECT_ROOT
                / "artifacts"
                / "checkpoints"
                / "humtrans-max-v4-factorized"
                / "vocal-v4-final.pt"
            ),
        )
    )
    try:
        from app.infrastructure.neural_pitch_extractor import NeuralPitchExtractor

        return NeuralPitchExtractor(
            checkpoint,
            normalize_quiet_input=(
                os.getenv("HTI_NORMALIZE_QUIET_INPUT", "true").lower() == "true"
            ),
        )
    except Exception as exc:
        allow_fallback = os.getenv("HTI_ALLOW_YIN_FALLBACK", "false").lower() in {
            "1",
            "true",
            "yes",
        }
        if not allow_fallback:
            raise RuntimeError(
                "Neural model unavailable. Set HTI_ALLOW_YIN_FALLBACK=true only "
                "when degraded YIN operation is acceptable."
            ) from exc
        LOGGER.warning("Neural model unavailable; using explicit YIN fallback: %s", exc)
        return YinPitchExtractor()

decoder = FfmpegAudioDecoder()
pitch_extractor = _build_pitch_extractor()
transcriber = TranscribeAudio(decoder, pitch_extractor)
store = FileTranscriptionStore(PROJECT_ROOT / "data" / "transcriptions")
checkpoint = getattr(pitch_extractor, "checkpoint_path", None)
digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()[:12] if checkpoint else None
app = create_app(
    transcriber, store, pitch_extractor.name, analysis_decoder=decoder,
    basic_pitch=BasicPitchTranscriber(os.getenv("HTI_BASIC_PITCH_PYTHON")),
    vocal_version=f"{pitch_extractor.name}-{digest}" if digest else pitch_extractor.name,
)
