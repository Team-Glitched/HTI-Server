from __future__ import annotations

import atexit
import hashlib
import logging
import os
from pathlib import Path

from app.api import create_app
from app.application.transcribe import TranscribeAudio
from app.infrastructure.basic_pitch import BasicPitchTranscriber, bundled_cuda_library_dirs
from app.infrastructure.ffmpeg_audio_decoder import FfmpegAudioDecoder
from app.infrastructure.file_transcription_store import FileTranscriptionStore
from app.infrastructure.inference_capacity import plan_capacity
from app.infrastructure.yin_pitch_extractor import YinPitchExtractor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s: %(message)s")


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

# Everything below runs before uvicorn accepts a request, so the Pod becomes Ready only with every
# model loaded: the vocal model, GTCRN and PESTO (NeuralPitchExtractor warms them up) and the
# warmed Basic Pitch workers that plan_capacity starts.
decoder = FfmpegAudioDecoder()
pitch_extractor = _build_pitch_extractor()
transcriber = TranscribeAudio(decoder, pitch_extractor)
store = FileTranscriptionStore(PROJECT_ROOT / "data" / "transcriptions")
device = getattr(pitch_extractor, "device", "cpu")
basic_pitch = BasicPitchTranscriber(
    os.getenv("HTI_BASIC_PITCH_PYTHON"),
    device=device,
    library_dirs=bundled_cuda_library_dirs() if device == "cuda" else (),
)
atexit.register(basic_pitch.close)
plan = plan_capacity(transcriber, basic_pitch, device, decoder.sample_rate)
checkpoint = getattr(pitch_extractor, "checkpoint_path", None)
digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()[:12] if checkpoint else None
app = create_app(
    transcriber, store, pitch_extractor.name, analysis_decoder=decoder,
    basic_pitch=basic_pitch,
    vocal_version=f"{pitch_extractor.name}-{digest}" if digest else pitch_extractor.name,
    concurrency=plan.concurrency,
    runtime={**plan.as_dict(), "basicPitchProviders": basic_pitch.providers},
)
