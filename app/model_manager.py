"""Loads the models and conversion components from the settings, holds them for the routes, and
releases them on shutdown."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import logging

from app.convert.application.ports import PitchExtractor
from app.convert.application.transcribe import TranscribeAudio
from app.convert.infrastructure.audio_enhancer import EnhancerWeights
from app.convert.infrastructure.basic_pitch import BasicPitchTranscriber, bundled_cuda_library_dirs
from app.convert.infrastructure.ffmpeg_audio_decoder import FfmpegAudioDecoder
from app.convert.infrastructure.file_transcription_store import FileTranscriptionStore
from app.convert.infrastructure.inference_capacity import plan_capacity
from app.convert.infrastructure.torch_device import select_torch_device
from app.convert.infrastructure.yin_pitch_extractor import YinPitchExtractor
from app.load_env import Settings

LOGGER = logging.getLogger(__name__)


def build_pitch_extractor(settings: Settings) -> PitchExtractor:
    """The humming extractor: v4 neural, or YIN when chosen or (if allowed) when v4 cannot load."""
    if settings.pitch_engine == "yin":
        return YinPitchExtractor()
    try:
        from app.convert.infrastructure.neural_pitch_extractor import NeuralPitchExtractor

        select_torch_device(settings.device)
        defaults = EnhancerWeights()
        return NeuralPitchExtractor(
            settings.model_path,
            normalize_quiet_input=settings.normalize_quiet_input,
            enhancement_mode=settings.enhancement_mode,
            enhancer_weights=EnhancerWeights(
                gtcrn=settings.gtcrn_model_path or defaults.gtcrn,
                hdemucs=settings.hdemucs_model_path or defaults.hdemucs,
                convtasnet=settings.convtasnet_model_path or defaults.convtasnet,
            ),
            **settings.refinement.as_kwargs(),
        )
    except Exception as exc:
        if not settings.allow_yin_fallback:
            raise RuntimeError(
                "Neural model unavailable. Set HTI_ALLOW_YIN_FALLBACK=true only "
                "when degraded YIN operation is acceptable."
            ) from exc
        LOGGER.warning("Neural model unavailable; using explicit YIN fallback: %s", exc)
        return YinPitchExtractor()


@dataclass
class ModelManager:
    """What the routes use. ``concurrency`` equals the Basic Pitch pool size; ``runtime`` is the
    startup capacity plan reported by /health."""

    transcriber: TranscribeAudio
    store: FileTranscriptionStore
    engine_name: str = "unknown"
    decoder: FfmpegAudioDecoder | None = None
    basic_pitch: BasicPitchTranscriber | None = None
    vocal_version: str | None = None
    concurrency: int = 1
    runtime: dict | None = None

    @classmethod
    def load(cls, settings: Settings) -> ModelManager:
        """Load every model before the first request: the vocal model, GTCRN and PESTO (the
        extractor warms them up) and the warmed Basic Pitch workers the capacity plan starts."""
        decoder = FfmpegAudioDecoder()
        extractor = build_pitch_extractor(settings)
        transcriber = TranscribeAudio(
            decoder, extractor, preserve_short_repeats=settings.preserve_short_repeats
        )
        device = getattr(extractor, "device", "cpu")
        basic_pitch = BasicPitchTranscriber(
            settings.basic_pitch_python,
            device=device,
            library_dirs=bundled_cuda_library_dirs() if device == "cuda" else (),
        )
        try:
            plan = plan_capacity(
                transcriber,
                basic_pitch,
                device,
                decoder.sample_rate,
                candidates=settings.concurrency_candidates,
                vram_budget_fraction=settings.vram_budget_fraction,
                memory_budget_fraction=settings.memory_budget_fraction,
            )
        except BaseException:
            basic_pitch.close()
            raise
        checkpoint = getattr(extractor, "checkpoint_path", None)
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()[:12] if checkpoint else None
        return cls(
            transcriber=transcriber,
            store=FileTranscriptionStore(settings.transcriptions_dir),
            engine_name=extractor.name,
            decoder=decoder,
            basic_pitch=basic_pitch,
            vocal_version=f"{extractor.name}-{digest}" if digest else extractor.name,
            concurrency=plan.concurrency,
            runtime={**plan.as_dict(), "basicPitchProviders": basic_pitch.providers},
        )

    def close(self) -> None:
        """Stop the Basic Pitch workers."""
        if self.basic_pitch is not None:
            self.basic_pitch.close()
