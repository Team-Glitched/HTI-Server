"""Loads the tools from the settings, assembles the conversion pipeline, holds what the routes use,
and releases it on shutdown."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import logging

from app.load_env import Settings
from app.pipeline.pipeline import ConversionPipeline
from app.pipeline.types import PitchExtractor
from app.result_store import FileTranscriptionStore
from app.tool.basic_pitch import BasicPitchTranscriber, bundled_cuda_library_dirs
from app.tool.decoder import FfmpegAudioDecoder
from app.tool.denoiser import Denoiser, EnhancerWeights
from app.tool.device import select_torch_device
from app.tool.hti_vocal import HtiVocal
from app.tool.notes import NoteBuilder
from app.tool.yin import YinPitchExtractor

LOGGER = logging.getLogger(__name__)


def build_pitch_extractor(settings: Settings) -> PitchExtractor:
    """The humming extractor: v4 neural, or YIN when chosen or (if allowed) when v4 cannot load."""
    if settings.pitch_engine == "yin":
        return YinPitchExtractor()
    try:
        from app.tool.hti_vocal import NeuralPitchExtractor

        select_torch_device(settings.device)
        return NeuralPitchExtractor(
            settings.model_path,
            normalize_quiet_input=settings.normalize_quiet_input,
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


def build_denoiser(settings: Settings) -> Denoiser:
    defaults = EnhancerWeights()
    weights = EnhancerWeights(
        gtcrn=settings.gtcrn_model_path or defaults.gtcrn,
    )
    return Denoiser(weights, default_mode=settings.enhancement_mode)


@dataclass
class ModelManager:
    """What the routes use. ``runtime`` is reported by /health."""

    pipeline: ConversionPipeline
    store: FileTranscriptionStore
    engine_name: str = "unknown"
    vocal_version: str | None = None
    runtime: dict | None = None

    @classmethod
    def load(cls, settings: Settings) -> ModelManager:
        """Load every model onto the device before the first request and keep it there: the vocal
        model and PESTO (warmed by the extractor), GTCRN (warmed by the denoiser) and one warmed
        Basic Pitch worker. The server converts one request at a time."""
        extractor = build_pitch_extractor(settings)
        denoiser = build_denoiser(settings)
        denoiser.warmup()
        device = getattr(extractor, "device", "cpu")
        basic_pitch = BasicPitchTranscriber(
            settings.basic_pitch_python,
            device=device,
            library_dirs=bundled_cuda_library_dirs() if device == "cuda" else (),
        )
        basic_pitch.start()
        checkpoint = getattr(extractor, "checkpoint_path", None)
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()[:12] if checkpoint else None
        return cls(
            pipeline=ConversionPipeline(
                decoder=FfmpegAudioDecoder(),
                denoiser=denoiser,
                hti=HtiVocal(extractor, NoteBuilder(preserve_short_repeats=settings.preserve_short_repeats)),
                basic_pitch=basic_pitch,
            ),
            store=FileTranscriptionStore(settings.transcriptions_dir),
            engine_name=extractor.name,
            vocal_version=f"{extractor.name}-{digest}" if digest else extractor.name,
            runtime={"device": device, "basicPitchProviders": basic_pitch.providers},
        )

    def close(self) -> None:
        """Stop the Basic Pitch workers."""
        if isinstance(self.pipeline.basic_pitch, BasicPitchTranscriber):
            self.pipeline.basic_pitch.close()
