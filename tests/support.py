from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.model_manager import ModelManager
from app.pipeline.pipeline import ConversionPipeline
from app.pipeline.types import AudioBuffer
from app.router import create_router
from app.tool.denoiser import Denoised


class PassThroughDenoiser:
    """The noise-removal stage without a model: the audio is left as it is."""

    def run(self, audio: AudioBuffer, mode: str | None = None) -> Denoised:
        return Denoised(audio, "none")


def api_client(*, store, engine_name="unknown", vocal_version=None, **tools) -> TestClient:
    """A client for the API routes over a pipeline of ``tools`` (decoder, hti, basic_pitch and
    optionally denoiser, which defaults to a pass-through)."""
    tools.setdefault("denoiser", PassThroughDenoiser())
    models = ModelManager(
        pipeline=ConversionPipeline(**tools),
        store=store,
        engine_name=engine_name,
        vocal_version=vocal_version,
    )
    app = FastAPI()
    app.include_router(create_router(models))
    return TestClient(app)
