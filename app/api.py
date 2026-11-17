from __future__ import annotations

import asyncio
import os

from fastapi import FastAPI, File, Form, HTTPException, Path, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.application.transcribe import TranscribeAudio
from app.domain.models import TranscriptionOptions
from app.infrastructure.ffmpeg_audio_decoder import AudioDecodeError
from app.infrastructure.file_transcription_store import FileTranscriptionStore

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def create_app(
    transcriber: TranscribeAudio,
    store: FileTranscriptionStore,
    engine_name: str = "unknown",
) -> FastAPI:
    app = FastAPI(
        title="HTI MIDI Service",
        version="0.1.0",
        description="Convert monophonic humming or singing audio to adlips-compatible MIDI JSON.",
    )
    origins = [item.strip() for item in os.getenv("HTI_CORS_ORIGINS", "*").split(",")]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=origins != ["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    inference_slots = max(1, int(os.getenv("HTI_MAX_CONCURRENT_TRANSFORMS", "1")))
    inference_semaphore = asyncio.Semaphore(inference_slots)

    @app.get("/", include_in_schema=False)
    async def index() -> dict[str, str]:
        return {
            "service": "hti-midi-service",
            "status": "ok",
            "apiVersion": "v1",
            "engine": engine_name,
            "transformEndpoint": "/api/v1/clips/{clipId}/hti-transform",
        }

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "engine": engine_name}

    @app.post("/api/v1/clips/{clipId}/hti-transform")
    async def transform_clip(
        clipId: int = Path(..., gt=0),
        audio: UploadFile = File(...),
        bpm: float = Form(120.0),
        ppq: int = Form(480),
        velocity: int = Form(100),
        quantize: int = Form(0),
        min_note_ms: int = Form(80),
        enhance: str = Form("auto"),
    ) -> dict:
        content = await audio.read(MAX_UPLOAD_BYTES + 1)
        await audio.close()
        if not content:
            raise HTTPException(status_code=422, detail="오디오 파일이 비어 있습니다.")
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="오디오 파일은 25MB 이하여야 합니다.")
        try:
            options = TranscriptionOptions(
                bpm=bpm,
                ppq=ppq,
                velocity=velocity,
                quantize=quantize,
                min_note_ms=min_note_ms,
                enhance=enhance,
            )
            async with inference_semaphore:
                result = await run_in_threadpool(
                    transcriber.execute, content, audio.filename, options
                )
        except (ValueError, AudioDecodeError) as exception:
            raise HTTPException(status_code=422, detail=str(exception)) from exception

        payload = result.as_dict()
        duration_tick = max(1, round(result.duration_ms / 1_000 * bpm * ppq / 60))
        response = {
            "clipId": clipId,
            "status": "COMPLETED",
            "jsonUrl": f"/api/v1/clips/{clipId}/hti-transform",
            "durationTick": duration_tick,
            **payload,
        }
        await run_in_threadpool(store.save_for_clip, clipId, response)
        return response

    @app.get("/api/v1/clips/{clipId}/hti-transform")
    async def download_clip_transformation(
        clipId: int = Path(..., gt=0),
    ) -> FileResponse:
        path = store.path_for_clip(clipId)
        if path is None:
            raise HTTPException(status_code=404, detail="변환 결과를 찾을 수 없습니다.")
        return FileResponse(
            path,
            media_type="application/json",
            filename=f"hti-clip-{clipId}.json",
        )

    return app
