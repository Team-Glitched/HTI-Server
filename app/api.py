from __future__ import annotations

import asyncio
import logging
from typing import Literal
import os

from fastapi import FastAPI, File, Form, HTTPException, Path, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.application.transcribe import TranscribeAudio
from app.application.signal_routing import route_audio, RoutingDecision
from app.domain.models import AudioBuffer, TranscriptionOptions
from app.infrastructure.basic_pitch import BasicPitchTranscriber, BasicPitchUnavailable
from app.infrastructure.ffmpeg_audio_decoder import AudioDecodeError, FfmpegAudioDecoder
from app.infrastructure.file_transcription_store import FileTranscriptionStore

LOGGER = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def create_app(
    transcriber: TranscribeAudio,
    store: FileTranscriptionStore,
    engine_name: str = "unknown",
    *,
    analysis_decoder: FfmpegAudioDecoder | None = None,
    basic_pitch: BasicPitchTranscriber | None = None,
    vocal_version: str | None = None,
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
        soundKind: Literal["AUTO", "HUMMING", "INSTRUMENT"] = Form("HUMMING"),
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
            )
            async with inference_semaphore:
                def convert():
                    if soundKind == "HUMMING":
                        decision = RoutingDecision("HTI", "USER_SELECTED", "단선율 변환을 선택했습니다.", {})
                        return transcriber.execute(content, audio.filename, options), decision
                    if analysis_decoder is None:
                        raise BasicPitchUnavailable("자동 분석 환경이 설정되지 않았습니다.")
                    buffer = analysis_decoder.decode(content, audio.filename)
                    decision = route_audio(buffer) if soundKind == "AUTO" else RoutingDecision(
                        "BASIC_PITCH", "USER_SELECTED", "악기용 변환을 선택했습니다.", {})
                    if decision.engine == "HTI":
                        return transcriber.from_audio(buffer, options), decision
                    if basic_pitch is None:
                        raise BasicPitchUnavailable("악기 변환 환경이 설정되지 않았습니다.")
                    return basic_pitch.execute(buffer, options), decision
                result, decision = await run_in_threadpool(convert)
        except BasicPitchUnavailable as exception:
            LOGGER.warning("Instrument conversion unavailable", exc_info=True)
            raise HTTPException(status_code=503, detail=str(exception)) from exception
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
            "routing": decision.as_dict(),
        }
        await run_in_threadpool(store.save_for_clip, clipId, response)
        return response

    @app.post("/api/v1/audio-analysis")
    async def analyze_audio(
        audio: UploadFile = File(...),
        soundKind: Literal["HUMMING", "INSTRUMENT"] = Form(...),
        bpm: float = Form(...),
        ppq: int = Form(...),
        offsetMs: int = Form(0, ge=0),
        durationMs: int = Form(..., gt=0, le=60_050),
    ) -> dict:
        content = await audio.read(MAX_UPLOAD_BYTES + 1)
        await audio.close()
        if not content or len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(422 if not content else 413, "오디오 파일은 25MB 이하여야 합니다.")
        if analysis_decoder is None or (soundKind == "INSTRUMENT" and basic_pitch is None):
            raise HTTPException(503, "오디오 분석 환경이 설정되지 않았습니다.")

        def analyze() -> dict:
            options = TranscriptionOptions(bpm=bpm, ppq=ppq)
            decoded = analysis_decoder.decode(content, audio.filename)
            start = round(offsetMs * decoded.sample_rate / 1000)
            stop = start + round(durationMs * decoded.sample_rate / 1000)
            region = decoded.samples[start:stop]
            if not len(region):
                raise ValueError("클립에 분석할 오디오가 없습니다.")
            buffer = AudioBuffer(region, decoded.sample_rate, len(region) / decoded.sample_rate)
            if soundKind == "HUMMING":
                result = transcriber.from_audio(buffer, options)
                engine = vocal_version or result.engine
            else:
                result = basic_pitch.execute(buffer, options)
                engine = result.engine
            return {"engineVersion": engine, **result.as_dict()}

        try:
            async with inference_semaphore:
                return await run_in_threadpool(analyze)
        except BasicPitchUnavailable as exception:
            LOGGER.warning("Basic Pitch analysis failed", exc_info=True)
            raise HTTPException(503, str(exception)) from exception
        except ValueError as exception:
            raise HTTPException(422, str(exception)) from exception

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
