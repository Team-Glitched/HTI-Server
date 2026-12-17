"""Application entrypoint (``uvicorn app.main:app``): settings from the environment, the models they
select, and the API router."""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.load_env import load_env
from app.model_manager import ModelManager
from app.router import create_router

logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s: %(message)s")

settings = load_env()
# Loaded at import, before uvicorn accepts a request, so the Pod becomes Ready only with every model.
models = ModelManager.load(settings)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    models.close()


app = FastAPI(
    title="HTI MIDI Service",
    version="0.1.0",
    description="Convert monophonic humming or singing audio to adlips-compatible MIDI JSON.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=settings.cors_origins != ("*",),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
# The API routes share the model manager initialized above.
app.include_router(create_router(models))
