from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.model_manager import ModelManager
from app.router import create_router


def api_client(**models) -> TestClient:
    """A client for the API routes served with ``ModelManager(**models)``."""
    app = FastAPI()
    app.include_router(create_router(ModelManager(**models)))
    return TestClient(app)
