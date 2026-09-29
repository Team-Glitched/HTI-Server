from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any


class FileTranscriptionStore:
    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._directory.mkdir(parents=True, exist_ok=True)

    def save(self, result: dict[str, Any]) -> str:
        transcription_id = str(uuid.uuid4())
        destination = self._path(transcription_id)
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, destination)
        return transcription_id

    def save_for_clip(self, clip_id: int, result: dict[str, Any]) -> Path:
        if clip_id <= 0:
            raise ValueError("clip_id must be positive")
        destination = self._clip_path(clip_id)
        temporary = destination.with_name(
            f".{destination.name}.{uuid.uuid4().hex}.tmp"
        )
        temporary.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, destination)
        return destination

    def load_for_clip(self, clip_id: int) -> dict[str, Any] | None:
        path = self.path_for_clip(clip_id)
        if path is None:
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def path_for_clip(self, clip_id: int) -> Path | None:
        if clip_id <= 0:
            return None
        path = self._clip_path(clip_id)
        return path if path.is_file() else None

    def load(self, transcription_id: str) -> dict[str, Any] | None:
        try:
            normalized = str(uuid.UUID(transcription_id))
        except ValueError:
            return None
        path = self._path(normalized)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def path_for(self, transcription_id: str) -> Path | None:
        try:
            normalized = str(uuid.UUID(transcription_id))
        except ValueError:
            return None
        path = self._path(normalized)
        return path if path.is_file() else None

    def _path(self, transcription_id: str) -> Path:
        return self._directory / f"{transcription_id}.json"

    def _clip_path(self, clip_id: int) -> Path:
        return self._directory / f"clip-{clip_id}.json"
