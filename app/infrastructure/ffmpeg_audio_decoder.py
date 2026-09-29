from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from app.domain.models import AudioBuffer


class AudioDecodeError(ValueError):
    pass


class FfmpegAudioDecoder:
    """Decode browser audio formats to mono PCM without trusting the file extension."""

    def __init__(self, sample_rate: int = 22_050, max_duration_seconds: float = 60.0) -> None:
        self.sample_rate = sample_rate
        self.max_duration_seconds = max_duration_seconds

    def decode(self, content: bytes, filename: str | None) -> AudioBuffer:
        executable = shutil.which("ffmpeg")
        if executable is None:
            raise AudioDecodeError("ffmpeg is required to decode uploaded audio")
        suffix = self._safe_suffix(filename)
        with tempfile.TemporaryDirectory(prefix="hti-audio-") as temp_directory:
            directory = Path(temp_directory)
            source = directory / f"input{suffix}"
            target = directory / "decoded.wav"
            source.write_bytes(content)
            command = [
                executable,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(source),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(self.sample_rate),
                "-c:a",
                "pcm_s16le",
                str(target),
            ]
            try:
                completed = subprocess.run(
                    command,
                    capture_output=True,
                    check=False,
                    timeout=30,
                )
            except subprocess.TimeoutExpired as exception:
                raise AudioDecodeError("audio decoding timed out") from exception
            if completed.returncode != 0 or not target.exists():
                detail = completed.stderr.decode("utf-8", errors="replace").strip()
                raise AudioDecodeError(f"unable to decode audio: {detail[-300:]}")

            sample_rate, raw = wavfile.read(target)
            samples = self._to_float_mono(raw)
            duration_seconds = len(samples) / sample_rate
            if duration_seconds <= 0:
                raise AudioDecodeError("decoded audio is empty")
            if duration_seconds > self.max_duration_seconds + 0.05:
                raise AudioDecodeError(
                    f"audio must be {self.max_duration_seconds:g} seconds or shorter"
                )
            return AudioBuffer(samples, int(sample_rate), duration_seconds)

    @staticmethod
    def _safe_suffix(filename: str | None) -> str:
        suffix = Path(filename or "audio.bin").suffix.lower()
        if suffix in {".wav", ".webm", ".mp4", ".m4a", ".mp3", ".ogg", ".flac"}:
            return suffix
        return ".bin"

    @staticmethod
    def _to_float_mono(raw: np.ndarray) -> np.ndarray:
        if raw.ndim == 2:
            raw = raw.mean(axis=1)
        if np.issubdtype(raw.dtype, np.integer):
            info = np.iinfo(raw.dtype)
            scale = float(max(abs(info.min), info.max))
            return (raw.astype(np.float32) / scale).clip(-1.0, 1.0)
        return raw.astype(np.float32).clip(-1.0, 1.0)

