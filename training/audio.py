from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np


def normalize_audio(input_path: str | Path, output_path: str | Path, sample_rate: int) -> Path:
    source = Path(input_path)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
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
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(target),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True)
    except FileNotFoundError as exc:
        raise RuntimeError("FFmpeg is required to prepare training audio") from exc
    except subprocess.CalledProcessError as exc:
        message = exc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg failed for {source.name}: {message}") from exc
    return target


def load_pcm16_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        content = wav_file.readframes(frame_count)
    if channels != 1 or sample_width != 2:
        raise ValueError("prepared WAV must be mono 16-bit PCM")
    samples = np.frombuffer(content, dtype="<i2").astype(np.float32) / 32768.0
    if samples.size == 0:
        raise ValueError("audio file is empty")
    return samples, sample_rate
