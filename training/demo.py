from __future__ import annotations

import json
import math
import wave
from pathlib import Path

import numpy as np


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())


def create_demo_dataset(output_dir: str | Path, sample_rate: int = 22_050) -> Path:
    root = Path(output_dir).resolve()
    audio_dir = root / "audio"
    annotation_dir = root / "annotations"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    specifications = [
        ("demo-train-a1", "train", "synthetic-a", 0),
        ("demo-train-a2", "train", "synthetic-a", 2),
        ("demo-train-b1", "train", "synthetic-b", -2),
        ("demo-train-b2", "train", "synthetic-b", 5),
        ("demo-validation", "validation", "synthetic-c", 1),
        ("demo-test", "test", "synthetic-d", -1),
    ]
    duration = 2.4
    base_notes = [(60, 0.15, 0.75), (64, 0.88, 1.48), (67, 1.62, 2.22)]
    manifest_path = root / "manifest.jsonl"
    manifest_lines: list[str] = []

    for item_index, (item_id, split, performer_id, transpose) in enumerate(specifications):
        sample_count = round(duration * sample_rate)
        samples = np.zeros(sample_count, dtype=np.float64)
        labels: list[dict[str, float | int]] = []
        for pitch, start, end in base_notes:
            shifted_pitch = pitch + transpose
            start_index = round(start * sample_rate)
            end_index = min(sample_count, round(end * sample_rate))
            time = np.arange(end_index - start_index) / sample_rate
            frequency = 440.0 * 2.0 ** ((shifted_pitch - 69) / 12.0)
            envelope = np.sin(np.linspace(0.0, math.pi, len(time))) ** 0.35
            tone = (
                np.sin(2.0 * math.pi * frequency * time)
                + 0.22 * np.sin(4.0 * math.pi * frequency * time)
            )
            samples[start_index:end_index] += 0.34 * envelope * tone
            labels.append(
                {
                    "pitch": shifted_pitch,
                    "startSeconds": start,
                    "endSeconds": end,
                    "velocity": 100,
                }
            )
        random = np.random.default_rng(1_000 + item_index)
        samples += random.normal(0.0, 0.0015, size=sample_count)
        audio_path = audio_dir / f"{item_id}.wav"
        annotation_path = annotation_dir / f"{item_id}.json"
        _write_wav(audio_path, samples.astype(np.float32), sample_rate)
        annotation_path.write_text(
            json.dumps(
                {"durationSeconds": duration, "notes": labels},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        manifest_lines.append(
            json.dumps(
                {
                    "id": item_id,
                    "audioPath": str(audio_path.relative_to(root)),
                    "annotationPath": str(annotation_path.relative_to(root)),
                    "split": split,
                    "sourceType": "vocal",
                    "performerId": performer_id,
                    "license": "synthetic-demo-generated",
                },
                ensure_ascii=False,
            )
        )
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    return manifest_path
