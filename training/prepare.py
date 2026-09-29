from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from training.audio import load_pcm16_wav, normalize_audio
from training.config import TrainingConfig
from training.features import log_mel_spectrogram
from training.labels import build_frame_targets
from training.manifest import validate_manifest
from training.schema import load_notes


def prepare_dataset(
    manifest_path: str | Path, output_dir: str | Path, config: TrainingConfig
) -> Path:
    report = validate_manifest(manifest_path, source_type="vocal")
    target_dir = Path(output_dir).resolve()
    audio_dir = target_dir / "audio"
    example_dir = target_dir / "examples"
    audio_dir.mkdir(parents=True, exist_ok=True)
    example_dir.mkdir(parents=True, exist_ok=True)
    index_path = target_dir / "index.jsonl"
    records: list[dict[str, object]] = []

    for entry in report.entries:
        normalized_path = normalize_audio(
            entry.audio_path, audio_dir / f"{entry.id}.wav", config.sample_rate
        )
        samples, sample_rate = load_pcm16_wav(normalized_path)
        if sample_rate != config.sample_rate:
            raise RuntimeError(f"unexpected sample rate after FFmpeg conversion: {sample_rate}")
        features = log_mel_spectrogram(samples, config)
        notes, _ = load_notes(entry.annotation_path)
        pitch, voiced, onset = build_frame_targets(notes, len(features), config)
        example_path = example_dir / f"{entry.id}.npz"
        np.savez_compressed(
            example_path,
            features=features,
            pitch=pitch,
            voiced=voiced,
            onset=onset,
        )
        records.append(
            {
                "id": entry.id,
                "path": str(example_path.relative_to(target_dir)),
                "split": entry.split,
                "sourceType": entry.source_type,
                "performerId": entry.performer_id,
                "frames": int(len(features)),
                "durationSeconds": float(len(samples) / sample_rate),
            }
        )

    with index_path.open("w", encoding="utf-8") as index_file:
        for record in records:
            index_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    (target_dir / "config.json").write_text(
        json.dumps(config.as_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return index_path
