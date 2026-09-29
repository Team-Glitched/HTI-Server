from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from training.audio import load_pcm16_wav, normalize_audio
from training.config import TrainingConfig
from training.features import log_mel_spectrogram
from training.hybrid import _centered_yin_track
from training.model import build_vocal_model


DATASET = "MTG-QBH"
DOI = "10.5281/zenodo.1290712"
ARCHIVE_MD5 = "82a4e0a09832ebd8525e66c51d5111fc"
LICENSE = "internal non-commercial use only"


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for MTG-QBH pseudo-labeling") from exc
    return torch


def _chroma_distance(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    difference = np.abs((first - second) % 12)
    return np.minimum(difference, 12 - difference)


def pseudo_targets(
    teacher_pitch: np.ndarray,
    teacher_voicing_probability: np.ndarray,
    yin_midi: np.ndarray,
    yin_confidence: np.ndarray,
    config: TrainingConfig,
    minimum_yin_confidence: float = 0.90,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rounded_yin = np.rint(yin_midi).astype(np.float32)
    teacher_absolute = teacher_pitch + config.midi_min
    valid = (
        np.isfinite(rounded_yin)
        & (yin_confidence >= minimum_yin_confidence)
        & (teacher_voicing_probability >= 0.30)
        & (rounded_yin >= config.midi_min)
        & (rounded_yin <= config.midi_max)
        & (_chroma_distance(teacher_absolute, rounded_yin) <= 1)
    )
    pitch = np.full(len(teacher_pitch), -100, dtype=np.int64)
    pitch[valid] = rounded_yin[valid].astype(np.int64) - config.midi_min
    voiced = valid.astype(np.float32)
    onset = np.zeros(len(teacher_pitch), dtype=np.float32)
    onset[valid & ~np.r_[False, valid[:-1]]] = 1.0
    return pitch, voiced, onset


def _metadata(source_dir: Path) -> dict[str, dict[str, str]]:
    path = source_dir / "metadata" / "Queries.csv"
    with path.open(newline="", encoding="utf-8-sig") as source:
        return {row["Filename"]: row for row in csv.DictReader(source)}


def prepare_mtg_qbsh_pseudo_dataset(
    source_dir: str | Path,
    output_dir: str | Path,
    checkpoint_path: str | Path,
    config: TrainingConfig,
    device: str = "cpu",
    median_midi_min: float = 48.0,
    median_midi_max: float = 65.0,
    holdout_fraction: float = 0.20,
) -> Path:
    if not 0.0 < holdout_fraction < 0.5:
        raise ValueError("holdout_fraction must be between 0 and 0.5")
    torch = _torch()
    source = Path(source_dir).resolve()
    target = Path(output_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    teacher_config = TrainingConfig(**checkpoint["config"])
    dimensions = ("sample_rate", "n_fft", "hop_length", "n_mels", "midi_min", "midi_max")
    if any(getattr(config, key) != getattr(teacher_config, key) for key in dimensions):
        raise ValueError("teacher checkpoint and preparation config are incompatible")
    model = build_vocal_model(teacher_config).to(device)
    model.load_state_dict(checkpoint["modelState"])
    model.eval()
    metadata = _metadata(source)
    records: list[dict[str, Any]] = []
    rejected = 0
    work = target / ".work"
    work.mkdir(parents=True, exist_ok=True)
    for number, wav_path in enumerate(
        sorted((source / "audio").glob("*.wav"), key=lambda path: int(path.stem[1:])),
        start=1,
    ):
        identifier = f"mtg_qbsh_{wav_path.stem}"
        normalized = work / f"{identifier}.wav"
        normalize_audio(wav_path, normalized, config.sample_rate)
        samples, sample_rate = load_pcm16_wav(normalized)
        features = log_mel_spectrogram(samples, config)
        with torch.inference_mode():
            pitch_logits, voicing_logits, _ = model(
                torch.from_numpy(features).unsqueeze(0).to(device)
            )
        teacher_pitch = pitch_logits[0].argmax(dim=-1).cpu().numpy().astype(np.int64)
        voicing_probability = (
            torch.sigmoid(voicing_logits[0]).cpu().numpy().astype(np.float32)
        )
        yin_midi, yin_confidence = _centered_yin_track(
            samples, sample_rate, len(features), config
        )
        pitch, voiced, onset = pseudo_targets(
            teacher_pitch,
            voicing_probability,
            yin_midi,
            yin_confidence,
            config,
        )
        absolute = pitch[pitch >= 0] + config.midi_min
        if len(absolute) < max(50, len(pitch) // 20):
            rejected += 1
            continue
        median = float(np.median(absolute))
        if not median_midi_min <= median <= median_midi_max:
            rejected += 1
            continue
        example = target / "examples" / f"{identifier}.npz"
        example.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            example,
            features=features,
            pitch=pitch,
            voiced=voiced,
            onset=onset,
        )
        # Query metadata is intentionally reduced to opaque IDs: titles and artist
        # names are not needed for transcription training.
        query = metadata.get(wav_path.name, {})
        split_value = int.from_bytes(
            hashlib.sha256(identifier.encode("utf-8")).digest()[:8], "big"
        ) / 2**64
        split = "test" if split_value < holdout_fraction else "train"
        records.append(
            {
                "id": identifier,
                "path": str(example),
                "split": split,
                "sourceType": "vocal",
                "performerId": f"MTG-QBH-{identifier}",
                "frames": int(len(features)),
                "durationSeconds": float(len(samples) / sample_rate),
                "samplingWeight": 0.4,
                "distillationWeight": 0.25,
                "dataset": DATASET,
                "queryId": str(query.get("Query ID", wav_path.stem)),
                "pseudoLabelFrames": int((pitch >= 0).sum()),
                "medianMidi": median,
            }
        )
        normalized.unlink(missing_ok=True)
        if number % 10 == 0 or number == 118:
            print(
                json.dumps(
                    {"processed": number, "total": 118, "accepted": len(records)},
                    ensure_ascii=False,
                ),
                flush=True,
            )
    index = target / "index.jsonl"
    with index.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    split_counts = {
        split: sum(record["split"] == split for record in records)
        for split in ("train", "test")
    }
    (target / "dataset.json").write_text(
        json.dumps(
            {
                "dataset": DATASET,
                "doi": DOI,
                "archiveMd5": ARCHIVE_MD5,
                "license": LICENSE,
                "recordingsAvailable": 118,
                "recordingsAccepted": len(records),
                "recordingsRejected": rejected,
                "splitCounts": split_counts,
                "splitLimitation": (
                    "Recording-disjoint only; participant IDs are not included "
                    "in the public metadata."
                ),
                "selection": {
                    "medianMidiMinimum": median_midi_min,
                    "medianMidiMaximum": median_midi_max,
                    "yinConfidenceMinimum": 0.9,
                    "teacherYinChromaDistanceMaximum": 1,
                    "holdoutFraction": holdout_fraction,
                },
                "labelType": "teacher/YIN consensus pseudo-labels",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    shutil.rmtree(work, ignore_errors=True)
    return index
