from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from training.config import TrainingConfig
from training.model import build_vocal_model
from training.pitch_voicing_ensemble import _predict as _predict_ensemble
from training.sequence_decoder import SequenceDecoderConfig, decode_voicing
from training.voicing_benchmark import _metrics, _predict_split


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for subgroup evaluation") from exc
    return torch


def _decoder(payload: dict[str, Any]) -> SequenceDecoderConfig:
    return SequenceDecoderConfig(
        pitch_smoothing_frames=int(payload.get("pitchSmoothingFrames", 3)),
        voicing_smoothing_frames=int(payload.get("voicingSmoothingFrames", 3)),
        voicing_threshold=float(payload.get("voicingThreshold", 0.5)),
        voicing_off_threshold=float(
            payload.get("voicingOffThreshold", payload.get("voicingThreshold", 0.5))
        ),
        periodicity_threshold=float(payload.get("periodicityThreshold", 0.0)),
        periodicity_bypass_threshold=float(payload.get("periodicityBypassThreshold", 1.01)),
        rms_db_margin=float(payload.get("rmsDbMargin", 0.0)),
        noise_floor_percentile=float(payload.get("noiseFloorPercentile", 20.0)),
        min_voiced_frames=int(payload.get("minVoicedFrames", 1)),
    )


def _octave_error(records: list[Any], decoder: SequenceDecoderConfig) -> float:
    errors = 0
    reference_frames = 0
    for record in records:
        predicted_voiced = decode_voicing(
            record.voicing_probability,
            decoder,
            periodicity=record.periodicity,
            rms=record.rms,
        )
        reference = record.reference_voiced
        difference = np.abs(record.predicted_pitch - record.reference_pitch)
        errors += int(
            (predicted_voiced & reference & ((difference == 12) | (difference == 24))).sum()
        )
        reference_frames += int(reference.sum())
    return float(errors / reference_frames) if reference_frames else 0.0


def evaluate_gender_subgroups(
    checkpoint_path: str | Path,
    index_path: str | Path,
    output_path: str | Path,
    device: str = "cpu",
) -> Path:
    torch = _torch()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = TrainingConfig(**checkpoint["config"])
    model = build_vocal_model(config).to(device)
    model.load_state_dict(checkpoint["modelState"])
    index = Path(index_path).resolve()
    if "pitchModelState" in checkpoint:
        pitch_config = TrainingConfig(**checkpoint["pitchModelConfig"])
        pitch_model = build_vocal_model(pitch_config).to(device)
        pitch_model.load_state_dict(checkpoint["pitchModelState"])
        records, timing = _predict_ensemble(
            pitch_model,
            model,
            pitch_config,
            index,
            "test",
            device,
            checkpoint.get("voicingRefiner"),
        )
    else:
        records, timing = _predict_split(
            model,
            config,
            index,
            "test",
            device,
            checkpoint.get("voicingRefiner"),
        )
    decoder = _decoder(checkpoint.get("sequenceDecoder", {}))
    groups = {
        "all": records,
        "female": [record for record in records if record.id.startswith("F")],
        "male": [record for record in records if record.id.startswith("M")],
    }
    metrics: dict[str, Any] = {}
    for name, group in groups.items():
        summary = _metrics(group, decoder)
        summary["octaveErrorRate"] = _octave_error(group, decoder)
        summary["recordings"] = len(group)
        metrics[name] = summary
    report = {
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "index": str(index),
        "split": "test",
        "decoder": checkpoint.get("sequenceDecoder", {}),
        "metrics": metrics,
        "speed": timing,
    }
    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return destination
