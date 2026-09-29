from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from training.config import TrainingConfig
from training.features import log_mel_spectrogram
from training.model import build_vocal_model
from training.periodicity import centered_rms, yin_periodicity_track
from training.sequence_decoder import SequenceDecoderConfig, centered_mean
from training.voicing_benchmark import (
    VoicingRecord,
    _candidate_configs,
    _decoder_payload,
    _load_wav,
    _metrics,
    _records_for_split,
    _select,
)
from training.voicing_refiner import apply_voicing_refiner


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for ensemble benchmarking") from exc
    return torch


def _decoder(payload: dict[str, Any]) -> SequenceDecoderConfig:
    return SequenceDecoderConfig(
        pitch_smoothing_frames=int(payload.get("pitchSmoothingFrames", 3)),
        voicing_smoothing_frames=int(payload.get("voicingSmoothingFrames", 3)),
        voicing_threshold=float(payload.get("voicingThreshold", 0.05)),
        voicing_off_threshold=float(
            payload.get("voicingOffThreshold", payload.get("voicingThreshold", 0.05))
        ),
        periodicity_threshold=float(payload.get("periodicityThreshold", 0.0)),
        periodicity_bypass_threshold=float(payload.get("periodicityBypassThreshold", 1.01)),
        rms_db_margin=float(payload.get("rmsDbMargin", 0.0)),
        noise_floor_percentile=float(payload.get("noiseFloorPercentile", 20.0)),
        min_voiced_frames=int(payload.get("minVoicedFrames", 1)),
    )


def _predict(
    pitch_model: Any,
    voicing_model: Any,
    config: TrainingConfig,
    index: Path,
    split: str,
    device: str,
    voicing_refiner: dict[str, Any] | None,
) -> tuple[list[VoicingRecord], dict[str, float]]:
    torch = _torch()
    records = _records_for_split(index, split)
    root = index.parent
    results: list[VoicingRecord] = []
    model_seconds = 0.0
    periodicity_seconds = 0.0
    audio_seconds = 0.0
    pitch_model.eval()
    voicing_model.eval()
    for number, source in enumerate(records, start=1):
        identifier = str(source["id"])
        with np.load(root / source["path"]) as prepared:
            reference_pitch = prepared["pitch"].astype(np.int64)
            reference_voiced = prepared["voiced"].astype(bool)
        samples, sample_rate = _load_wav(root / "audio" / f"{identifier}.wav")
        features = log_mel_spectrogram(samples, config)
        tensor = torch.from_numpy(features).unsqueeze(0).to(device)
        started = time.perf_counter()
        with torch.inference_mode():
            pitch_logits, _, _ = pitch_model(tensor)
            voicing_pitch_logits, voicing_logits, _ = voicing_model(tensor)
        new_pitch_logits = pitch_logits[0].float().cpu().numpy()
        old_pitch_logits = voicing_pitch_logits[0].float().cpu().numpy()
        probability = 1.0 / (
            1.0 + np.exp(-np.clip(voicing_logits[0].float().cpu().numpy(), -30.0, 30.0))
        )
        probability = centered_mean(probability, 3)
        predicted_pitch = centered_mean(new_pitch_logits, 3).argmax(axis=-1).astype(np.int64)
        rms = centered_rms(samples, len(features), config.hop_length, config.n_fft)
        model_seconds += time.perf_counter() - started
        started = time.perf_counter()
        periodicity = yin_periodicity_track(
            samples, sample_rate, len(features), config.hop_length
        )
        periodicity_seconds += time.perf_counter() - started
        if voicing_refiner:
            probability = apply_voicing_refiner(
                voicing_refiner,
                old_pitch_logits,
                probability,
                periodicity,
                rms,
            )
        length = min(len(predicted_pitch), len(reference_pitch))
        duration = float(source["durationSeconds"])
        audio_seconds += duration
        results.append(
            VoicingRecord(
                id=identifier,
                predicted_pitch=predicted_pitch[:length],
                voicing_probability=probability[:length],
                periodicity=periodicity[:length],
                rms=rms[:length],
                reference_pitch=reference_pitch[:length],
                reference_voiced=reference_voiced[:length],
                audio_seconds=duration,
            )
        )
        print(json.dumps({"split": split, "processed": number, "total": len(records)}), flush=True)
    return results, {
        "audioSeconds": audio_seconds,
        "modelSeconds": model_seconds,
        "periodicitySeconds": periodicity_seconds,
    }


def benchmark_pitch_voicing_ensemble(
    pitch_checkpoint_path: str | Path,
    voicing_checkpoint_path: str | Path,
    index_path: str | Path,
    output_path: str | Path,
    output_checkpoint_path: str | Path,
    device: str = "cpu",
) -> Path:
    torch = _torch()
    pitch_checkpoint = torch.load(pitch_checkpoint_path, map_location=device, weights_only=True)
    voicing_checkpoint = torch.load(
        voicing_checkpoint_path, map_location=device, weights_only=True
    )
    pitch_config = TrainingConfig(**pitch_checkpoint["config"])
    voicing_config = TrainingConfig(**voicing_checkpoint["config"])
    dimensions = ("sample_rate", "n_fft", "hop_length", "n_mels", "midi_min", "midi_max")
    if any(getattr(pitch_config, key) != getattr(voicing_config, key) for key in dimensions):
        raise ValueError("pitch and voicing checkpoints have incompatible feature dimensions")
    pitch_model = build_vocal_model(pitch_config).to(device)
    pitch_model.load_state_dict(pitch_checkpoint["modelState"])
    voicing_model = build_vocal_model(voicing_config).to(device)
    voicing_model.load_state_dict(voicing_checkpoint["modelState"])
    index = Path(index_path).resolve()
    refiner = voicing_checkpoint.get("voicingRefiner")
    validation, validation_timing = _predict(
        pitch_model, voicing_model, pitch_config, index, "validation", device, refiner
    )
    test, test_timing = _predict(
        pitch_model, voicing_model, pitch_config, index, "test", device, refiner
    )
    baseline_decoder = _decoder(voicing_checkpoint.get("sequenceDecoder", {}))
    baseline_validation = _metrics(validation, baseline_decoder)
    baseline_test = _metrics(test, baseline_decoder)
    options = []
    comparisons: dict[str, Any] = {}
    for kind in ("thresholdOnly", "temporal", "acoustic"):
        decoder, validation_metrics = _select(
            validation, _candidate_configs(kind), baseline_validation
        )
        test_metrics = _metrics(test, decoder)
        comparisons[kind] = {
            "decoder": _decoder_payload(decoder),
            "validation": validation_metrics,
            "test": test_metrics,
        }
        options.append((kind, decoder, validation_metrics))
    selected_kind, selected_decoder, _ = max(
        options,
        key=lambda item: (
            item[2]["overallAccuracy"],
            item[2]["voicingF1"],
            item[2]["voicingPrecision"],
        ),
    )
    report = {
        "benchmark": "pitch-voicing-ensemble",
        "selectionSplit": "validation",
        "pitchCheckpoint": str(Path(pitch_checkpoint_path).resolve()),
        "voicingCheckpoint": str(Path(voicing_checkpoint_path).resolve()),
        "baseline": {
            "decoder": _decoder_payload(baseline_decoder),
            "validation": baseline_validation,
            "test": baseline_test,
        },
        "comparisons": comparisons,
        "selected": {
            "kind": selected_kind,
            "decoder": _decoder_payload(selected_decoder),
            "validation": comparisons[selected_kind]["validation"],
            "test": comparisons[selected_kind]["test"],
        },
        "speed": {"validation": validation_timing, "test": test_timing},
    }
    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    deployable = dict(voicing_checkpoint)
    deployable["pitchModelState"] = pitch_checkpoint["modelState"]
    deployable["pitchModelConfig"] = pitch_checkpoint["config"]
    deployable["sequenceDecoder"] = _decoder_payload(selected_decoder)
    deployable["pitchVoicingEnsemble"] = {
        "report": str(destination),
        "pitchCheckpoint": str(Path(pitch_checkpoint_path).resolve()),
    }
    output_checkpoint = Path(output_checkpoint_path).resolve()
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(deployable, output_checkpoint)
    return destination
