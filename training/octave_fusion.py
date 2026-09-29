from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from training.config import TrainingConfig
from training.hybrid import _centered_yin_track
from training.model import build_vocal_model
from training.periodicity import centered_rms, yin_periodicity_track
from training.sequence_decoder import SequenceDecoderConfig, centered_mean
from training.voicing_benchmark import (
    VoicingRecord,
    _load_wav,
    _metrics,
    _records_for_split,
)
from training.voicing_refiner import apply_voicing_refiner


@dataclass(frozen=True)
class OctaveFusionConfig:
    yin_confidence_threshold: float = 0.9
    maximum_neural_confidence: float = 1.01
    chroma_tolerance_semitones: float = 0.5
    minimum_consensus_frames: int = 5
    maximum_octave_shift: int = 24
    pitch_smoothing_frames: int = 3

    def __post_init__(self) -> None:
        if not 0 <= self.yin_confidence_threshold <= 1:
            raise ValueError("yin_confidence_threshold must be between 0 and 1")
        if not 0 <= self.maximum_neural_confidence <= 1.01:
            raise ValueError("maximum_neural_confidence must be between 0 and 1.01")
        if not 0 <= self.chroma_tolerance_semitones <= 2:
            raise ValueError("chroma_tolerance_semitones must be between 0 and 2")
        if self.minimum_consensus_frames <= 0:
            raise ValueError("minimum_consensus_frames must be positive")
        if self.maximum_octave_shift not in {12, 24}:
            raise ValueError("maximum_octave_shift must be 12 or 24")
        if self.pitch_smoothing_frames <= 0 or self.pitch_smoothing_frames % 2 == 0:
            raise ValueError("pitch_smoothing_frames must be a positive odd number")

    def as_payload(self) -> dict[str, int | float]:
        return asdict(self)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "OctaveFusionConfig":
        return cls(**payload)


@dataclass(frozen=True)
class OctaveFusionRecord:
    voicing: VoicingRecord
    pitch_logits: np.ndarray
    yin_midi: np.ndarray
    yin_confidence: np.ndarray


def _softmax_confidence(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exponent = np.exp(np.clip(shifted, -30.0, 0.0))
    return exponent.max(axis=-1) / np.maximum(exponent.sum(axis=-1), 1e-12)


def apply_octave_fusion(
    pitch_logits: np.ndarray,
    yin_midi: np.ndarray,
    yin_confidence: np.ndarray,
    midi_min: int,
    midi_max: int,
    config: OctaveFusionConfig,
) -> np.ndarray:
    """Correct only persistent, same-chroma neural/YIN octave disagreements."""

    smoothed = centered_mean(
        np.asarray(pitch_logits, dtype=np.float32), config.pitch_smoothing_frames
    )
    predicted = smoothed.argmax(axis=-1).astype(np.int64)
    neural_midi = predicted + midi_min
    neural_confidence = _softmax_confidence(smoothed)
    yin_midi = np.asarray(yin_midi, dtype=np.float32)
    yin_confidence = np.asarray(yin_confidence, dtype=np.float32)
    if yin_midi.shape != predicted.shape or yin_confidence.shape != predicted.shape:
        raise ValueError("YIN tracks must match pitch frame count")

    finite = np.isfinite(yin_midi)
    delta = np.zeros_like(yin_midi, dtype=np.float32)
    delta[finite] = yin_midi[finite] - neural_midi[finite]
    octave_shift = np.rint(delta / 12.0).astype(np.int64) * 12
    candidate = neural_midi + octave_shift
    eligible = (
        finite
        & (yin_confidence >= config.yin_confidence_threshold)
        & (neural_confidence <= config.maximum_neural_confidence)
        & (octave_shift != 0)
        & (np.abs(octave_shift) <= config.maximum_octave_shift)
        & (np.abs(delta - octave_shift) <= config.chroma_tolerance_semitones)
        & (candidate >= midi_min)
        & (candidate <= midi_max)
    )

    corrected = neural_midi.copy()
    start = 0
    while start < len(corrected):
        if not eligible[start]:
            start += 1
            continue
        shift = octave_shift[start]
        end = start + 1
        while end < len(corrected) and eligible[end] and octave_shift[end] == shift:
            end += 1
        if end - start >= config.minimum_consensus_frames:
            corrected[start:end] += shift
        start = end
    return corrected.astype(np.int64) - midi_min


def _decoder_from_checkpoint(checkpoint: dict[str, Any]) -> SequenceDecoderConfig:
    payload = checkpoint.get("sequenceDecoder", {})
    return SequenceDecoderConfig(
        pitch_smoothing_frames=int(payload.get("pitchSmoothingFrames", 3)),
        voicing_smoothing_frames=int(payload.get("voicingSmoothingFrames", 3)),
        voicing_threshold=float(payload.get("voicingThreshold", 0.05)),
        voicing_off_threshold=(
            float(payload["voicingOffThreshold"])
            if "voicingOffThreshold" in payload
            else None
        ),
        periodicity_threshold=float(payload.get("periodicityThreshold", 0.0)),
        periodicity_bypass_threshold=float(
            payload.get("periodicityBypassThreshold", 1.01)
        ),
        rms_db_margin=float(payload.get("rmsDbMargin", 0.0)),
        noise_floor_percentile=float(payload.get("noiseFloorPercentile", 20.0)),
        min_voiced_frames=int(payload.get("minVoicedFrames", 1)),
    )


def _collect(
    checkpoint: dict[str, Any], index: Path, split: str, device: str
) -> tuple[list[OctaveFusionRecord], float]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for octave fusion") from exc
    model_config = TrainingConfig(**checkpoint["config"])
    model = build_vocal_model(model_config).to(device)
    model.load_state_dict(checkpoint["modelState"])
    model.eval()
    root = index.parent
    results: list[OctaveFusionRecord] = []
    elapsed = 0.0
    records = _records_for_split(index, split)
    for number, source in enumerate(records, start=1):
        identifier = str(source["id"])
        with np.load(root / source["path"]) as prepared:
            reference_pitch = prepared["pitch"].astype(np.int64)
            reference_voiced = prepared["voiced"].astype(bool)
            features = prepared["features"].astype(np.float32)
        samples, sample_rate = _load_wav(root / "audio" / f"{identifier}.wav")
        started = time.perf_counter()
        tensor = torch.from_numpy(features).unsqueeze(0).to(device)
        with torch.inference_mode():
            pitch_logits, voicing_logits, _ = model(tensor)
        pitch_logits_np = pitch_logits[0].float().cpu().numpy()
        probability = torch.sigmoid(voicing_logits[0]).float().cpu().numpy()
        probability = centered_mean(probability, 3)
        rms = centered_rms(
            samples, len(features), model_config.hop_length, model_config.n_fft
        )
        periodicity = yin_periodicity_track(
            samples, sample_rate, len(features), model_config.hop_length
        )
        if checkpoint.get("voicingRefiner"):
            probability = apply_voicing_refiner(
                checkpoint["voicingRefiner"],
                pitch_logits_np,
                probability,
                periodicity,
                rms,
            )
        yin_midi, yin_confidence = _centered_yin_track(
            samples, sample_rate, len(features), model_config
        )
        elapsed += time.perf_counter() - started
        length = min(len(features), len(reference_pitch), len(reference_voiced))
        base_pitch = centered_mean(pitch_logits_np, 3).argmax(axis=-1).astype(np.int64)
        voicing = VoicingRecord(
            id=identifier,
            predicted_pitch=base_pitch[:length],
            voicing_probability=probability[:length],
            periodicity=periodicity[:length],
            rms=rms[:length],
            reference_pitch=reference_pitch[:length],
            reference_voiced=reference_voiced[:length],
            audio_seconds=float(source["durationSeconds"]),
        )
        results.append(
            OctaveFusionRecord(
                voicing=voicing,
                pitch_logits=pitch_logits_np[:length],
                yin_midi=yin_midi[:length],
                yin_confidence=yin_confidence[:length],
            )
        )
        print(
            json.dumps(
                {"octaveFusionSplit": split, "processed": number, "total": len(records)}
            ),
            flush=True,
        )
    return results, elapsed


def _fused_records(
    records: list[OctaveFusionRecord],
    model_config: TrainingConfig,
    fusion: OctaveFusionConfig | None,
) -> list[VoicingRecord]:
    if fusion is None:
        return [record.voicing for record in records]
    return [
        replace(
            record.voicing,
            predicted_pitch=apply_octave_fusion(
                record.pitch_logits,
                record.yin_midi,
                record.yin_confidence,
                model_config.midi_min,
                model_config.midi_max,
                fusion,
            ),
        )
        for record in records
    ]


def _candidates() -> list[OctaveFusionConfig]:
    return [
        OctaveFusionConfig(threshold, confidence, tolerance, minimum, maximum)
        for threshold in (0.8, 0.9, 0.95)
        for confidence in (0.4, 0.6, 0.8, 1.01)
        for tolerance in (0.35, 0.5, 0.75)
        for minimum in (3, 5, 9)
        for maximum in (12, 24)
    ]


def benchmark_octave_fusion(
    checkpoint_path: str | Path,
    index_path: str | Path,
    output_path: str | Path,
    output_checkpoint_path: str | Path,
    device: str = "cpu",
) -> Path:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for octave fusion") from exc
    checkpoint_file = Path(checkpoint_path).resolve()
    index = Path(index_path).resolve()
    checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=True)
    model_config = TrainingConfig(**checkpoint["config"])
    decoder = _decoder_from_checkpoint(checkpoint)
    validation, validation_seconds = _collect(checkpoint, index, "validation", device)
    baseline_validation = _metrics(_fused_records(validation, model_config, None), decoder)
    best_config: OctaveFusionConfig | None = None
    best_metrics = baseline_validation
    for candidate in _candidates():
        metrics = _metrics(_fused_records(validation, model_config, candidate), decoder)
        if (metrics["overallAccuracy"], metrics["rawPitchAccuracy"]) > (
            best_metrics["overallAccuracy"],
            best_metrics["rawPitchAccuracy"],
        ):
            best_config = candidate
            best_metrics = metrics

    test, test_seconds = _collect(checkpoint, index, "test", device)
    baseline_test = _metrics(_fused_records(test, model_config, None), decoder)
    selected_test = _metrics(
        _fused_records(test, model_config, best_config), decoder
    )
    report = {
        "method": "persistent-same-chroma-yin-octave-correction",
        "selection": {
            "split": "validation",
            "objective": "maximize overall accuracy, then raw pitch accuracy",
            "selected": None if best_config is None else best_config.as_payload(),
            "baseline": baseline_validation,
            "selectedMetrics": best_metrics,
        },
        "test": {
            "baseline": baseline_test,
            "selected": selected_test,
            "absoluteChanges": {
                key: selected_test[key] - baseline_test[key] for key in selected_test
            },
        },
        "inference": {
            "device": device,
            "seconds": validation_seconds + test_seconds,
            "audioSeconds": sum(r.voicing.audio_seconds for r in validation + test),
        },
    }
    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    output_checkpoint = Path(output_checkpoint_path).resolve()
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if best_config is None:
        checkpoint.pop("octaveFusion", None)
    else:
        checkpoint["octaveFusion"] = best_config.as_payload()
    torch.save(checkpoint, output_checkpoint)
    return destination
