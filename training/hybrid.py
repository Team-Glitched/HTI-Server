from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.domain.models import AudioBuffer
from app.infrastructure.yin_pitch_extractor import YinPitchExtractor
from training.audio import load_pcm16_wav
from training.config import TrainingConfig
from training.metrics import FrameMetricAccumulator
from training.model import build_vocal_model
from training.periodicity import batched_cmnd, centered_frame_matrix


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required; install the project with .[train]") from exc
    return torch


@dataclass(frozen=True)
class _HybridRecord:
    neural_pitch: np.ndarray
    neural_confidence: np.ndarray
    predicted_voiced: np.ndarray
    predicted_onset: np.ndarray
    yin_midi: np.ndarray
    yin_confidence: np.ndarray
    reference_pitch: np.ndarray
    reference_voiced: np.ndarray
    reference_onset: np.ndarray


def _neural_outputs(model: Any, features: np.ndarray, config: TrainingConfig, device: str):
    torch = _torch()
    pitch_parts: list[np.ndarray] = []
    voicing_parts: list[np.ndarray] = []
    onset_parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(features), config.frames_per_chunk):
            batch = torch.from_numpy(
                features[start : start + config.frames_per_chunk].astype(np.float32)
            ).unsqueeze(0).to(device)
            pitch_logits, voicing_logits, onset_logits = model(batch)
            probabilities = torch.softmax(pitch_logits, dim=-1)
            pitch_parts.append(probabilities.squeeze(0).cpu().numpy())
            voicing_parts.append(torch.sigmoid(voicing_logits).squeeze(0).cpu().numpy())
            onset_parts.append(torch.sigmoid(onset_logits).squeeze(0).cpu().numpy())
    return (
        np.concatenate(pitch_parts),
        np.concatenate(voicing_parts),
        np.concatenate(onset_parts),
    )


def _centered_yin_track(
    samples: np.ndarray,
    sample_rate: int,
    frame_count: int,
    config: TrainingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    extractor = YinPitchExtractor(
        frame_length=2_048,
        hop_length=config.hop_length,
        fmin=max(40.0, 440.0 * 2 ** ((config.midi_min - 69) / 12)),
        fmax=min(sample_rate / 2 - 1, 440.0 * 2 ** ((config.midi_max - 69) / 12)),
    )
    midi = np.full(frame_count, np.nan, dtype=np.float32)
    confidence = np.zeros(frame_count, dtype=np.float32)
    if frame_count <= 0:
        return midi, confidence
    size = extractor.frame_length
    max_tau = min(size // 2, int(sample_rate / extractor.fmin))
    min_tau = max(2, int(sample_rate / extractor.fmax))
    if max_tau <= min_tau:
        return midi, confidence
    mat = centered_frame_matrix(samples, frame_count, config.hop_length, size)
    for start in range(0, frame_count, 256):
        chunk = np.asarray(mat[start : start + 256], dtype=np.float64)
        rms = np.sqrt(np.mean(np.square(chunk), axis=1))
        active = np.flatnonzero(rms >= extractor.silence_rms)
        if active.size == 0:
            continue
        sub = chunk[active]
        centered = sub - np.mean(sub, axis=1, keepdims=True)
        cmnd_mat = batched_cmnd(centered, max_tau)
        for row_i, abs_i in enumerate(start + active):
            cmnd = cmnd_mat[row_i]
            candidates = np.flatnonzero(cmnd[min_tau : max_tau + 1] < extractor.yin_threshold)
            if candidates.size:
                tau = int(candidates[0] + min_tau)
                while tau + 1 <= max_tau and cmnd[tau + 1] < cmnd[tau]:
                    tau += 1
            else:
                tau = int(np.argmin(cmnd[min_tau : max_tau + 1]) + min_tau)
                if cmnd[tau] > 0.32:
                    continue
            refined_tau = float(tau)
            if 1 <= tau < max_tau:
                left, center, right = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
                denominator = left - 2 * center + right
                if abs(denominator) > 1e-12:
                    refined_tau += 0.5 * (left - right) / denominator
            frequency = sample_rate / refined_tau
            if extractor.fmin <= frequency <= extractor.fmax:
                midi[abs_i] = 69.0 + 12.0 * math.log2(frequency / 440.0)
                confidence[abs_i] = max(0.0, min(1.0, 1.0 - float(cmnd[tau])))
    return midi, confidence


def _collect_records(
    checkpoint_path: str | Path,
    index_path: str | Path,
    split: str,
    device: str,
) -> tuple[list[_HybridRecord], TrainingConfig]:
    torch = _torch()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = TrainingConfig(**checkpoint["config"])
    model = build_vocal_model(config).to(device)
    model.load_state_dict(checkpoint["modelState"])
    model.eval()

    index = Path(index_path).resolve()
    root = index.parent
    records = [
        json.loads(line)
        for line in index.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["split"] == split
    ]
    collected: list[_HybridRecord] = []
    for number, record in enumerate(records, start=1):
        with np.load(root / record["path"]) as example:
            features = example["features"].astype(np.float32)
            reference_pitch = example["pitch"].astype(np.int64)
            reference_voiced = example["voiced"].astype(bool)
            reference_onset = example["onset"].astype(bool)
        pitch_probabilities, voicing_probability, onset_probability = _neural_outputs(
            model, features, config, device
        )
        samples, sample_rate = load_pcm16_wav(root / "audio" / f"{record['id']}.wav")
        yin_midi, yin_confidence = _centered_yin_track(
            samples, sample_rate, len(features), config
        )
        collected.append(
            _HybridRecord(
                neural_pitch=pitch_probabilities.argmax(axis=-1).astype(np.int64),
                neural_confidence=pitch_probabilities.max(axis=-1).astype(np.float32),
                predicted_voiced=voicing_probability >= config.voicing_threshold,
                predicted_onset=onset_probability >= config.onset_threshold,
                yin_midi=yin_midi,
                yin_confidence=yin_confidence,
                reference_pitch=reference_pitch,
                reference_voiced=reference_voiced,
                reference_onset=reference_onset,
            )
        )
        if number % 10 == 0 or number == len(records):
            print(json.dumps({"yinProcessed": number, "total": len(records), "split": split}))
    return collected, config


def _pitch_with_optional_octave_correction(
    record: _HybridRecord,
    config: TrainingConfig,
    yin_threshold: float,
    octave_correction: bool,
    neural_octave_confidence: float,
    fusion_mode: str,
) -> tuple[np.ndarray, int]:
    result = record.neural_pitch.copy()
    rounded = np.rint(record.yin_midi).astype(np.float32)
    valid = (
        np.isfinite(rounded)
        & (record.yin_confidence >= yin_threshold)
        & (rounded >= config.midi_min)
        & (rounded <= config.midi_max)
    )
    selected = rounded.copy()
    if octave_correction:
        neural_midi = record.neural_pitch + config.midi_min
        for shift in (-24, -12, 12, 24):
            candidate = rounded + shift
            improve = (
                valid
                & (record.neural_confidence >= neural_octave_confidence)
                & (candidate >= config.midi_min)
                & (candidate <= config.midi_max)
                & (np.abs(candidate - neural_midi) <= 2)
                & (np.abs(candidate - neural_midi) < np.abs(selected - neural_midi))
            )
            selected[improve] = candidate[improve]
    if fusion_mode == "frame":
        result[valid] = selected[valid].astype(np.int64) - config.midi_min
        return result, int(valid.sum())
    if fusion_mode != "noteMedian":
        raise ValueError(f"unsupported fusion mode: {fusion_mode}")

    selected_frames = 0
    start: int | None = None
    boundaries: list[tuple[int, int]] = []
    for index, voiced in enumerate(record.predicted_voiced):
        if voiced and (start is None or record.predicted_onset[index]):
            if start is not None and index > start:
                boundaries.append((start, index))
            start = index
        elif not voiced and start is not None:
            boundaries.append((start, index))
            start = None
    if start is not None:
        boundaries.append((start, len(result)))

    for start, end in boundaries:
        segment_valid = valid[start:end]
        if not np.any(segment_valid):
            continue
        segment_values = selected[start:end][segment_valid]
        note_midi = int(np.rint(np.median(segment_values)))
        if not config.midi_min <= note_midi <= config.midi_max:
            continue
        result[start:end] = note_midi - config.midi_min
        selected_frames += end - start
    return result, selected_frames


def _summarize(
    records: list[_HybridRecord],
    config: TrainingConfig,
    yin_threshold: float | None = None,
    octave_correction: bool = False,
    neural_octave_confidence: float = 1.0,
    fusion_mode: str = "frame",
) -> dict[str, float]:
    metrics = FrameMetricAccumulator()
    selected_frames = 0
    total_frames = 0
    tolerance_frames = round(
        config.onset_tolerance_ms / 1_000.0 * config.sample_rate / config.hop_length
    )
    for record in records:
        predicted_pitch = record.neural_pitch
        if yin_threshold is not None:
            predicted_pitch, selected = _pitch_with_optional_octave_correction(
                record,
                config,
                yin_threshold,
                octave_correction,
                neural_octave_confidence,
                fusion_mode,
            )
            selected_frames += selected
        total_frames += len(predicted_pitch)
        metrics.update(
            predicted_pitch=predicted_pitch[None, :],
            predicted_voiced=record.predicted_voiced[None, :],
            predicted_onset=record.predicted_onset[None, :],
            reference_pitch=record.reference_pitch[None, :],
            reference_voiced=record.reference_voiced[None, :],
            reference_onset=record.reference_onset[None, :],
            lengths=np.asarray([len(predicted_pitch)]),
            onset_tolerance_frames=tolerance_frames,
        )
    summary = metrics.summary()
    summary["yinSelectedFrames"] = float(selected_frames)
    summary["yinSelectionRate"] = float(selected_frames / total_frames) if total_frames else 0.0
    return summary


def compare_neural_and_hybrid(
    checkpoint_path: str | Path,
    index_path: str | Path,
    output_path: str | Path,
    device: str = "cpu",
) -> Path:
    validation_records, config = _collect_records(
        checkpoint_path, index_path, "validation", device
    )
    best: tuple[float, dict[str, Any], dict[str, float]] | None = None
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9):
        candidates = [(False, 1.0), (True, 0.25), (True, 0.5), (True, 0.7)]
        for fusion_mode in ("frame", "noteMedian"):
            for octave_correction, neural_confidence in candidates:
                metrics = _summarize(
                    validation_records,
                    config,
                    threshold,
                    octave_correction,
                    neural_confidence,
                    fusion_mode,
                )
                parameters = {
                    "yinConfidenceThreshold": threshold,
                    "octaveCorrection": octave_correction,
                    "neuralOctaveConfidence": neural_confidence,
                    "fusionMode": fusion_mode,
                }
                candidate = (metrics["rawPitchAccuracy"], parameters, metrics)
                if best is None or candidate[0] > best[0]:
                    best = candidate
    assert best is not None
    _, parameters, validation_hybrid = best

    test_records, _ = _collect_records(checkpoint_path, index_path, "test", device)
    neural = _summarize(test_records, config)
    hybrid = _summarize(
        test_records,
        config,
        parameters["yinConfidenceThreshold"],
        parameters["octaveCorrection"],
        parameters["neuralOctaveConfidence"],
        parameters["fusionMode"],
    )
    payload = {
        "method": "neural-onset-voicing-plus-yin-pitch",
        "calibrationSplit": "validation",
        "parameters": parameters,
        "validationHybrid": validation_hybrid,
        "test": {"neural": neural, "hybrid": hybrid},
        "rawPitchAccuracyAbsoluteGain": (
            hybrid["rawPitchAccuracy"] - neural["rawPitchAccuracy"]
        ),
    }
    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return destination
