from __future__ import annotations

import json
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from training.config import TrainingConfig
from training.features import log_mel_spectrogram
from training.model import build_vocal_model
from training.periodicity import centered_rms, yin_periodicity_track
from training.sequence_decoder import (
    SequenceDecoderConfig,
    centered_mean,
    decode_voicing,
)
from training.voicing_refiner import apply_voicing_refiner


@dataclass(frozen=True)
class VoicingRecord:
    id: str
    predicted_pitch: np.ndarray
    voicing_probability: np.ndarray
    periodicity: np.ndarray
    rms: np.ndarray
    reference_pitch: np.ndarray
    reference_voiced: np.ndarray
    audio_seconds: float


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for voicing benchmarking") from exc
    return torch


def _load_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav_file:
        if wav_file.getnchannels() != 1 or wav_file.getsampwidth() != 2:
            raise ValueError(f"expected mono PCM16 WAV: {path}")
        sample_rate = wav_file.getframerate()
        samples = np.frombuffer(
            wav_file.readframes(wav_file.getnframes()), dtype="<i2"
        ).astype(np.float32)
    return samples / 32768.0, sample_rate


def _records_for_split(index: Path, split: str) -> list[dict[str, Any]]:
    return [
        payload
        for line in index.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for payload in [json.loads(line)]
        if payload["split"] == split
    ]


def _predict_split(
    model: Any,
    model_config: TrainingConfig,
    index: Path,
    split: str,
    device: str,
    refiner_payload: dict[str, Any] | None = None,
) -> tuple[list[VoicingRecord], dict[str, float]]:
    torch = _torch()
    root = index.parent
    source_records = _records_for_split(index, split)
    if not source_records:
        raise ValueError(f"no records for split={split}")
    results: list[VoicingRecord] = []
    model_seconds = 0.0
    periodicity_seconds = 0.0
    audio_seconds = 0.0

    model.eval()
    for number, source in enumerate(source_records, start=1):
        identifier = str(source["id"])
        with np.load(root / source["path"]) as prepared:
            reference_pitch = prepared["pitch"].astype(np.int64)
            reference_voiced = prepared["voiced"].astype(bool)
        samples, sample_rate = _load_wav(root / "audio" / f"{identifier}.wav")
        if sample_rate != model_config.sample_rate:
            raise ValueError(f"sample rate mismatch for {identifier}")

        started = time.perf_counter()
        features = log_mel_spectrogram(samples, model_config)
        tensor = torch.from_numpy(features).unsqueeze(0).to(device)
        with torch.inference_mode():
            pitch_logits, voicing_logits, _ = model(tensor)
        pitch_logits_np = pitch_logits[0].float().cpu().numpy()
        voicing_logits_np = voicing_logits[0].float().cpu().numpy()
        smoothed_pitch = centered_mean(pitch_logits_np, 3)
        predicted_pitch = smoothed_pitch.argmax(axis=-1).astype(np.int64)
        probability = 1.0 / (1.0 + np.exp(-np.clip(voicing_logits_np, -30.0, 30.0)))
        probability = centered_mean(probability, 3)
        rms = centered_rms(
            samples, len(features), model_config.hop_length, model_config.n_fft
        )
        model_seconds += time.perf_counter() - started

        started = time.perf_counter()
        periodicity = yin_periodicity_track(
            samples,
            sample_rate,
            len(features),
            model_config.hop_length,
        )
        periodicity_seconds += time.perf_counter() - started

        if refiner_payload:
            probability = apply_voicing_refiner(
                refiner_payload,
                pitch_logits_np,
                probability,
                periodicity,
                rms,
            )

        length = min(
            len(predicted_pitch), len(reference_pitch), len(reference_voiced)
        )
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
        print(
            json.dumps(
                {"split": split, "processed": number, "total": len(source_records)}
            ),
            flush=True,
        )
    return results, {
        "audioSeconds": audio_seconds,
        "neuralPipelineSeconds": model_seconds,
        "periodicitySeconds": periodicity_seconds,
    }


def _metrics(
    records: Iterable[VoicingRecord], decoder: SequenceDecoderConfig
) -> dict[str, float]:
    counts = {
        "total": 0,
        "referenceVoiced": 0,
        "referenceUnvoiced": 0,
        "correctPitch": 0,
        "correctChroma": 0,
        "correctUnvoiced": 0,
        "truePositive": 0,
        "falsePositive": 0,
        "falseNegative": 0,
        "falseActivationRuns": 0,
        "audioSeconds": 0.0,
    }
    for record in records:
        predicted_voiced = decode_voicing(
            record.voicing_probability,
            decoder,
            periodicity=record.periodicity,
            rms=record.rms,
        )
        reference_voiced = record.reference_voiced
        pitch_equal = record.predicted_pitch == record.reference_pitch
        chroma_equal = (
            (record.predicted_pitch - record.reference_pitch) % 12 == 0
        )
        true_positive = predicted_voiced & reference_voiced
        false_positive = predicted_voiced & ~reference_voiced
        false_negative = ~predicted_voiced & reference_voiced
        false_starts = false_positive & ~np.r_[False, false_positive[:-1]]
        counts["total"] += len(reference_voiced)
        counts["referenceVoiced"] += int(reference_voiced.sum())
        counts["referenceUnvoiced"] += int((~reference_voiced).sum())
        counts["correctPitch"] += int(
            (pitch_equal & predicted_voiced & reference_voiced).sum()
        )
        counts["correctChroma"] += int(
            (chroma_equal & predicted_voiced & reference_voiced).sum()
        )
        counts["correctUnvoiced"] += int((~predicted_voiced & ~reference_voiced).sum())
        counts["truePositive"] += int(true_positive.sum())
        counts["falsePositive"] += int(false_positive.sum())
        counts["falseNegative"] += int(false_negative.sum())
        counts["falseActivationRuns"] += int(false_starts.sum())
        counts["audioSeconds"] += record.audio_seconds

    def divide(numerator: float, denominator: float) -> float:
        return float(numerator / denominator) if denominator else 0.0

    precision = divide(
        counts["truePositive"], counts["truePositive"] + counts["falsePositive"]
    )
    recall = divide(
        counts["truePositive"], counts["truePositive"] + counts["falseNegative"]
    )
    minutes = counts["audioSeconds"] / 60.0
    return {
        "rawPitchAccuracy": divide(counts["correctPitch"], counts["referenceVoiced"]),
        "rawChromaAccuracy": divide(counts["correctChroma"], counts["referenceVoiced"]),
        "voicingPrecision": precision,
        "voicingRecall": recall,
        "voicingF1": divide(2 * precision * recall, precision + recall),
        "overallAccuracy": divide(
            counts["correctPitch"] + counts["correctUnvoiced"], counts["total"]
        ),
        "falsePositiveRate": divide(
            counts["falsePositive"], counts["referenceUnvoiced"]
        ),
        "falsePositiveFramesPerMinute": divide(counts["falsePositive"], minutes),
        "falseActivationRunsPerMinute": divide(
            counts["falseActivationRuns"], minutes
        ),
    }


def _candidate_configs(kind: str) -> Iterable[SequenceDecoderConfig]:
    thresholds = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    if kind == "thresholdOnly":
        for threshold in thresholds:
            yield SequenceDecoderConfig(voicing_threshold=threshold)
        return
    if kind == "temporal":
        for threshold in thresholds:
            for off_ratio in (0.5, 0.75, 1.0):
                for minimum in (1, 3, 5, 7):
                    yield SequenceDecoderConfig(
                        voicing_threshold=threshold,
                        voicing_off_threshold=threshold * off_ratio,
                        min_voiced_frames=minimum,
                    )
        return
    if kind == "acoustic":
        for threshold in thresholds:
            for off_ratio in (0.5, 0.75, 1.0):
                for periodicity in (0.7, 0.8, 0.85, 0.9):
                    for bypass in (0.5, 0.7, 1.01):
                        for rms_margin in (0.0, 3.0, 6.0):
                            for minimum in (1, 3, 5):
                                yield SequenceDecoderConfig(
                                    voicing_threshold=threshold,
                                    voicing_off_threshold=threshold * off_ratio,
                                    periodicity_threshold=periodicity,
                                    periodicity_bypass_threshold=bypass,
                                    rms_db_margin=rms_margin,
                                    min_voiced_frames=minimum,
                                )
        return
    raise ValueError(f"unsupported candidate kind: {kind}")


def _select(
    records: list[VoicingRecord],
    candidates: Iterable[SequenceDecoderConfig],
    baseline: dict[str, float],
) -> tuple[SequenceDecoderConfig, dict[str, float]]:
    acceptable_pitch = baseline["rawPitchAccuracy"] - 0.01
    best: tuple[tuple[float, float, float], SequenceDecoderConfig, dict[str, float]] | None = None
    fallback: tuple[tuple[float, float], SequenceDecoderConfig, dict[str, float]] | None = None
    for decoder in candidates:
        metrics = _metrics(records, decoder)
        fallback_score = (metrics["overallAccuracy"], metrics["voicingF1"])
        if fallback is None or fallback_score > fallback[0]:
            fallback = (fallback_score, decoder, metrics)
        if metrics["rawPitchAccuracy"] < acceptable_pitch:
            continue
        if metrics["voicingRecall"] < 0.90:
            continue
        score = (
            metrics["overallAccuracy"],
            metrics["voicingF1"],
            metrics["voicingPrecision"],
        )
        if best is None or score > best[0]:
            best = (score, decoder, metrics)
    selected = best if best is not None else fallback
    assert selected is not None
    return selected[1], selected[2]


def _decoder_payload(config: SequenceDecoderConfig) -> dict[str, int | float]:
    return {
        "pitchSmoothingFrames": config.pitch_smoothing_frames,
        "voicingSmoothingFrames": config.voicing_smoothing_frames,
        "voicingThreshold": config.voicing_threshold,
        "voicingOffThreshold": (
            config.voicing_threshold
            if config.voicing_off_threshold is None
            else config.voicing_off_threshold
        ),
        "periodicityThreshold": config.periodicity_threshold,
        "periodicityBypassThreshold": config.periodicity_bypass_threshold,
        "rmsDbMargin": config.rms_db_margin,
        "noiseFloorPercentile": config.noise_floor_percentile,
        "minVoicedFrames": config.min_voiced_frames,
    }


def benchmark_voicing_gate(
    checkpoint_path: str | Path,
    index_path: str | Path,
    output_path: str | Path,
    output_checkpoint_path: str | Path,
    device: str = "cpu",
) -> Path:
    torch = _torch()
    checkpoint_file = Path(checkpoint_path).resolve()
    index = Path(index_path).resolve()
    checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=True)
    model_config = TrainingConfig(**checkpoint["config"])
    model = build_vocal_model(model_config).to(device)
    model.load_state_dict(checkpoint["modelState"])

    refiner_payload = checkpoint.get("voicingRefiner")
    validation, validation_timing = _predict_split(
        model, model_config, index, "validation", device, refiner_payload
    )
    test, test_timing = _predict_split(
        model, model_config, index, "test", device, refiner_payload
    )
    decoder_payload = checkpoint.get("sequenceDecoder", {})
    baseline_config = SequenceDecoderConfig(
        pitch_smoothing_frames=int(decoder_payload.get("pitchSmoothingFrames", 3)),
        voicing_smoothing_frames=int(decoder_payload.get("voicingSmoothingFrames", 3)),
        voicing_threshold=float(decoder_payload.get("voicingThreshold", 0.05)),
        voicing_off_threshold=(
            float(decoder_payload["voicingOffThreshold"])
            if "voicingOffThreshold" in decoder_payload
            else None
        ),
        periodicity_threshold=float(decoder_payload.get("periodicityThreshold", 0.0)),
        periodicity_bypass_threshold=float(
            decoder_payload.get("periodicityBypassThreshold", 1.01)
        ),
        rms_db_margin=float(decoder_payload.get("rmsDbMargin", 0.0)),
        noise_floor_percentile=float(
            decoder_payload.get("noiseFloorPercentile", 20.0)
        ),
        min_voiced_frames=int(decoder_payload.get("minVoicedFrames", 1)),
    )
    baseline_validation = _metrics(validation, baseline_config)
    baseline_test = _metrics(test, baseline_config)

    comparisons: dict[str, Any] = {}
    selected_options: list[tuple[str, SequenceDecoderConfig, dict[str, float]]] = []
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
        selected_options.append((kind, decoder, validation_metrics))

    selected_kind, selected_decoder, _ = max(
        selected_options,
        key=lambda item: (
            item[2]["overallAccuracy"],
            item[2]["voicingF1"],
            item[2]["voicingPrecision"],
        ),
    )
    selected_test = comparisons[selected_kind]["test"]
    total_audio_seconds = validation_timing["audioSeconds"] + test_timing["audioSeconds"]
    neural_seconds = (
        validation_timing["neuralPipelineSeconds"]
        + test_timing["neuralPipelineSeconds"]
    )
    periodicity_seconds = (
        validation_timing["periodicitySeconds"] + test_timing["periodicitySeconds"]
    )
    uses_periodicity = selected_decoder.periodicity_threshold > 0
    selected_seconds = neural_seconds + (periodicity_seconds if uses_periodicity else 0.0)
    report = {
        "benchmark": "humtrans-max-v3-voicing-gate",
        "selection": {
            "split": "validation",
            "objective": "maximize overall accuracy, then voicing F1 and precision",
            "constraints": {
                "maximumRawPitchAccuracyDrop": 0.01,
                "minimumVoicingRecall": 0.90,
            },
        },
        "baseline": {
            "decoder": _decoder_payload(baseline_config),
            "validation": baseline_validation,
            "test": baseline_test,
        },
        "comparisons": comparisons,
        "selected": {
            "kind": selected_kind,
            "decoder": _decoder_payload(selected_decoder),
            "test": selected_test,
            "absoluteChangesFromBaseline": {
                key: selected_test[key] - baseline_test[key]
                for key in selected_test
            },
        },
        "speed": {
            "device": device,
            "audioSeconds": total_audio_seconds,
            "baselineSeconds": neural_seconds,
            "baselineXRealTime": total_audio_seconds / neural_seconds,
            "selectedSeconds": selected_seconds,
            "selectedXRealTime": total_audio_seconds / selected_seconds,
            "periodicitySeconds": periodicity_seconds,
        },
    }
    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    checkpoint["sequenceDecoder"] = _decoder_payload(selected_decoder)
    checkpoint["voicingCalibration"] = {
        "report": str(destination),
        "selectedKind": selected_kind,
        "validationMetrics": comparisons[selected_kind]["validation"],
        "testMetrics": selected_test,
    }
    output_checkpoint = Path(output_checkpoint_path).resolve()
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output_checkpoint)
    return destination
