from __future__ import annotations

import json
import tempfile
import wave
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from training.config import TrainingConfig
from training.audio import load_pcm16_wav, normalize_audio
from training.features import log_mel_spectrogram
from training.model import build_vocal_model
from training.periodicity import centered_rms, yin_periodicity_track
from training.sequence_decoder import centered_mean


FEATURE_NAMES = (
    "neural_probability",
    "neural_probability_mean_3",
    "neural_probability_mean_7",
    "periodicity",
    "periodicity_mean_3",
    "relative_rms_db",
    "pitch_probability",
    "pitch_margin",
    "pitch_entropy",
    "neural_delta",
    "periodicity_delta",
)


def _torch():
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for voicing refiner training") from exc
    return torch, nn


def build_refiner(input_size: int):
    _, nn = _torch()
    return nn.Sequential(
        nn.Linear(input_size, 24),
        nn.ReLU(),
        nn.Linear(24, 1),
    )


def build_refiner_features(
    pitch_logits: np.ndarray,
    voicing_probability: np.ndarray,
    periodicity: np.ndarray,
    rms: np.ndarray,
) -> np.ndarray:
    pitch_logits = np.asarray(pitch_logits, dtype=np.float32)
    probability = np.asarray(voicing_probability, dtype=np.float32)
    periodicity = np.asarray(periodicity, dtype=np.float32)
    rms = np.asarray(rms, dtype=np.float32)
    if pitch_logits.ndim != 2:
        raise ValueError("pitch logits must have shape [frames, classes]")
    if not (len(pitch_logits) == len(probability) == len(periodicity) == len(rms)):
        raise ValueError("voicing refiner inputs must have matching frame counts")

    stabilized = pitch_logits - pitch_logits.max(axis=1, keepdims=True)
    pitch_probability = np.exp(stabilized)
    pitch_probability /= np.maximum(pitch_probability.sum(axis=1, keepdims=True), 1e-12)
    ordered = np.partition(pitch_probability, -2, axis=1)
    maximum = ordered[:, -1]
    margin = ordered[:, -1] - ordered[:, -2]
    entropy = -np.sum(
        pitch_probability * np.log(np.maximum(pitch_probability, 1e-12)), axis=1
    ) / np.log(pitch_probability.shape[1])
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    # Clamp digital-silence 20th percentile (-160 dB) to avoid extreme outliers suppressing quiet notes.
    noise_floor_db = max(float(np.percentile(rms_db, 20.0)), -65.0)
    relative_rms = rms_db - noise_floor_db
    probability_delta = np.abs(np.gradient(probability))
    periodicity_delta = np.abs(np.gradient(periodicity))
    return np.column_stack(
        (
            probability,
            centered_mean(probability, 3),
            centered_mean(probability, 7),
            periodicity,
            centered_mean(periodicity, 3),
            relative_rms,
            maximum,
            margin,
            entropy,
            probability_delta,
            periodicity_delta,
        )
    ).astype(np.float32)


def apply_voicing_refiner(
    payload: dict[str, Any],
    pitch_logits: np.ndarray,
    voicing_probability: np.ndarray,
    periodicity: np.ndarray,
    rms: np.ndarray,
) -> np.ndarray:
    features = build_refiner_features(
        pitch_logits, voicing_probability, periodicity, rms
    )
    mean = np.asarray(payload["featureMean"], dtype=np.float32)
    scale = np.asarray(payload["featureScale"], dtype=np.float32)
    normalized = (features - mean) / np.maximum(scale, 1e-6)
    first_weight = np.asarray(payload["firstWeight"], dtype=np.float32)
    first_bias = np.asarray(payload["firstBias"], dtype=np.float32)
    output_weight = np.asarray(payload["outputWeight"], dtype=np.float32)
    output_bias = float(payload["outputBias"])
    hidden = np.maximum(0.0, normalized @ first_weight.T + first_bias)
    logits = hidden @ output_weight.reshape(-1) + output_bias
    return (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))).astype(
        np.float32
    )


def _load_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav_file:
        sample_rate = wav_file.getframerate()
        samples = np.frombuffer(
            wav_file.readframes(wav_file.getnframes()), dtype="<i2"
        ).astype(np.float32)
    return samples / 32768.0, sample_rate


def _load_record_audio(
    root: Path,
    identifier: str,
    config: TrainingConfig,
    wav_zip: zipfile.ZipFile | None,
    work_dir: Path | None,
) -> tuple[np.ndarray, int]:
    prepared_audio = root / "audio" / f"{identifier}.wav"
    if prepared_audio.is_file() and getattr(prepared_audio.stat(), "st_blocks", 1) > 0:
        return _load_wav(prepared_audio)
    if wav_zip is None or work_dir is None:
        raise FileNotFoundError(
            f"prepared audio is unavailable for {identifier}; provide --wav-archive"
        )

    raw_audio = work_dir / f"{identifier}.source.wav"
    normalized_audio = work_dir / f"{identifier}.normalized.wav"
    try:
        member = f"wav_data_sync_with_midi/{identifier}.wav"
        with wav_zip.open(member) as source:
            raw_audio.write_bytes(source.read())
        normalize_audio(raw_audio, normalized_audio, config.sample_rate)
        return load_pcm16_wav(normalized_audio)
    finally:
        raw_audio.unlink(missing_ok=True)
        normalized_audio.unlink(missing_ok=True)


def _records(index: Path, split: str) -> list[dict[str, Any]]:
    return [
        payload
        for line in index.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for payload in [json.loads(line)]
        if payload["split"] == split
    ]


def _collect_split(
    model: Any,
    config: TrainingConfig,
    index: Path,
    split: str,
    device: str,
    wav_zip: zipfile.ZipFile | None = None,
    work_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    torch, _ = _torch()
    feature_parts: list[np.ndarray] = []
    pitch_parts: list[np.ndarray] = []
    reference_pitch_parts: list[np.ndarray] = []
    voiced_parts: list[np.ndarray] = []
    root = index.parent
    source_records = _records(index, split)
    model.eval()
    for number, record in enumerate(source_records, start=1):
        with np.load(root / record["path"]) as prepared:
            reference_pitch = prepared["pitch"].astype(np.int64)
            reference_voiced = prepared["voiced"].astype(bool)
        samples, sample_rate = _load_record_audio(
            root, str(record["id"]), config, wav_zip, work_dir
        )
        features = log_mel_spectrogram(samples, config)
        tensor = torch.from_numpy(features).unsqueeze(0).to(device)
        with torch.inference_mode():
            pitch_logits, voicing_logits, _ = model(tensor)
        pitch_logits_np = pitch_logits[0].float().cpu().numpy()
        voicing_probability = (
            torch.sigmoid(voicing_logits[0]).float().cpu().numpy()
        )
        periodicity = yin_periodicity_track(
            samples, sample_rate, len(features), config.hop_length
        )
        rms = centered_rms(samples, len(features), config.hop_length, config.n_fft)
        length = min(len(features), len(reference_pitch), len(reference_voiced))
        feature_parts.append(
            build_refiner_features(
                pitch_logits_np[:length],
                voicing_probability[:length],
                periodicity[:length],
                rms[:length],
            )
        )
        pitch_parts.append(pitch_logits_np[:length].argmax(axis=-1))
        reference_pitch_parts.append(reference_pitch[:length])
        voiced_parts.append(reference_voiced[:length])
        print(
            json.dumps(
                {"refinerSplit": split, "processed": number, "total": len(source_records)}
            ),
            flush=True,
        )
    return (
        np.concatenate(feature_parts),
        np.concatenate(pitch_parts),
        np.concatenate(reference_pitch_parts),
        np.concatenate(voiced_parts),
    )


def _evaluate(
    probability: np.ndarray,
    predicted_pitch: np.ndarray,
    reference_pitch: np.ndarray,
    reference_voiced: np.ndarray,
) -> dict[str, float]:
    best: dict[str, float] | None = None
    for threshold in np.arange(0.05, 0.951, 0.01):
        decoded = probability >= threshold
        true_positive = int((decoded & reference_voiced).sum())
        false_positive = int((decoded & ~reference_voiced).sum())
        false_negative = int((~decoded & reference_voiced).sum())
        true_negative = int((~decoded & ~reference_voiced).sum())
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
        overall = (
            int(
                (
                    decoded
                    & reference_voiced
                    & (predicted_pitch == reference_pitch)
                ).sum()
            )
            + true_negative
        ) / len(reference_voiced)
        metrics = {
            "threshold": float(threshold),
            "voicingPrecision": float(precision),
            "voicingRecall": float(recall),
            "voicingF1": float(f1),
            "overallAccuracy": float(overall),
            "falsePositiveRate": float(
                false_positive / max(1, int((~reference_voiced).sum()))
            ),
        }
        if recall < 0.85:
            continue
        if best is None or (overall, f1, precision) > (
            best["overallAccuracy"],
            best["voicingF1"],
            best["voicingPrecision"],
        ):
            best = metrics
    if best is None:
        raise RuntimeError("refiner calibration retained no threshold")
    return best


def train_voicing_refiner(
    checkpoint_path: str | Path,
    index_path: str | Path,
    output_path: str | Path,
    epochs: int = 20,
    learning_rate: float = 2e-3,
    negative_weight: float = 2.0,
    objective: str = "voicing",
    requested_device: str = "auto",
    wav_archive: str | Path | None = None,
) -> Path:
    from training.engine import select_device

    torch, _ = _torch()
    device = select_device(requested_device)
    checkpoint_file = Path(checkpoint_path).resolve()
    checkpoint = torch.load(checkpoint_file, map_location=device, weights_only=True)
    config = TrainingConfig(**checkpoint["config"])
    model = build_vocal_model(config).to(device)
    model.load_state_dict(checkpoint["modelState"])
    index = Path(index_path).resolve()
    archive_path = Path(wav_archive).resolve() if wav_archive else None
    if archive_path is not None and not archive_path.is_file():
        raise FileNotFoundError(f"local HumTrans WAV archive not found: {archive_path}")
    work_root = index.parent / ".work"
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="voicing-refiner-", dir=work_root) as temporary:
        wav_zip = zipfile.ZipFile(archive_path) if archive_path is not None else None
        try:
            train_features, train_pitch, train_reference_pitch, train_voiced = _collect_split(
                model, config, index, "train", device, wav_zip, Path(temporary)
            )
            validation_features, validation_pitch, validation_reference_pitch, validation_voiced = (
                _collect_split(
                    model, config, index, "validation", device, wav_zip, Path(temporary)
                )
            )
        finally:
            if wav_zip is not None:
                wav_zip.close()
    feature_mean = train_features.mean(axis=0).astype(np.float32)
    feature_scale = train_features.std(axis=0).astype(np.float32)
    train_normalized = (train_features - feature_mean) / np.maximum(feature_scale, 1e-6)
    validation_normalized = (validation_features - feature_mean) / np.maximum(
        feature_scale, 1e-6
    )
    if objective == "voicing":
        eligible = np.ones(len(train_voiced), dtype=bool)
        train_target = train_voiced
    elif objective == "overall":
        pitch_correct = train_pitch == train_reference_pitch
        eligible = (~train_voiced) | (train_voiced & pitch_correct)
        train_target = train_voiced & pitch_correct
    else:
        raise ValueError(f"unsupported refiner objective: {objective}")
    refiner = build_refiner(train_features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(refiner.parameters(), lr=learning_rate, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(config.seed)
    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(train_normalized[eligible]),
        torch.from_numpy(train_target[eligible].astype(np.float32)),
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=4096,
        shuffle=True,
        generator=generator,
    )
    validation_tensor = torch.from_numpy(validation_normalized).to(device)
    best_score = -1.0
    best_payload: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        refiner.train()
        losses: list[float] = []
        for features, target in loader:
            features = features.to(device)
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = refiner(features).squeeze(-1)
            base = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, target, reduction="none"
            )
            weights = torch.where(
                target >= 0.5, torch.ones_like(target), torch.full_like(target, negative_weight)
            )
            loss = (base * weights).mean()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        refiner.eval()
        with torch.inference_mode():
            probability = torch.sigmoid(refiner(validation_tensor).squeeze(-1)).cpu().numpy()
        metrics = _evaluate(
            probability,
            validation_pitch,
            validation_reference_pitch,
            validation_voiced,
        )
        record = {
            "epoch": epoch,
            "trainLoss": float(np.mean(losses)),
            "validation": metrics,
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        score = metrics["overallAccuracy"]
        if score > best_score:
            best_score = score
            state = refiner.state_dict()
            best_payload = {
                "featureNames": list(FEATURE_NAMES),
                "featureMean": feature_mean.tolist(),
                "featureScale": feature_scale.tolist(),
                "firstWeight": state["0.weight"].detach().cpu().numpy().tolist(),
                "firstBias": state["0.bias"].detach().cpu().numpy().tolist(),
                "outputWeight": state["2.weight"].detach().cpu().numpy().tolist(),
                "outputBias": float(state["2.bias"].detach().cpu().item()),
                "negativeWeight": negative_weight,
                "objective": objective,
                "eligibleTrainingFrames": int(eligible.sum()),
                "validation": metrics,
            }
    assert best_payload is not None
    result = dict(checkpoint)
    result["voicingRefiner"] = best_payload
    result["sequenceDecoder"] = {
        "pitchSmoothingFrames": 3,
        "voicingSmoothingFrames": 1,
        "voicingThreshold": best_payload["validation"]["threshold"],
        "voicingOffThreshold": best_payload["validation"]["threshold"],
        "periodicityThreshold": 0.0,
        "periodicityBypassThreshold": 1.01,
        "rmsDbMargin": 0.0,
        "noiseFloorPercentile": 20.0,
        "minVoicedFrames": 1,
    }
    result["voicingRefinerHistory"] = history
    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, destination)
    return destination
