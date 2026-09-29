from __future__ import annotations

import hashlib
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from training.audio import load_pcm16_wav
from training.config import TrainingConfig


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Pitch benchmarking requires PyTorch") from exc
    return torch


class PitchEstimator(Protocol):
    name: str

    def predict(
        self, samples: np.ndarray, sample_rate: int, target_length: int
    ) -> tuple[np.ndarray, np.ndarray]: ...


def _interpolate_track(values: np.ndarray, target_length: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if target_length <= 0:
        return np.empty(0, dtype=np.float32)
    if len(values) == target_length:
        return values.astype(np.float32)
    if len(values) == 0:
        return np.zeros(target_length, dtype=np.float32)
    if len(values) == 1:
        return np.full(target_length, values[0], dtype=np.float32)
    source = np.linspace(0.0, 1.0, len(values))
    target = np.linspace(0.0, 1.0, target_length)
    return np.interp(target, source, values).astype(np.float32)


class CrepeEstimator:
    name = "crepe-tiny-official-local-average"

    def __init__(self, device: str = "cpu") -> None:
        del device
        from third_party import crepe

        self.crepe = crepe
        # Build once so model initialization is excluded from per-file timing.
        crepe.core.build_and_load_model("tiny")

    def predict(self, samples: np.ndarray, sample_rate: int, target_length: int):
        _, pitch, confidence, _ = self.crepe.predict(
            samples,
            sample_rate,
            model_capacity="tiny",
            viterbi=False,
            center=True,
            step_size=10,
            verbose=0,
        )
        return (
            _interpolate_track(pitch, target_length),
            _interpolate_track(confidence, target_length),
        )


def _safe_pesto_checkpoint(path: Path) -> dict[str, Any]:
    torch = _torch()
    import typing
    from collections import defaultdict as default_dict_type

    from omegaconf import DictConfig, ListConfig
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import AnyNode

    safe = [
        DictConfig,
        ListConfig,
        ContainerMetadata,
        Metadata,
        AnyNode,
        typing.Any,
        default_dict_type,
        list,
        dict,
        tuple,
        set,
        int,
        float,
        str,
        bool,
    ]
    with torch.serialization.safe_globals(safe):
        return torch.load(path, map_location="cpu", weights_only=True)


class PestoEstimator:
    name = "pesto-mir1k-g7"

    def __init__(
        self, sample_rate: int, device: str = "cpu", hop_length: int = 256
    ) -> None:
        from third_party import pesto
        from third_party.pesto.data import Preprocessor
        from third_party.pesto.model import PESTO, Resnet1d

        torch = _torch()
        checkpoint_path = Path(pesto.__file__).parent / "weights" / "mir-1k_g7.ckpt"
        checkpoint = _safe_pesto_checkpoint(checkpoint_path)
        hparams = checkpoint["hparams"]
        hcqt_params = checkpoint["hcqt_params"]
        step_size = 1_000.0 * hop_length / sample_rate
        preprocessor = Preprocessor(
            hop_size=step_size, sampling_rate=sample_rate, **hcqt_params
        )
        encoder = Resnet1d(**hparams["encoder"])
        self.model = PESTO(
            encoder,
            preprocessor=preprocessor,
            crop_kwargs=hparams["pitch_shift"],
            reduction="alwa",
        )
        self.model.load_state_dict(checkpoint["state_dict"], strict=False)
        self.model = self.model.to(device).eval()
        self.device = device
        self.checkpoint_path = checkpoint_path

    def predict(self, samples: np.ndarray, sample_rate: int, target_length: int):
        torch = _torch()
        audio = torch.from_numpy(samples).float().to(self.device)
        with torch.inference_mode():
            pitch, confidence, _, _ = self.model(
                audio, sr=sample_rate, convert_to_freq=True, return_activations=True
            )
        return (
            _interpolate_track(pitch.cpu().numpy(), target_length),
            _interpolate_track(confidence.cpu().numpy(), target_length),
        )


class FcpeEstimator:
    name = "fcpe-bundled-local-argmax-clipped"

    def __init__(self, device: str = "cpu") -> None:
        import torchfcpe
        from torchfcpe.models_infer import InferCFNaiveMelPE
        from torchfcpe.tools import DotDict

        torch = _torch()
        checkpoint_path = (
            Path(torchfcpe.__file__).parent / "assets" / "fcpe_c_v001.pt"
        )
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        checkpoint["config_dict"]["model"]["conv_dropout"] = 0.0
        checkpoint["config_dict"]["model"]["atten_dropout"] = 0.0
        self.model = InferCFNaiveMelPE(
            DotDict(checkpoint["config_dict"]), checkpoint["model"]
        ).to(device).eval()
        self.device = device
        self.checkpoint_path = checkpoint_path

    def predict(self, samples: np.ndarray, sample_rate: int, target_length: int):
        torch = _torch()
        samples = np.clip(samples, -1.0, 1.0)
        audio = torch.from_numpy(samples).float().unsqueeze(0).unsqueeze(-1).to(self.device)
        with torch.inference_mode():
            mel = self.model.wav2mel(audio, sample_rate, keyshift=0)
            latent = self.model.model(mel)
            pitch = self.model.model.infer(
                mel, decoder="local_argmax", threshold=0.0
            )
            confidence = latent.max(dim=-1, keepdim=True).values
        return (
            _interpolate_track(pitch.squeeze().cpu().numpy(), target_length),
            _interpolate_track(confidence.squeeze().cpu().numpy(), target_length),
        )


class RmvpeEstimator:
    name = "rmvpe-rvc-public-weight"

    def __init__(self, checkpoint_path: str | Path, device: str = "cpu") -> None:
        from third_party.rmvpe.rvc import RMVPE

        self.device = device
        self.model = RMVPE(str(checkpoint_path), is_half=False, device=device)
        self.checkpoint_path = Path(checkpoint_path)

    def predict(self, samples: np.ndarray, sample_rate: int, target_length: int):
        torch = _torch()
        from scipy.signal import resample_poly

        if sample_rate != 16_000:
            divisor = math.gcd(sample_rate, 16_000)
            samples = resample_poly(
                samples, 16_000 // divisor, sample_rate // divisor
            ).astype(np.float32)
        audio = torch.from_numpy(samples).float().to(self.device)
        with torch.inference_mode():
            mel = self.model.extract_mel(audio, center=True)
            salience = self.model.mel2hidden(mel)
        salience_np = salience.squeeze(0).cpu().numpy().astype(np.float32)
        pitch = self.model.decode(salience_np, thred=0.0)
        confidence = salience_np.max(axis=-1)
        return (
            _interpolate_track(pitch, target_length),
            _interpolate_track(confidence, target_length),
        )


@dataclass(frozen=True)
class PredictionRecord:
    id: str
    pitch_hz: np.ndarray
    confidence: np.ndarray
    reference_pitch: np.ndarray
    reference_voiced: np.ndarray


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_split_records(index_path: Path, split: str) -> list[dict[str, Any]]:
    return [
        payload
        for line in index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for payload in [json.loads(line)]
        if payload["split"] == split
    ]


def _predict_split(
    estimator: PitchEstimator,
    index_path: Path,
    split: str,
    cache_root: Path,
) -> tuple[list[PredictionRecord], float]:
    root = index_path.parent
    model_cache = cache_root / estimator.name
    model_cache.mkdir(parents=True, exist_ok=True)
    records: list[PredictionRecord] = []
    elapsed = 0.0
    split_records = _load_split_records(index_path, split)
    for number, record in enumerate(split_records, start=1):
        cache_path = model_cache / f"{record['id']}.npz"
        with np.load(root / record["path"]) as example:
            reference_pitch = example["pitch"].astype(np.int64)
            reference_voiced = example["voiced"].astype(bool)
        if cache_path.is_file():
            with np.load(cache_path) as cached:
                pitch_hz = cached["pitchHz"].astype(np.float32)
                confidence = cached["confidence"].astype(np.float32)
                inference_seconds = float(cached["inferenceSeconds"])
        else:
            samples, sample_rate = load_pcm16_wav(
                root / "audio" / f"{record['id']}.wav"
            )
            started = time.perf_counter()
            pitch_hz, confidence = estimator.predict(
                samples, sample_rate, len(reference_pitch)
            )
            inference_seconds = time.perf_counter() - started
            np.savez_compressed(
                cache_path,
                pitchHz=pitch_hz,
                confidence=confidence,
                inferenceSeconds=np.asarray(inference_seconds),
            )
        if len(pitch_hz) != len(reference_pitch):
            raise ValueError(f"frame mismatch for {estimator.name}/{record['id']}")
        elapsed += inference_seconds
        records.append(
            PredictionRecord(
                id=record["id"],
                pitch_hz=pitch_hz,
                confidence=confidence,
                reference_pitch=reference_pitch,
                reference_voiced=reference_voiced,
            )
        )
        if number % 5 == 0 or number == len(split_records):
            print(
                json.dumps(
                    {
                        "model": estimator.name,
                        "split": split,
                        "processed": number,
                        "total": len(split_records),
                    }
                ),
                flush=True,
            )
    return records, elapsed


def _circular_chroma_distance(predicted: np.ndarray, reference: np.ndarray) -> np.ndarray:
    delta = np.mod(predicted - reference + 6.0, 12.0) - 6.0
    return np.abs(delta)


def _metrics(
    records: list[PredictionRecord], threshold: float, midi_min: int = 24
) -> dict[str, float]:
    counts: defaultdict[str, float] = defaultdict(float)
    for record in records:
        finite = np.isfinite(record.pitch_hz) & (record.pitch_hz > 0)
        predicted_voiced = finite & (record.confidence >= threshold)
        predicted_midi = np.zeros_like(record.pitch_hz, dtype=np.float64)
        predicted_midi[finite] = 69.0 + 12.0 * np.log2(record.pitch_hz[finite] / 440.0)
        reference_midi = record.reference_pitch.astype(np.float64) + float(midi_min)
        reference_voiced = record.reference_voiced
        pitch_distance = np.abs(predicted_midi - reference_midi)
        pitch_correct = predicted_voiced & reference_voiced & (pitch_distance <= 0.5)
        chroma_correct = (
            predicted_voiced
            & reference_voiced
            & (_circular_chroma_distance(predicted_midi, reference_midi) <= 0.5)
        )
        exact_midi = (
            predicted_voiced
            & reference_voiced
            & (np.rint(predicted_midi) == reference_midi)
        )
        octave_error = (
            predicted_voiced
            & reference_voiced
            & (np.abs(np.rint(pitch_distance / 12.0) * 12.0 - pitch_distance) <= 0.5)
            & (pitch_distance >= 6.0)
        )
        true_positive = predicted_voiced & reference_voiced
        false_positive = predicted_voiced & ~reference_voiced
        false_negative = ~predicted_voiced & reference_voiced
        counts["referenceVoiced"] += float(reference_voiced.sum())
        counts["total"] += float(len(reference_voiced))
        counts["pitchCorrect"] += float(pitch_correct.sum())
        counts["chromaCorrect"] += float(chroma_correct.sum())
        counts["exactMidi"] += float(exact_midi.sum())
        counts["octaveError"] += float(octave_error.sum())
        counts["voicedTruePositive"] += float(true_positive.sum())
        counts["voicedFalsePositive"] += float(false_positive.sum())
        counts["voicedFalseNegative"] += float(false_negative.sum())
        counts["correctUnvoiced"] += float((~predicted_voiced & ~reference_voiced).sum())

    def divide(numerator: float, denominator: float) -> float:
        return numerator / denominator if denominator else 0.0

    precision = divide(
        counts["voicedTruePositive"],
        counts["voicedTruePositive"] + counts["voicedFalsePositive"],
    )
    recall = divide(
        counts["voicedTruePositive"],
        counts["voicedTruePositive"] + counts["voicedFalseNegative"],
    )
    return {
        "confidenceThreshold": threshold,
        "rawPitchAccuracy50Cents": divide(
            counts["pitchCorrect"], counts["referenceVoiced"]
        ),
        "rawChromaAccuracy50Cents": divide(
            counts["chromaCorrect"], counts["referenceVoiced"]
        ),
        "exactMidiAccuracy": divide(counts["exactMidi"], counts["referenceVoiced"]),
        "octaveErrorRate": divide(counts["octaveError"], counts["referenceVoiced"]),
        "voicingPrecision": precision,
        "voicingRecall": recall,
        "voicingF1": divide(2 * precision * recall, precision + recall),
        "overallAccuracy": divide(
            counts["pitchCorrect"] + counts["correctUnvoiced"], counts["total"]
        ),
    }


def _calibrate(
    records: list[PredictionRecord], midi_min: int = 24
) -> tuple[float, dict[str, float]]:
    best: tuple[float, float, dict[str, float]] | None = None
    for threshold in np.linspace(0.0, 0.95, 20):
        metrics = _metrics(records, float(threshold), midi_min)
        score = metrics["rawPitchAccuracy50Cents"] + metrics["voicingF1"]
        candidate = (score, float(threshold), metrics)
        if best is None or candidate[0] > best[0]:
            best = candidate
    assert best is not None
    return best[1], best[2]


def benchmark_pitch_estimators(
    index_path: str | Path,
    output_dir: str | Path,
    rmvpe_checkpoint: str | Path,
    device: str = "cpu",
) -> Path:
    index = Path(index_path).resolve()
    destination = Path(output_dir).resolve()
    cache = destination / "predictions"
    destination.mkdir(parents=True, exist_ok=True)
    config = TrainingConfig(**json.loads((index.parent / "config.json").read_text()))
    estimators: list[PitchEstimator] = [
        CrepeEstimator(device),
        RmvpeEstimator(rmvpe_checkpoint, device),
        PestoEstimator(config.sample_rate, device, config.hop_length),
        FcpeEstimator(device),
    ]
    results: dict[str, Any] = {}
    evaluation_records = _load_split_records(index, "validation") + _load_split_records(
        index, "test"
    )
    audio_seconds = sum(float(record["durationSeconds"]) for record in evaluation_records)
    if audio_seconds <= 0:
        raise ValueError("benchmark audio duration must be positive")
    for estimator in estimators:
        validation, validation_seconds = _predict_split(
            estimator, index, "validation", cache
        )
        threshold, validation_metrics = _calibrate(validation, config.midi_min)
        test, test_seconds = _predict_split(estimator, index, "test", cache)
        inference_seconds = validation_seconds + test_seconds
        results[estimator.name] = {
            "calibration": {
                "split": "validation",
                "metrics": validation_metrics,
            },
            "test": _metrics(test, threshold, config.midi_min),
            "inferenceSeconds": inference_seconds,
            "realTimeFactor": inference_seconds / audio_seconds,
            "speedXRealTime": audio_seconds / inference_seconds,
        }
    sources = {
        "crepe": {
            "repository": "https://github.com/marl/crepe",
            "revision": "c9b71ce61491454125a0693f584f7244f29d9884",
            "capacity": "tiny",
            "decoder": "local-average",
            "checkpointSha256": _sha256(
                Path(__file__).parents[1] / "third_party" / "crepe" / "model-tiny.h5"
            ),
        },
        "rmvpe": {
            "paperRepository": "https://github.com/Dream-High/RMVPE",
            "runtimeRepository": "https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI",
            "runtimeRevision": "81eed5e8f68b6bed1789f682fe78cdd324495afc",
            "checkpointSha256": _sha256(Path(rmvpe_checkpoint)),
            "checkpointSource": "https://huggingface.co/lj1995/VoiceConversionWebUI",
        },
        "pesto": {
            "repository": "https://github.com/SonyCSLParis/pesto",
            "revision": "62bc0c9702558f19af4593752947fb9db1eadac9",
            "vendoredRuntime": "third_party/pesto",
        },
        "fcpe": {
            "repository": "https://github.com/CNChTu/FCPE",
            "revision": "6a149c1afb1c7e7821b71869dfb31ad50c95b516",
        },
    }
    payload = {
        "benchmark": "humtrans-corrected-400-pretrained-f0",
        "testItems": 50,
        "validationItems": 50,
        "audioSeconds": audio_seconds,
        "frameHopSeconds": config.hop_length / config.sample_rate,
        "pitchToleranceCents": 50,
        "thresholdSelection": "maximize validation RPA50 + voicing F1",
        "results": results,
        "sources": sources,
    }
    report = destination / "report.json"
    report.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return report
