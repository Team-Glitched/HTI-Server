from __future__ import annotations

import hashlib
import json
import shutil
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from training.config import TrainingConfig
from training.features import log_mel_spectrogram


DATASET = "MIR-QBSH"
SOURCE_REVISION = "1e9ce7f414619a9d2db5bf2892a809cf28fc8bc0"
ARCHIVE_SHA256 = "5eb978b61beac608bc2300a8bd32e1035229cffae68250d82bb41b94447ef181"
PITCH_FRAME_SECONDS = 256 / 8_000


@dataclass(frozen=True)
class Candidate:
    wav_path: Path
    pitch_path: Path
    performer_id: str
    item_id: str
    voiced_fraction: float
    minimum_midi: float
    median_midi: float
    lower_decile_midi: float


def read_pitch_vector(path: str | Path) -> np.ndarray:
    values = np.asarray(
        [float(value) for value in Path(path).read_text(errors="replace").split()],
        dtype=np.float32,
    )
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"empty MIR-QBSH pitch vector: {path}")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"non-finite MIR-QBSH pitch vector: {path}")
    return values


def frame_targets_from_pitch_vector(
    pitch_vector: np.ndarray,
    frame_count: int,
    config: TrainingConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align 32 ms manual MIDI-F0 labels to centered log-mel frames."""

    vector = np.asarray(pitch_vector, dtype=np.float32)
    times = np.arange(frame_count, dtype=np.float64) * config.hop_length / config.sample_rate
    source_indices = np.floor(times / PITCH_FRAME_SECONDS).astype(np.int64)
    available = source_indices < len(vector)
    source_indices = np.clip(source_indices, 0, max(0, len(vector) - 1))
    absolute_pitch = np.rint(vector[source_indices]).astype(np.int64)
    voiced = (
        available
        & (vector[source_indices] > 0)
        & (absolute_pitch >= config.midi_min)
        & (absolute_pitch <= config.midi_max)
    )
    pitch = np.full(frame_count, -100, dtype=np.int64)
    pitch[voiced] = absolute_pitch[voiced] - config.midi_min
    voiced_target = voiced.astype(np.float32)
    onset = np.zeros(frame_count, dtype=np.float32)
    # PV values contain performed F0, so semitone crossings caused by vibrato are not
    # note onsets. Only a new voiced region is a reliable onset target here.
    onset[voiced & ~np.r_[False, voiced[:-1]]] = 1.0
    return pitch, voiced_target, onset


def _load_pcm8_wav(path: Path, target_sample_rate: int) -> tuple[np.ndarray, float]:
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 1:
            raise ValueError(f"expected mono PCM8 MIR-QBSH WAV: {path}")
        sample_rate = source.getframerate()
        frames = source.getnframes()
        content = source.readframes(frames)
    samples = (np.frombuffer(content, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if sample_rate != target_sample_rate:
        divisor = int(np.gcd(sample_rate, target_sample_rate))
        samples = resample_poly(
            samples, target_sample_rate // divisor, sample_rate // divisor
        ).astype(np.float32)
    return samples, frames / sample_rate


def _performer_and_id(root: Path, pitch_path: Path) -> tuple[str, str]:
    relative = pitch_path.relative_to(root)
    if len(relative.parts) < 4 or relative.parts[0] != "waveFile":
        raise ValueError(f"unexpected MIR-QBSH path: {pitch_path}")
    performer = f"{relative.parts[1]}-{relative.parts[2]}"
    item = f"mir_qbsh_{performer}_{pitch_path.stem}"
    return performer, item


def discover_low_register_candidates(
    source_dir: str | Path,
    median_midi_min: float = 36.0,
    median_midi_max: float = 55.0,
    lower_decile_midi_max: float = 55.0,
    minimum_voiced_fraction: float = 0.20,
) -> list[Candidate]:
    root = Path(source_dir).resolve()
    candidates: list[Candidate] = []
    for pitch_path in sorted((root / "waveFile").rglob("*.pv")):
        vector = read_pitch_vector(pitch_path)
        voiced = vector[vector > 0]
        if not len(voiced):
            continue
        voiced_fraction = float(len(voiced) / len(vector))
        median = float(np.median(voiced))
        lower_decile = float(np.quantile(voiced, 0.1))
        if voiced_fraction < minimum_voiced_fraction:
            continue
        if not median_midi_min <= median <= median_midi_max:
            continue
        if lower_decile > lower_decile_midi_max:
            continue
        performer, item = _performer_and_id(root, pitch_path)
        wav_path = pitch_path.with_suffix(".wav")
        if not wav_path.is_file():
            raise FileNotFoundError(wav_path)
        candidates.append(
            Candidate(
                wav_path=wav_path,
                pitch_path=pitch_path,
                performer_id=performer,
                item_id=item,
                voiced_fraction=voiced_fraction,
                minimum_midi=float(voiced.min()),
                median_midi=median,
                lower_decile_midi=lower_decile,
            )
        )
    return candidates


def _split_for_performer(performer_id: str, seed: int, holdout_fraction: float) -> str:
    digest = hashlib.sha256(f"{seed}:{performer_id}".encode()).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    return "test" if value < holdout_fraction else "train"


def _prepare_one(
    candidate: Candidate,
    split: str,
    target_dir: Path,
    config: TrainingConfig,
    sampling_weight: float,
) -> dict[str, Any]:
    example_path = target_dir / "examples" / f"{candidate.item_id}.npz"
    if example_path.is_file():
        with np.load(example_path) as prepared:
            frames = int(len(prepared["features"]))
        duration = float(frames * config.hop_length / config.sample_rate)
    else:
        samples, duration = _load_pcm8_wav(candidate.wav_path, config.sample_rate)
        features = log_mel_spectrogram(samples, config)
        pitch, voiced, onset = frame_targets_from_pitch_vector(
            read_pitch_vector(candidate.pitch_path), len(features), config
        )
        example_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            example_path,
            features=features,
            pitch=pitch,
            voiced=voiced,
            onset=onset,
        )
        frames = int(len(features))
    return {
        "id": candidate.item_id,
        "path": str(example_path),
        "split": split,
        "sourceType": "vocal",
        "performerId": f"MIR-QBSH-{candidate.performer_id}",
        "frames": frames,
        "durationSeconds": duration,
        # The earlier GTSinger run over-weighted four professional singers. This
        # diverse in-domain set is deliberately kept below the base-data weight.
        "samplingWeight": sampling_weight,
        "dataset": DATASET,
        "minimumMidi": candidate.minimum_midi,
        "medianMidi": candidate.median_midi,
        "voicedFraction": candidate.voiced_fraction,
    }


def prepare_mir_qbsh_low_dataset(
    source_dir: str | Path,
    output_dir: str | Path,
    config: TrainingConfig,
    workers: int = 8,
    holdout_fraction: float = 0.15,
    median_midi_min: float = 36.0,
    median_midi_max: float = 55.0,
    lower_decile_midi_max: float = 55.0,
    sampling_weight: float = 0.10,
) -> Path:
    if not 0.0 < holdout_fraction < 0.5:
        raise ValueError("holdout_fraction must be between 0 and 0.5")
    if not 0.0 < sampling_weight <= 1.0:
        raise ValueError("sampling_weight must be in (0, 1]")
    source = Path(source_dir).resolve()
    target = Path(output_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)
    candidates = discover_low_register_candidates(
        source,
        median_midi_min=median_midi_min,
        median_midi_max=median_midi_max,
        lower_decile_midi_max=lower_decile_midi_max,
    )
    if not candidates:
        raise ValueError("no low-register MIR-QBSH examples matched the selection")
    split_by_performer = {
        candidate.performer_id: _split_for_performer(
            candidate.performer_id, config.seed, holdout_fraction
        )
        for candidate in candidates
    }
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(
                _prepare_one,
                candidate,
                split_by_performer[candidate.performer_id],
                target,
                config,
                sampling_weight,
            ): candidate
            for candidate in candidates
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            records.append(future.result())
            if completed % 100 == 0 or completed == len(futures):
                print(
                    json.dumps(
                        {"stage": "prepared", "completed": completed, "total": len(futures)}
                    ),
                    flush=True,
                )

    records.sort(key=lambda record: str(record["id"]))
    index_path = target / "index.jsonl"
    with index_path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    performers = {
        split: sorted(
            performer for performer, assigned in split_by_performer.items() if assigned == split
        )
        for split in ("train", "test")
    }
    counts = {
        split: sum(record["split"] == split for record in records)
        for split in ("train", "test")
    }
    (target / "config.json").write_text(
        json.dumps(config.as_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (target / "dataset.json").write_text(
        json.dumps(
            {
                "dataset": DATASET,
                "sourceRevision": SOURCE_REVISION,
                "archiveSha256": ARCHIVE_SHA256,
                "selection": {
                    "medianMidiMinimum": median_midi_min,
                    "medianMidiMaximum": median_midi_max,
                    "lowerDecileMidiMaximum": lower_decile_midi_max,
                    "minimumVoicedFraction": 0.20,
                },
                "labelFrameSeconds": PITCH_FRAME_SECONDS,
                "samplingWeight": sampling_weight,
                "splitPolicy": "deterministic performer-disjoint holdout",
                "counts": counts,
                "performerCounts": {key: len(value) for key, value in performers.items()},
                "performers": performers,
                "privacy": "Only opaque year/person identifiers are retained; names are not copied.",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    shutil.rmtree(target / ".work", ignore_errors=True)
    return index_path
