from __future__ import annotations

import json
import random
import threading
import time
import wave
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from training.audio import load_pcm16_wav, normalize_audio
from training.config import TrainingConfig
from training.features import log_mel_spectrogram
from training.humtrans import (
    DEFAULT_PERFORMER_SPLITS,
    HUMTRANS_LICENSE,
    HUMTRANS_MIDI_URL,
    HUMTRANS_SPLIT_URL,
    HUMTRANS_WAV_URL,
    _load_corrected_intervals,
    _write_annotation,
)
from training.labels import build_frame_targets
from training.schema import load_notes


def _dependencies():
    try:
        import requests
        from remotezip import RemoteZip
    except ImportError as exc:
        raise RuntimeError("Maximum HumTrans preparation requires .[data]") from exc
    return requests, RemoteZip


def _is_materialized_file(path: Path) -> bool:
    """Return false for cloud placeholders whose contents are not present locally."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return False
    if stat.st_size <= 0:
        return False
    blocks = getattr(stat, "st_blocks", None)
    return blocks is None or blocks > 0


def _selected_records(
    corrections: dict[str, list[tuple[int, int]]],
    official_keys: set[str],
    reference_index: Path,
    max_train_per_performer: int,
    seed: int,
    include_evaluation_speakers: bool = False,
) -> list[dict[str, str]]:
    fixed_evaluation = {
        row["id"]: row
        for line in reference_index.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in [json.loads(line)]
        if row["split"] in {"validation", "test"}
    }
    by_performer: dict[str, list[str]] = defaultdict(list)
    for key in sorted(set(corrections) & official_keys):
        by_performer[key.split("_", 1)[0]].append(key)

    randomizer = random.Random(seed)
    records: list[dict[str, str]] = []
    training_performers = list(DEFAULT_PERFORMER_SPLITS["train"])
    if include_evaluation_speakers:
        training_performers.extend(DEFAULT_PERFORMER_SPLITS["validation"])
        training_performers.extend(DEFAULT_PERFORMER_SPLITS["test"])
    for performer in training_performers:
        candidates = [key for key in by_performer[performer] if key not in fixed_evaluation]
        if max_train_per_performer > 0 and len(candidates) > max_train_per_performer:
            candidates = sorted(randomizer.sample(candidates, max_train_per_performer))
        records.extend(
            {
                "id": key,
                "split": "train",
                "performerId": performer,
            }
            for key in candidates
        )
    for row in fixed_evaluation.values():
        key = str(row["id"])
        if key not in corrections or key not in official_keys:
            raise ValueError(f"fixed evaluation item is unavailable: {key}")
        records.append(
            {
                "id": key,
                "split": str(row["split"]),
                "performerId": str(row["performerId"]),
            }
        )
    return sorted(records, key=lambda row: (row["split"], row["performerId"], row["id"]))


def prepare_max_humtrans_dataset(
    output_dir: str | Path,
    corrected_label_dir: str | Path,
    reference_index: str | Path,
    config: TrainingConfig,
    max_train_per_performer: int = 0,
    workers: int = 4,
    seed: int = 20_260_928,
    include_evaluation_speakers: bool = False,
    retain_train_audio: bool = True,
    wav_archive: str | Path | None = None,
) -> Path:
    if max_train_per_performer < 0:
        raise ValueError("max_train_per_performer must not be negative")
    if workers <= 0:
        raise ValueError("workers must be positive")
    requests, RemoteZip = _dependencies()
    destination = Path(output_dir).resolve()
    local_wav_archive = Path(wav_archive).resolve() if wav_archive else None
    if local_wav_archive is not None:
        if not local_wav_archive.is_file():
            raise FileNotFoundError(f"local HumTrans WAV archive not found: {local_wav_archive}")
        with zipfile.ZipFile(local_wav_archive) as wav_zip:
            if not any(name.startswith("wav_data_sync_with_midi/") for name in wav_zip.namelist()):
                raise ValueError(f"invalid HumTrans WAV archive: {local_wav_archive}")
    audio_dir = destination / "audio"
    example_dir = destination / "examples"
    annotation_dir = destination / "annotations"
    work_dir = destination / ".work"
    for directory in (audio_dir, example_dir, annotation_dir, work_dir):
        directory.mkdir(parents=True, exist_ok=True)

    corrections, correction_archives = _load_corrected_intervals(
        Path(corrected_label_dir).resolve()
    )
    split_response = requests.get(HUMTRANS_SPLIT_URL, timeout=60)
    split_response.raise_for_status()
    official_payload: dict[str, list[str]] = split_response.json()
    official_keys = {key for values in official_payload.values() for key in values}
    selected = _selected_records(
        corrections,
        official_keys,
        Path(reference_index).resolve(),
        max_train_per_performer,
        seed,
        include_evaluation_speakers,
    )

    midi_archive_path = work_dir / "all_midi.zip"
    if not midi_archive_path.is_file():
        response = requests.get(HUMTRANS_MIDI_URL, timeout=120)
        response.raise_for_status()
        temporary_midi_archive = work_dir / "all_midi.zip.download"
        temporary_midi_archive.write_bytes(response.content)
        with zipfile.ZipFile(temporary_midi_archive) as midi_zip:
            if midi_zip.testzip() is not None:
                raise ValueError("downloaded HumTrans MIDI archive is corrupt")
        temporary_midi_archive.replace(midi_archive_path)

    thread_state = threading.local()

    def download_wav_member(member: str, target: Path) -> None:
        if local_wav_archive is not None:
            if not hasattr(thread_state, "local_wav_zip"):
                thread_state.local_wav_zip = zipfile.ZipFile(local_wav_archive)
            with thread_state.local_wav_zip.open(member) as source:
                target.write_bytes(source.read())
            return

        last_error: Exception | None = None
        for attempt in range(1, 4):
            try:
                if not hasattr(thread_state, "wav_zip"):
                    thread_state.wav_zip = RemoteZip(HUMTRANS_WAV_URL)
                with thread_state.wav_zip.open(member) as source:
                    target.write_bytes(source.read())
                return
            except Exception as exc:
                last_error = exc
                archive = getattr(thread_state, "wav_zip", None)
                if archive is not None:
                    try:
                        archive.close()
                    except Exception:
                        pass
                    del thread_state.wav_zip
                target.unlink(missing_ok=True)
                if attempt < 3:
                    time.sleep(2**attempt)
        raise RuntimeError(f"failed to download {member} after 3 attempts") from last_error

    def prepare_one(record: dict[str, str]) -> dict[str, Any]:
        key = record["id"]
        audio_path = audio_dir / f"{key}.wav"
        example_path = example_dir / f"{key}.npz"
        annotation_path = annotation_dir / f"{key}.json"
        reusable_example = _is_materialized_file(example_path)
        reusable_without_audio = (
            reusable_example
            and record["split"] == "train"
            and not retain_train_audio
        )
        if reusable_example and (audio_path.is_file() or reusable_without_audio):
            with np.load(example_path) as example:
                frames = int(len(example["features"]))
            if audio_path.is_file():
                samples, sample_rate = load_pcm16_wav(audio_path)
                duration_seconds = float(len(samples) / sample_rate)
            else:
                duration_seconds = float(frames * config.hop_length / config.sample_rate)
            result = {
                **record,
                "path": str(example_path.relative_to(destination)),
                "sourceType": "vocal",
                "frames": frames,
                "durationSeconds": duration_seconds,
            }
            if record["split"] == "train" and not retain_train_audio:
                audio_path.unlink(missing_ok=True)
            return result

        raw_audio = work_dir / f"{key}.source.wav"
        raw_midi = work_dir / f"{key}.mid"
        temporary_audio = work_dir / f"{key}.normalized.wav"
        temporary_annotation = work_dir / f"{key}.annotation.json"
        temporary_example = work_dir / f"{key}.example.npz"
        try:
            if not annotation_path.is_file() or not audio_path.is_file():
                wav_member = f"wav_data_sync_with_midi/{key}.wav"
                download_wav_member(wav_member, raw_audio)
                with zipfile.ZipFile(midi_archive_path) as midi_zip:
                    raw_midi.write_bytes(midi_zip.read(f"midi_data/{key}.mid"))
                with wave.open(str(raw_audio), "rb") as wav_file:
                    source_sample_rate = wav_file.getframerate()
                    source_frames = wav_file.getnframes()
                intervals = corrections[key]
                if intervals[-1][1] > source_frames:
                    raise ValueError(f"corrected label extends past audio for {key}")
                _write_annotation(
                    raw_midi,
                    temporary_annotation,
                    corrected_intervals=intervals,
                    sample_rate=source_sample_rate,
                )
                normalize_audio(raw_audio, temporary_audio, config.sample_rate)
                temporary_annotation.replace(annotation_path)
                temporary_audio.replace(audio_path)

            samples, sample_rate = load_pcm16_wav(audio_path)
            features = log_mel_spectrogram(samples, config)
            notes, _ = load_notes(annotation_path)
            pitch, voiced, onset = build_frame_targets(notes, len(features), config)
            np.savez_compressed(
                temporary_example,
                features=features,
                pitch=pitch,
                voiced=voiced,
                onset=onset,
            )
            temporary_example.replace(example_path)
            result = {
                **record,
                "path": str(example_path.relative_to(destination)),
                "sourceType": "vocal",
                "frames": int(len(features)),
                "durationSeconds": float(len(samples) / sample_rate),
            }
            if record["split"] == "train" and not retain_train_audio:
                audio_path.unlink(missing_ok=True)
            return result
        finally:
            raw_audio.unlink(missing_ok=True)
            raw_midi.unlink(missing_ok=True)
            temporary_audio.unlink(missing_ok=True)
            temporary_annotation.unlink(missing_ok=True)
            temporary_example.unlink(missing_ok=True)

    prepared: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(prepare_one, record): record for record in selected}
        for number, future in enumerate(as_completed(futures), start=1):
            prepared.append(future.result())
            if number % 25 == 0 or number == len(selected):
                print(
                    json.dumps(
                        {"prepared": number, "total": len(selected)},
                        ensure_ascii=False,
                    ),
                    flush=True,
                )

    split_order = {"train": 0, "validation": 1, "test": 2}
    prepared.sort(key=lambda row: (split_order[row["split"]], row["performerId"], row["id"]))
    index_path = destination / "index.jsonl"
    index_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in prepared) + "\n",
        encoding="utf-8",
    )
    (destination / "config.json").write_text(
        json.dumps(config.as_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    metadata = {
        "dataset": "HumTrans",
        "source": "https://huggingface.co/datasets/dadinghh2/HumTrans",
        "license": HUMTRANS_LICENSE,
        "commercialUseAllowed": False,
        "selection": (
            "all corrected items except fixed evaluation recordings"
            if include_evaluation_speakers and max_train_per_performer == 0
            else "all corrected training-speaker items"
            if max_train_per_performer == 0
            else "capped corrected items"
        ),
        "includeEvaluationSpeakersInTraining": include_evaluation_speakers,
        "retainTrainAudio": retain_train_audio,
        "wavArchiveMode": "local" if local_wav_archive is not None else "remote-range",
        "wavArchive": str(local_wav_archive) if local_wav_archive is not None else None,
        "maxTrainPerPerformer": max_train_per_performer,
        "fixedEvaluationIndex": str(Path(reference_index).resolve()),
        "items": len(prepared),
        "splitCounts": {
            split: sum(row["split"] == split for row in prepared)
            for split in ("train", "validation", "test")
        },
        "durationSeconds": sum(float(row["durationSeconds"]) for row in prepared),
        "correctionArchives": correction_archives,
    }
    (destination / "dataset-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return index_path
