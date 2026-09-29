from __future__ import annotations

import json
import random
import hashlib
import wave
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from training.schema import NoteLabel


HUMTRANS_WAV_URL = (
    "https://huggingface.co/datasets/dadinghh2/HumTrans/resolve/main/all_wav.zip"
)
HUMTRANS_MIDI_URL = (
    "https://huggingface.co/datasets/dadinghh2/HumTrans/resolve/main/all_midi.zip"
)
HUMTRANS_SPLIT_URL = (
    "https://huggingface.co/datasets/dadinghh2/HumTrans/resolve/main/"
    "train_valid_test_keys.json"
)
HUMTRANS_LICENSE = "CC-BY-NC-4.0"

DEFAULT_PERFORMER_SPLITS = {
    "train": ("F01", "F02", "F03", "M01", "M02", "M03"),
    "validation": ("F04", "M04"),
    "test": ("F05", "M05"),
}


def _require_dataset_dependencies():
    try:
        import mido
        import requests
        from remotezip import RemoteZip
    except ImportError as exc:
        raise RuntimeError("HumTrans import requires the project data extra: .[data]") from exc
    return mido, requests, RemoteZip


def _midi_note_events(path: str | Path) -> list[NoteLabel]:
    mido, _, _ = _require_dataset_dependencies()
    midi = mido.MidiFile(path)
    tempo = 500_000
    current_seconds = 0.0
    active: dict[int, tuple[float, int]] = {}
    raw_notes: list[NoteLabel] = []
    for message in mido.merge_tracks(midi.tracks):
        current_seconds += mido.tick2second(message.time, midi.ticks_per_beat, tempo)
        if message.type == "set_tempo":
            tempo = message.tempo
            continue
        if message.type == "note_on" and message.velocity > 0:
            if message.note in active:
                start, velocity = active.pop(message.note)
                if current_seconds > start:
                    raw_notes.append(NoteLabel(message.note, start, current_seconds, velocity))
            active[message.note] = (current_seconds, message.velocity)
        elif message.type in {"note_off", "note_on"} and message.note in active:
            start, velocity = active.pop(message.note)
            if current_seconds > start:
                raw_notes.append(NoteLabel(message.note, start, current_seconds, velocity))
    for pitch, (start, velocity) in active.items():
        if current_seconds > start:
            raw_notes.append(NoteLabel(pitch, start, current_seconds, velocity))

    return sorted(raw_notes, key=lambda item: (item.start_seconds, item.pitch))


def midi_to_notes(path: str | Path) -> list[NoteLabel]:
    raw_notes = _midi_note_events(path)
    # HumTrans is monophonic, but a few labels contain tiny boundary overlaps.
    # Trim them deterministically so frame targets remain strictly monophonic.
    cleaned: list[NoteLabel] = []
    for note in sorted(raw_notes, key=lambda item: (item.start_seconds, item.pitch)):
        if cleaned and note.start_seconds < cleaned[-1].end_seconds:
            previous = cleaned.pop()
            if note.start_seconds - previous.start_seconds >= 0.02:
                cleaned.append(
                    NoteLabel(
                        previous.pitch,
                        previous.start_seconds,
                        note.start_seconds,
                        previous.velocity,
                    )
                )
        if note.end_seconds - note.start_seconds >= 0.02:
            cleaned.append(note)
    return cleaned


def _write_annotation(
    midi_path: Path,
    annotation_path: Path,
    corrected_intervals: list[tuple[int, int]] | None = None,
    sample_rate: int | None = None,
) -> tuple[int, int, int]:
    if corrected_intervals is None:
        notes = midi_to_notes(midi_path)
    else:
        if not sample_rate or sample_rate <= 0:
            raise ValueError("sample_rate is required for corrected sample intervals")
        original = _midi_note_events(midi_path)
        if len(original) != len(corrected_intervals):
            raise ValueError(
                f"corrected interval count ({len(corrected_intervals)}) does not match "
                f"MIDI note count ({len(original)}): {midi_path.name}"
            )
        notes = []
        previous_end = 0
        for source, (start_sample, end_sample) in zip(original, corrected_intervals):
            if start_sample < previous_end or end_sample <= start_sample:
                raise ValueError(f"invalid corrected intervals for {midi_path.name}")
            start = start_sample / sample_rate
            end = end_sample / sample_rate
            if end - start < 0.02:
                raise ValueError(f"corrected note shorter than 20 ms: {midi_path.name}")
            notes.append(NoteLabel(source.pitch, start, end, source.velocity))
            previous_end = end_sample
    if not notes:
        raise ValueError(f"MIDI contains no usable notes: {midi_path}")
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    annotation_path.write_text(
        json.dumps(
            {
                "durationSeconds": max(note.end_seconds for note in notes),
                "notes": [
                    {
                        "pitch": note.pitch,
                        "startSeconds": note.start_seconds,
                        "endSeconds": note.end_seconds,
                        "velocity": note.velocity,
                    }
                    for note in notes
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return len(notes), min(note.pitch for note in notes), max(note.pitch for note in notes)


def _load_corrected_intervals(directory: Path) -> tuple[dict[str, list[tuple[int, int]]], list[dict[str, str]]]:
    archives = sorted(directory.glob("filtered_*.zip"))
    if not archives:
        raise ValueError(f"no filtered_*.zip correction archives found in {directory}")
    corrections: dict[str, list[tuple[int, int]]] = {}
    sources: list[dict[str, str]] = []
    for archive in archives:
        sources.append(
            {
                "file": archive.name,
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            }
        )
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.namelist():
                filename = Path(member).name
                suffix = "_onsets_offsets.txt"
                if not filename.endswith(suffix):
                    continue
                key = filename[: -len(suffix)]
                rows: list[tuple[int, int]] = []
                for raw_line in bundle.read(member).decode("utf-8").splitlines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    start, end = (int(value) for value in line.split())
                    rows.append((start, end))
                if key in corrections:
                    raise ValueError(f"duplicate corrected label: {key}")
                corrections[key] = rows
    return corrections, sources


def import_humtrans_subset(
    output_dir: str | Path,
    train_per_performer: int = 10,
    eval_per_performer: int = 5,
    seed: int = 20_260_927,
    corrected_label_dir: str | Path | None = None,
    correction_source_revision: str | None = None,
) -> Path:
    _, requests, RemoteZip = _require_dataset_dependencies()
    if train_per_performer <= 0 or eval_per_performer <= 0:
        raise ValueError("per-performer sample counts must be positive")
    root = Path(output_dir).resolve()
    audio_dir = root / "audio"
    midi_dir = root / "midi"
    annotation_dir = root / "annotations"
    for directory in (audio_dir, midi_dir, annotation_dir):
        directory.mkdir(parents=True, exist_ok=True)

    previous_manifest_ids: set[str] = set()
    previous_manifest = root / "manifest.jsonl"
    if previous_manifest.is_file():
        for line in previous_manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                previous_manifest_ids.add(json.loads(line)["id"])

    corrections: dict[str, list[tuple[int, int]]] | None = None
    correction_archives: list[dict[str, str]] = []
    if corrected_label_dir is not None:
        corrections, correction_archives = _load_corrected_intervals(
            Path(corrected_label_dir).resolve()
        )

    response = requests.get(HUMTRANS_SPLIT_URL, timeout=60)
    response.raise_for_status()
    official_splits: dict[str, list[str]] = response.json()
    official_keys = {
        key for values in official_splits.values() for key in values
    }
    randomizer = random.Random(seed)
    selected: list[tuple[str, str, str]] = []
    by_performer: dict[str, list[str]] = defaultdict(list)
    for key in sorted(official_keys):
        if corrections is not None and key not in corrections:
            continue
        by_performer[key.split("_", 1)[0]].append(key)
    for split, performers in DEFAULT_PERFORMER_SPLITS.items():
        count = train_per_performer if split == "train" else eval_per_performer
        for performer in performers:
            candidates = by_performer[performer]
            if len(candidates) < count:
                raise ValueError(
                    f"not enough eligible HumTrans items for performer {performer}: "
                    f"requested {count}, found {len(candidates)}"
                )
            # Prefer already completed pairs so an interrupted range download can resume
            # without fetching the same large WAV members again.
            previously_selected = [
                key
                for key in candidates
                if key in previous_manifest_ids
                if (audio_dir / f"{key}.wav").is_file()
                and (midi_dir / f"{key}.mid").is_file()
                and (annotation_dir / f"{key}.json").is_file()
            ]
            other_completed = [
                key
                for key in candidates
                if key not in previous_manifest_ids
                if (audio_dir / f"{key}.wav").is_file()
                and (midi_dir / f"{key}.mid").is_file()
                and (annotation_dir / f"{key}.json").is_file()
            ]
            completed = (previously_selected + other_completed)[:count]
            remaining = [key for key in candidates if key not in set(completed)]
            chosen = completed + randomizer.sample(remaining, count - len(completed))
            for key in sorted(chosen):
                selected.append((key, split, performer))

    manifest_records: list[dict[str, Any]] = []
    note_count = 0
    minimum_pitch = 127
    maximum_pitch = 0
    with RemoteZip(HUMTRANS_WAV_URL) as wav_zip, RemoteZip(HUMTRANS_MIDI_URL) as midi_zip:
        wav_names = set(wav_zip.namelist())
        midi_names = set(midi_zip.namelist())
        for index, (key, split, performer) in enumerate(selected, start=1):
            wav_member = f"wav_data_sync_with_midi/{key}.wav"
            midi_member = f"midi_data/{key}.mid"
            if wav_member not in wav_names or midi_member not in midi_names:
                raise ValueError(f"missing aligned HumTrans pair: {key}")
            audio_path = audio_dir / f"{key}.wav"
            midi_path = midi_dir / f"{key}.mid"
            annotation_path = annotation_dir / f"{key}.json"
            if not audio_path.exists():
                with wav_zip.open(wav_member) as source, audio_path.open("wb") as target:
                    target.write(source.read())
            if not midi_path.exists():
                with midi_zip.open(midi_member) as source, midi_path.open("wb") as target:
                    target.write(source.read())
            corrected = corrections[key] if corrections is not None else None
            with wave.open(str(audio_path), "rb") as wav_file:
                sample_rate = wav_file.getframerate()
                audio_frames = wav_file.getnframes()
            if corrected and corrected[-1][1] > audio_frames:
                raise ValueError(f"corrected label extends past audio for {key}")
            notes, low, high = _write_annotation(
                midi_path,
                annotation_path,
                corrected_intervals=corrected,
                sample_rate=sample_rate,
            )
            note_count += notes
            minimum_pitch = min(minimum_pitch, low)
            maximum_pitch = max(maximum_pitch, high)
            manifest_records.append(
                {
                    "id": key,
                    "audioPath": str(audio_path.relative_to(root)),
                    "annotationPath": str(annotation_path.relative_to(root)),
                    "split": split,
                    "sourceType": "vocal",
                    "performerId": performer,
                    "license": HUMTRANS_LICENSE,
                }
            )
            if index % 10 == 0 or index == len(selected):
                print(json.dumps({"downloaded": index, "total": len(selected)}))

    manifest_path = root / "manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in manifest_records) + "\n",
        encoding="utf-8",
    )
    metadata = {
        "dataset": "HumTrans",
        "source": "https://huggingface.co/datasets/dadinghh2/HumTrans",
        "license": HUMTRANS_LICENSE,
        "commercialUseAllowed": False,
        "seed": seed,
        "performerSplits": DEFAULT_PERFORMER_SPLITS,
        "items": len(manifest_records),
        "notes": note_count,
        "pitchRange": [minimum_pitch, maximum_pitch],
        "timingLabels": "heuristic-filtered-corrected" if corrections is not None else "original-midi",
    }
    if corrections is not None:
        metadata["timingCorrection"] = {
            "source": "https://github.com/shubham-gupta-30/humming_transcription",
            "revision": correction_source_revision,
            "archives": correction_archives,
            "eligibleItems": len(corrections),
            "redistributed": False,
        }
    (root / "dataset-metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest_path
