from __future__ import annotations

import json
import hashlib
import re
import shutil
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from training.audio import load_pcm16_wav, normalize_audio
from training.config import TrainingConfig
from training.features import log_mel_spectrogram
from training.labels import build_frame_targets
from training.schema import NoteLabel


REPOSITORY = "GTSinger/GTSinger"
REVISION = "4426c862beed558b7e1cb8a4dce7e8c0c83bb208"
LICENSE = "CC BY-NC-SA 4.0"
DEFAULT_SPEAKERS = (
    "Italian/IT-Bass-1",
    "Italian/IT-Bass-2",
    "Spanish/ES-Bass-1",
    "Korean/KO-Tenor-1",
)


def _request(url: str, attempts: int = 5) -> urllib.response.addinfourl:
    error: Exception | None = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "hti-midi-service/0.1"})
            # python.org macOS builds do not always inherit the system keychain.
            # Prefer certifi if available, then the normal trust store / OS bundle fallback.
            try:
                context = ssl.create_default_context()
                return urllib.request.urlopen(request, timeout=120, context=context)
            except urllib.error.URLError as exc:
                if "CERTIFICATE_VERIFY_FAILED" not in str(exc):
                    raise
                cafile: str | None = None
                try:
                    import certifi

                    cafile = certifi.where()
                except ImportError:
                    system_bundle = Path("/etc/ssl/cert.pem")
                    if system_bundle.is_file():
                        cafile = str(system_bundle)
                if not cafile:
                    raise
                context = ssl.create_default_context(cafile=cafile)
                return urllib.request.urlopen(request, timeout=120, context=context)
        except Exception as exc:  # pragma: no cover - network behavior is environment-specific
            error = exc
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
    raise RuntimeError(f"failed to download {url}: {error}")


def _tree_url(prefix: str) -> str:
    encoded = urllib.parse.quote(prefix, safe="/")
    return (
        f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/"
        f"{REVISION}/{encoded}?recursive=true&expand=false&limit=1000"
    )


def list_repository_files(prefix: str) -> list[dict[str, Any]]:
    url: str | None = _tree_url(prefix)
    records: list[dict[str, Any]] = []
    while url:
        with _request(url) as response:
            records.extend(json.load(response))
            link = response.headers.get("Link", "")
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = match.group(1) if match else None
    return [record for record in records if record.get("type") == "file"]


def _resolve_url(path: str) -> str:
    encoded = urllib.parse.quote(path, safe="/")
    return f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{encoded}"


def _download_json(path: str) -> list[dict[str, Any]]:
    with _request(_resolve_url(path)) as response:
        payload = json.load(response)
    if not isinstance(payload, list):
        raise ValueError(f"unexpected GTSinger annotation structure: {path}")
    return payload


def _download_file(path: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".download")
    with _request(_resolve_url(path)) as response, partial.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
    partial.replace(destination)
    return destination


def notes_from_annotation(payload: list[dict[str, Any]]) -> list[NoteLabel]:
    candidates: list[NoteLabel] = []
    seen: set[tuple[int, int, int]] = set()
    for word in payload:
        pitches = word.get("note", [])
        starts = word.get("note_start", [])
        ends = word.get("note_end", [])
        for pitch_value, start_value, end_value in zip(pitches, starts, ends):
            pitch = int(pitch_value)
            start = float(start_value)
            end = float(end_value)
            if pitch <= 0 or start < 0 or end <= start:
                continue
            key = (pitch, round(start * 10_000), round(end * 10_000))
            if key in seen:
                continue
            seen.add(key)
            candidates.append(NoteLabel(pitch, start, end))

    candidates.sort(key=lambda note: (note.start_seconds, note.end_seconds, note.pitch))
    repaired: list[NoteLabel] = []
    for note in candidates:
        if not repaired:
            repaired.append(note)
            continue
        previous = repaired[-1]
        if note.start_seconds >= previous.end_seconds - 1e-6:
            repaired.append(note)
            continue
        if note.pitch == previous.pitch:
            repaired[-1] = NoteLabel(
                previous.pitch,
                previous.start_seconds,
                max(previous.end_seconds, note.end_seconds),
            )
            continue
        clipped_start = previous.end_seconds
        if note.end_seconds - clipped_start >= 0.01:
            repaired.append(NoteLabel(note.pitch, clipped_start, note.end_seconds))
    return repaired


def _selection_metadata(payload: list[dict[str, Any]]) -> dict[str, Any] | None:
    notes = notes_from_annotation(payload)
    if not notes:
        return None
    pitches = np.asarray([note.pitch for note in notes], dtype=np.int64)
    ranges = {str(word.get("range", "")).lower() for word in payload}
    # The low-register filter is deliberately permissive for tenors while requiring
    # every selected phrase to expose the network to at least one note at G3 or below.
    if int(pitches.min()) > 55:
        return None
    return {
        "notes": notes,
        "minimumMidi": int(pitches.min()),
        "maximumMidi": int(pitches.max()),
        "medianMidi": float(np.median(pitches)),
        "declaredLowRange": "low" in ranges,
    }


def _speaker_id(prefix: str) -> str:
    return prefix.rsplit("/", 1)[-1]


def _candidate_annotations(prefix: str) -> list[str]:
    paths = [
        str(record["path"])
        for record in list_repository_files(prefix)
        if str(record.get("path", "")).endswith(".json")
        and "/Control_Group/" in str(record.get("path", ""))
    ]
    return sorted(paths)


def _select_candidates(
    prefix: str, max_per_performer: int, workers: int
) -> list[tuple[str, list[dict[str, Any]], dict[str, Any]]]:
    paths = _candidate_annotations(prefix)
    selected: list[tuple[str, list[dict[str, Any]], dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {executor.submit(_download_json, path): path for path in paths}
        for future in as_completed(futures):
            path = futures[future]
            payload = future.result()
            metadata = _selection_metadata(payload)
            if metadata is not None:
                selected.append((path, payload, metadata))
    selected.sort(
        key=lambda item: (
            not bool(item[2]["declaredLowRange"]),
            float(item[2]["medianMidi"]),
            item[0],
        )
    )
    if max_per_performer > 0:
        selected = selected[:max_per_performer]
    return selected


def _prepare_one(
    annotation_path: str,
    annotation: list[dict[str, Any]],
    metadata: dict[str, Any],
    target_dir: Path,
    config: TrainingConfig,
    performer_id: str,
) -> dict[str, Any]:
    relative_stem = annotation_path.removesuffix(".json")
    item_id = "gts_" + re.sub(r"[^A-Za-z0-9]+", "_", relative_stem).strip("_")
    if not relative_stem.isascii():
        suffix = hashlib.sha1(relative_stem.encode("utf-8")).hexdigest()[:12]
        item_id = f"{item_id}_{suffix}"
    example_path = target_dir / "examples" / f"{item_id}.npz"
    source_path = target_dir / "sources" / f"{item_id}.json"
    if example_path.is_file() and source_path.is_file():
        with np.load(example_path) as prepared:
            frames = int(len(prepared["features"]))
        source = json.loads(source_path.read_text(encoding="utf-8"))
        return {**source["indexRecord"], "frames": frames, "path": str(example_path)}

    work_dir = target_dir / ".work"
    wav_path = work_dir / f"{item_id}.source.wav"
    normalized_path = work_dir / f"{item_id}.wav"
    try:
        _download_file(relative_stem + ".wav", wav_path)
        normalize_audio(wav_path, normalized_path, config.sample_rate)
        samples, sample_rate = load_pcm16_wav(normalized_path)
        features = log_mel_spectrogram(samples, config)
        notes = [
            note
            for note in metadata["notes"]
            if config.midi_min <= note.pitch <= config.midi_max
            and note.start_seconds < len(samples) / sample_rate
        ]
        notes = [
            NoteLabel(
                note.pitch,
                note.start_seconds,
                min(note.end_seconds, len(samples) / sample_rate),
            )
            for note in notes
            if min(note.end_seconds, len(samples) / sample_rate) > note.start_seconds
        ]
        pitch, voiced, onset = build_frame_targets(notes, len(features), config)
        example_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            example_path,
            features=features,
            pitch=pitch,
            voiced=voiced,
            onset=onset,
        )
        sampling_weight = 2.0 if "Bass" in performer_id else 1.5
        record = {
            "id": item_id,
            "path": str(example_path),
            "split": "train",
            "sourceType": "vocal",
            "performerId": f"GTSinger-{performer_id}",
            "frames": int(len(features)),
            "durationSeconds": float(len(samples) / sample_rate),
            "samplingWeight": sampling_weight,
            "dataset": "GTSinger",
            "minimumMidi": metadata["minimumMidi"],
            "maximumMidi": metadata["maximumMidi"],
        }
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_text(
            json.dumps(
                {
                    "repository": REPOSITORY,
                    "revision": REVISION,
                    "sourceAnnotation": annotation_path,
                    "license": LICENSE,
                    "indexRecord": record,
                    "annotation": annotation,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return record
    finally:
        wav_path.unlink(missing_ok=True)
        normalized_path.unlink(missing_ok=True)


def prepare_gtsinger_low_dataset(
    output_dir: str | Path,
    config: TrainingConfig,
    speakers: Iterable[str] = DEFAULT_SPEAKERS,
    max_per_performer: int = 200,
    workers: int = 4,
) -> Path:
    target_dir = Path(output_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []
    for prefix in speakers:
        performer_id = _speaker_id(prefix)
        selected = _select_candidates(prefix, max_per_performer, workers)
        print(
            json.dumps(
                {"stage": "selected", "performer": performer_id, "examples": len(selected)},
                ensure_ascii=False,
            ),
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            futures = [
                executor.submit(
                    _prepare_one,
                    path,
                    payload,
                    metadata,
                    target_dir,
                    config,
                    performer_id,
                )
                for path, payload, metadata in selected
            ]
            completed = 0
            for future in as_completed(futures):
                all_records.append(future.result())
                completed += 1
                if completed % 25 == 0 or completed == len(futures):
                    print(
                        json.dumps(
                            {
                                "stage": "prepared",
                                "performer": performer_id,
                                "completed": completed,
                                "total": len(futures),
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )

    all_records.sort(key=lambda record: str(record["id"]))
    index_path = target_dir / "index.jsonl"
    with index_path.open("w", encoding="utf-8") as output:
        for record in all_records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    (target_dir / "config.json").write_text(
        json.dumps(config.as_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (target_dir / "dataset.json").write_text(
        json.dumps(
            {
                "dataset": "GTSinger low-register male subset",
                "repository": REPOSITORY,
                "revision": REVISION,
                "license": LICENSE,
                "speakers": list(speakers),
                "selection": "Control_Group phrases containing MIDI <= 55, low median first",
                "examples": len(all_records),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    shutil.rmtree(target_dir / ".work", ignore_errors=True)
    return index_path


def merge_training_indexes(
    base_index: str | Path,
    additional_indexes: Iterable[str | Path],
    output_path: str | Path,
) -> Path:
    sources = [Path(base_index).resolve(), *(Path(path).resolve() for path in additional_indexes)]
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source_number, source in enumerate(sources):
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if source_number and record["split"] != "train":
                continue
            record.setdefault("distillationWeight", 0.0 if source_number else 1.0)
            item_id = str(record["id"])
            if item_id in seen:
                raise ValueError(f"duplicate prepared id: {item_id}")
            seen.add(item_id)
            path = Path(str(record["path"]))
            record["path"] = str(path if path.is_absolute() else (source.parent / path).resolve())
            records.append(record)
    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    return destination
