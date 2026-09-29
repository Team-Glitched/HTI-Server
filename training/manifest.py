from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from training.schema import ManifestEntry, load_notes


@dataclass(frozen=True)
class ManifestReport:
    entries: tuple[ManifestEntry, ...]
    split_counts: dict[str, int]
    total_notes: int


def load_manifest(path: str | Path) -> list[ManifestEntry]:
    manifest_path = Path(path).resolve()
    entries: list[ManifestEntry] = []
    for line_number, raw_line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            payload = json.loads(line)
            entries.append(ManifestEntry.from_dict(payload, manifest_path.parent))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid manifest line {line_number}: {exc}") from exc
    if not entries:
        raise ValueError("manifest contains no entries")
    return entries


def validate_manifest(path: str | Path, source_type: str = "vocal") -> ManifestReport:
    entries = load_manifest(path)
    ids: set[str] = set()
    performers: dict[str, str] = {}
    split_counts = {"train": 0, "validation": 0, "test": 0}
    total_notes = 0

    for entry in entries:
        if entry.id in ids:
            raise ValueError(f"duplicate manifest id: {entry.id}")
        ids.add(entry.id)
        if entry.source_type != source_type:
            raise ValueError(
                f"entry {entry.id} has sourceType={entry.source_type}; expected {source_type}"
            )
        if not entry.audio_path.is_file():
            raise ValueError(f"audio does not exist for {entry.id}: {entry.audio_path}")
        if not entry.annotation_path.is_file():
            raise ValueError(f"annotation does not exist for {entry.id}: {entry.annotation_path}")
        previous_split = performers.setdefault(entry.performer_id, entry.split)
        if previous_split != entry.split:
            raise ValueError(
                f"performer {entry.performer_id} appears in both "
                f"{previous_split} and {entry.split}"
            )
        notes, _ = load_notes(entry.annotation_path)
        ordered = sorted(notes, key=lambda note: (note.start_seconds, note.end_seconds))
        for previous, current in zip(ordered, ordered[1:]):
            if current.start_seconds < previous.end_seconds - 1e-6:
                raise ValueError(f"overlapping vocal notes in {entry.annotation_path}")
        split_counts[entry.split] += 1
        total_notes += len(notes)

    missing_splits = [split for split, count in split_counts.items() if count == 0]
    if missing_splits:
        raise ValueError(f"manifest is missing required splits: {', '.join(missing_splits)}")
    return ManifestReport(tuple(entries), split_counts, total_notes)
