"""Download, octave-align, and partition multi-corpus singing/humming datasets."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
import ssl
import struct
import tarfile
from typing import Any
import urllib.request
import wave
import zipfile

import certifi
import numpy as np
import requests
import torch

from app.infrastructure.acoustic_pitch_refiner import extract_normalized_acoustic_tracks
from app.infrastructure.humming_input import normalize_quiet_humming
from training.audio import load_pcm16_wav, normalize_audio
from training.config import TrainingConfig
from training.features import log_mel_spectrogram
from training.gtsinger import (
    _candidate_annotations,
    _download_file as gts_download_file,
    _download_json as gts_download_json,
    _speaker_id as gts_speaker_id,
    notes_from_annotation as gts_notes_from_annotation,
)
from training.humtrans import (
    HUMTRANS_LICENSE,
    HUMTRANS_MIDI_URL,
    HUMTRANS_SPLIT_URL,
    HUMTRANS_WAV_URL,
    _load_corrected_intervals,
)
from training.labels import build_frame_targets
from training.mir_qbsh import (
    ARCHIVE_SHA256 as MIR_ARCHIVE_SHA256,
    PITCH_FRAME_SECONDS as MIR_PITCH_FRAME_SECONDS,
    _load_pcm8_wav as mir_load_pcm8_wav,
    _performer_and_id as mir_performer_and_id,
    frame_targets_from_pitch_vector as mir_frame_targets,
    read_pitch_vector,
)
from training.schema import NoteLabel

MIR_TAR_URL = "https://media.githubusercontent.com/media/JimmeDon/MIR-QBSH/main/MIR-QBSH-corpus.tar.gz"
SHUBHAM_FILTERED_URLS = {
    "filtered_train.zip": "https://raw.githubusercontent.com/shubham-gupta-30/humming_transcription/main/heurestic_filtered_onsets_offsets/filtered_train.zip",
    "filtered_valid.zip": "https://raw.githubusercontent.com/shubham-gupta-30/humming_transcription/main/heurestic_filtered_onsets_offsets/filtered_valid.zip",
    "filtered_test.zip": "https://raw.githubusercontent.com/shubham-gupta-30/humming_transcription/main/heurestic_filtered_onsets_offsets/filtered_test.zip",
}

GTSINGER_UNSEEN_TEST_SPEAKERS = (
    "German/DE-Tenor-1",
    "Russian/RU-Alto-1",
    "Italian/IT-Bass-2",
)
GTSINGER_TRAIN_VAL_SPEAKERS = (
    "Korean/KO-Tenor-1",
    "Korean/KO-Soprano-1",
    "Korean/KO-Soprano-2",
    "English/EN-Tenor-1",
    "English/EN-Alto-1",
    "Italian/IT-Bass-1",
    "Spanish/ES-Bass-1",
)


def _ssl_context() -> ssl.SSLContext:
    return ssl.create_default_context(cafile=certifi.where())


def _stable_unit_hash(text: str) -> float:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def _write_pcm16_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    int16 = np.rint(pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(int16.tobytes())


def _download_binary(url: str, destination: Path) -> Path:
    if destination.is_file() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "hti-midi-service/0.1"})
    with urllib.request.urlopen(req, context=_ssl_context(), timeout=180) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    tmp.replace(destination)
    return destination


def _read_vlq(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    while True:
        b = buf[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            return val, pos


def parse_smf_raw_notes(midi_bytes: bytes) -> list[NoteLabel]:
    """Parse SMF Type-0/Type-1 bytes into NoteLabel list matching mido timing."""
    if midi_bytes[:4] != b"MThd":
        raise ValueError("invalid MIDI header")
    hdr_len, _fmt, ntracks, division = struct.unpack(">IHHH", midi_bytes[4:14])
    if division & 0x8000:
        raise ValueError("SMPTE MIDI timing is not supported")
    pos = 8 + hdr_len
    events: list[tuple[int, int, str, int, int]] = []
    order = 0
    for _ in range(ntracks):
        if midi_bytes[pos : pos + 4] != b"MTrk":
            raise ValueError("invalid MIDI track chunk")
        trk_len = struct.unpack(">I", midi_bytes[pos + 4 : pos + 8])[0]
        pos += 8
        end = pos + trk_len
        tick = 0
        running = 0
        while pos < end:
            dt, pos = _read_vlq(midi_bytes, pos)
            tick += dt
            b = midi_bytes[pos]
            if b & 0x80:
                status = b
                pos += 1
                if status < 0xF0:
                    running = status
            else:
                status = running
            if status == 0xFF:
                mtype = midi_bytes[pos]
                pos += 1
                mlen, pos = _read_vlq(midi_bytes, pos)
                mdata = midi_bytes[pos : pos + mlen]
                pos += mlen
                if mtype == 0x51 and mlen == 3:
                    events.append((tick, order, "tempo", int.from_bytes(mdata, "big"), 0))
                    order += 1
            elif status in (0xF0, 0xF7):
                slen, pos = _read_vlq(midi_bytes, pos)
                pos += slen
            else:
                hi = status & 0xF0
                if hi in (0xC0, 0xD0):
                    pos += 1
                else:
                    d1, d2 = midi_bytes[pos], midi_bytes[pos + 1]
                    pos += 2
                    if hi == 0x90 and d2 > 0:
                        events.append((tick, order, "on", d1, d2))
                        order += 1
                    elif hi in (0x80, 0x90):
                        events.append((tick, order, "off", d1, 0))
                        order += 1
        pos = end
    events.sort(key=lambda x: (x[0], x[1]))
    tempo = 500_000
    cur_tick = 0
    cur_sec = 0.0
    active: dict[int, tuple[float, int]] = {}
    notes: list[NoteLabel] = []
    for tick, _, kind, a, b in events:
        dt = tick - cur_tick
        if dt > 0:
            cur_sec += (dt * tempo) / (division * 1_000_000.0)
            cur_tick = tick
        if kind == "tempo":
            tempo = a
        elif kind == "on":
            if a in active:
                st, vel = active.pop(a)
                if cur_sec > st:
                    notes.append(NoteLabel(a, st, cur_sec, vel))
            active[a] = (cur_sec, b)
        elif kind == "off" and a in active:
            st, vel = active.pop(a)
            if cur_sec > st:
                notes.append(NoteLabel(a, st, cur_sec, vel))
    for pitch, (st, vel) in active.items():
        if cur_sec > st:
            notes.append(NoteLabel(pitch, st, cur_sec, vel))
    notes.sort(key=lambda item: (item.start_seconds, item.pitch))
    return notes


class SeekableHTTPRangeReader(io.RawIOBase):
    """Buffered HTTP Range reader for streaming individual ZIP entries."""

    def __init__(
        self,
        url: str,
        *,
        chunk_size: int = 1024 * 1024,
        seed_size: int | None = None,
        resolved_url: str | None = None,
        shared_cache: dict[int, bytes] | None = None,
    ) -> None:
        self.url = url
        self.session = requests.Session()
        self.session.verify = certifi.where()
        self.session.headers.update({"User-Agent": "hti-midi-service/0.1"})
        if seed_size is not None and resolved_url is not None:
            self.size = seed_size
            self.resolved_url = resolved_url
        else:
            head = self.session.head(url, allow_redirects=True, timeout=30)
            head.raise_for_status()
            self.resolved_url = head.url
            self.size = int(head.headers["Content-Length"])
        self.pos = 0
        self.chunk_size = chunk_size
        self.cache: dict[int, bytes] = dict(shared_cache) if shared_cache else {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = max(0, offset)
        elif whence == io.SEEK_CUR:
            self.pos = max(0, self.pos + offset)
        elif whence == io.SEEK_END:
            self.pos = max(0, self.size + offset)
        else:
            raise ValueError(f"unsupported whence: {whence}")
        return self.pos

    def tell(self) -> int:
        return self.pos

    def _get_range(self, start: int, end: int) -> bytes:
        for attempt in range(4):
            try:
                resp = self.session.get(
                    self.resolved_url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=60,
                )
                if resp.status_code not in (200, 206):
                    resp.raise_for_status()
                return resp.content
            except Exception:
                if attempt == 3:
                    raise
        return b""

    def readinto(self, b) -> int:
        if self.pos >= self.size:
            return 0
        n = min(len(b), self.size - self.pos)
        if n > self.chunk_size // 2:
            data = self._get_range(self.pos, self.pos + n - 1)
            m = min(len(data), n)
            b[:m] = data[:m]
            self.pos += m
            return m
        out = bytearray()
        cur = self.pos
        rem = n
        while rem > 0:
            blk = cur // self.chunk_size
            if blk not in self.cache:
                s = blk * self.chunk_size
                e = min(self.size - 1, s + self.chunk_size - 1)
                self.cache[blk] = self._get_range(s, e)
                if len(self.cache) > 24:
                    oldest = next(iter(self.cache))
                    if oldest != blk:
                        del self.cache[oldest]
            buf = self.cache[blk]
            off = cur - blk * self.chunk_size
            take = min(rem, len(buf) - off)
            if take <= 0:
                break
            out.extend(buf[off : off + take])
            cur += take
            rem -= take
        b[: len(out)] = out
        self.pos += len(out)
        return len(out)


def pv_to_notes(
    pitch_vector: np.ndarray,
    frame_seconds: float = MIR_PITCH_FRAME_SECONDS,
    min_note_frames: int = 3,
) -> list[NoteLabel]:
    """Convert 32 ms MIR-QBSH pitch vectors into clean discrete note intervals."""
    pv = np.asarray(pitch_vector, dtype=np.float32).copy()
    n = len(pv)
    if n < min_note_frames:
        return []
    # Fill isolated 1-frame unvoiced dropouts inside continuous humming.
    for i in range(1, n - 1):
        if pv[i] <= 0.0 and pv[i - 1] > 0.0 and pv[i + 1] > 0.0 and abs(pv[i - 1] - pv[i + 1]) <= 1.5:
            pv[i] = 0.5 * (pv[i - 1] + pv[i + 1])
    # Median smooth voiced regions with radius 1 to suppress 1-frame vibrato crossings.
    q = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if pv[i] <= 0.0:
            continue
        win = pv[max(0, i - 1) : min(n, i + 2)]
        win = win[win > 0.0]
        q[i] = int(round(float(np.median(win))))

    runs: list[list[int]] = []
    i = 0
    while i < n:
        if q[i] <= 0:
            i += 1
            continue
        j = i + 1
        while j < n and q[j] == q[i]:
            j += 1
        runs.append([i, j, int(q[i])])
        i = j

    # Absorb 1-frame boundary transition glitches between adjacent notes.
    cleaned: list[list[int]] = []
    for r in runs:
        if (r[1] - r[0]) < 2 and cleaned and r[0] == cleaned[-1][1] and abs(r[2] - cleaned[-1][2]) <= 3:
            cleaned[-1][1] = r[1]
        elif cleaned and (cleaned[-1][1] - cleaned[-1][0]) < 2 and r[0] == cleaned[-1][1] and abs(r[2] - cleaned[-1][2]) <= 3:
            cleaned[-1][2] = r[2]
            cleaned[-1][1] = r[1]
        else:
            cleaned.append(r)

    notes: list[NoteLabel] = []
    for s_idx, e_idx, midi_p in cleaned:
        if (e_idx - s_idx) >= min_note_frames and 30 <= midi_p <= 90:
            notes.append(NoteLabel(midi_p, s_idx * frame_seconds, e_idx * frame_seconds))
    return notes


def _continuous_pitch_from_notes(
    notes: list[NoteLabel],
    frame_count: int,
    config: TrainingConfig,
) -> np.ndarray:
    times = np.arange(frame_count, dtype=np.float64) * config.hop_length / config.sample_rate
    cont = np.full(frame_count, np.nan, dtype=np.float32)
    for note in notes:
        if not (config.midi_min <= note.pitch <= config.midi_max):
            continue
        fa = int(np.searchsorted(times, note.start_seconds, side="left"))
        fb = int(np.searchsorted(times, note.end_seconds, side="left"))
        if fb - fa >= 3:
            cont[fa + 1 : fb - 1] = float(note.pitch)
        elif fb > fa:
            cont[fa:fb] = float(note.pitch)
    return cont


def _clip_notes_to_duration(
    notes: list[NoteLabel],
    duration: float,
    config: TrainingConfig,
) -> list[NoteLabel]:
    frame_seconds = config.hop_length / config.sample_rate
    ordered = sorted(notes, key=lambda n: (n.start_seconds, n.pitch))
    out: list[NoteLabel] = []
    prev_end_frame = 0
    for note in ordered:
        if not (config.midi_min <= note.pitch <= config.midi_max):
            continue
        s = max(0.0, float(note.start_seconds))
        e = min(float(duration), float(note.end_seconds))
        if e - s < 0.02:
            continue
        fa = max(prev_end_frame, int(round(s / frame_seconds)))
        fb = max(fa + 1, int(round(e / frame_seconds)))
        adj_s = max(s, fa * frame_seconds)
        adj_e = min(float(duration), max(adj_s + frame_seconds * 0.6, e))
        if int(round(adj_s / frame_seconds)) < prev_end_frame:
            adj_s = prev_end_frame * frame_seconds
        if adj_e - adj_s < 0.015:
            continue
        fa_f = int(round(adj_s / frame_seconds))
        fb_f = max(fa_f + 1, int(round(adj_e / frame_seconds)))
        prev_end_frame = fb_f
        out.append(NoteLabel(int(note.pitch), adj_s, adj_e, note.velocity))
    return out


def _save_packed_shard(
    items: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    out_path: Path,
) -> list[dict[str, Any]]:
    """Save a split into one compressed float16/int16/uint8 shard and stamp shard metadata."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items.sort(key=lambda pair: str(pair[0]["id"]))
    records: list[dict[str, Any]] = []
    feats_list, pitch_list, voiced_list, onset_list, cont_list, ids = [], [], [], [], [], []
    offsets = [0]
    for rec, f, p, v, o, c in items:
        f16 = np.asarray(f, dtype=np.float16)
        feats_list.append(f16)
        pitch_list.append(np.asarray(p, dtype=np.int16))
        voiced_list.append(np.asarray(v, dtype=np.uint8))
        onset_list.append(np.asarray(o, dtype=np.uint8))
        cont_list.append(np.asarray(c, dtype=np.float16))
        ids.append(str(rec["id"]))
        r_copy = dict(rec)
        r_copy["shard"] = str(out_path)
        r_copy["shardIndex"] = len(ids) - 1
        r_copy.pop("path", None)
        records.append(r_copy)
        offsets.append(offsets[-1] + len(f16))
    if ids:
        np.savez_compressed(
            out_path,
            features=np.concatenate(feats_list, axis=0),
            pitch=np.concatenate(pitch_list, axis=0),
            voiced=np.concatenate(voiced_list, axis=0),
            onset=np.concatenate(onset_list, axis=0),
            pitch_cont=np.concatenate(cont_list, axis=0),
            offsets=np.asarray(offsets, dtype=np.int64),
            ids=np.asarray(ids, dtype="<U64"),
        )
        print(
            f"[Shard] {out_path.name}: {len(ids)} clips, {offsets[-1]} frames, "
            f"{out_path.stat().st_size / (1024 * 1024):.1f} MB",
            flush=True,
        )
    return records


def prepare_mir_qbsh_multicorpus(
    ext_root: Path,
    config: TrainingConfig,
    *,
    max_train: int = 1200,
    workers: int = 8,
    seed: int = 20261117,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Prepare song-disjoint and singer-disjoint MIR-QBSH train/val/unseen_test sets."""
    out_cache = ext_root / "cache" / "mir-qbsh" / "examples"
    eval_val_dir = ext_root / "eval_sets" / "mir_qbsh_val"
    eval_test_dir = ext_root / "eval_sets" / "mir_qbsh_unseen_test"
    manifest_cache = ext_root / "manifests" / "mir_qbsh.json"
    if manifest_cache.is_file():
        payload = json.loads(manifest_cache.read_text(encoding="utf-8"))
        if payload.get("counts", {}).get("train", 0) >= 800 and eval_test_dir.is_dir():
            return payload["train"], payload["val"], payload["unseen_test"]

    work_dir = ext_root / ".work" / "mir_qbsh"
    raw_dir = work_dir / "extracted"
    if not (raw_dir / "waveFile").is_dir():
        archive = _download_binary(MIR_TAR_URL, work_dir / "MIR-QBSH-corpus.tar.gz")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != MIR_ARCHIVE_SHA256:
            raise ValueError(f"MIR-QBSH SHA256 mismatch: {digest}")
        raw_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(raw_dir, filter="data")
        archive.unlink(missing_ok=True)

    root = raw_dir
    if not (root / "waveFile").is_dir():
        candidates = list(raw_dir.glob("*/waveFile"))
        if candidates:
            root = candidates[0].parent

    all_pvs = sorted((root / "waveFile").rglob("*.pv"))
    all_songs = sorted({p.stem for p in all_pvs})
    test_songs = set(all_songs[4::5][:10])
    remaining = [s for s in all_songs if s not in test_songs]
    val_songs = set(remaining[2::5][:6])
    train_songs = set(remaining) - val_songs

    train_cands: list[tuple[Path, str, str, float, float]] = []
    val_cands: list[tuple[Path, str, str, float, float]] = []
    test_cands: list[tuple[Path, str, str, float, float]] = []

    for pv_path in all_pvs:
        wav_path = pv_path.with_suffix(".wav")
        if not wav_path.is_file():
            continue
        pv = read_pitch_vector(pv_path)
        voiced = pv[pv > 0.0]
        if len(voiced) < 20:
            continue
        vfrac = float(len(voiced) / len(pv))
        med = float(np.median(voiced))
        if vfrac < 0.35 or not (36.0 <= med <= 78.0):
            continue
        performer, item_id = mir_performer_and_id(root, pv_path)
        song_id = pv_path.stem
        h = _stable_unit_hash(f"mir_perf:{performer}")
        if h < 0.18:
            if song_id in test_songs:
                test_cands.append((pv_path, performer, item_id, med, vfrac))
        elif h < 0.30:
            if song_id in val_songs:
                val_cands.append((pv_path, performer, item_id, med, vfrac))
        else:
            if song_id in train_songs:
                train_cands.append((pv_path, performer, item_id, med, vfrac))

    # Stratified register selection across train candidates up to max_train
    rng = random.Random(seed)
    buckets: dict[int, list[tuple[Path, str, str, float, float]]] = defaultdict(list)
    for c in train_cands:
        med = c[3]
        b = 0 if med < 49.0 else (1 if med < 55.0 else (2 if med < 61.0 else 3))
        buckets[b].append(c)
    selected_train: list[tuple[Path, str, str, float, float]] = []
    per_bucket = max_train // 4
    leftovers: list[tuple[Path, str, str, float, float]] = []
    for b in range(4):
        items = list(buckets[b])
        rng.shuffle(items)
        selected_train.extend(items[:per_bucket])
        leftovers.extend(items[per_bucket:])
    if len(selected_train) < max_train and leftovers:
        rng.shuffle(leftovers)
        selected_train.extend(leftovers[: max_train - len(selected_train)])

    def _build_item(
        cand: tuple[Path, str, str, float, float],
        split_name: str,
        eval_dir: Path | None,
    ) -> dict[str, Any]:
        pv_path, performer, item_id, med, vfrac = cand
        wav_path = pv_path.with_suffix(".wav")
        npz_path = out_cache / f"{item_id}.npz"
        samples, dur = mir_load_pcm8_wav(wav_path, config.sample_rate)
        pv = read_pitch_vector(pv_path)
        if npz_path.is_file():
            with np.load(npz_path) as d:
                n_frames = int(len(d["features"]))
        else:
            feat_samples = normalize_quiet_humming(samples, config.sample_rate)
            feats = log_mel_spectrogram(feat_samples, config)
            n_frames = len(feats)
            pitch, voiced, onset = mir_frame_targets(pv, n_frames, config)
            # Interpolate .pv vector onto log-mel frames cleanly for soft targets.
            times = np.arange(n_frames, dtype=np.float64) * config.hop_length / config.sample_rate
            src_idx = np.clip(np.floor(times / MIR_PITCH_FRAME_SECONDS).astype(np.int64), 0, len(pv) - 1)
            raw_cont = pv[src_idx].astype(np.float32)
            pitch_cont = np.where((voiced > 0.5) & (raw_cont > 0.0), raw_cont, np.nan).astype(np.float32)
            npz_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                npz_path,
                features=feats,
                pitch=pitch,
                voiced=voiced,
                onset=onset,
                pitch_cont=pitch_cont,
            )

        rec: dict[str, Any] = {
            "id": item_id,
            "path": str(npz_path),
            "split": split_name,
            "sourceType": "vocal",
            "dataset": "MIR-QBSH",
            "performerId": f"MIR-QBSH-{performer}",
            "songId": pv_path.stem,
            "frames": n_frames,
            "durationSeconds": float(dur),
            "medianMidi": float(med),
            "voicedFraction": float(vfrac),
            "samplingWeight": 1.25 if med < 55.0 else 1.0,
        }
        if eval_dir is not None:
            wav_out = eval_dir / "audio" / f"{item_id}.wav"
            ann_out = eval_dir / "annotations" / f"{item_id}.json"
            _write_pcm16_wav(wav_out, samples, config.sample_rate)
            notes = pv_to_notes(pv)
            ann_payload = {
                "id": item_id,
                "dataset": "MIR-QBSH",
                "performerId": f"MIR-QBSH-{performer}",
                "songId": pv_path.stem,
                "durationSeconds": float(dur),
                "pvFrameSeconds": MIR_PITCH_FRAME_SECONDS,
                "pvVector": [round(float(x), 3) for x in pv.tolist()],
                "notes": [
                    {
                        "pitch": int(n.pitch),
                        "startSeconds": round(float(n.start_seconds), 4),
                        "endSeconds": round(float(n.end_seconds), 4),
                        "velocity": 100,
                    }
                    for n in notes
                ],
            }
            ann_out.parent.mkdir(parents=True, exist_ok=True)
            ann_out.write_text(json.dumps(ann_payload, ensure_ascii=False) + "\n", encoding="utf-8")
            rec["audioPath"] = str(wav_out)
            rec["annotationPath"] = str(ann_out)
        return rec

    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    test_recs: list[dict[str, Any]] = []
    jobs = (
        [(c, "train", None) for c in selected_train]
        + [(c, "validation", eval_val_dir) for c in val_cands]
        + [(c, "test", eval_test_dir) for c in test_cands]
    )
    # Preload cached PESTO checkpoint on main thread before multithreaded extraction.
    warm = np.zeros(config.hop_length * 12, dtype=np.float32)
    extract_normalized_acoustic_tracks(warm, config.sample_rate, 12, config, device="cpu")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_build_item, c, sp, ed) for c, sp, ed in jobs]
        for fut in as_completed(futs):
            rec = fut.result()
            if rec["split"] == "train":
                train_recs.append(rec)
            elif rec["split"] == "validation":
                val_recs.append(rec)
            else:
                test_recs.append(rec)

    train_recs.sort(key=lambda r: r["id"])
    val_recs.sort(key=lambda r: r["id"])
    test_recs.sort(key=lambda r: r["id"])

    shutil.rmtree(work_dir, ignore_errors=True)
    summary = {
        "counts": {"train": len(train_recs), "val": len(val_recs), "unseen_test": len(test_recs)},
        "train": train_recs,
        "val": val_recs,
        "unseen_test": test_recs,
    }
    manifest_cache.parent.mkdir(parents=True, exist_ok=True)
    manifest_cache.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[MIR-QBSH] train={len(train_recs)} val={len(val_recs)} unseen_test={len(test_recs)}", flush=True)
    return train_recs, val_recs, test_recs


def _gts_song_key(path: str) -> str:
    parts = path.split("/")
    return parts[-3] if len(parts) >= 4 else path


def prepare_gtsinger_multicorpus(
    ext_root: Path,
    config: TrainingConfig,
    *,
    max_per_train_speaker: int = 50,
    max_per_test_speaker: int = 25,
    workers: int = 6,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Prepare multi-language GTSinger natural singing (strictly unseen test singers & songs)."""
    shards_dir = ext_root / "shards"
    eval_test_dir = ext_root / "eval_sets" / "gtsinger_unseen_test"
    manifest_cache = ext_root / "manifests" / "gtsinger.json"
    if manifest_cache.is_file():
        payload = json.loads(manifest_cache.read_text(encoding="utf-8"))
        if payload.get("counts", {}).get("train", 0) >= 200 and eval_test_dir.is_dir():
            return payload["train"], payload["val"], payload["unseen_test"]

    work_dir = ext_root / ".work" / "gtsinger"
    work_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, str, str, Path | None]] = []

    for prefix in GTSINGER_TRAIN_VAL_SPEAKERS:
        sp = gts_speaker_id(prefix)
        paths = _candidate_annotations(prefix)
        by_song: dict[str, list[str]] = defaultdict(list)
        for p in paths:
            by_song[_gts_song_key(p)].append(p)
        songs = sorted(by_song)
        n_val_songs = max(1, min(2, len(songs) // 5))
        val_song_set = set(songs[-n_val_songs:])
        t_list = [p for s in songs if s not in val_song_set for p in by_song[s]]
        v_list = [p for s in songs if s in val_song_set for p in by_song[s]]
        for p in t_list[:max_per_train_speaker]:
            jobs.append((p, sp, "train", None))
        for p in v_list[:7]:
            jobs.append((p, sp, "validation", None))

    for prefix in GTSINGER_UNSEEN_TEST_SPEAKERS:
        sp = gts_speaker_id(prefix)
        paths = _candidate_annotations(prefix)
        by_song: dict[str, list[str]] = defaultdict(list)
        for p in paths:
            by_song[_gts_song_key(p)].append(p)
        selected_test: list[str] = []
        # Take evenly across songs to span diverse keys and tempos.
        song_lists = [by_song[s] for s in sorted(by_song)]
        idx = 0
        while len(selected_test) < max_per_test_speaker:
            progressed = False
            for sl in song_lists:
                if idx < len(sl):
                    selected_test.append(sl[idx])
                    progressed = True
                    if len(selected_test) >= max_per_test_speaker:
                        break
            if not progressed:
                break
            idx += 1
        for p in selected_test:
            jobs.append((p, sp, "test", eval_test_dir))

    def _process_gts(
        job: tuple[str, str, str, Path | None],
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        ann_path, sp, split_name, eval_dir = job
        stem = ann_path.removesuffix(".json")
        h = hashlib.sha1(stem.encode("utf-8")).hexdigest()[:12]
        item_id = f"gts_{sp}_{h}"
        payload = gts_download_json(ann_path)
        raw_notes = gts_notes_from_annotation(payload)
        if not raw_notes:
            return None

        src_wav = work_dir / f"{item_id}.src.wav"
        norm_wav = work_dir / f"{item_id}.norm.wav"
        try:
            gts_download_file(stem + ".wav", src_wav)
            normalize_audio(src_wav, norm_wav, config.sample_rate)
            samples, sr = load_pcm16_wav(norm_wav)
            dur = len(samples) / sr
            notes = _clip_notes_to_duration(raw_notes, dur, config)
            if len(notes) < 2:
                return None
            feat_samples = normalize_quiet_humming(samples, sr)
            feats = log_mel_spectrogram(feat_samples, config)
            n_frames = len(feats)
            pitch, voiced, onset = build_frame_targets(notes, n_frames, config)
            if int(np.sum(voiced > 0.5)) < 20:
                return None
            pitch_cont = _continuous_pitch_from_notes(notes, n_frames, config)
            med = float(np.median([n.pitch for n in notes]))
            rec: dict[str, Any] = {
                "id": item_id,
                "split": split_name,
                "sourceType": "vocal",
                "dataset": "GTSinger",
                "performerId": f"GTSinger-{sp}",
                "songId": _gts_song_key(ann_path),
                "frames": n_frames,
                "durationSeconds": float(dur),
                "medianMidi": float(med),
                "samplingWeight": 1.15 if "Bass" in sp or "Tenor" in sp else 1.0,
            }
            if eval_dir is not None:
                wav_out = eval_dir / "audio" / f"{item_id}.wav"
                ann_out = eval_dir / "annotations" / f"{item_id}.json"
                _write_pcm16_wav(wav_out, samples, sr)
                ann_out.parent.mkdir(parents=True, exist_ok=True)
                ann_out.write_text(
                    json.dumps(
                        {
                            "id": item_id,
                            "dataset": "GTSinger",
                            "performerId": f"GTSinger-{sp}",
                            "songId": _gts_song_key(ann_path),
                            "durationSeconds": float(dur),
                            "notes": [
                                {
                                    "pitch": int(n.pitch),
                                    "startSeconds": round(float(n.start_seconds), 4),
                                    "endSeconds": round(float(n.end_seconds), 4),
                                    "velocity": 100,
                                }
                                for n in notes
                            ],
                        },
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                rec["audioPath"] = str(wav_out)
                rec["annotationPath"] = str(ann_out)
            return rec, feats, pitch, voiced, onset, pitch_cont
        finally:
            src_wav.unlink(missing_ok=True)
            norm_wav.unlink(missing_ok=True)

    train_items: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    val_items: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    test_items: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_process_gts, job) for job in jobs]
        for done, fut in enumerate(as_completed(futs), 1):
            item = fut.result()
            if item is None:
                continue
            sp_name = item[0]["split"]
            if sp_name == "train":
                train_items.append(item)
            elif sp_name == "validation":
                val_items.append(item)
            else:
                test_items.append(item)
            if done % 50 == 0 or done == len(futs):
                print(f"[GTSinger] processed {done}/{len(futs)}", flush=True)

    train_recs = _save_packed_shard(train_items, shards_dir / "gtsinger_train.npz")
    val_recs = _save_packed_shard(val_items, shards_dir / "gtsinger_val.npz")
    test_recs = _save_packed_shard(test_items, shards_dir / "gtsinger_test.npz")
    shutil.rmtree(work_dir, ignore_errors=True)
    summary = {
        "counts": {"train": len(train_recs), "val": len(val_recs), "unseen_test": len(test_recs)},
        "train": train_recs,
        "val": val_recs,
        "unseen_test": test_recs,
    }
    manifest_cache.parent.mkdir(parents=True, exist_ok=True)
    manifest_cache.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[GTSinger] train={len(train_recs)} val={len(val_recs)} unseen_test={len(test_recs)}", flush=True)
    return train_recs, val_recs, test_recs


def _align_humtrans_notes_by_acoustics(
    raw_notes: list[NoteLabel],
    samples: np.ndarray,
    sample_rate: int,
    config: TrainingConfig,
) -> tuple[list[NoteLabel], np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float, float, np.ndarray] | None:
    """Fix HumTrans +12st male octave label errors using YIN+PESTO physical agreement."""
    duration = len(samples) / sample_rate
    if duration < 1.2 or not raw_notes:
        return None
    feat_samples = normalize_quiet_humming(samples, sample_rate)
    feats = log_mel_spectrogram(feat_samples, config)
    n_frames = len(feats)
    if n_frames < 20:
        return None

    yin_m, yin_c, pes_m, pes_c = extract_normalized_acoustic_tracks(
        feat_samples, sample_rate, n_frames, config, device="cpu"
    )
    ac_ok = (
        np.isfinite(pes_m)
        & np.isfinite(yin_m)
        & (pes_c >= 0.60)
        & (yin_c >= 0.72)
        & (np.abs(pes_m - yin_m) <= 1.25)
    )
    ac_m = 0.55 * pes_m + 0.45 * yin_m

    clipped = _clip_notes_to_duration(raw_notes, duration, TrainingConfig(**{**config.as_dict(), "midi_min": 24, "midi_max": 96}))
    if not clipped:
        return None

    # Compare original labels vs acoustic F0 on voiced interiors.
    wide_cfg = TrainingConfig(**{**config.as_dict(), "midi_min": 24, "midi_max": 96})
    p_wide, v_wide, _ = build_frame_targets(clipped, n_frames, wide_cfg)
    both = ac_ok & (v_wide > 0.5) & (p_wide >= 0)
    if int(np.sum(both)) < 16:
        return None
    lbl_midi = p_wide[both].astype(np.float32) + 24.0
    diff = lbl_midi - ac_m[both]
    med_diff = float(np.median(diff))
    oct_shift = -12 * int(round(med_diff / 12.0))
    err_before = float(np.median(np.abs(diff)))
    err_after = float(np.median(np.abs(diff + oct_shift)))
    if oct_shift != 0 and (err_before - err_after >= 5.5 or err_after <= 1.6):
        shifted_notes = [
            NoteLabel(n.pitch + oct_shift, n.start_seconds, n.end_seconds, n.velocity)
            for n in clipped
        ]
    else:
        oct_shift = 0
        shifted_notes = clipped

    final_notes = _clip_notes_to_duration(shifted_notes, duration, config)
    if len(final_notes) < 2:
        return None
    pitch, voiced, onset = build_frame_targets(final_notes, n_frames, config)
    valid = ac_ok & (voiced > 0.5) & (pitch >= 0)
    if int(np.sum(valid)) < 15:
        return None
    final_lbl = pitch[valid].astype(np.float32) + float(config.midi_min)
    final_err = np.abs(final_lbl - ac_m[valid])
    med_err = float(np.median(final_err))
    within_2st = float(np.mean(final_err <= 2.0))
    if med_err > 1.85 or within_2st < 0.52:
        return None

    pitch_cont = _continuous_pitch_from_notes(final_notes, n_frames, config)
    use_ac = valid & (np.abs(ac_m - (pitch.astype(np.float32) + config.midi_min)) <= 0.70)
    pitch_cont = np.where(use_ac & np.isfinite(pitch_cont), ac_m, pitch_cont).astype(np.float32)
    return final_notes, feats, pitch, voiced, onset, oct_shift, med_err, within_2st, pitch_cont


def prepare_humtrans_multicorpus(
    ext_root: Path,
    local_humtrans_dir: Path,
    config: TrainingConfig,
    *,
    max_new_train: int = 550,
    max_val: int = 50,
    max_unseen_test: int = 80,
    workers: int = 6,
    seed: int = 20261117,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Expand HumTrans across 250+ unseen songs with YIN+PESTO octave correction."""
    shards_dir = ext_root / "shards"
    eval_test_dir = ext_root / "eval_sets" / "humtrans_unseen_test"
    manifest_cache = ext_root / "manifests" / "humtrans.json"
    if manifest_cache.is_file():
        payload = json.loads(manifest_cache.read_text(encoding="utf-8"))
        if payload.get("counts", {}).get("train", 0) >= 500 and eval_test_dir.is_dir():
            return payload["train"], payload["val"], payload["unseen_test"]

    work_dir = ext_root / ".work" / "humtrans"
    meta_dir = work_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load metadata archives (all_midi.zip, train_valid_test_keys.json, filtered_*.zip)
    midi_zip_path = _download_binary(HUMTRANS_MIDI_URL, meta_dir / "all_midi.zip")
    splits_path = _download_binary(HUMTRANS_SPLIT_URL, meta_dir / "train_valid_test_keys.json")
    official_splits = json.loads(splits_path.read_text(encoding="utf-8"))
    official_keys = {k for vs in official_splits.values() for k in vs}
    for fname, furl in SHUBHAM_FILTERED_URLS.items():
        _download_binary(furl, meta_dir / fname)
    corrections, _ = _load_corrected_intervals(meta_dir)

    # Collect existing expanded-corrected & dev-speakers holdout song IDs to ensure 0 leakage.
    local_expanded = local_humtrans_dir / "expanded-corrected"
    local_dev = local_humtrans_dir / "dev-speakers"
    reserved_eval_songs: set[str] = set()
    existing_train_rows: list[dict[str, Any]] = []
    for root_dir in (local_expanded, local_dev):
        mfile = root_dir / "manifest.jsonl"
        if not mfile.is_file():
            continue
        for line in mfile.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            song_id = row["id"].split("_")[1]
            if row["split"] in {"validation", "test"} or row.get("performerId") in {"F04", "M04", "F05", "M05"}:
                reserved_eval_songs.add(song_id)
            elif root_dir == local_expanded and row["split"] == "train":
                existing_train_rows.append({"id": row["id"], "root": root_dir, "performer": row["performerId"]})

    # Discover all remote keys not colliding with existing local train/eval splits
    local_ids = {r["id"] for r in existing_train_rows}
    candidates = sorted((set(corrections) & official_keys) - local_ids)

    master_reader = SeekableHTTPRangeReader(HUMTRANS_WAV_URL)
    master_zip = zipfile.ZipFile(master_reader)
    zip_wav_keys = {
        Path(name).stem
        for name in master_zip.namelist()
        if name.endswith(".wav")
    }
    remote_cands = [k for k in candidates if k in zip_wav_keys]

    # Partition remote songs cleanly into unseen_test, val, and multi-song train
    by_song: dict[str, list[str]] = defaultdict(list)
    for k in remote_cands:
        by_song[k.split("_")[1]].append(k)

    all_new_songs = sorted(s for s in by_song if s not in reserved_eval_songs)
    rng = random.Random(seed)
    rng.shuffle(all_new_songs)

    test_song_pool = [s for s in all_new_songs if any(k.startswith(("M05_", "F05_")) for k in by_song[s])]
    chosen_test_songs = set(test_song_pool[:70])
    val_song_pool = [s for s in all_new_songs if s not in chosen_test_songs and any(k.startswith(("M04_", "F04_")) for k in by_song[s])]
    chosen_val_songs = set(val_song_pool[:45])

    unseen_test_keys: list[str] = []
    for s in sorted(chosen_test_songs):
        keys = [k for k in by_song[s] if k.startswith(("M05_", "F05_"))]
        unseen_test_keys.extend(keys[:2])
    unseen_test_keys = unseen_test_keys[: int(max_unseen_test * 1.35)]

    val_keys: list[str] = []
    for s in sorted(chosen_val_songs):
        keys = [k for k in by_song[s] if k.startswith(("M04_", "F04_"))]
        val_keys.extend(keys[:2])
    val_keys = val_keys[: int(max_val * 1.35)]

    train_song_pool = sorted(set(all_new_songs) - chosen_test_songs - chosen_val_songs)
    remote_train_keys: list[str] = []
    # Pick evenly across speakers F01..M03 and as many distinct songs as possible!
    per_song_picks: dict[str, list[str]] = {}
    for s in train_song_pool:
        ks = [k for k in by_song[s] if k.split("_", 1)[0] in {"F01", "F02", "F03", "M01", "M02", "M03"}]
        if ks:
            rng.shuffle(ks)
            # Prioritize male clips on half the songs for strong male generalization
            ks.sort(key=lambda x: (0 if x.startswith("M") else 1, x))
            per_song_picks[s] = ks[:3]
    for rnd in range(3):
        for s in train_song_pool:
            ks = per_song_picks.get(s, [])
            if rnd < len(ks):
                remote_train_keys.append(ks[rnd])
                if len(remote_train_keys) >= max_new_train:
                    break
        if len(remote_train_keys) >= max_new_train:
            break

    midi_zf = zipfile.ZipFile(midi_zip_path)
    midi_members = {Path(n).stem: n for n in midi_zf.namelist() if n.endswith(".mid")}

    def _notes_for_key(key: str, sr: int, local_mid: Path | None = None) -> list[NoteLabel]:
        if local_mid is not None and local_mid.is_file():
            raw = parse_smf_raw_notes(local_mid.read_bytes())
        else:
            raw = parse_smf_raw_notes(midi_zf.read(midi_members[key]))
        corr = corrections.get(key)
        if corr is not None and len(corr) == len(raw):
            out: list[NoteLabel] = []
            prev_e = 0
            for src, (sa, sb) in zip(raw, corr):
                if sa >= prev_e and sb > sa and (sb - sa) / sr >= 0.02:
                    out.append(NoteLabel(src.pitch, sa / sr, sb / sr, src.velocity))
                    prev_e = sb
            if out:
                return out
        return raw

    import threading

    tls = threading.local()

    def _worker_wav_zip() -> zipfile.ZipFile:
        if not hasattr(tls, "zf"):
            rdr = SeekableHTTPRangeReader(
                HUMTRANS_WAV_URL,
                seed_size=master_reader.size,
                resolved_url=master_reader.resolved_url,
                shared_cache=master_reader.cache,
            )
            tls.zf = zipfile.ZipFile(rdr)
        return tls.zf

    def _process_humtrans_item(
        key: str,
        split_name: str,
        eval_dir: Path | None,
        local_root: Path | None,
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        item_id = f"ht_{key}"
        performer = key.split("_", 1)[0]
        song_id = key.split("_")[1]
        tmp_src = work_dir / f"{item_id}.src.wav"
        tmp_norm = work_dir / f"{item_id}.norm.wav"
        try:
            if local_root is not None:
                local_wav = local_root / "audio" / f"{key}.wav"
                local_mid = local_root / "midi" / f"{key}.mid"
                with wave.open(str(local_wav), "rb") as wf:
                    orig_sr = wf.getframerate()
                normalize_audio(local_wav, tmp_norm, config.sample_rate)
            else:
                zf = _worker_wav_zip()
                member = f"wav_data_sync_with_midi/{key}.wav"
                raw_bytes = zf.read(member)
                tmp_src.write_bytes(raw_bytes)
                with wave.open(str(tmp_src), "rb") as wf:
                    orig_sr = wf.getframerate()
                normalize_audio(tmp_src, tmp_norm, config.sample_rate)
                local_mid = None

            raw_notes = _notes_for_key(key, orig_sr, local_mid)
            samples, sr = load_pcm16_wav(tmp_norm)
            aligned = _align_humtrans_notes_by_acoustics(raw_notes, samples, sr, config)
            if aligned is None:
                return None
            final_notes, feats, pitch, voiced, onset, oct_shift, med_err, within_2st, pitch_cont = aligned
            dur = len(samples) / sr
            med_midi = float(np.median([n.pitch for n in final_notes]))
            rec: dict[str, Any] = {
                "id": item_id,
                "split": split_name,
                "sourceType": "vocal",
                "dataset": "HumTrans-OctFixed",
                "performerId": performer,
                "songId": song_id,
                "frames": int(len(feats)),
                "durationSeconds": float(dur),
                "medianMidi": float(med_midi),
                "octaveShiftApplied": int(oct_shift),
                "alignmentMedianErrSt": round(float(med_err), 3),
                "alignmentWithin2St": round(float(within_2st), 3),
                "samplingWeight": 1.2 if performer.startswith("M") else 0.9,
            }
            if eval_dir is not None:
                wav_out = eval_dir / "audio" / f"{item_id}.wav"
                ann_out = eval_dir / "annotations" / f"{item_id}.json"
                _write_pcm16_wav(wav_out, samples, sr)
                ann_out.parent.mkdir(parents=True, exist_ok=True)
                ann_out.write_text(
                    json.dumps(
                        {
                            "id": item_id,
                            "dataset": "HumTrans-OctFixed",
                            "license": HUMTRANS_LICENSE,
                            "performerId": performer,
                            "songId": song_id,
                            "octaveShiftApplied": int(oct_shift),
                            "durationSeconds": float(dur),
                            "notes": [
                                {
                                    "pitch": int(n.pitch),
                                    "startSeconds": round(float(n.start_seconds), 4),
                                    "endSeconds": round(float(n.end_seconds), 4),
                                    "velocity": int(n.velocity),
                                }
                                for n in final_notes
                            ],
                        },
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                rec["audioPath"] = str(wav_out)
                rec["annotationPath"] = str(ann_out)
            return rec, feats, pitch, voiced, onset, pitch_cont
        except Exception:
            return None
        finally:
            tmp_src.unlink(missing_ok=True)
            tmp_norm.unlink(missing_ok=True)

    train_items: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    val_items: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    test_items: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    oct_fixed_count = 0

    all_jobs: list[tuple[str, str, Path | None, Path | None]] = (
        [(r["id"], "train", None, r["root"]) for r in existing_train_rows]
        + [(k, "train", None, None) for k in remote_train_keys]
        + [(k, "validation", None, None) for k in val_keys]
        + [(k, "test", eval_test_dir, None) for k in unseen_test_keys]
    )

    # Preload cached PESTO checkpoint on main thread before multithreaded extraction.
    warm = np.zeros(config.hop_length * 12, dtype=np.float32)
    extract_normalized_acoustic_tracks(warm, config.sample_rate, 12, config, device="cpu")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_process_humtrans_item, k, sp, ed, lr) for k, sp, ed, lr in all_jobs]
        for done, fut in enumerate(as_completed(futs), 1):
            item = fut.result()
            if item is None:
                continue
            rec = item[0]
            if rec.get("octaveShiftApplied", 0) != 0:
                oct_fixed_count += 1
            if rec["split"] == "train":
                train_items.append(item)
            elif rec["split"] == "validation":
                val_items.append(item)
            else:
                test_items.append(item)
            if done % 100 == 0 or done == len(futs):
                print(
                    f"[HumTrans] processed {done}/{len(futs)} (kept={len(train_items)+len(val_items)+len(test_items)}, oct_fixed={oct_fixed_count})",
                    flush=True,
                )

    train_recs = _save_packed_shard(train_items, shards_dir / "humtrans_train.npz")
    val_recs = _save_packed_shard(val_items, shards_dir / "humtrans_val.npz")
    test_recs = _save_packed_shard(test_items, shards_dir / "humtrans_test.npz")
    shutil.rmtree(work_dir, ignore_errors=True)
    summary = {
        "counts": {
            "train": len(train_recs),
            "val": len(val_recs),
            "unseen_test": len(test_recs),
            "octaveFixedCount": oct_fixed_count,
        },
        "train": train_recs,
        "val": val_recs,
        "unseen_test": test_recs,
    }
    manifest_cache.parent.mkdir(parents=True, exist_ok=True)
    manifest_cache.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[HumTrans] train={len(train_recs)} val={len(val_recs)} unseen_test={len(test_recs)} (oct_fixed={oct_fixed_count})",
        flush=True,
    )
    return train_recs, val_recs, test_recs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "artifacts/checkpoints/humtrans-max-v4-factorized/vocal-v4-final.pt",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data/training/external",
    )
    parser.add_argument(
        "--local-humtrans-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent.parent / "data/training/humtrans",
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = TrainingConfig(**ckpt["config"])
    ext_root = args.output_root.resolve()
    ext_root.mkdir(parents=True, exist_ok=True)

    mir_tr, mir_va, mir_te = prepare_mir_qbsh_multicorpus(ext_root, config, workers=args.workers)
    gts_tr, gts_va, gts_te = prepare_gtsinger_multicorpus(ext_root, config, workers=args.workers)
    ht_tr, ht_va, ht_te = prepare_humtrans_multicorpus(
        ext_root, args.local_humtrans_dir.resolve(), config, workers=args.workers
    )

    all_train = mir_tr + gts_tr + ht_tr
    all_val = mir_va + gts_va + ht_va
    all_test = mir_te + gts_te + ht_te

    for fname, recs in (
        ("train_index.jsonl", all_train),
        ("val_index.jsonl", all_val),
        ("unseen_test_index.jsonl", all_test),
    ):
        (ext_root / fname).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs),
            encoding="utf-8",
        )

    summary = {
        "totalClips": len(all_train) + len(all_val) + len(all_test),
        "splits": {
            "train": {
                "total": len(all_train),
                "MIR-QBSH": len(mir_tr),
                "GTSinger": len(gts_tr),
                "HumTrans-OctFixed": len(ht_tr),
            },
            "validation": {
                "total": len(all_val),
                "MIR-QBSH": len(mir_va),
                "GTSinger": len(gts_va),
                "HumTrans-OctFixed": len(ht_va),
            },
            "unseen_test": {
                "total": len(all_test),
                "MIR-QBSH": len(mir_te),
                "GTSinger": len(gts_te),
                "HumTrans-OctFixed": len(ht_te),
            },
        },
        "uniquePerformersTrain": len({r["performerId"] for r in all_train}),
        "uniquePerformersTest": len({r["performerId"] for r in all_test}),
        "uniqueSongsTest": len({r["songId"] for r in all_test}),
    }
    (ext_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
