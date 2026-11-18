from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.io import wavfile

from app.domain.models import AudioBuffer, MidiNote, TranscriptionOptions, TranscriptionResult


LOGGER = logging.getLogger(__name__)


class BasicPitchUnavailable(RuntimeError):
    pass


def event_notes(events, duration_ms: int, options: TranscriptionOptions) -> tuple[MidiNote, ...]:
    """Convert model events independently; concurrent pitches remain concurrent."""
    rate = options.bpm * options.ppq / 60
    limit = max(1, round(duration_ms / 1000 * rate))
    grid = options.ppq * 4 / options.quantize if options.quantize else 1

    def tick(seconds: float) -> int:
        return round(round(seconds * rate / grid) * grid)

    notes = {}
    for start, end, pitch, amplitude in events:
        if not (0 <= pitch <= 127 and all(math.isfinite(value) for value in (start, end, amplitude))):
            continue
        if end <= start:
            continue
        begin, stop = max(0, tick(start)), min(limit, tick(end))
        if begin >= limit or stop <= begin:
            continue
        note = MidiNote(pitch, begin, stop - begin, max(1, min(127, round(amplitude * 127))))
        key = pitch, begin, stop
        if key not in notes or notes[key].velocity < note.velocity:
            notes[key] = note
    return tuple(sorted(notes.values(), key=lambda note: (note.start_tick, note.pitch)))


class BasicPitchTranscriber:
    def __init__(self, python: str | None) -> None:
        self._python = python
        self._worker = Path(__file__).with_name("basic_pitch_worker.py")

    def execute(self, audio: AudioBuffer, options: TranscriptionOptions) -> TranscriptionResult:
        if not self._python or not Path(self._python).is_file():
            raise BasicPitchUnavailable("Basic Pitch 분석 환경이 설정되지 않았습니다.")
        duration_ms = round(audio.duration_seconds * 1000)
        with tempfile.TemporaryDirectory(prefix="hti-basic-pitch-") as directory:
            source = Path(directory) / "audio.wav"
            output = Path(directory) / "notes.json"
            pcm = np.rint(np.clip(audio.samples, -1.0, 1.0) * 32767).astype(np.int16)
            wavfile.write(source, audio.sample_rate, pcm)
            try:
                subprocess.run(
                    [self._python, "-I", str(self._worker), str(source), str(output), str(options.min_note_ms)],
                    check=True, timeout=90, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                )
                result = json.loads(output.read_text())
            except subprocess.CalledProcessError as exc:
                LOGGER.warning("Basic Pitch worker exited with %s: %s", exc.returncode,
                               (exc.stderr or b"").decode("utf-8", errors="replace")[-500:])
                raise BasicPitchUnavailable("악기 녹음에서 음을 추출하지 못했습니다.") from exc
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                raise BasicPitchUnavailable("악기 녹음에서 음을 추출하지 못했습니다.") from exc
        return TranscriptionResult(options.bpm, options.ppq, duration_ms,
                                   event_notes(result["events"], duration_ms, options), result["engine"])
