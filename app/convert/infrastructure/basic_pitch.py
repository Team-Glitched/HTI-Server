from __future__ import annotations

from collections.abc import Sequence
import json
import logging
import math
import os
from pathlib import Path
import queue
import selectors
import subprocess
import tempfile
import threading
import time

import numpy as np
from scipy.io import wavfile

from app.convert.domain.models import AudioBuffer, MidiNote, TranscriptionOptions, TranscriptionResult
import app.models.basic_pitch as basic_pitch_package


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


def bundled_cuda_library_dirs() -> list[str]:
    """CUDA/cuDNN libraries installed with the PyTorch wheel (``nvidia-*`` packages).

    The Basic Pitch environment's ONNX Runtime loads these through ``LD_LIBRARY_PATH`` instead of
    shipping a second multi-gigabyte copy.
    """
    try:
        import nvidia
    except ImportError:
        return []
    return sorted({str(path) for base in nvidia.__path__ for path in Path(base).glob("*/lib")})


def _write_wav(path: Path, samples, sample_rate: int) -> None:
    pcm = np.rint(np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    wavfile.write(path, sample_rate, pcm)


def _warmup_signal(sample_rate: int = 22_050) -> np.ndarray:
    """Two seconds of a two-note chord: runs every model and note-decoding path once."""
    t = np.arange(2 * sample_rate) / sample_rate
    return (0.3 * np.sin(2 * np.pi * 261.63 * t) + 0.2 * np.sin(2 * np.pi * 329.63 * t)).astype(np.float32)


class _Worker:
    """One ``app/models/basic_pitch/worker.py`` process speaking newline-delimited JSON."""

    def __init__(self, command: Sequence[str], env: dict[str, str], start_timeout: float) -> None:
        self._process = subprocess.Popen(
            list(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, bufsize=0
        )
        self._buffer = b""
        try:
            ready = self._read(start_timeout)
        except BaseException:
            self.close()
            raise
        if not ready.get("ready"):
            self.close()
            raise RuntimeError(f"Basic Pitch worker failed to start: {ready.get('error')}")
        self.engine: str = ready["engine"]
        self.providers: list[str] = ready["providers"]

    @property
    def pid(self) -> int:
        return self._process.pid

    def run(self, audio_path: Path, min_note_ms: int, timeout: float) -> list:
        """Events for one file. Raises OSError/TimeoutError/EOFError when the process is unusable."""
        request = {"audio": str(audio_path), "minNoteMs": min_note_ms}
        assert self._process.stdin is not None
        self._process.stdin.write((json.dumps(request) + "\n").encode())
        reply = self._read(timeout)
        if "error" in reply:
            raise BasicPitchUnavailable(f"Basic Pitch inference failed: {reply['error']}")
        return reply["events"]

    def _read(self, timeout: float) -> dict:
        assert self._process.stdout is not None
        deadline = time.monotonic() + timeout
        with selectors.DefaultSelector() as selector:
            selector.register(self._process.stdout, selectors.EVENT_READ)
            while b"\n" not in self._buffer:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not selector.select(remaining):
                    raise TimeoutError("Basic Pitch worker did not answer in time")
                chunk = os.read(self._process.stdout.fileno(), 65_536)
                if not chunk:
                    raise EOFError(f"Basic Pitch worker exited with {self._process.poll()}")
                self._buffer += chunk
        line, _, self._buffer = self._buffer.partition(b"\n")
        return json.loads(line)

    def close(self) -> None:
        """Close stdin so the worker exits after its current request; kill it if it does not."""
        if self._process.poll() is not None:
            return
        try:
            assert self._process.stdin is not None
            self._process.stdin.close()
            self._process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            try:
                self._process.kill()
                self._process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                # Some container runtimes deny signals; the closed stdin still ends it once it returns.
                LOGGER.warning("Could not stop Basic Pitch worker %s", self._process.pid, exc_info=True)


class BasicPitchTranscriber:
    """A pool of persistent Basic Pitch workers.

    Each worker loads the ONNX model once (on the GPU when ``device`` is ``cuda``) and is warmed up
    with a short chord, which also fills the numba cache, so no request pays a model load or JIT
    compile. The API's concurrency limit equals the pool size, so a request always finds a worker.
    A worker that times out or dies is replaced before it serves again.
    """

    request_timeout = 90.0
    start_timeout = 180.0

    def __init__(
        self,
        python: str | None,
        *,
        device: str = "cpu",
        library_dirs: Sequence[str] = (),
        worker_script: Path | None = None,
    ) -> None:
        self._python = python
        script = worker_script or Path(basic_pitch_package.__file__).with_name("worker.py")
        self._command = [python or "", "-I", str(script)]
        self._env = dict(os.environ, HTI_BASIC_PITCH_DEVICE="cuda" if device == "cuda" else "cpu")
        if library_dirs:
            self._env["LD_LIBRARY_PATH"] = os.pathsep.join(
                [*library_dirs, *filter(None, [os.environ.get("LD_LIBRARY_PATH")])]
            )
        # None marks a slot whose worker died and could not be replaced yet.
        self._idle: queue.SimpleQueue[_Worker | None] = queue.SimpleQueue()
        self._live: set[_Worker] = set()
        self._lock = threading.Lock()
        self.slots = 0
        self.engine: str | None = None
        self.providers: list[str] = []

    @property
    def available(self) -> bool:
        return bool(self._python) and Path(self._python).is_file()

    @property
    def worker_pids(self) -> list[int]:
        with self._lock:
            return [worker.pid for worker in self._live]

    def start(self, count: int) -> None:
        """Add ``count`` warmed-up workers. Without the Basic Pitch environment this does nothing."""
        if not self.available:
            return
        for _ in range(count):
            self._idle.put(self._spawn())
            self.slots += 1

    def _spawn(self) -> _Worker:
        worker = _Worker(self._command, self._env, self.start_timeout)
        try:
            with tempfile.TemporaryDirectory(prefix="hti-basic-pitch-") as directory:
                source = Path(directory) / "warmup.wav"
                _write_wav(source, _warmup_signal(), 22_050)
                worker.run(source, 80, self.start_timeout)
        except BaseException:
            worker.close()
            raise
        with self._lock:
            self._live.add(worker)
        self.engine, self.providers = worker.engine, worker.providers
        return worker

    def _retire(self, worker: _Worker) -> None:
        with self._lock:
            self._live.discard(worker)
        worker.close()

    def execute(self, audio: AudioBuffer, options: TranscriptionOptions) -> TranscriptionResult:
        if self.slots == 0:
            raise BasicPitchUnavailable("Basic Pitch 분석 환경이 설정되지 않았습니다.")
        duration_ms = round(audio.duration_seconds * 1000)
        worker = self._idle.get()
        try:
            if worker is None:
                worker = self._spawn()
            with tempfile.TemporaryDirectory(prefix="hti-basic-pitch-") as directory:
                source = Path(directory) / "audio.wav"
                _write_wav(source, audio.samples, audio.sample_rate)
                events = worker.run(source, options.min_note_ms, self.request_timeout)
            engine = worker.engine
        except BasicPitchUnavailable:
            LOGGER.warning("Basic Pitch rejected the audio", exc_info=True)
            raise BasicPitchUnavailable("악기 녹음에서 음을 추출하지 못했습니다.") from None
        except (OSError, ValueError, RuntimeError, TimeoutError, EOFError) as exc:
            LOGGER.warning("Basic Pitch worker failed; replacing it", exc_info=True)
            if worker is not None:
                self._retire(worker)
            worker = None
            raise BasicPitchUnavailable("악기 녹음에서 음을 추출하지 못했습니다.") from exc
        finally:
            self._idle.put(worker)
        return TranscriptionResult(options.bpm, options.ppq, duration_ms,
                                   event_notes(events, duration_ms, options), engine)

    def close(self) -> None:
        with self._lock:
            workers, self._live = list(self._live), set()
        for worker in workers:
            worker.close()
