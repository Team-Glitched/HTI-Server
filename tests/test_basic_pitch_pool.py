import os
from pathlib import Path
import sys
import tempfile
import textwrap
import threading
import unittest
from unittest.mock import patch

import numpy as np

from app.convert.domain.models import AudioBuffer, TranscriptionOptions
from app.convert.infrastructure.basic_pitch import BasicPitchTranscriber, BasicPitchUnavailable

# Speaks the worker protocol. Exits instead of answering once while FAKE_CRASH_ONCE exists,
# and answers with an error for files named like a rejection.
FAKE_WORKER = textwrap.dedent(
    """
    import json, os, sys
    print(json.dumps({"ready": True, "engine": "fake-bp", "providers": ["CPUExecutionProvider"]}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        marker = os.environ.get("FAKE_CRASH_ONCE")
        if marker and os.path.exists(marker) and "warmup" not in request["audio"]:
            os.remove(marker)
            sys.exit(3)
        size = os.path.getsize(request["audio"])
        print(json.dumps({"events": [[0.0, 0.5, 60, 0.8], [0.0, 0.5, 64, 0.6]], "size": size}), flush=True)
    """
)


def tone(seconds=1.0, rate=22_050):
    samples = 0.3 * np.sin(2 * np.pi * 261.63 * np.arange(int(seconds * rate)) / rate)
    return AudioBuffer(samples.astype(np.float32), rate, seconds)


class BasicPitchPoolTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.script = Path(self.folder.name) / "worker.py"
        self.script.write_text(FAKE_WORKER)

    def pool(self, **env):
        with patch.dict(os.environ, env):
            pool = BasicPitchTranscriber(sys.executable, worker_script=self.script)
        self.addCleanup(pool.close)
        return pool

    def test_persistent_workers_serve_concurrent_requests_and_keep_chords(self):
        pool = self.pool()
        pool.start(2)
        self.assertEqual(2, len(pool.worker_pids))
        results = []
        threads = [threading.Thread(target=lambda: results.append(
            pool.execute(tone(), TranscriptionOptions()))) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual(4, len(results))
        self.assertEqual({(60, 64)}, {tuple(n.pitch for n in r.midi_notes) for r in results})
        self.assertEqual("fake-bp", results[0].engine)
        # The same two processes answered every request.
        self.assertEqual(2, len(pool.worker_pids))

    def test_a_crashed_worker_fails_its_request_and_is_replaced(self):
        marker = Path(self.folder.name) / "crash"
        marker.touch()
        pool = self.pool(FAKE_CRASH_ONCE=str(marker))
        pool.start(1)
        first_pid = pool.worker_pids[0]

        with self.assertRaises(BasicPitchUnavailable):
            pool.execute(tone(), TranscriptionOptions())

        result = pool.execute(tone(), TranscriptionOptions())
        self.assertEqual((60, 64), tuple(note.pitch for note in result.midi_notes))
        self.assertNotEqual(first_pid, pool.worker_pids[0])

    def test_without_the_basic_pitch_environment_requests_are_unavailable(self):
        pool = BasicPitchTranscriber(None)
        pool.start(2)
        with self.assertRaises(BasicPitchUnavailable):
            pool.execute(tone(), TranscriptionOptions())


if __name__ == "__main__":
    unittest.main()
