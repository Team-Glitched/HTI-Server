"""Exercise a short, synthetic CUDA transcription before accepting real traffic."""

from io import BytesIO
import json
from math import pi, sin
import struct
from urllib.request import Request, urlopen
import wave


BASE = "http://127.0.0.1:8000"
with urlopen(f"{BASE}/health", timeout=5) as response:
    health = json.load(response)
runtime = health["runtime"]
if runtime["device"] != "cuda" or "CUDAExecutionProvider" not in runtime["basicPitchProviders"]:
    raise RuntimeError(f"CUDA models did not initialize: {runtime}")

buffer = BytesIO()
with wave.open(buffer, "wb") as wav:
    wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
    wav.writeframes(b"".join(struct.pack("<h", int(8000 * sin(2 * pi * 220 * i / 16000)))
                             for i in range(32000)))

boundary = "hti-rollout-check"
parts = [
    f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
    for key, value in {"soundKind": "HUMMING", "bpm": "120", "ppq": "480", "durationMs": "2000"}.items()
]
parts.extend((
    f'--{boundary}\r\nContent-Disposition: form-data; name="audio"; filename="check.wav"\r\n'
    'Content-Type: audio/wav\r\n\r\n'.encode(),
    buffer.getvalue(),
    f"\r\n--{boundary}--\r\n".encode(),
))
request = Request(f"{BASE}/api/v1/audio-analysis", data=b"".join(parts),
                  headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
with urlopen(request, timeout=90) as response:
    result = json.load(response)
if not result.get("engineVersion"):
    raise RuntimeError("CUDA transcription did not return an engine version")
print("CUDA transcription passed:", result["engineVersion"])
