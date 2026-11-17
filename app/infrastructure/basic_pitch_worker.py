"""Run an isolated Basic Pitch version and emit note events as JSON."""
from importlib.metadata import version
import json
from pathlib import Path
import sys


def main() -> None:
    from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
    from basic_pitch.inference import predict

    _, _, events = predict(
        sys.argv[1],
        model_or_model_path=build_icassp_2022_model_path(FilenameSuffix.onnx),
        minimum_note_length=float(sys.argv[3]),
    )
    Path(sys.argv[2]).write_text(json.dumps({
        "engine": f"basic-pitch-onnx-{version('basic-pitch')}",
        "events": [[float(start), float(end), int(pitch), float(amplitude)]
                   for start, end, pitch, amplitude, _ in events],
    }))


if __name__ == "__main__":
    main()
