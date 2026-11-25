"""Long-lived Basic Pitch worker for its isolated Python environment.

Loads the bundled ONNX model once (on the GPU when ``HTI_BASIC_PITCH_DEVICE=cuda``) and answers
newline-delimited JSON requests on stdin until stdin closes:

    request  {"audio": "/path/to.wav", "minNoteMs": 80}
    reply    {"events": [[start, end, pitch, amplitude], ...]} or {"error": "..."}

The first line written is ``{"ready": true, "engine": ..., "providers": [...]}``. Replies use the
original stdout; anything the library prints goes to stderr so it cannot corrupt the protocol.
"""
from importlib.metadata import version
import json
import os
import sys


def main() -> None:
    protocol = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    import onnxruntime as ort
    from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
    from basic_pitch.inference import Model, predict

    use_cuda = os.environ.get("HTI_BASIC_PITCH_DEVICE", "cpu") == "cuda"
    providers: list = ["CPUExecutionProvider"]
    if use_cuda:
        # kSameAsRequested keeps the arena at what inference needs instead of doubling it.
        cuda = {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC"}
        providers = [("CUDAExecutionProvider", cuda), "CPUExecutionProvider"]
    session = ort.InferenceSession(
        str(build_icassp_2022_model_path(FilenameSuffix.onnx)), providers=providers
    )
    if use_cuda and "CUDAExecutionProvider" not in session.get_providers():
        protocol.write(json.dumps({"error": "CUDAExecutionProvider is unavailable"}) + "\n")
        sys.exit(1)
    # Basic Pitch's own Model() pins the CPU provider; hand predict() this session instead.
    model = Model.__new__(Model)
    model.model_type = Model.MODEL_TYPES.ONNX
    model.model = session
    protocol.write(json.dumps({
        "ready": True,
        "engine": f"basic-pitch-onnx-{version('basic-pitch')}",
        "providers": session.get_providers(),
    }) + "\n")

    for line in sys.stdin:
        try:
            request = json.loads(line)
            _, _, events = predict(
                request["audio"],
                model_or_model_path=model,
                minimum_note_length=float(request["minNoteMs"]),
            )
            reply = {"events": [[float(start), float(end), int(pitch), float(amplitude)]
                                for start, end, pitch, amplitude, _ in events]}
        except Exception as exc:  # reported to the caller; the worker keeps serving
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        protocol.write(json.dumps(reply) + "\n")


if __name__ == "__main__":
    main()
