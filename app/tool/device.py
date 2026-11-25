"""The one torch device every model in the process runs on, selected once at startup."""
from __future__ import annotations

DEVICES = ("auto", "cuda", "mps", "cpu")

_selected: str | None = None


def select_torch_device(requested: str) -> str:
    """Resolve and keep the process device. ``auto`` picks CUDA, then Apple MPS, then CPU; an
    explicit device that is missing fails startup."""
    global _selected
    if requested not in DEVICES:
        raise ValueError(f"device must be one of {list(DEVICES)}, received {requested!r}")
    import torch

    cuda = torch.cuda.is_available()
    mps_backend = getattr(torch.backends, "mps", None)
    mps = mps_backend is not None and mps_backend.is_available()
    if requested == "auto":
        _selected = "cuda" if cuda else "mps" if mps else "cpu"
    elif (requested == "cuda" and not cuda) or (requested == "mps" and not mps):
        raise RuntimeError(f"HTI_DEVICE={requested} but that device is not available")
    else:
        _selected = requested
    return _selected


def torch_device() -> str:
    """The selected device; ``auto`` when nothing selected one (tests, library use)."""
    return _selected if _selected is not None else select_torch_device("auto")
