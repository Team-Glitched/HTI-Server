"""The one torch device every model in the process runs on (``HTI_DEVICE``)."""
from __future__ import annotations

from functools import lru_cache
import os

DEVICES = {"auto", "cuda", "mps", "cpu"}


@lru_cache(maxsize=1)
def torch_device() -> str:
    """``auto`` picks CUDA, then Apple MPS, then CPU. An explicit device that is missing fails startup."""
    requested = os.getenv("HTI_DEVICE", "auto").strip().lower()
    if requested not in DEVICES:
        raise ValueError(f"HTI_DEVICE must be one of {sorted(DEVICES)}, received {requested!r}")
    import torch

    cuda = torch.cuda.is_available()
    mps_backend = getattr(torch.backends, "mps", None)
    mps = mps_backend is not None and mps_backend.is_available()
    if requested == "auto":
        return "cuda" if cuda else "mps" if mps else "cpu"
    if (requested == "cuda" and not cuda) or (requested == "mps" and not mps):
        raise RuntimeError(f"HTI_DEVICE={requested} but that device is not available")
    return requested
