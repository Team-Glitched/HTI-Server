"""How many conversions run at once, chosen from candidates at startup.

On CUDA a concurrency slot costs a resident Basic Pitch worker (its CUDA context, the ONNX session,
the libraries it maps) plus the activations of one HTI request at the longest accepted input, in VRAM
and in the container's memory. Startup measures the request cost once, then adds workers one at a
time while the next candidate still fits ``HTI_VRAM_BUDGET_FRACTION`` of the card and
``HTI_MEMORY_BUDGET_FRACTION`` of the container memory limit, each worker priced at what the last one
actually took. Elsewhere the smallest candidate is used: CPU contention, not memory, is the limit.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
import logging
import os
from pathlib import Path
import resource

import numpy as np

from convert.domain.models import AudioBuffer, TranscriptionOptions

LOGGER = logging.getLogger(__name__)
MIB = 1024 * 1024
# FfmpegAudioDecoder rejects longer input, so this is the worst case a slot must hold.
MAX_INPUT_SECONDS = 60.0


@dataclass(frozen=True)
class Usage:
    vram_mib: float
    memory_mib: float


@dataclass(frozen=True)
class CapacityPlan:
    device: str
    concurrency: int
    candidates: tuple[int, ...]
    vram_total_mib: float | None = None
    vram_budget_mib: float | None = None
    vram_used_mib: float | None = None
    memory_budget_mib: float | None = None
    memory_used_mib: float | None = None
    request_vram_mib: float | None = None
    request_memory_mib: float | None = None
    worker_vram_mib: float | None = None
    worker_memory_mib: float | None = None

    def as_dict(self) -> dict:
        return {key: value for key, value in asdict(self).items() if value is not None}


def parse_candidates(text: str) -> tuple[int, ...]:
    try:
        values = sorted({int(item) for item in text.split(",") if item.strip()})
    except ValueError as exc:
        raise ValueError(f"HTI_CONCURRENCY_CANDIDATES must list integers, received {text!r}") from exc
    if not values or values[0] < 1:
        raise ValueError(f"HTI_CONCURRENCY_CANDIDATES must list positive integers, received {text!r}")
    return tuple(values)


def size_slots(
    candidates: tuple[int, ...],
    *,
    usage: Callable[[], Usage],
    start_worker: Callable[[], None] | None,
    request: Usage,
    budget: Usage,
) -> tuple[int, Usage]:
    """Start workers for the largest fitting candidate; return it and the last worker's cost.

    ``usage`` reports what is in use now (workers included); a candidate n fits when that, plus the
    workers still to start priced like the last one, plus n requests, stays within ``budget``.
    Without ``start_worker`` (no Basic Pitch environment) only the requests count.
    """
    started = 0
    worker = Usage(0.0, 0.0)

    def start() -> None:
        nonlocal started, worker
        before = usage()
        start_worker()
        after = usage()
        started += 1
        worker = Usage(after.vram_mib - before.vram_mib, after.memory_mib - before.memory_mib)

    if start_worker is not None:
        start()  # every concurrency needs one; its measured cost prices the rest
    chosen = 0
    for n in candidates:
        now = usage()
        missing = max(0, n - started) if start_worker is not None else 0
        need = Usage(
            now.vram_mib + missing * worker.vram_mib + n * request.vram_mib,
            now.memory_mib + missing * worker.memory_mib + n * request.memory_mib,
        )
        if need.vram_mib > budget.vram_mib or need.memory_mib > budget.memory_mib:
            break
        while start_worker is not None and started < n:
            start()
        chosen = n
    if chosen == 0:
        now = usage()
        raise RuntimeError(
            f"No concurrency candidate fits: one slot needs {now.vram_mib + request.vram_mib:.0f} of "
            f"{budget.vram_mib:.0f} MiB VRAM and {now.memory_mib + request.memory_mib:.0f} of "
            f"{budget.memory_mib:.0f} MiB memory"
        )
    return chosen, worker


def worst_case_humming(sample_rate: int, seconds: float = MAX_INPUT_SECONDS) -> AudioBuffer:
    """A gliding hum with harmonics and noise: exercises enhancement, PESTO and the vocal model."""
    rng = np.random.default_rng(0)
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    pitch = 196.0 * 2 ** (np.sin(2 * np.pi * t / 7.0) / 2)
    phase = 2 * np.pi * np.cumsum(pitch) / sample_rate
    tone = 0.25 * np.sin(phase) + 0.08 * np.sin(2 * phase) + 0.03 * np.sin(3 * phase)
    samples = (tone + 0.01 * rng.standard_normal(t.size)).astype(np.float32)
    return AudioBuffer(samples, sample_rate, seconds)


def _cgroup_memory_mib() -> tuple[float, float]:
    """(limit, in use) of this container's memory cgroup; the host's RAM when unlimited.

    In use is anonymous memory only: the page cache of the CUDA libraries the processes map is
    reclaimable, so it does not lead to an OOM kill, yet it would count as a large share of
    ``memory.current``.
    """
    root = Path("/sys/fs/cgroup")
    limit_text = (root / "memory.max").read_text().strip()
    stat = dict(line.split() for line in (root / "memory.stat").read_text().splitlines())
    used = int(stat["anon"]) / MIB
    if limit_text != "max":
        return int(limit_text) / MIB, used
    total_kib = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemTotal:"))
    return total_kib / 1024, used


def _fraction(name: str) -> float:
    value = float(os.getenv(name, "0.85"))
    if not 0 < value <= 1:
        raise ValueError(f"{name} must be in (0, 1], received {value}")
    return value


def plan_capacity(transcriber, basic_pitch, device: str, sample_rate: int) -> CapacityPlan:
    """Start the Basic Pitch workers for the chosen concurrency and return the plan."""
    candidates = parse_candidates(os.getenv("HTI_CONCURRENCY_CANDIDATES", "1,2,3,4"))
    if device != "cuda":
        basic_pitch.start(candidates[0])
        return CapacityPlan(device, candidates[0], candidates)

    import torch

    memory_limit, _ = _cgroup_memory_mib()

    def usage() -> Usage:
        free, total = torch.cuda.mem_get_info()
        return Usage((total - free) / MIB, _cgroup_memory_mib()[1])

    # One request at the longest input, with GTCRN forced on so the enhancement path is counted.
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    peak_rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    transcriber.from_audio(worst_case_humming(sample_rate), TranscriptionOptions(enhance="denoise"))
    torch.cuda.synchronize()
    request = Usage(
        (torch.cuda.max_memory_allocated() - allocated) / MIB,
        max(0.0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 - peak_rss_before),
    )
    torch.cuda.empty_cache()

    vram_total = torch.cuda.mem_get_info()[1] / MIB
    budget = Usage(vram_total * _fraction("HTI_VRAM_BUDGET_FRACTION"),
                   memory_limit * _fraction("HTI_MEMORY_BUDGET_FRACTION"))
    concurrency, worker = size_slots(
        candidates,
        usage=usage,
        start_worker=(lambda: basic_pitch.start(1)) if basic_pitch.available else None,
        request=request,
        budget=budget,
    )
    now = usage()
    plan = CapacityPlan(
        "cuda", concurrency, candidates,
        vram_total_mib=round(vram_total), vram_budget_mib=round(budget.vram_mib),
        vram_used_mib=round(now.vram_mib), memory_budget_mib=round(budget.memory_mib),
        memory_used_mib=round(now.memory_mib),
        request_vram_mib=round(request.vram_mib), request_memory_mib=round(request.memory_mib),
        worker_vram_mib=round(worker.vram_mib), worker_memory_mib=round(worker.memory_mib),
    )
    LOGGER.info("Inference capacity: %s", plan.as_dict())
    return plan
