"""Every environment variable the service reads, parsed and validated once at startup.

No other module reads the environment: the rest of the service receives these settings.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
import os
from pathlib import Path

from app.convert.infrastructure.torch_device import DEVICES
from app.models.hti_vocal import V4_CHECKPOINT

DEFAULT_MODEL_PATH = V4_CHECKPOINT
TRANSCRIPTIONS_DIR = Path(__file__).resolve().parent.parent / "data" / "transcriptions"


@dataclass(frozen=True)
class RefinementSettings:
    """Overrides of the neural extractor's refinement steps (``HTI_<FIELD>`` in upper case).

    ``None`` (variable unset) keeps the step's own default, some of which depend on which optional
    models are mounted.
    """

    hybrid_refinement: bool | None = None
    low_register_refinement: bool | None = None
    use_rmvpe: bool | None = None
    use_some: bool | None = None
    consensus_voicing_rescue: bool | None = None
    anchor_measured_pitch: bool | None = None
    absorb_approach_slides: bool | None = None
    cue_agreement_rearticulation: bool | None = None
    suppress_unvoiced_hallucinations: bool | None = None
    melodic_scale_calibration: bool | None = None
    melodic_interval_refinement: bool | None = None
    note_boundary_calibration: bool | None = None
    note_level_calibration: bool | None = None
    note_rearticulation_calibration: bool | None = None

    def as_kwargs(self) -> dict[str, bool | None]:
        return {item.name: getattr(self, item.name) for item in fields(self)}


@dataclass(frozen=True)
class Settings:
    cors_origins: tuple[str, ...] = ("*",)
    # Pitch engine for humming: the v4 neural extractor, or YIN.
    pitch_engine: str = "neural"
    model_path: Path = DEFAULT_MODEL_PATH
    allow_yin_fallback: bool = False
    normalize_quiet_input: bool = True
    # Every torch model runs on this device: auto, cuda, mps or cpu.
    device: str = "auto"
    concurrency_candidates: tuple[int, ...] = (1, 2, 3, 4)
    vram_budget_fraction: float = 0.85
    memory_budget_fraction: float = 0.85
    # Python of the Basic Pitch environment; without it INSTRUMENT conversion is unavailable.
    basic_pitch_python: str | None = None
    # Default enhancement when a caller does not choose one; None keeps the extractor's "auto".
    enhancement_mode: str | None = None
    preserve_short_repeats: bool | None = None
    # Enhancement checkpoint overrides; None keeps app/models/<model>/weights/.
    gtcrn_model_path: Path | None = None
    hdemucs_model_path: Path | None = None
    convtasnet_model_path: Path | None = None
    refinement: RefinementSettings = field(default_factory=RefinementSettings)
    transcriptions_dir: Path = TRANSCRIPTIONS_DIR


def parse_candidates(text: str) -> tuple[int, ...]:
    try:
        values = sorted({int(item) for item in text.split(",") if item.strip()})
    except ValueError as exc:
        raise ValueError(f"HTI_CONCURRENCY_CANDIDATES must list integers, received {text!r}") from exc
    if not values or values[0] < 1:
        raise ValueError(f"HTI_CONCURRENCY_CANDIDATES must list positive integers, received {text!r}")
    return tuple(values)


def load_env(environ: Mapping[str, str] = os.environ) -> Settings:
    """Settings from ``environ``; invalid values fail startup."""

    def text(name: str) -> str | None:
        value = environ.get(name)
        return value if value else None

    def flag(name: str, default: bool) -> bool:
        return environ.get(name, "true" if default else "false").lower() == "true"

    def optional_flag(name: str) -> bool | None:
        value = environ.get(name)
        return None if value is None else value.lower() == "true"

    def optional_path(name: str) -> Path | None:
        return Path(value) if (value := text(name)) else None

    def fraction(name: str) -> float:
        value = float(environ.get(name, "0.85"))
        if not 0 < value <= 1:
            raise ValueError(f"{name} must be in (0, 1], received {value}")
        return value

    device = environ.get("HTI_DEVICE", "auto").strip().lower()
    if device not in DEVICES:
        raise ValueError(f"HTI_DEVICE must be one of {list(DEVICES)}, received {device!r}")
    refinement = RefinementSettings(
        **{item.name: optional_flag(f"HTI_{item.name.upper()}") for item in fields(RefinementSettings)}
    )
    return Settings(
        cors_origins=tuple(item.strip() for item in environ.get("HTI_CORS_ORIGINS", "*").split(",")),
        pitch_engine="yin" if environ.get("HTI_PITCH_ENGINE", "neural").lower() == "yin" else "neural",
        model_path=optional_path("HTI_MODEL_PATH") or DEFAULT_MODEL_PATH,
        allow_yin_fallback=environ.get("HTI_ALLOW_YIN_FALLBACK", "false").lower() in {"1", "true", "yes"},
        normalize_quiet_input=flag("HTI_NORMALIZE_QUIET_INPUT", True),
        device=device,
        concurrency_candidates=parse_candidates(environ.get("HTI_CONCURRENCY_CANDIDATES", "1,2,3,4")),
        vram_budget_fraction=fraction("HTI_VRAM_BUDGET_FRACTION"),
        memory_budget_fraction=fraction("HTI_MEMORY_BUDGET_FRACTION"),
        basic_pitch_python=text("HTI_BASIC_PITCH_PYTHON"),
        enhancement_mode=text("HTI_ENHANCEMENT_MODE"),
        preserve_short_repeats=optional_flag("HTI_PRESERVE_SHORT_REPEATS"),
        gtcrn_model_path=optional_path("HTI_GTCRN_MODEL_PATH"),
        hdemucs_model_path=optional_path("HTI_HDEMUCS_MODEL_PATH"),
        convtasnet_model_path=optional_path("HTI_CONVTASNET_MODEL_PATH"),
        refinement=refinement,
    )
