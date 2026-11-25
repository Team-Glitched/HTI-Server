"""Noise removal before model selection: adaptive GTCRN denoising (``enhance`` modes), and
``Denoiser``, the pipeline's tool."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import threading

import numpy as np
from scipy.signal import resample_poly

from app.models import weights_path
from app.pipeline.types import AudioBuffer
from app.tool.device import torch_device

LOGGER = logging.getLogger(__name__)
ENHANCEMENT_MODES = frozenset({"auto", "off", "denoise"})

_MIN_ENHANCE_SAMPLES = 2_048
_MODEL_LOCK = threading.Lock()
_LOADED_MODELS: dict[tuple[str, str], object] = {}


@dataclass(frozen=True)
class EnhancementReport:
    samples: np.ndarray
    applied: str
    mode: str
    snr_db: float | None = None
    noise_ratio: float | None = None


@dataclass(frozen=True)
class EnhancerWeights:
    """Enhancement checkpoint: GTCRN is bundled."""

    gtcrn: Path = weights_path("gtcrn", "model_trained_on_dns3.tar")


def _resample(
    samples: np.ndarray,
    orig_sr: int,
    target_sr: int,
    *,
    target_len: int | None = None,
) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if orig_sr == target_sr or arr.size == 0:
        out = arr
    else:
        try:
            import soxr

            out = soxr.resample(arr, orig_sr, target_sr, quality="HQ").astype(np.float32)
        except ImportError:
            factor = math.gcd(orig_sr, target_sr)
            up = target_sr // factor
            down = orig_sr // factor
            out = resample_poly(arr, up, down).astype(np.float32)
    if target_len is not None:
        if len(out) < target_len:
            out = np.pad(out, (0, target_len - len(out)))
        elif len(out) > target_len:
            out = out[:target_len]
    return out.astype(np.float32)


def _clamp_relative_peak(signal: np.ndarray, peak_ref: float) -> np.ndarray:
    max_allowed = max(1.0, peak_ref)
    peak = float(np.max(np.abs(signal))) if signal.size else 0.0
    if peak > max_allowed:
        signal = signal * (max_allowed / peak)
    return signal.astype(np.float32)


def _get_gtcrn_model(checkpoint_path: Path):
    key = ("gtcrn", str(checkpoint_path.resolve()))
    cached = _LOADED_MODELS.get(key)
    if cached is not None:
        return cached
    with _MODEL_LOCK:
        cached = _LOADED_MODELS.get(key)
        if cached is not None:
            return cached
        import torch
        from app.models.gtcrn.model import GTCRN

        model = GTCRN().eval()
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state)
        model.to(torch_device())
        window = torch.hann_window(512).pow(0.5)
        bundle = (model, window)
        _LOADED_MODELS[key] = bundle
        return bundle


def warmup_gtcrn(ckpt: Path = EnhancerWeights.gtcrn) -> None:
    """Preload GTCRN during startup so the first noisy request incurs zero model-load delay."""
    if not ckpt.is_file():
        return
    try:
        dummy = np.full(4_096, 0.01, dtype=np.float32)
        _denoise_gtcrn(dummy, 22_050, ckpt)
    except Exception:
        LOGGER.warning("GTCRN preload failed; enhancer warmup skipped", exc_info=True)


def _restore_high_band(
    orig: np.ndarray,
    orig_low_band: np.ndarray,
    enhanced_low_band: np.ndarray,
) -> np.ndarray:
    """Preserve >7.8 kHz consonants/rearticulation texture scaled by speech gain."""
    win = 1_024
    hop = 256
    if orig.size < win:
        return enhanced_low_band
    high_band = orig - orig_low_band
    f_in = np.lib.stride_tricks.sliding_window_view(orig_low_band, win)[::hop]
    f_en = np.lib.stride_tricks.sliding_window_view(enhanced_low_band, win)[::hop]
    rms_in = np.sqrt(np.mean(f_in.astype(np.float64) ** 2, axis=1) + 1e-12)
    rms_en = np.sqrt(np.mean(f_en.astype(np.float64) ** 2, axis=1) + 1e-12)
    gain_f = np.clip(rms_en / rms_in, 0.0, 1.0).astype(np.float32)
    centers = np.arange(len(rms_en)) * hop + win // 2
    sample_gain = np.interp(np.arange(orig.size), centers, gain_f).astype(np.float32)
    return (enhanced_low_band + high_band * sample_gain).astype(np.float32)


def _denoise_gtcrn(
    samples: np.ndarray,
    sample_rate: int,
    checkpoint_path: Path,
) -> tuple[np.ndarray, dict[str, float]]:
    import torch

    model, window = _get_gtcrn_model(checkpoint_path)
    x16 = _resample(samples, sample_rate, 16_000)
    spec_in = torch.stft(
        torch.from_numpy(x16),
        n_fft=512,
        hop_length=256,
        win_length=512,
        window=window,
        return_complex=True,
    )
    with torch.inference_mode():
        out_real = model(torch.view_as_real(spec_in)[None].to(torch_device()))[0].cpu()
    spec_out = torch.view_as_complex(out_real.contiguous())
    enh16 = torch.istft(
        spec_out,
        n_fft=512,
        hop_length=256,
        win_length=512,
        window=window,
        length=len(x16),
    ).numpy()

    e_in = float(np.mean(x16 ** 2)) + 1e-12
    noise_ratio = float(np.mean((x16 - enh16) ** 2) / e_in)

    mag = torch.abs(spec_in).numpy()
    f_rms = np.sqrt(np.mean(mag ** 2, axis=0))
    p15 = float(np.percentile(f_rms, 15))
    p25 = float(np.percentile(f_rms, 25))
    p90 = float(np.percentile(f_rms, 90))
    snr_db = float(20.0 * np.log10(max(p90, 1e-7) / max(p15, 1e-7)))
    bg_idx = f_rms <= max(p25 * 1.2, 1e-5)
    bg_band = mag[7:128, bg_idx] if np.any(bg_idx) else mag[7:128, :]
    gmean = np.exp(np.mean(np.log(bg_band + 1e-8), axis=0))
    amean = np.mean(bg_band + 1e-8, axis=0)
    bg_flat = float(np.median(gmean / amean))

    if sample_rate <= 16_000:
        enhanced = _resample(enh16, 16_000, sample_rate, target_len=len(samples))
    else:
        low_orig = _resample(x16, 16_000, sample_rate, target_len=len(samples))
        enh_sr = _resample(enh16, 16_000, sample_rate, target_len=len(samples))
        enhanced = _restore_high_band(samples, low_orig, enh_sr)

    peak_in = float(np.max(np.abs(samples)))
    enhanced = _clamp_relative_peak(enhanced, peak_in)
    return enhanced, {
        "snr_db": snr_db,
        "noise_ratio": noise_ratio,
        "bg_flat": bg_flat,
    }


def enhance_audio(
    samples: np.ndarray,
    sample_rate: int,
    *,
    mode: str = "auto",
    weights: EnhancerWeights = EnhancerWeights(),
) -> EnhancementReport:
    """Apply noise suppression according to mode."""
    normalized_mode = str(mode or "auto").strip().lower()
    if normalized_mode not in ENHANCEMENT_MODES:
        raise ValueError(
            f"enhancement mode must be one of {sorted(ENHANCEMENT_MODES)}, received {mode!r}"
        )
    arr = np.asarray(samples, dtype=np.float32)
    if (
        normalized_mode == "off"
        or arr.ndim != 1
        or arr.size < _MIN_ENHANCE_SAMPLES
        or not np.isfinite(arr).all()
        or float(np.max(np.abs(arr))) < 1e-4
    ):
        return EnhancementReport(samples=arr, applied="none", mode=normalized_mode)

    gtcrn_ckpt = weights.gtcrn

    if normalized_mode == "denoise":
        if not gtcrn_ckpt.is_file():
            return EnhancementReport(samples=arr, applied="none", mode=normalized_mode)
        enh, stats = _denoise_gtcrn(arr, sample_rate, gtcrn_ckpt)
        return EnhancementReport(
            samples=enh,
            applied="gtcrn",
            mode=normalized_mode,
            snr_db=stats["snr_db"],
            noise_ratio=stats["noise_ratio"],
        )

    # mode == "auto": run fast GTCRN probe once, keep GTCRN output when significant noise
    # is present, and pass clean solo humming untouched.
    if not gtcrn_ckpt.is_file():
        return EnhancementReport(samples=arr, applied="none", mode=normalized_mode)

    n_fr = max(1, 1 + len(arr) // 256)
    from app.models.hti_vocal.periodicity import yin_periodicity_track

    yp = yin_periodicity_track(arr, sample_rate, n_fr, 256)
    padded = np.pad(arr, (1_024, 1_024))
    fr = np.lib.stride_tricks.sliding_window_view(padded, 2_048)[::256][: len(yp)]
    rms_t = np.sqrt(np.mean(fr.astype(np.float64) ** 2, axis=1))
    rms_p90 = float(np.percentile(rms_t, 90))
    act = rms_t >= 0.35 * rms_p90
    yp_act = float(np.median(yp[act])) if np.any(act) else 0.0

    enh_gtcrn, stats = _denoise_gtcrn(arr, sample_rate, gtcrn_ckpt)
    is_pure_clean_tone = yp_act >= 0.96 and stats["bg_flat"] < 0.08
    if is_pure_clean_tone:
        return EnhancementReport(
            samples=arr,
            applied="none",
            mode=normalized_mode,
            snr_db=stats["snr_db"],
            noise_ratio=stats["noise_ratio"],
        )

    if stats["noise_ratio"] >= 0.025 or (stats["snr_db"] < 26.0 and yp_act < 0.94):
        return EnhancementReport(
            samples=enh_gtcrn,
            applied="gtcrn",
            mode=normalized_mode,
            snr_db=stats["snr_db"],
            noise_ratio=stats["noise_ratio"],
        )

    return EnhancementReport(
        samples=arr,
        applied="none",
        mode=normalized_mode,
        snr_db=stats["snr_db"],
        noise_ratio=stats["noise_ratio"],
    )


@dataclass(frozen=True)
class Denoised:
    audio: AudioBuffer
    # The backend that ran ("none" or "gtcrn"), reported as diagnostics.enhancement.
    applied: str


class Denoiser:
    """The pipeline's noise-removal stage. A failure keeps the original audio."""

    def __init__(self, weights: EnhancerWeights = EnhancerWeights(), default_mode: str | None = None) -> None:
        self.weights = weights
        self.default_mode = default_mode or "auto"

    def warmup(self) -> None:
        """Load GTCRN before the first request, unless enhancement is off by default."""
        if self.default_mode.strip().lower() != "off":
            warmup_gtcrn(self.weights.gtcrn)

    def run(self, audio: AudioBuffer, mode: str | None = None) -> Denoised:
        mode = (mode or self.default_mode).strip().lower()
        if mode not in ENHANCEMENT_MODES:
            raise ValueError(f"enhance must be one of {sorted(ENHANCEMENT_MODES)}, received {mode!r}")
        if mode == "off":
            return Denoised(audio, "none")
        try:
            report = enhance_audio(audio.samples, audio.sample_rate, mode=mode, weights=self.weights)
        except Exception:
            LOGGER.warning("Audio enhancement failed; using original audio", exc_info=True)
            return Denoised(audio, "none")
        if report.applied == "none":
            return Denoised(audio, "none")
        return Denoised(AudioBuffer(report.samples, audio.sample_rate, audio.duration_seconds), report.applied)
