"""Noise removal before model selection: adaptive GTCRN denoising, HDemucs vocal separation and
Conv-TasNet speaker separation (``enhance`` modes), and ``Denoiser``, the pipeline's tool."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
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
ENHANCEMENT_MODES = frozenset({"auto", "off", "denoise", "vocal", "speaker"})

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
    """Enhancement checkpoints: GTCRN is bundled; HDemucs and Conv-TasNet run only when mounted."""

    gtcrn: Path = weights_path("gtcrn", "model_trained_on_dns3.tar")
    hdemucs: Path = weights_path("hdemucs", "hdemucs_high_trained.pt")
    convtasnet: Path = weights_path("convtasnet", "conv_tasnet_base_libri2mix.pt")


def _torchaudio_available() -> bool:
    return importlib.util.find_spec("torchaudio") is not None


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


def _get_hdemucs_model(checkpoint_path: Path):
    key = ("hdemucs", str(checkpoint_path.resolve()))
    cached = _LOADED_MODELS.get(key)
    if cached is not None:
        return cached
    with _MODEL_LOCK:
        cached = _LOADED_MODELS.get(key)
        if cached is not None:
            return cached
        import torch
        import torchaudio

        model = torchaudio.models.hdemucs_high(sources=["drums", "bass", "other", "vocals"])
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval().to(torch_device())
        _LOADED_MODELS[key] = model
        return model


def _get_convtasnet_model(checkpoint_path: Path):
    key = ("convtasnet", str(checkpoint_path.resolve()))
    cached = _LOADED_MODELS.get(key)
    if cached is not None:
        return cached
    with _MODEL_LOCK:
        cached = _LOADED_MODELS.get(key)
        if cached is not None:
            return cached
        import torch
        import torchaudio

        model = torchaudio.models.ConvTasNet(num_sources=2)
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval().to(torch_device())
        _LOADED_MODELS[key] = model
        return model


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
    bg_crest = float(np.median(np.max(bg_band, axis=0) / (np.mean(bg_band, axis=0) + 1e-8)))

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
        "bg_crest": bg_crest,
    }


def _separate_vocals_hdemucs(
    samples: np.ndarray,
    sample_rate: int,
    checkpoint_path: Path,
) -> np.ndarray:
    import torch

    model = _get_hdemucs_model(checkpoint_path)
    x44 = _resample(samples, sample_rate, 44_100)
    ref_std = max(float(np.std(x44)), 1e-5)
    norm_x44 = (x44 / ref_std).astype(np.float32)

    chunk_len = 529_200  # 12.0s at 44.1 kHz
    overlap = 44_100     # 1.0s linear crossfade
    total = len(norm_x44)
    if total <= chunk_len:
        t_in = torch.from_numpy(norm_x44)[None, None, :].repeat(1, 2, 1).to(torch_device())
        with torch.inference_mode():
            voc44 = model(t_in)[0, 3].mean(dim=0).cpu().numpy()
    else:
        step = chunk_len - overlap
        acc = np.zeros(total, dtype=np.float64)
        wsum = np.zeros(total, dtype=np.float64)
        for start in range(0, total, step):
            end = min(total, start + chunk_len)
            seg = norm_x44[start:end]
            t_in = torch.from_numpy(seg)[None, None, :].repeat(1, 2, 1).to(torch_device())
            with torch.inference_mode():
                voc_seg = model(t_in)[0, 3].mean(dim=0).cpu().numpy()
            w = np.ones(len(voc_seg), dtype=np.float64)
            if start > 0:
                fade = min(overlap, len(voc_seg) // 2)
                w[:fade] = np.linspace(0.0, 1.0, fade)
            if end < total:
                fade = min(overlap, len(voc_seg) // 2)
                w[-fade:] = np.linspace(1.0, 0.0, fade)
            acc[start:end] += voc_seg * w
            wsum[start:end] += w
            if end == total:
                break
        voc44 = (acc / np.maximum(wsum, 1e-8)).astype(np.float32)

    voc44 = (voc44 * ref_std).astype(np.float32)
    out = _resample(voc44, 44_100, sample_rate, target_len=len(samples))
    return _clamp_relative_peak(out, float(np.max(np.abs(samples))))


def _separate_speaker_convtasnet(
    samples: np.ndarray,
    sample_rate: int,
    checkpoint_path: Path,
) -> np.ndarray:
    import torch

    model = _get_convtasnet_model(checkpoint_path)
    x8 = _resample(samples, sample_rate, 8_000)
    with torch.inference_mode():
        est = model(torch.from_numpy(x8)[None, None, :].to(torch_device()))[0].cpu().numpy()

    s0, s1 = est[0], est[1]
    p0 = (float(np.dot(s0, x8)) / (float(np.dot(s0, s0)) + 1e-12)) * s0
    p1 = (float(np.dot(s1, x8)) / (float(np.dot(s1, s1)) + 1e-12)) * s1
    if len(p0) >= 800:
        f0 = np.sqrt(np.mean(np.lib.stride_tricks.sliding_window_view(p0, 800)[::200] ** 2, axis=1))
        f1 = np.sqrt(np.mean(np.lib.stride_tricks.sliding_window_view(p1, 800)[::200] ** 2, axis=1))
        dom_score_0 = float(np.percentile(f0, 96))
        dom_score_1 = float(np.percentile(f1, 96))
    else:
        dom_score_0 = float(np.sqrt(np.mean(p0 ** 2)))
        dom_score_1 = float(np.sqrt(np.mean(p1 ** 2)))
    dom8, sub8 = (p0, p1) if dom_score_0 >= dom_score_1 else (p1, p0)

    if sample_rate <= 8_000 or samples.size < 1_024:
        out = _resample(dom8.astype(np.float32), 8_000, sample_rate, target_len=len(samples))
        return _clamp_relative_peak(out, float(np.max(np.abs(samples))))

    dom_sr = _resample(dom8.astype(np.float32), 8_000, sample_rate, target_len=len(samples))
    sub_sr = _resample(sub8.astype(np.float32), 8_000, sample_rate, target_len=len(samples))
    n_fft = 1_024
    win = torch.hann_window(n_fft)
    stft_mix = torch.stft(torch.from_numpy(samples), n_fft, 256, n_fft, win, return_complex=True)
    mag_dom = torch.abs(torch.stft(torch.from_numpy(dom_sr), n_fft, 256, n_fft, win, return_complex=True))
    mag_sub = torch.abs(torch.stft(torch.from_numpy(sub_sr), n_fft, 256, n_fft, win, return_complex=True))
    mask = (mag_dom ** 1.5) / (mag_dom ** 1.5 + mag_sub ** 1.5 + 1e-8)

    lo_bin = max(1, round(300.0 * n_fft / sample_rate))
    hi_bin = min(mask.shape[0] - 1, max(lo_bin + 1, round(3_800.0 * n_fft / sample_rate)))
    if hi_bin < mask.shape[0]:
        hi_ratio = mask[lo_bin:hi_bin, :].mean(dim=0, keepdim=True)
        mask[hi_bin:, :] = hi_ratio

    out = torch.istft(stft_mix * mask, n_fft, 256, n_fft, win, length=len(samples)).numpy()
    return _clamp_relative_peak(out.astype(np.float32), float(np.max(np.abs(samples))))


def _maybe_post_denoise(
    samples: np.ndarray,
    sample_rate: int,
    prefix: str,
    mode: str,
    gtcrn_ckpt: Path,
) -> EnhancementReport:
    if not gtcrn_ckpt.is_file():
        return EnhancementReport(samples=samples, applied=prefix, mode=mode)
    enh, stats = _denoise_gtcrn(samples, sample_rate, gtcrn_ckpt)
    if stats["noise_ratio"] >= 0.04:
        return EnhancementReport(
            samples=enh,
            applied=f"{prefix}+gtcrn",
            mode=mode,
            snr_db=stats["snr_db"],
            noise_ratio=stats["noise_ratio"],
        )
    return EnhancementReport(
        samples=samples,
        applied=prefix,
        mode=mode,
        snr_db=stats["snr_db"],
        noise_ratio=stats["noise_ratio"],
    )


def enhance_audio(
    samples: np.ndarray,
    sample_rate: int,
    *,
    mode: str = "auto",
    weights: EnhancerWeights = EnhancerWeights(),
) -> EnhancementReport:
    """Apply noise suppression / vocal separation / speaker separation according to mode."""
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
    hdemucs_ckpt = weights.hdemucs
    convtasnet_ckpt = weights.convtasnet
    has_ta = _torchaudio_available()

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

    if normalized_mode == "vocal":
        if has_ta and hdemucs_ckpt.is_file():
            vocals = _separate_vocals_hdemucs(arr, sample_rate, hdemucs_ckpt)
            return _maybe_post_denoise(vocals, sample_rate, "hdemucs", normalized_mode, gtcrn_ckpt)
        if gtcrn_ckpt.is_file():
            enh, stats = _denoise_gtcrn(arr, sample_rate, gtcrn_ckpt)
            return EnhancementReport(
                samples=enh,
                applied="gtcrn",
                mode=normalized_mode,
                snr_db=stats["snr_db"],
                noise_ratio=stats["noise_ratio"],
            )
        return EnhancementReport(samples=arr, applied="none", mode=normalized_mode)

    if normalized_mode == "speaker":
        if has_ta and convtasnet_ckpt.is_file():
            fg = _separate_speaker_convtasnet(arr, sample_rate, convtasnet_ckpt)
            return _maybe_post_denoise(fg, sample_rate, "convtasnet", normalized_mode, gtcrn_ckpt)
        if gtcrn_ckpt.is_file():
            enh, stats = _denoise_gtcrn(arr, sample_rate, gtcrn_ckpt)
            return EnhancementReport(
                samples=enh,
                applied="gtcrn",
                mode=normalized_mode,
                snr_db=stats["snr_db"],
                noise_ratio=stats["noise_ratio"],
            )
        return EnhancementReport(samples=arr, applied="none", mode=normalized_mode)

    # mode == "auto": run fast GTCRN probe once, route to HDemucs on musical chord bleed,
    # keep GTCRN output when significant noise is present, and pass clean solo humming untouched.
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

    is_music_bleed = (
        has_ta
        and hdemucs_ckpt.is_file()
        and yp_act < 0.90
        and stats["snr_db"] < 22.0
        and stats["bg_flat"] < 0.12
        and stats["bg_crest"] > 18.0
        and stats["noise_ratio"] >= 0.12
    )
    if is_music_bleed:
        vocals = _separate_vocals_hdemucs(arr, sample_rate, hdemucs_ckpt)
        return _maybe_post_denoise(vocals, sample_rate, "hdemucs", normalized_mode, gtcrn_ckpt)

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
    # The backend that ran ("none", "gtcrn", "hdemucs+gtcrn", ...), reported as diagnostics.enhancement.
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
