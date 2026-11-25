"""Bounded signal heuristics, not a learned voice/instrument classifier."""

from dataclasses import dataclass
import numpy as np
from scipy.signal import find_peaks, resample_poly
from math import gcd
from app.convert.domain.models import AudioBuffer

VERSION = "signal-rules-v1"


@dataclass(frozen=True)
class RoutingDecision:
    engine: str
    kind: str
    reason: str
    metrics: dict

    def as_dict(self):
        return dict(
            engine=self.engine,
            kind=self.kind,
            reason=self.reason,
            version=VERSION,
            metrics=self.metrics,
        )


def _harmonic_fit(frame, rate):
    size = 16384
    spectrum = np.abs(
        np.fft.rfft((frame - frame.mean()) * np.hanning(len(frame)), n=size)
    )
    peaks, _ = find_peaks(
        spectrum, prominence=max(float(spectrum.max()) * 0.025, 1e-9), distance=5
    )
    frequencies = peaks * rate / size
    valid = (frequencies >= 70) & (frequencies <= 4000)
    frequencies = frequencies[valid]
    energy = spectrum[peaks[valid]] ** 2
    if not len(energy):
        return 0.0, 1.0, 0.0
    # Discard tiny peaks; grouping integer harmonics prevents counting overtones as notes.
    keep = energy >= energy.max() * 0.004
    frequencies = frequencies[keep]
    energy = energy[keep]
    candidates = np.concatenate([frequencies, frequencies / 2, frequencies / 3])
    best = 0.0
    for f0 in candidates[(candidates >= 70) & (candidates <= 1200)]:
        ratios = frequencies / f0
        harmonic = np.rint(ratios)
        match = (
            (harmonic >= 1)
            & (harmonic <= 12)
            & (np.abs(ratios - harmonic) <= np.maximum(0.025, ratios * 0.012))
        )
        present = set(harmonic[match].astype(int))
        if 1 not in present and not ({2, 3, 4} <= present):
            continue
        best = max(best, float(energy[match].sum() / energy.sum()))
    # Flat, broadband spectra must not be mistaken for several musical fundamentals.
    flatness = float(
        np.exp(np.mean(np.log(spectrum[60:2500] + 1e-9)))
        / (np.mean(spectrum[60:2500]) + 1e-9)
    )
    centered = frame - frame.mean()
    power = np.abs(np.fft.rfft(centered, n=8192)) ** 2
    ac = np.fft.irfft(power, n=8192)
    periodicity = float(np.max(ac[int(rate / 1200) : int(rate / 70)]) / (ac[0] + 1e-12))
    return best, flatness, periodicity


def route_audio(audio: AudioBuffer) -> RoutingDecision:
    samples = np.asarray(audio.samples, dtype=np.float64)
    if samples.ndim != 1 or not len(samples) or not np.all(np.isfinite(samples)):
        raise ValueError("분석할 오디오 신호가 올바르지 않습니다.")
    samples = samples - float(np.mean(samples))
    rate = 22050
    if audio.sample_rate != rate:
        divisor = gcd(audio.sample_rate, rate)
        samples = resample_poly(samples, rate // divisor, audio.sample_rate // divisor)
    if len(samples) < rate * 0.15 or np.sqrt(np.mean(samples * samples)) < 0.0005:
        raise ValueError(
            "녹음에서 분석할 소리를 찾지 못했습니다. 음량을 확인해 주세요."
        )
    window = 4096
    hop = 2205
    starts = list(range(0, len(samples) - window + 1, hop))
    if starts and starts[-1] != len(samples) - window:
        starts.append(len(samples) - window)
    frames = [samples[i : i + window] for i in starts]
    if not frames:
        frames = [np.pad(samples, (0, max(0, window - len(samples))))]
    rms = np.array([np.sqrt(np.mean(f * f)) for f in frames])
    active = rms > max(0.0005, float(rms.max()) * 0.06)
    fits = []
    poly = []
    flat = []
    periods = []
    for frame, is_active in zip(frames, active):
        if not is_active:
            poly.append(False)
            continue
        fit, flatness, periodicity = _harmonic_fit(frame, rate)
        fits.append(fit)
        flat.append(flatness)
        periods.append(periodicity)
        poly.append(fit < 0.82 and flatness < 0.12)
    longest = run = 0
    for value in poly:
        run = run + 1 if value else 0
        longest = max(longest, run)
    active_indices = np.flatnonzero(active)
    if not len(active_indices):
        raise ValueError(
            "녹음에서 분석할 소리를 찾지 못했습니다. 음량을 확인해 주세요."
        )
    boundary_poly = bool(poly[active_indices[0]] or poly[active_indices[-1]])
    active_count = max(1, int(active.sum()))
    poly_ratio = sum(poly) / active_count
    tonal_ratio = float(np.mean(np.array(flat) < 0.12)) if flat else 0.0
    # Repeated fast attacks followed by decay are an instrument hint, not a source identity.
    envelope = np.sqrt(
        np.mean(
            np.pad(samples, (0, (-len(samples)) % 441)).reshape(-1, 441) ** 2, axis=1
        )
    )
    attacks, _ = find_peaks(
        envelope, prominence=max(0.002, float(envelope.max()) * 0.25), distance=15
    )
    decays = sum(
        1
        for i in attacks
        if i + 15 < len(envelope) and envelope[i + 15] < envelope[i] * 0.45
    )
    metrics = dict(
        activeFrames=active_count,
        polyphonicFraction=round(poly_ratio, 3),
        longestPolyphonicRun=longest,
        lowFlatnessFraction=round(tonal_ratio, 3),
        decayingAttacks=decays,
        periodicFraction=round(float(np.mean(np.array(periods) > 0.75)), 3),
    )
    if longest >= 3 and poly_ratio >= 0.015 and tonal_ratio > 0.6:
        return RoutingDecision(
            "BASIC_PITCH",
            "POLYPHONIC",
            "동시에 여러 음이 감지되어 악기용 변환을 사용합니다.",
            metrics,
        )
    if decays >= 1 and tonal_ratio > 0.9:
        return RoutingDecision(
            "BASIC_PITCH",
            "PERCUSSIVE",
            "뚜렷한 어택과 감쇠가 감지되어 악기용 변환을 사용합니다.",
            metrics,
        )
    if (
        fits
        and longest <= 1
        and not boundary_poly
        and np.mean(np.array(fits) > 0.82) > 0.7
        and np.mean(np.array(periods) > 0.75) > 0.7
    ):
        return RoutingDecision(
            "HTI",
            "MONOPHONIC",
            "한 음씩 이어지는 신호로 판단해 단선율 변환을 사용합니다.",
            metrics,
        )
    return RoutingDecision(
        "BASIC_PITCH",
        "UNCERTAIN",
        "소리 종류가 모호해 여러 음을 보존하는 변환을 사용합니다. 결과를 확인해 주세요.",
        metrics,
    )
