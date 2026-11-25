from __future__ import annotations

import math

import numpy as np

from app.convert.domain.models import AudioBuffer, PitchFrame, PitchTrack


class YinPitchExtractor:
    """A dependency-light YIN baseline for clean, monophonic humming and singing."""

    name = "yin-baseline-v1"

    def __init__(
        self,
        frame_length: int = 2_048,
        hop_length: int = 256,
        fmin: float = 65.0,
        fmax: float = 1_200.0,
        yin_threshold: float = 0.16,
        silence_rms: float = 0.004,
    ) -> None:
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.fmin = fmin
        self.fmax = fmax
        self.yin_threshold = yin_threshold
        self.silence_rms = silence_rms

    def extract(
        self,
        audio: AudioBuffer,
        *,
        min_note_seconds: float = 0.08,
        enhance: str | None = None,
    ) -> PitchTrack:
        del min_note_seconds, enhance
        samples = np.asarray(audio.samples, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError("pitch extractor expects mono audio")
        if len(samples) < self.frame_length:
            samples = np.pad(samples, (0, self.frame_length - len(samples)))

        window = np.hanning(self.frame_length).astype(np.float32)
        frame_starts = range(0, max(1, len(samples) - self.frame_length + 1), self.hop_length)
        raw: list[tuple[float | None, float, float, float]] = []
        previous_spectrum: np.ndarray | None = None

        for start in frame_starts:
            frame = samples[start : start + self.frame_length]
            if len(frame) < self.frame_length:
                frame = np.pad(frame, (0, self.frame_length - len(frame)))
            rms = float(np.sqrt(np.mean(np.square(frame), dtype=np.float64)))
            spectrum = np.abs(np.fft.rfft((frame - float(np.mean(frame))) * window))
            flux = 0.0 if previous_spectrum is None else float(
                np.maximum(spectrum - previous_spectrum, 0).sum() / (spectrum.sum() + 1e-9)
            )
            previous_spectrum = spectrum
            if rms < self.silence_rms:
                raw.append((None, 0.0, rms, flux))
                continue
            frequency, confidence = self._yin_frequency(frame, audio.sample_rate)
            midi = None if frequency is None else 69 + 12 * math.log2(frequency / 440.0)
            raw.append((midi, confidence, rms, flux))

        fluxes = np.asarray([item[3] for item in raw], dtype=np.float64)
        median_flux = float(np.median(fluxes)) if len(fluxes) else 0.0
        mad_flux = float(np.median(np.abs(fluxes - median_flux))) if len(fluxes) else 0.0
        onset_threshold = median_flux + max(0.025, 3.0 * mad_flux)

        frames: list[PitchFrame] = []
        for index, (midi, confidence, rms, flux) in enumerate(raw):
            local_peak = (
                flux >= onset_threshold
                and (index == 0 or flux >= fluxes[index - 1])
                and (index == len(raw) - 1 or flux >= fluxes[index + 1])
            )
            voiced_after_silence = midi is not None and (
                index == 0 or raw[index - 1][0] is None
            )
            frames.append(
                PitchFrame(
                    time_seconds=index * self.hop_length / audio.sample_rate,
                    midi_pitch=midi,
                    confidence=confidence,
                    rms=rms,
                    onset=bool(local_peak or voiced_after_silence),
                )
            )

        return PitchTrack(tuple(frames), audio.duration_seconds, self.name)

    def _yin_frequency(self, frame: np.ndarray, sample_rate: int) -> tuple[float | None, float]:
        centered = frame.astype(np.float64) - float(np.mean(frame))
        size = len(centered)
        max_tau = min(size // 2, int(sample_rate / self.fmin))
        min_tau = max(2, int(sample_rate / self.fmax))
        if max_tau <= min_tau:
            return None, 0.0

        fft_size = 1 << (2 * size - 1).bit_length()
        spectrum = np.fft.rfft(centered, n=fft_size)
        autocorrelation = np.fft.irfft(spectrum * np.conjugate(spectrum), n=fft_size)[: max_tau + 1]
        squared = centered * centered
        prefix = np.concatenate(([0.0], np.cumsum(squared)))
        taus = np.arange(max_tau + 1)
        left_energy = prefix[size - taus]
        right_energy = prefix[size] - prefix[taus]
        difference = np.maximum(0.0, left_energy + right_energy - 2.0 * autocorrelation)
        cumulative = np.cumsum(difference[1:])
        cmnd = np.ones(max_tau + 1, dtype=np.float64)
        cmnd[1:] = difference[1:] * np.arange(1, max_tau + 1) / np.maximum(cumulative, 1e-12)

        candidates = np.flatnonzero(cmnd[min_tau : max_tau + 1] < self.yin_threshold)
        if candidates.size:
            tau = int(candidates[0] + min_tau)
            while tau + 1 <= max_tau and cmnd[tau + 1] < cmnd[tau]:
                tau += 1
        else:
            tau = int(np.argmin(cmnd[min_tau : max_tau + 1]) + min_tau)
            if cmnd[tau] > 0.32:
                return None, max(0.0, 1.0 - float(cmnd[tau]))

        refined_tau = float(tau)
        if 1 <= tau < max_tau:
            left, center, right = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
            denominator = left - 2 * center + right
            if abs(denominator) > 1e-12:
                refined_tau += 0.5 * (left - right) / denominator
        frequency = sample_rate / refined_tau
        if not self.fmin <= frequency <= self.fmax:
            return None, 0.0
        return float(frequency), max(0.0, min(1.0, 1.0 - float(cmnd[tau])))

