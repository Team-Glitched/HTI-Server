import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from app.application.transcribe import TranscribeAudio
from app.domain.models import AudioBuffer, TranscriptionOptions
from app.infrastructure.audio_enhancer import (
    _torchaudio_available,
    default_convtasnet_checkpoint_path,
    default_gtcrn_checkpoint_path,
    default_hdemucs_checkpoint_path,
    enhance_audio,
)
from app.infrastructure.neural_pitch_extractor import NeuralPitchExtractor


def _harmonic_humming(
    freq_hz: float = 220.0,
    duration_s: float = 1.6,
    sample_rate: int = 22_050,
    amp: float = 0.20,
    lead_silence_s: float = 0.25,
) -> np.ndarray:
    n_lead = int(lead_silence_s * sample_rate)
    n_tone = int(duration_s * sample_rate) - n_lead
    t = np.arange(n_tone, dtype=np.float32) / sample_rate
    tone = amp * (
        0.75 * np.sin(2.0 * np.pi * freq_hz * t)
        + 0.20 * np.sin(4.0 * np.pi * freq_hz * t)
        + 0.05 * np.sin(6.0 * np.pi * freq_hz * t)
    )
    fade = min(int(0.02 * sample_rate), n_tone // 4)
    if fade > 0:
        tone[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        tone[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return np.concatenate([np.zeros(n_lead, dtype=np.float32), tone.astype(np.float32)])


class AudioEnhancerTest(unittest.TestCase):
    def test_gtcrn_preserves_shape_reduces_noise_and_skips_short_or_silent_audio(self) -> None:
        self.assertTrue(default_gtcrn_checkpoint_path().is_file())
        sr = 22_050

        short = _harmonic_humming(duration_s=0.06, sample_rate=sr, lead_silence_s=0.0)
        rep_short = enhance_audio(short, sr, mode="auto")
        self.assertEqual("none", rep_short.applied)
        self.assertEqual(len(short), len(rep_short.samples))

        silent = np.zeros(sr, dtype=np.float32)
        rep_silent = enhance_audio(silent, sr, mode="denoise")
        self.assertEqual("none", rep_silent.applied)

        clean = _harmonic_humming(duration_s=1.8, sample_rate=sr)
        rep_clean = enhance_audio(clean, sr, mode="auto")
        self.assertEqual("none", rep_clean.applied)

        rng = np.random.default_rng(7)
        t = np.arange(len(clean), dtype=np.float32) / sr
        noise = 0.035 * rng.normal(0.0, 1.0, len(clean)).astype(np.float32)
        noise += 0.03 * np.sin(2.0 * np.pi * 60.0 * t)
        noisy = (clean + noise).astype(np.float32)

        rep_noisy = enhance_audio(noisy, sr, mode="auto")
        self.assertEqual("gtcrn", rep_noisy.applied)
        self.assertEqual(len(noisy), len(rep_noisy.samples))
        self.assertEqual(np.float32, rep_noisy.samples.dtype)
        self.assertTrue(np.isfinite(rep_noisy.samples).all())
        lead = int(0.22 * sr)
        raw_floor = float(np.sqrt(np.mean(noisy[:lead] ** 2)))
        enh_floor = float(np.sqrt(np.mean(rep_noisy.samples[:lead] ** 2)))
        self.assertLess(enh_floor, raw_floor * 0.4)

    def test_invalid_mode_and_missing_optional_checkpoint_fallbacks(self) -> None:
        clean = _harmonic_humming(duration_s=1.2, sample_rate=22_050)
        with self.assertRaises(ValueError):
            enhance_audio(clean, 22_050, mode="invalid_mode")

        rep_off = enhance_audio(clean, 22_050, mode="off")
        self.assertEqual("none", rep_off.applied)

        with patch.dict(
            os.environ,
            {
                "HTI_HDEMUCS_MODEL_PATH": "/nonexistent/hdemucs.pt",
                "HTI_CONVTASNET_MODEL_PATH": "/nonexistent/convtasnet.pt",
            },
        ):
            self.assertEqual("gtcrn", enhance_audio(clean, 22_050, mode="vocal").applied)
            self.assertEqual("gtcrn", enhance_audio(clean, 22_050, mode="speaker").applied)

    def test_white_noise_through_neural_extractor_with_enhancer_produces_zero_notes(self) -> None:
        ckpt = (
            Path(__file__).resolve().parents[1]
            / "artifacts"
            / "checkpoints"
            / "humtrans-max-v4-factorized"
            / "vocal-v4-final.pt"
        )
        if not ckpt.is_file():
            self.skipTest("vocal-v4-final.pt missing")
        ext = NeuralPitchExtractor(
            ckpt,
            device="cpu",
            use_rmvpe=False,
            use_some=False,
            enhancement_mode="auto",
        )
        noise = np.random.default_rng(11).normal(0.0, 1e-3, 2 * 22_050).astype(np.float32)
        buf = AudioBuffer(samples=tuple(noise.tolist()), sample_rate=22_050, duration_seconds=2.0)
        tr = ext.extract(buf)
        segs = TranscribeAudio._segment(tr.frames, tr.duration_seconds, 0.08)
        self.assertEqual([], segs)
        self.assertIn(tr.enhancement_applied, {"none", "gtcrn"})

    @unittest.skipUnless(
        _torchaudio_available() and default_hdemucs_checkpoint_path().is_file(),
        "HDemucs optional checkpoint or torchaudio unavailable",
    )
    def test_hdemucs_vocal_mode_and_auto_chord_routing(self) -> None:
        sr = 22_050
        hum = _harmonic_humming(freq_hz=220.0, duration_s=2.0, sample_rate=sr, amp=0.20)
        t = np.arange(len(hum), dtype=np.float32) / sr
        chord = 0.07 * (
            np.sin(2.0 * np.pi * 261.63 * t)
            + 0.8 * np.sin(2.0 * np.pi * 329.63 * t)
            + 0.8 * np.sin(2.0 * np.pi * 392.00 * t)
        )
        mix = (hum + chord).astype(np.float32)
        rep_auto = enhance_audio(mix, sr, mode="auto")
        self.assertTrue(rep_auto.applied.startswith("hdemucs"))
        rep_voc = enhance_audio(mix, sr, mode="vocal")
        self.assertTrue(rep_voc.applied.startswith("hdemucs"))
        self.assertEqual(len(mix), len(rep_voc.samples))
        self.assertTrue(np.isfinite(rep_voc.samples).all())

    @unittest.skipUnless(
        _torchaudio_available() and default_convtasnet_checkpoint_path().is_file(),
        "Conv-TasNet optional checkpoint or torchaudio unavailable",
    )
    def test_convtasnet_speaker_separation_mode(self) -> None:
        sr = 22_050
        fg = _harmonic_humming(freq_hz=220.0, duration_s=1.8, sample_rate=sr, amp=0.25)
        bg = _harmonic_humming(freq_hz=370.0, duration_s=1.8, sample_rate=sr, amp=0.08, lead_silence_s=0.0)
        mix = (fg + bg).astype(np.float32)
        rep = enhance_audio(mix, sr, mode="speaker")
        self.assertTrue(rep.applied.startswith("convtasnet"))
        self.assertEqual(len(mix), len(rep.samples))
        self.assertTrue(np.isfinite(rep.samples).all())
