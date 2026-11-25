from __future__ import annotations

import unittest

import numpy as np

from app.models.hti_vocal.config import TrainingConfig
from app.models.hti_vocal.features import log_mel_spectrogram, mel_filterbank
from app.models.hti_vocal.octave_fusion import OctaveFusionConfig, apply_octave_fusion
from app.models.hti_vocal.periodicity import yin_periodicity
from app.models.hti_vocal.sequence_decoder import (
    SequenceDecoderConfig,
    centered_mean,
    decode_sequence,
    decode_voicing,
)
from app.models.hti_vocal.voicing_refiner import (
    build_refiner_features,
    build_voicing_refiner,
)
from app.models.hti_vocal.yin_track import centered_yin_track


class ModelConfigTests(unittest.TestCase):
    def test_pitch_class_and_chunk_counts(self) -> None:
        config = TrainingConfig(midi_min=36, midi_max=96, chunk_seconds=2.0)
        self.assertEqual(61, config.pitch_classes)
        self.assertEqual(round(2.0 * config.sample_rate / config.hop_length), config.frames_per_chunk)


class FeatureTests(unittest.TestCase):
    def test_log_mel_shape_and_range(self) -> None:
        config = TrainingConfig(n_mels=32)
        time = np.arange(config.sample_rate, dtype=np.float32) / config.sample_rate
        samples = np.sin(2 * np.pi * 440.0 * time).astype(np.float32)
        features = log_mel_spectrogram(samples, config)
        self.assertEqual(32, features.shape[1])
        self.assertGreater(features.shape[0], 80)
        self.assertGreaterEqual(float(features.min()), 0.0)
        self.assertLessEqual(float(features.max()), 1.0)
        self.assertEqual((32, config.n_fft // 2 + 1), mel_filterbank(config).shape)

    def test_centered_yin_track_finds_clean_a4(self) -> None:
        config = TrainingConfig(n_fft=1_024, hop_length=256, midi_min=24, midi_max=96)
        time = np.arange(config.sample_rate, dtype=np.float32) / config.sample_rate
        samples = (0.5 * np.sin(2 * np.pi * 440.0 * time)).astype(np.float32)
        frame_count = len(log_mel_spectrogram(samples, config))
        midi, confidence = centered_yin_track(
            samples, config.sample_rate, frame_count, config
        )
        voiced = np.isfinite(midi) & (confidence >= 0.8)
        self.assertGreater(int(voiced.sum()), frame_count // 2)
        self.assertAlmostEqual(69.0, float(np.median(midi[voiced])), delta=0.2)

    def test_yin_periodicity_rejects_silence_and_accepts_a4(self) -> None:
        sample_rate = 16_000
        time = np.arange(2_048, dtype=np.float32) / sample_rate
        sine = np.sin(2 * np.pi * 440.0 * time).astype(np.float32)
        self.assertEqual(0.0, yin_periodicity(np.zeros_like(sine), sample_rate))
        self.assertGreater(yin_periodicity(sine, sample_rate), 0.99)

    def test_log_mel_returns_zeros_on_pure_silence(self) -> None:
        config = TrainingConfig(n_mels=32)
        features = log_mel_spectrogram(np.zeros(config.sample_rate, dtype=np.float32), config)
        self.assertTrue(bool(np.all(features == 0.0)))


class SequenceDecoderTests(unittest.TestCase):
    def test_octave_fusion_requires_persistent_same_chroma_yin_evidence(self) -> None:
        logits = np.full((8, 37), -8.0, dtype=np.float32)
        logits[:, 24] = 8.0  # MIDI 60 for a MIDI minimum of 36.
        yin_midi = np.full(8, 48.0, dtype=np.float32)
        confidence = np.full(8, 0.98, dtype=np.float32)
        corrected = apply_octave_fusion(
            logits,
            yin_midi,
            confidence,
            36,
            72,
            OctaveFusionConfig(minimum_consensus_frames=5),
        )
        np.testing.assert_array_equal(np.full(8, 12), corrected)

        interrupted = confidence.copy()
        interrupted[3] = 0.0
        unchanged = apply_octave_fusion(
            logits,
            yin_midi,
            interrupted,
            36,
            72,
            OctaveFusionConfig(minimum_consensus_frames=5),
        )
        np.testing.assert_array_equal(np.full(8, 24), unchanged)

    def test_centered_mean_uses_edge_padding(self) -> None:
        values = np.array([1.0, 4.0, 7.0], dtype=np.float32)
        np.testing.assert_allclose(
            np.array([2.0, 4.0, 6.0], dtype=np.float32),
            centered_mean(values, 3),
        )

    def test_decoder_smooths_pitch_and_applies_voicing_threshold(self) -> None:
        pitch_logits = np.array(
            [[5.0, 0.0], [0.0, 4.0], [5.0, 0.0]], dtype=np.float32
        )
        voicing_logits = np.array([-3.0, -3.0, -3.0], dtype=np.float32)
        pitch, voiced, probability = decode_sequence(
            pitch_logits,
            voicing_logits,
            SequenceDecoderConfig(
                pitch_smoothing_frames=3,
                voicing_smoothing_frames=3,
                voicing_threshold=0.04,
            ),
        )
        np.testing.assert_array_equal(np.array([0, 0, 0]), pitch)
        self.assertTrue(bool(voiced.all()))


class VoicingRefinerTests(unittest.TestCase):
    def test_refiner_features_are_finite_and_the_mlp_runs_on_them(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required")
        pitch_logits = np.array(
            [[3.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 3.0]],
            dtype=np.float32,
        )
        probability = np.array([0.2, 0.8, 0.4], dtype=np.float32)
        periodicity = np.array([0.1, 0.9, 0.5], dtype=np.float32)
        rms = np.array([0.01, 0.1, 0.03], dtype=np.float32)
        features = build_refiner_features(
            pitch_logits, probability, periodicity, rms
        )
        payload = {
            "featureMean": np.zeros(features.shape[1]).tolist(),
            "featureScale": np.ones(features.shape[1]).tolist(),
            "firstWeight": np.zeros((2, features.shape[1])).tolist(),
            "firstBias": [1.0, 0.0],
            "outputWeight": [[1.0, 0.0]],
            "outputBias": 0.0,
        }
        with torch.inference_mode():
            refined = build_voicing_refiner(payload, "cpu")(torch.from_numpy(features)).numpy()
        self.assertEqual((3, len(features[0])), features.shape)
        self.assertTrue(bool(np.isfinite(features).all()))
        np.testing.assert_allclose(refined, np.full(3, 0.7310586), rtol=1e-5)
        self.assertTrue(bool((probability > 0.04).all()))

    def test_decoder_applies_periodicity_energy_and_minimum_duration(self) -> None:
        probability = np.array(
            [0.01, 0.20, 0.20, 0.01, 0.30, 0.30, 0.30], dtype=np.float32
        )
        periodicity = np.array(
            [0.0, 0.95, 0.95, 0.0, 0.2, 0.95, 0.95], dtype=np.float32
        )
        rms = np.array(
            [0.001, 0.02, 0.02, 0.001, 0.02, 0.02, 0.02], dtype=np.float32
        )
        voiced = decode_voicing(
            probability,
            SequenceDecoderConfig(
                voicing_threshold=0.1,
                voicing_off_threshold=0.05,
                periodicity_threshold=0.8,
                rms_db_margin=6.0,
                min_voiced_frames=3,
            ),
            periodicity=periodicity,
            rms=rms,
        )
        np.testing.assert_array_equal(np.zeros(7, dtype=bool), voiced)

    def test_high_neural_confidence_bypasses_acoustic_gate(self) -> None:
        voiced = decode_voicing(
            np.array([0.8, 0.8], dtype=np.float32),
            SequenceDecoderConfig(
                voicing_threshold=0.1,
                periodicity_threshold=0.9,
                periodicity_bypass_threshold=0.7,
            ),
            periodicity=np.zeros(2, dtype=np.float32),
        )
        self.assertTrue(bool(voiced.all()))

    def test_min_rms_and_periodicity_reject_silence_and_noise_despite_bypass(self) -> None:
        config = SequenceDecoderConfig(
            voicing_threshold=0.4,
            periodicity_threshold=0.9,
            periodicity_bypass_threshold=0.5,
            min_rms=1e-4,
            min_periodicity=0.35,
        )
        probability = np.array([0.99, 0.99, 0.99], dtype=np.float32)
        periodicity = np.array([0.0, 0.15, 0.95], dtype=np.float32)
        rms = np.array([0.0, 0.05, 0.02], dtype=np.float32)
        voiced = decode_voicing(probability, config, periodicity=periodicity, rms=rms)
        np.testing.assert_array_equal(np.array([False, False, True]), voiced)

    def test_refiner_clamps_digital_silence_noise_floor(self) -> None:
        pitch_logits = np.zeros((10, 4), dtype=np.float32)
        pitch_logits[:, 0] = 3.0
        probability = np.full(10, 0.5, dtype=np.float32)
        periodicity = np.full(10, 0.9, dtype=np.float32)
        rms = np.array([0.0, 0.0, 0.0] + [0.024] * 7, dtype=np.float32)
        features = build_refiner_features(pitch_logits, probability, periodicity, rms)
        # With 30% digital silence clamped at -65 dB, relative RMS at rms=0.024 (~ -32.4 dB) stays near +32.6 dB.
        self.assertLess(float(features[-1, 5]), 40.0)


if __name__ == "__main__":
    unittest.main()
