from __future__ import annotations

import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from training.cli import _parser
from training.config import TrainingConfig
from training.demo import create_demo_dataset
from training.engine import _distillation_loss, _pitch_shift_features
from training.features import log_mel_spectrogram, mel_filterbank
from training.humtrans import _load_corrected_intervals
from training.gtsinger import merge_training_indexes, notes_from_annotation
from training.hybrid import _centered_yin_track
from training.labels import build_frame_targets
from training.manifest import validate_manifest
from training.max_humtrans import _is_materialized_file
from training.mir_qbsh import frame_targets_from_pitch_vector
from training.metrics import FrameMetricAccumulator
from training.mtg_qbsh import pseudo_targets
from training.model import build_vocal_model
from training.octave_fusion import OctaveFusionConfig, apply_octave_fusion
from training.prepare import prepare_dataset
from training.pitch_benchmark import PredictionRecord, _metrics
from training.periodicity import yin_periodicity
from training.schema import NoteLabel, load_notes
from training.sequence_decoder import (
    SequenceDecoderConfig,
    centered_mean,
    decode_sequence,
    decode_voicing,
)
from training.voicing_refiner import apply_voicing_refiner, build_refiner_features


class TrainingConfigTests(unittest.TestCase):
    def test_regular_file_is_materialized(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.npz"
            path.write_bytes(b"local")
            self.assertTrue(_is_materialized_file(path))
            self.assertFalse(_is_materialized_file(path.with_name("missing.npz")))

    def test_max_humtrans_accepts_local_wav_archive(self) -> None:
        args = _parser().parse_args(
            [
                "prepare-max-humtrans",
                "--output-dir",
                "prepared",
                "--corrected-label-dir",
                "labels",
                "--reference-index",
                "reference.jsonl",
                "--wav-archive",
                "all_wav.zip",
                "--workers",
                "8",
            ]
        )
        self.assertEqual("all_wav.zip", args.wav_archive)
        self.assertEqual(8, args.workers)

    def test_voicing_refiner_accepts_local_wav_archive(self) -> None:
        args = _parser().parse_args(
            [
                "train-voicing-refiner",
                "--checkpoint",
                "model.pt",
                "--index",
                "index.jsonl",
                "--output",
                "refined.pt",
                "--wav-archive",
                "all_wav.zip",
            ]
        )
        self.assertEqual("all_wav.zip", args.wav_archive)

    def test_pitch_class_and_chunk_counts(self) -> None:
        config = TrainingConfig(midi_min=36, midi_max=96, chunk_seconds=2.0)
        self.assertEqual(61, config.pitch_classes)
        self.assertEqual(round(2.0 * config.sample_rate / config.hop_length), config.frames_per_chunk)

    def test_v4_factorized_heads_preserve_v3_initial_outputs(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required")
        torch.manual_seed(7)
        v3_config = TrainingConfig(model_version="v3", n_mels=24, midi_min=36, midi_max=72)
        v4_config = TrainingConfig(model_version="v4", n_mels=24, midi_min=36, midi_max=72)
        v3 = build_vocal_model(v3_config).eval()
        v4 = build_vocal_model(v4_config).eval()
        incompatible = v4.load_state_dict(v3.state_dict(), strict=False)
        self.assertEqual(
            {
                "chroma_head.weight",
                "chroma_head.bias",
                "octave_head.weight",
                "octave_head.bias",
            },
            set(incompatible.missing_keys),
        )
        features = torch.rand(1, 12, 24)
        with torch.inference_mode():
            v3_outputs = v3(features)
            v4_outputs = v4(features)
        for v3_output, v4_output in zip(v3_outputs, v4_outputs):
            torch.testing.assert_close(v3_output, v4_output)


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

    def test_mel_pitch_shift_moves_energy_and_preserves_shape(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required")
        config = TrainingConfig(n_mels=32)
        features = torch.zeros(1, 4, config.n_mels)
        features[:, :, 12] = 1.0
        shifted = _pitch_shift_features(features, 5, config)
        self.assertEqual(features.shape, shifted.shape)
        self.assertGreater(int(shifted[0, 0].argmax()), 12)
        self.assertTrue(torch.isfinite(shifted).all())

    def test_centered_yin_track_finds_clean_a4(self) -> None:
        config = TrainingConfig(n_fft=1_024, hop_length=256, midi_min=24, midi_max=96)
        time = np.arange(config.sample_rate, dtype=np.float32) / config.sample_rate
        samples = (0.5 * np.sin(2 * np.pi * 440.0 * time)).astype(np.float32)
        frame_count = len(log_mel_spectrogram(samples, config))
        midi, confidence = _centered_yin_track(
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


class LabelTests(unittest.TestCase):
    def test_mtg_pseudo_targets_require_teacher_yin_chroma_consensus(self) -> None:
        config = TrainingConfig(midi_min=36, midi_max=72)
        pitch, voiced, _ = pseudo_targets(
            teacher_pitch=np.asarray([12, 12, 12]),
            teacher_voicing_probability=np.asarray([0.9, 0.9, 0.1]),
            yin_midi=np.asarray([48.1, 49.2, 48.0]),
            yin_confidence=np.asarray([0.95, 0.95, 0.95]),
            config=config,
        )
        self.assertEqual([12, 13, -100], pitch.tolist())
        self.assertEqual([1.0, 1.0, 0.0], voiced.tolist())

    def test_mir_qbsh_pitch_vector_alignment_ignores_vibrato_as_onsets(self) -> None:
        config = TrainingConfig(sample_rate=8_000, hop_length=256, n_fft=1_024, fmax=4_000)
        vector = np.asarray([0.0, 48.4, 48.7, 0.0], dtype=np.float32)
        pitch, voiced, onset = frame_targets_from_pitch_vector(vector, 4, config)
        self.assertEqual([-100, 12, 13, -100], pitch.tolist())
        self.assertEqual([0.0, 1.0, 1.0, 0.0], voiced.tolist())
        self.assertEqual([0.0, 1.0, 0.0, 0.0], onset.tolist())

    def test_notes_become_pitch_voicing_and_onset_targets(self) -> None:
        config = TrainingConfig(sample_rate=16_000, hop_length=160, n_fft=1_024, fmax=4_000)
        pitch, voiced, onset = build_frame_targets(
            [NoteLabel(60, 0.1, 0.3)], frame_count=50, config=config
        )
        self.assertEqual(24, pitch[10])
        self.assertEqual(1.0, voiced[10])
        self.assertEqual(1.0, onset[10])
        self.assertEqual(-100, pitch[0])

    def test_overlapping_vocal_notes_are_rejected(self) -> None:
        config = TrainingConfig()
        with self.assertRaisesRegex(ValueError, "overlapping"):
            build_frame_targets(
                [NoteLabel(60, 0.1, 0.5), NoteLabel(64, 0.4, 0.8)],
                frame_count=100,
                config=config,
            )


class AnnotationTests(unittest.TestCase):
    def test_gtsinger_notes_skip_silence_and_repair_same_pitch_overlap(self) -> None:
        notes = notes_from_annotation(
            [
                {"note": [0], "note_start": [0.0], "note_end": [0.5]},
                {"note": [48], "note_start": [0.5], "note_end": [1.0]},
                {"note": [48, 50], "note_start": [0.9, 1.2], "note_end": [1.2, 1.5]},
            ]
        )
        self.assertEqual([48, 50], [note.pitch for note in notes])
        self.assertEqual(1.2, notes[0].end_seconds)

    def test_existing_service_json_is_supported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notes.json"
            path.write_text(
                json.dumps(
                    {
                        "bpm": 120,
                        "ppq": 480,
                        "durationMs": 1000,
                        "midiNotes": [
                            {"pitch": 60, "startTick": 480, "durationTick": 240, "velocity": 90}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            notes, duration = load_notes(path)
            self.assertAlmostEqual(0.5, notes[0].start_seconds)
            self.assertAlmostEqual(0.75, notes[0].end_seconds)
            self.assertEqual(1.0, duration)

    def test_corrected_humtrans_archives_are_loaded_by_recording_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "filtered_train.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr(
                    "filtered_train/F01_example_onsets_offsets.txt",
                    "100 200\n250 400\n",
                )
            corrections, sources = _load_corrected_intervals(Path(directory))
            self.assertEqual([(100, 200), (250, 400)], corrections["F01_example"])
            self.assertEqual("filtered_train.zip", sources[0]["file"])
            self.assertEqual(64, len(sources[0]["sha256"]))


class ManifestAndPreparationTests(unittest.TestCase):
    def test_merge_indexes_keeps_base_splits_and_train_only_additions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base" / "index.jsonl"
            extra = root / "extra" / "index.jsonl"
            base.parent.mkdir()
            extra.parent.mkdir()
            (base.parent / "a.npz").touch()
            (base.parent / "b.npz").touch()
            (extra.parent / "c.npz").touch()
            (extra.parent / "d.npz").touch()
            base.write_text(
                '\n'.join(
                    json.dumps(row)
                    for row in (
                        {"id": "a", "path": "a.npz", "split": "train"},
                        {"id": "b", "path": "b.npz", "split": "test"},
                    )
                )
                + '\n'
            )
            extra.write_text(
                '\n'.join(
                    json.dumps(row)
                    for row in (
                        {"id": "c", "path": "c.npz", "split": "train"},
                        {"id": "d", "path": "d.npz", "split": "test"},
                    )
                )
                + '\n'
            )
            merged = merge_training_indexes(base, [extra], root / "merged.jsonl")
            rows = [json.loads(line) for line in merged.read_text().splitlines()]
            self.assertEqual(["a", "b", "c"], [row["id"] for row in rows])
            self.assertTrue(all(Path(row["path"]).is_absolute() for row in rows))

    def test_demo_manifest_has_isolated_performer_splits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = create_demo_dataset(directory)
            report = validate_manifest(manifest)
            self.assertEqual({"train": 4, "validation": 1, "test": 1}, report.split_counts)
            self.assertEqual(18, report.total_notes)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required")
    def test_prepare_creates_training_arrays_and_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = create_demo_dataset(root / "source")
            config = TrainingConfig(n_mels=24, n_fft=1_024, hop_length=256)
            index = prepare_dataset(manifest, root / "prepared", config)
            records = [json.loads(line) for line in index.read_text().splitlines()]
            self.assertEqual(6, len(records))
            with np.load(index.parent / records[0]["path"]) as example:
                self.assertEqual(24, example["features"].shape[1])
                self.assertEqual(len(example["features"]), len(example["pitch"]))
                self.assertGreater(int(example["onset"].sum()), 0)


class MetricTests(unittest.TestCase):
    def test_distillation_loss_is_zero_for_identical_logits(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is required")
        config = TrainingConfig(n_mels=24, distillation_loss_weight=1.0)
        pitch = torch.randn(2, 4, config.pitch_classes)
        other = torch.zeros(2, 4)
        batch = {
            "lengths": torch.tensor([4, 3]),
            "distillation_weights": torch.tensor([1.0, 0.5]),
        }
        loss = _distillation_loss((pitch, other, other), (pitch, other, other), batch, config)
        self.assertAlmostEqual(0.0, float(loss), places=6)

    def test_perfect_predictions_return_perfect_scores(self) -> None:
        metrics = FrameMetricAccumulator()
        pitch = np.array([[-100, 24, 24, -100]])
        voiced = np.array([[False, True, True, False]])
        onset = np.array([[False, True, False, False]])
        metrics.update(pitch, voiced, onset, pitch, voiced, onset, np.array([4]), 1)
        summary = metrics.summary()
        self.assertEqual(1.0, summary["voicingF1"])
        self.assertEqual(1.0, summary["rawPitchAccuracy"])
        self.assertEqual(1.0, summary["onsetF1"])

    def test_pitch_benchmark_counts_octave_and_voicing_errors(self) -> None:
        record = PredictionRecord(
            id="synthetic",
            pitch_hz=np.array([440.0, 880.0, 440.0, 0.0], dtype=np.float32),
            confidence=np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32),
            reference_pitch=np.array([33, 33, -100, -100]),
            reference_voiced=np.array([True, True, False, False]),
        )
        summary = _metrics([record], threshold=0.5, midi_min=36)
        self.assertEqual(0.5, summary["rawPitchAccuracy50Cents"])
        self.assertEqual(1.0, summary["rawChromaAccuracy50Cents"])
        self.assertEqual(0.5, summary["exactMidiAccuracy"])
        self.assertEqual(0.5, summary["octaveErrorRate"])
        self.assertAlmostEqual(2 / 3, summary["voicingPrecision"])
        self.assertEqual(1.0, summary["voicingRecall"])
        self.assertEqual(0.5, summary["overallAccuracy"])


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
    def test_refiner_features_and_numpy_runtime_are_finite(self) -> None:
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
        refined = apply_voicing_refiner(
            payload, pitch_logits, probability, periodicity, rms
        )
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
