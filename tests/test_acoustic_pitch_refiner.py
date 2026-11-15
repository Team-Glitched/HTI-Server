import unittest
from unittest.mock import patch
import numpy as np
from app.infrastructure.acoustic_pitch_refiner import (
    _bounded_pitch_runs,
    _calibrate_melodic_plateaus,
    _plateau_interior_pitch,
    default_rmvpe_checkpoint_path,
    default_some_checkpoint_path,
    detect_acoustic_rearticulations,
    estimate_dynamic_tuning_curve,
    estimate_tuning_offset,
    extract_rmvpe_track,
    extract_some_track,
    fuse_acoustic_estimators,
    quantize_low_register_plateaus,
    refine_hybrid_acoustic,
    refine_low_register,
    viterbi_decode_pitch_contour,
)

class AcousticRefinerTests(unittest.TestCase):
    def test_low_pitch_decoder_uses_corroborated_shallow_rearticulation(self):
        import app.infrastructure.acoustic_pitch_refiner as refiner

        n = 48
        rms = np.full(n, 0.05, dtype=np.float32)
        # A shallow dip needs independent evidence; a strong existing dip remains valid.
        for dip, supported, expected in ((0.032, False, False),
                                         (0.032, True, True),
                                         (0.025, False, True)):
            with self.subTest(dip=dip, supported=supported):
                rms[24] = dip
                bounds = np.zeros(n, dtype=np.float32)
                if supported:
                    bounds[24] = 0.45
                with patch.object(refiner, "_decode_low_register_run",
                                  wraps=refiner._decode_low_register_run) as decode:
                    pitch, voiced = refiner.refine_hybrid_acoustic(
                        np.full(n, 55 - 24), np.ones(n, dtype=bool),
                        np.full(n, 0.9), np.zeros(n, dtype=bool),
                        np.full(n, 43.), np.full(n, 0.99),
                        np.full(n, 43.), np.full(n, 0.9), rms, 24, 96,
                        some_bounds=bounds,
                    )
                self.assertTrue(decode.called)
                internal_onsets = decode.call_args.kwargs["onsets"]
                self.assertEqual(bool(internal_onsets[25]), expected)
                self.assertEqual(int(internal_onsets.sum()), int(expected))
                np.testing.assert_array_equal(pitch + 24, np.full(n, 43))
                self.assertTrue(voiced.all())

    def run_case(self, yin=43., confidence=.99, rms=.05, voiced=True, probability=.8, count=20):
        return refine_low_register(np.full(count,55-36),np.full(count,voiced),np.full(count,probability),np.full(count,yin),np.full(count,confidence),np.full(count,rms),36)
    def test_corrects_sustained_low_octave(self):
        p,v=self.run_case();self.assertTrue(np.all(p==7));self.assertTrue(v.all())
    def test_preserves_high_notes(self):
        p,_=self.run_case(yin=72);self.assertTrue(np.all(p==19))
    def test_rejects_weak_unreliable_and_transient_evidence(self):
        for kwargs in [dict(rms=0),dict(confidence=.5),dict(count=3),dict(yin=float('nan'))]:
            p,_=self.run_case(**kwargs);self.assertTrue(np.all(p==19))
    def test_does_not_turn_unvoiced_noise_into_notes(self):
        _,v=self.run_case(voiced=False,probability=.01);self.assertFalse(v.any())
    def test_recovers_supported_low_voicing(self):
        p,v=self.run_case(voiced=False,probability=.2);self.assertTrue(v.all());self.assertTrue(np.all(p==7))


class HybridAcousticRefinerTests(unittest.TestCase):
    def test_low_phrase_preserves_a_jump_to_high_register(self) -> None:
        acoustic = np.array([43.] * 16 + [67.] * 16 + [45.] * 16)
        neural = np.array([55] * 16 + [79] * 16 + [57] * 16) - 36
        n = len(acoustic)
        pitch, voiced = refine_hybrid_acoustic(
            neural, np.ones(n, bool), np.full(n, .9), np.zeros(n, bool),
            acoustic, np.full(n, .96), acoustic, np.full(n, .9),
            np.full(n, .05), 36, 96,
        )
        np.testing.assert_array_equal(pitch + 36, acoustic)
        self.assertTrue(voiced.all())

    def test_no_extrapolation_or_long_interpolation_without_acoustic_evidence(self) -> None:
        acoustic = np.array([np.nan] * 12 + [43.] * 16 + [np.nan] * 16 + [45.] * 16 + [np.nan] * 12)
        n = len(acoustic)
        neural = np.full(n, 55 - 36)
        pitch, _ = refine_hybrid_acoustic(
            neural, np.ones(n, bool), np.full(n, .9), np.zeros(n, bool),
            acoustic, np.full(n, .96), acoustic, np.full(n, .9),
            np.full(n, .05), 36, 96,
        )
        # Plateau-level octave agreement may still change the register, but
        # must not invent the changing low melody through unsupported gaps.
        self.assertTrue(np.all(pitch[28:44] == pitch[0]))
        self.assertTrue(np.all(pitch[-12:] == pitch[0]))

    def test_bounded_runs_bridge_only_short_internal_dropouts(self) -> None:
        track = np.array([np.nan] * 6 + [43.] * 3 + [np.nan] * 3 + [43.] * 3 + [np.nan] * 8 + [45.] * 3 + [np.nan] * 6)
        runs = _bounded_pitch_runs(track)
        self.assertEqual([(6, 15), (23, 26)], [(a, b) for a, b, _ in runs])
        np.testing.assert_array_equal(runs[0][2], np.full(9, 43.))

    def test_low_register_bridges_brief_yin_dip_without_octave_jump(self) -> None:
        count = 24
        pitch = np.full(count, 55 - 36, dtype=int)
        voiced = np.ones(count, dtype=bool)
        probability = np.full(count, 0.9, dtype=np.float32)
        onset_mask = np.zeros(count, dtype=bool)
        onset_mask[0] = True
        yin_midi = np.full(count, 43.0, dtype=np.float32)
        yin_conf = np.full(count, 0.92, dtype=np.float32)
        yin_conf[10:13] = 0.50  # brief YIN dip where naive YIN gating would revert to 55
        pesto_midi = np.full(count, 43.0, dtype=np.float32)
        pesto_conf = np.full(count, 0.85, dtype=np.float32)
        rms = np.full(count, 0.05, dtype=np.float32)

        refined, det = refine_hybrid_acoustic(
            pitch, voiced, probability, onset_mask, yin_midi, yin_conf, pesto_midi, pesto_conf, rms, 36, 96
        )
        self.assertTrue(det.all())
        self.assertTrue(np.all(refined == (43 - 36)))

    def test_rescues_missed_low_register_note_when_pesto_and_yin_agree(self) -> None:
        count = 16
        pitch = np.zeros(count, dtype=int)
        voiced = np.zeros(count, dtype=bool)
        probability = np.full(count, 0.02, dtype=np.float32)
        onset_mask = np.zeros(count, dtype=bool)
        yin_midi = np.full(count, 48.0, dtype=np.float32)
        yin_conf = np.full(count, 0.96, dtype=np.float32)
        pesto_midi = np.full(count, 48.0, dtype=np.float32)
        pesto_conf = np.full(count, 0.88, dtype=np.float32)
        rms = np.full(count, 0.05, dtype=np.float32)

        refined, det = refine_hybrid_acoustic(
            pitch, voiced, probability, onset_mask, yin_midi, yin_conf, pesto_midi, pesto_conf, rms, 36, 96
        )
        self.assertTrue(det.all())
        self.assertTrue(np.all(refined == (48 - 36)))

    def test_corrects_plus_and_minus_octave_errors_on_mid_high_plateaus(self) -> None:
        count = 20
        pitch = np.array([72 - 36] * 10 + [55 - 36] * 10, dtype=int)
        voiced = np.ones(count, dtype=bool)
        probability = np.full(count, 0.95, dtype=np.float32)
        onset_mask = np.zeros(count, dtype=bool)
        yin_midi = np.array([60.0] * 10 + [67.0] * 10, dtype=np.float32)
        yin_conf = np.full(count, 0.94, dtype=np.float32)
        pesto_midi = np.array([60.0] * 10 + [67.0] * 10, dtype=np.float32)
        pesto_conf = np.full(count, 0.85, dtype=np.float32)
        rms = np.full(count, 0.05, dtype=np.float32)

        refined, det = refine_hybrid_acoustic(
            pitch, voiced, probability, onset_mask, yin_midi, yin_conf, pesto_midi, pesto_conf, rms, 36, 96
        )
        self.assertTrue(det.all())
        self.assertTrue(np.all(refined[:10] == (60 - 36)))
        self.assertTrue(np.all(refined[10:] == (67 - 36)))

    def test_hysteresis_plateau_prevents_vibrato_split_but_keeps_stepped_notes(self) -> None:
        scoop = np.full(20, 42.4, dtype=np.float32)
        scoop[10:] = 42.7
        q_scoop = quantize_low_register_plateaus(scoop, np.zeros(20, dtype=bool))
        self.assertEqual(1, len(np.unique(q_scoop)))

        stepped = np.array([45.0] * 10 + [48.0] * 10 + [50.0] * 10, dtype=np.float32)
        q_stepped = quantize_low_register_plateaus(stepped, np.zeros(30, dtype=bool))
        self.assertEqual([45, 48, 50], [int(q_stepped[2]), int(q_stepped[12]), int(q_stepped[25])])

    def test_rejects_unvoiced_silence_and_noise_floor(self) -> None:
        count = 20
        pitch = np.zeros(count, dtype=int)
        voiced = np.zeros(count, dtype=bool)
        probability = np.full(count, 0.02, dtype=np.float32)
        onset_mask = np.zeros(count, dtype=bool)
        yin_midi = np.full(count, 43.0, dtype=np.float32)
        yin_conf = np.full(count, 0.90, dtype=np.float32)
        pesto_midi = np.full(count, 43.0, dtype=np.float32)
        pesto_conf = np.full(count, 0.85, dtype=np.float32)
        rms = np.full(count, 0.0005, dtype=np.float32)

        _, det = refine_hybrid_acoustic(
            pitch, voiced, probability, onset_mask, yin_midi, yin_conf, pesto_midi, pesto_conf, rms, 36, 96
        )
        self.assertFalse(det.any())

    def test_estimates_tuning_offset_for_flat_humming(self) -> None:
        count = 24
        yin_midi = np.full(count, 42.72, dtype=np.float32)
        pesto_midi = np.full(count, 42.68, dtype=np.float32)
        v4_midi = np.full(count, 55.0, dtype=np.float32)
        delta = estimate_tuning_offset(
            pesto_midi,
            np.full(count, 0.90, dtype=np.float32),
            yin_midi,
            np.full(count, 0.95, dtype=np.float32),
            v4_midi=v4_midi,
            voiced=np.ones(count, dtype=bool),
        )
        self.assertAlmostEqual(-0.30, delta, delta=0.05)

    def test_collapses_unarticulated_one_semitone_aba_oscillation_in_plateaus(self) -> None:
        contour = np.array([49.0] * 8 + [50.0] * 5 + [49.0] * 8, dtype=np.float32)
        q = quantize_low_register_plateaus(contour, np.zeros(len(contour), dtype=bool))
        self.assertTrue(np.all(q == 49))

    def test_corrects_mid_register_one_semitone_plateau_error(self) -> None:
        count = 14
        pitch = np.full(count, 61 - 36, dtype=int)
        voiced = np.ones(count, dtype=bool)
        probability = np.full(count, 0.95, dtype=np.float32)
        onset_mask = np.zeros(count, dtype=bool)
        yin_midi = np.full(count, 60.05, dtype=np.float32)
        yin_conf = np.full(count, 0.94, dtype=np.float32)
        pesto_midi = np.full(count, 59.98, dtype=np.float32)
        pesto_conf = np.full(count, 0.90, dtype=np.float32)
        rms = np.full(count, 0.05, dtype=np.float32)

        refined, det = refine_hybrid_acoustic(
            pitch, voiced, probability, onset_mask, yin_midi, yin_conf, pesto_midi, pesto_conf, rms, 36, 96
        )
        self.assertTrue(det.all())
        self.assertTrue(np.all(refined == (60 - 36)))

    def test_absorbs_short_unarticulated_passing_step_and_rescues_mid_consensus(self) -> None:
        passing = np.array([50.0] * 12 + [51.0] * 4 + [52.0] * 12, dtype=np.float32)
        q = quantize_low_register_plateaus(passing, np.zeros(len(passing), dtype=bool))
        self.assertEqual([50, 52], sorted(set(int(v) for v in q)))

        count = 28
        pitch = np.full(count, 69 - 36, dtype=int)
        voiced = np.ones(count, dtype=bool)
        probability = np.full(count, 0.95, dtype=np.float32)
        onset_mask = np.zeros(count, dtype=bool)
        contour = np.array([57.0] * 9 + [59.0] * 10 + [57.0] * 9, dtype=np.float32)
        refined, det = refine_hybrid_acoustic(
            pitch,
            voiced,
            probability,
            onset_mask,
            contour,
            np.full(count, 0.94, dtype=np.float32),
            contour,
            np.full(count, 0.92, dtype=np.float32),
            np.full(count, 0.05, dtype=np.float32),
            36,
            96,
        )
        self.assertTrue(det.all())
        self.assertEqual(57, int(refined[3] + 36))
        self.assertEqual(59, int(refined[13] + 36))
        self.assertEqual(57, int(refined[-3] + 36))

    def test_plateau_interior_pitch_avoids_vibrato_arch_peak_bias(self) -> None:
        arch = np.array(
            [51.45, 51.60, 51.85, 52.10, 52.66, 52.66, 52.66, 52.20, 51.99, 51.80, 51.55, 51.45],
            dtype=np.float32,
        )
        self.assertEqual(52, _plateau_interior_pitch(arch, float(np.median(arch))))

    def test_calibrates_diatonic_boundary_drift_while_preserving_leading_tone(self) -> None:
        # D-minor phrase: G2(43) F2(41) G2(42.42->43) A2(44.35->45) C3(48) A2(45) G2(43) F2(41) D2(38)
        notes = [
            (43, 43.0, 12),
            (41, 41.0, 12),
            (42, 42.42, 12),
            (44, 44.35, 12),
            (48, 48.0, 12),
            (45, 45.0, 12),
            (43, 43.0, 12),
            (41, 41.0, 12),
            (38, 38.0, 12),
        ]
        ac_vals = np.concatenate([np.full(dur, c, dtype=np.float32) for _, c, dur in notes])
        p_vals = np.concatenate([np.full(dur, p - 36, dtype=int) for p, _, dur in notes])
        n = len(p_vals)
        _calibrate_melodic_plateaus(
            result=p_vals,
            detected=np.ones(n, dtype=bool),
            onsets=np.zeros(n, dtype=bool),
            yin=ac_vals,
            yin_conf=np.full(n, 0.94, dtype=np.float32),
            pesto=ac_vals,
            pesto_conf=np.full(n, 0.92, dtype=np.float32),
            midi_min=36,
            max_idx=60,
            tuning_offset=0.0,
        )
        decoded = [int(p_vals[i] + 36) for i in range(0, n, 12)]
        self.assertEqual([43, 41, 43, 45, 48, 45, 43, 41, 38], decoded)

        # Sustained leading-tone resolution D3(50) -> C#3(49) -> D3(50) sung dead-center at 49.0
        lead_notes = [
            (55, 55.0, 14),
            (57, 57.0, 14),
            (50, 50.0, 22),
            (49, 49.0, 22),
            (50, 50.0, 22),
            (52, 52.0, 14),
            (53, 53.0, 14),
        ]
        ac_lead = np.concatenate([np.full(dur, c, dtype=np.float32) for _, c, dur in lead_notes])
        p_lead = np.concatenate([np.full(dur, p - 36, dtype=int) for p, _, dur in lead_notes])
        m = len(p_lead)
        _calibrate_melodic_plateaus(
            result=p_lead,
            detected=np.ones(m, dtype=bool),
            onsets=np.zeros(m, dtype=bool),
            yin=ac_lead,
            yin_conf=np.full(m, 0.94, dtype=np.float32),
            pesto=ac_lead,
            pesto_conf=np.full(m, 0.92, dtype=np.float32),
            midi_min=36,
            max_idx=60,
            tuning_offset=0.0,
        )
        self.assertEqual(49, int(p_lead[14 + 14 + 22 + 10] + 36))

    def test_stabilizes_pedal_jitter_and_absorbs_two_semitone_passing_slide(self) -> None:
        # 4 repeated pedal plateaus oscillating around 49/50 with continuous pitch 49.55..49.75 -> 50
        pedal = [
            (49, 49.55, 10),
            (50, 49.75, 10),
            (49, 49.60, 10),
            (50, 49.70, 10),
        ]
        # Followed by gap and F2(41) -> F#2(42) slide (10 frames) -> G2(43)
        slide = [
            (41, 41.0, 26),
            (42, 42.0, 10),
            (43, 43.0, 26),
        ]
        ac = np.concatenate(
            [np.full(dur, c, dtype=np.float32) for _, c, dur in pedal]
            + [np.full(4, np.nan, dtype=np.float32)]
            + [np.full(dur, c, dtype=np.float32) for _, c, dur in slide]
        )
        p = np.concatenate(
            [np.full(dur, pv - 36, dtype=int) for pv, _, dur in pedal]
            + [np.zeros(4, dtype=int)]
            + [np.full(dur, pv - 36, dtype=int) for pv, _, dur in slide]
        )
        det = np.concatenate(
            [np.ones(40, dtype=bool), np.zeros(4, dtype=bool), np.ones(62, dtype=bool)]
        )
        n = len(p)
        _calibrate_melodic_plateaus(
            result=p,
            detected=det,
            onsets=np.zeros(n, dtype=bool),
            yin=ac,
            yin_conf=np.full(n, 0.94, dtype=np.float32),
            pesto=ac,
            pesto_conf=np.full(n, 0.92, dtype=np.float32),
            midi_min=36,
            max_idx=60,
            tuning_offset=0.0,
        )
        self.assertTrue(np.all(p[:40] == (50 - 36)))
        self.assertNotIn(42 - 36, set(int(v) for v in p[44:]))

    def test_dynamic_tuning_curve_tracks_drift_and_stays_zero_when_in_tune(self) -> None:
        in_tune = np.full(80, 43.0, dtype=np.float32)
        p_conf = np.full(80, 0.90, dtype=np.float32)
        y_conf = np.full(80, 0.94, dtype=np.float32)
        flat_curve = estimate_dynamic_tuning_curve(in_tune, p_conf, in_tune, y_conf)
        self.assertTrue(np.allclose(flat_curve, 0.0, atol=1e-4))

        drifting = np.concatenate([np.full(100, 43.26, dtype=np.float32), np.full(100, 44.74, dtype=np.float32)])
        p_conf_d = np.full(200, 0.90, dtype=np.float32)
        y_conf_d = np.full(200, 0.94, dtype=np.float32)
        drift_curve = estimate_dynamic_tuning_curve(drifting, p_conf_d, drifting, y_conf_d)
        self.assertGreater(float(drift_curve[20]), 0.10)
        self.assertLess(float(drift_curve[-20]), -0.10)

    def test_detect_acoustic_rearticulations_splits_energy_dip_without_flat_false_positives(self) -> None:
        n = 36
        voiced = np.ones(n, dtype=bool)
        p_conf = np.full(n, 0.90, dtype=np.float32)
        y_conf = np.full(n, 0.94, dtype=np.float32)
        existing = np.zeros(n, dtype=bool)
        existing[0] = True

        flat_rms = np.full(n, 0.05, dtype=np.float32)
        out_flat = detect_acoustic_rearticulations(flat_rms, p_conf, y_conf, voiced, existing)
        np.testing.assert_array_equal(out_flat, existing)

        dip_rms = np.full(n, 0.08, dtype=np.float32)
        dip_rms[16] = 0.015
        dip_rms[17] = 0.020
        out_dip = detect_acoustic_rearticulations(dip_rms, p_conf, y_conf, voiced, existing)
        self.assertGreaterEqual(int(np.sum(out_dip)), 2)
        self.assertTrue(np.any(out_dip[17:20]))

    def test_viterbi_decode_absorbs_phrase_scoop_while_preserving_onset_step(self) -> None:
        contour = np.array([41.0, 41.8] + [43.0] * 14 + [45.0] * 7, dtype=np.float32)
        conf = np.full(len(contour), 0.90, dtype=np.float32)
        onsets = np.zeros(len(contour), dtype=bool)
        onsets[16] = True
        decoded = viterbi_decode_pitch_contour(contour, conf, None, onsets, midi_min=36, midi_max=60)
        self.assertEqual(43, int(decoded[0]))
        self.assertEqual(43, int(decoded[8]))
        self.assertEqual(45, int(decoded[18]))

    def test_fuse_acoustic_estimators_rejects_single_estimator_subharmonic_outlier(self) -> None:
        n = 28
        yin_m = np.full(n, 59.0, dtype=np.float32)
        yin_c = np.full(n, 0.90, dtype=np.float32)
        rmvpe_m = np.full(n, 59.0, dtype=np.float32)
        rmvpe_c = np.full(n, 0.90, dtype=np.float32)
        pesto_m = np.full(n, 59.0, dtype=np.float32)
        pesto_c = np.full(n, 0.90, dtype=np.float32)
        pesto_m[10:18] = 47.0
        pesto_c[10:18] = 0.85

        fused_m, fused_c = fuse_acoustic_estimators(yin_m, yin_c, pesto_m, pesto_c, rmvpe_m, rmvpe_c)
        self.assertTrue(np.allclose(fused_m, 59.0, atol=0.1))
        self.assertTrue(np.all(fused_c >= 0.75))

        midi_min = 36
        pitch = np.full(n, 59 - midi_min, dtype=int)
        pitch[10:18] = 47 - midi_min
        voiced = np.ones(n, dtype=bool)
        prob = np.full(n, 0.95, dtype=np.float32)
        onsets = np.zeros(n, dtype=bool)
        rms = np.full(n, 0.05, dtype=np.float32)

        refined, ref_voiced = refine_hybrid_acoustic(
            pitch,
            voiced,
            prob,
            onsets,
            yin_m,
            yin_c,
            pesto_m,
            pesto_c,
            rms,
            midi_min,
            84,
            rmvpe_midi=rmvpe_m,
            rmvpe_confidence=rmvpe_c,
        )
        self.assertTrue(ref_voiced.all())
        self.assertNotIn(47 - midi_min, set(int(v) for v in refined))
        self.assertTrue(np.all(refined == (59 - midi_min)))

    def test_extract_rmvpe_track_aligns_sine_wave_frames(self) -> None:
        self.assertTrue(default_rmvpe_checkpoint_path().is_file())
        sr = 22_050
        hop = 256
        duration = 0.6
        t = np.arange(int(round(duration * sr)), dtype=np.float32) / float(sr)
        wave = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        frame_count = 1 + (len(wave) - 1024) // hop

        midi, conf, flux = extract_rmvpe_track(wave, sr, frame_count, hop, device="cpu")
        self.assertEqual(frame_count, len(midi))
        self.assertEqual(frame_count, len(conf))
        self.assertEqual(frame_count, len(flux))
        finite = midi[np.isfinite(midi)]
        self.assertGreaterEqual(len(finite), frame_count // 2)
        self.assertAlmostEqual(57.0, float(np.median(finite)), delta=0.5)

    def test_extract_some_track_returns_aligned_tracks_and_ignores_silence(self) -> None:
        self.assertTrue(default_some_checkpoint_path().is_file())
        sr = 22_050
        hop = 256
        duration = 0.8
        n_samples = int(round(duration * sr))
        frame_count = 1 + (n_samples - 1024) // hop

        silence = np.zeros(n_samples, dtype=np.float32)
        s_midi, s_conf, s_bounds = extract_some_track(silence, sr, frame_count, hop, device="cpu")
        self.assertEqual(frame_count, len(s_midi))
        self.assertEqual(frame_count, len(s_conf))
        self.assertEqual(frame_count, len(s_bounds))
        self.assertFalse(np.isfinite(s_midi).any())
        self.assertTrue(np.all(s_conf == 0.0))
        self.assertTrue(np.all(s_bounds == 0.0))

        t = np.arange(n_samples, dtype=np.float32) / float(sr)
        wave = (
            0.25 * np.sin(2.0 * np.pi * 220.0 * t)
            + 0.12 * np.sin(2.0 * np.pi * 440.0 * t)
            + 0.06 * np.sin(2.0 * np.pi * 660.0 * t)
        ).astype(np.float32)
        midi, conf, bounds = extract_some_track(wave, sr, frame_count, hop, device="cpu")
        self.assertEqual(frame_count, len(midi))
        self.assertEqual(frame_count, len(conf))
        self.assertEqual(frame_count, len(bounds))
        finite = midi[np.isfinite(midi)]
        self.assertGreaterEqual(len(finite), frame_count // 2)
        self.assertAlmostEqual(57.0, float(np.median(finite)), delta=0.75)

    def test_high_register_consensus_rescues_above_60_semitones_and_suppresses_flat_rms_some_bounds(self) -> None:
        n = 36
        midi_min = 36
        # True melody moves 62 -> 63 -> 61 above the old 60.5 ceiling, while raw neural is off.
        target = np.array([62.0] * 12 + [63.0] * 12 + [61.0] * 12, dtype=np.float32)
        pitch = np.array([59] * 12 + [64] * 12 + [64] * 12, dtype=int) - midi_min
        voiced = np.ones(n, dtype=bool)
        prob = np.full(n, 0.92, dtype=np.float32)
        onsets = np.zeros(n, dtype=bool)
        onsets[[0, 12, 24]] = True

        yin_m = target.copy()
        yin_c = np.full(n, 0.95, dtype=np.float32)
        rmvpe_m = target.copy()
        rmvpe_c = np.full(n, 0.94, dtype=np.float32)
        some_m = target.copy()
        some_c = np.full(n, 0.90, dtype=np.float32)
        # Simulate PESTO confidence dip in the middle 63 plateau (as observed around 0.50).
        pesto_m = target.copy()
        pesto_c = np.full(n, 0.85, dtype=np.float32)
        pesto_c[12:24] = 0.50
        rms = np.full(n, 0.05, dtype=np.float32)

        refined, ref_voiced = refine_hybrid_acoustic(
            pitch,
            voiced,
            prob,
            onsets,
            yin_m,
            yin_c,
            pesto_m,
            pesto_c,
            rms,
            midi_min,
            84,
            rmvpe_midi=rmvpe_m,
            rmvpe_confidence=rmvpe_c,
            some_midi=some_m,
            some_confidence=some_c,
        )
        self.assertTrue(ref_voiced.all())
        np.testing.assert_array_equal(refined + midi_min, target.astype(int))

        # Flat-RMS sustained vowel with an isolated SOME boundary spike must NOT split,
        # whereas a real RMS dip paired with the SOME boundary spike DOES split.
        flat_bounds = np.zeros(24, dtype=np.float32)
        flat_bounds[12] = 0.45
        flat_aug = detect_acoustic_rearticulations(
            np.full(24, 0.05, dtype=np.float32),
            np.full(24, 0.9, dtype=np.float32),
            np.full(24, 0.9, dtype=np.float32),
            np.ones(24, dtype=bool),
            np.zeros(24, dtype=bool),
            some_bounds=flat_bounds,
        )
        self.assertFalse(flat_aug.any())

        dipped_rms = np.full(24, 0.05, dtype=np.float32)
        dipped_rms[12] = 0.032  # < 0.72 * 0.05, >= 0.65 * 0.05 (so isolated fallback branch fires)
        dip_aug = detect_acoustic_rearticulations(
            dipped_rms,
            np.full(24, 0.9, dtype=np.float32),
            np.full(24, 0.9, dtype=np.float32),
            np.ones(24, dtype=bool),
            np.zeros(24, dtype=bool),
            some_bounds=flat_bounds,
        )
        self.assertTrue(dip_aug[13])


