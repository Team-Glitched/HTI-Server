import unittest
from unittest.mock import patch
import numpy as np
from app.convert.infrastructure.acoustic_pitch_refiner import (
    _bounded_pitch_runs,
    _calibrate_melodic_plateaus,
    _infer_note_diatonic_scale,
    _plateau_interior_pitch,
    _refine_plateau_consensus,
    calibrate_note_boundaries,
    calibrate_note_pitches_and_scoops,
    calibrate_note_rearticulations_and_legato,
    default_pesto_checkpoint_path,
    default_rmvpe_checkpoint_path,
    default_some_checkpoint_path,
    detect_acoustic_rearticulations,
    estimate_dynamic_tuning_curve,
    estimate_tuning_offset,
    extract_pesto_track,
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
        import app.convert.infrastructure.acoustic_pitch_refiner as refiner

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

    def test_pedal_correction_preserves_a_later_clearly_sung_semitone(self) -> None:
        midi_min = 36
        pitches = np.repeat([49, 50, 49, 50, 36, 49], [10, 10, 10, 10, 28, 20])
        acoustic = np.repeat([49.52, 49.78, 49.52, 49.78, np.nan, 49.0],
                             [10, 10, 10, 10, 28, 20])
        result = pitches - midi_min
        confidence = np.full(len(result), 0.94)
        _calibrate_melodic_plateaus(
            result=result,
            detected=np.isfinite(acoustic),
            onsets=np.ones(len(result), dtype=bool),
            yin=acoustic,
            yin_conf=confidence,
            pesto=acoustic,
            pesto_conf=confidence,
            midi_min=midi_min,
            max_idx=60,
            tuning_offset=0.0,
        )
        np.testing.assert_array_equal(result[:40] + midi_min, 50)
        np.testing.assert_array_equal(result[-20:] + midi_min, 49)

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

    @unittest.skipUnless(
        default_rmvpe_checkpoint_path().is_file(),
        "Optional RMVPE checkpoint not present",
    )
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

    @unittest.skipUnless(
        default_some_checkpoint_path().is_file(),
        "Optional SOME checkpoint not present",
    )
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




class ConsensusVoicingRescueTests(unittest.TestCase):
    """Opt-in rescue of quiet notes the v4 voicing head and PESTO both miss."""

    def _tracks(self, n, yin=None, rmvpe=None, some=None, pesto=None):
        from app.convert.infrastructure.acoustic_pitch_refiner import _consensus_pitch_track

        def track(value, confidence):
            if value is None:
                return np.full(n, np.nan, dtype=np.float32), np.zeros(n, dtype=np.float32)
            return np.asarray(value, dtype=np.float32), np.full(n, confidence, dtype=np.float32)

        y, yc = track(yin, 0.9)
        r, rc = track(rmvpe, 0.8)
        s, sc = track(some, 0.9)
        p, pc = track(pesto, 0.9)
        return _consensus_pitch_track(
            [(y, yc, 0.78), (r, rc, 0.50), (s, sc, 0.60), (p, pc, 0.45)], n, 24.0, 96.0
        )

    def test_quiet_tail_note_is_voiced_when_two_trackers_agree(self):
        from app.convert.infrastructure.acoustic_pitch_refiner import _rescue_consensus_voicing

        n, midi_min = 60, 24
        result = np.full(n, 43 - midi_min, dtype=int)
        detected = np.zeros(n, dtype=bool)
        detected[5:30] = True
        rms = np.r_[np.full(30, 0.12), np.full(4, 0.002), np.full(20, 0.03), np.full(6, 0.0005)].astype(np.float32)
        pitch = np.r_[np.full(34, 43.0), np.full(26, 38.1)]
        consensus = self._tracks(n, yin=pitch, rmvpe=pitch + 0.1)
        rescued = _rescue_consensus_voicing(result, detected, rms, 0.0, consensus, midi_min, 72)
        self.assertTrue(rescued[34:54].all())
        self.assertFalse(rescued[:34].any())
        self.assertFalse(rescued[54:].any())  # below the energy floor
        np.testing.assert_array_equal(result[34:54] + midi_min, 38)
        np.testing.assert_array_equal(result[5:30] + midi_min, 43)  # existing frames untouched

    def test_single_tracker_or_brief_agreement_is_not_rescued(self):
        from app.convert.infrastructure.acoustic_pitch_refiner import _rescue_consensus_voicing

        n, midi_min = 40, 24
        rms = np.full(n, 0.05, dtype=np.float32)
        only_yin = self._tracks(n, yin=np.full(n, 45.0))
        self.assertFalse(np.isfinite(only_yin).any())
        disagree = self._tracks(n, yin=np.full(n, 45.0), rmvpe=np.full(n, 57.0))
        self.assertFalse(np.isfinite(disagree).any())
        brief = np.full(n, np.nan, dtype=np.float32)
        brief[10:14] = 45.0
        result = np.zeros(n, dtype=int)
        detected = np.zeros(n, dtype=bool)
        rescued = _rescue_consensus_voicing(result, detected, rms, 0.0, brief, midi_min, 72)
        self.assertFalse(rescued.any())
        self.assertFalse(detected.any())

    def test_bridged_gap_keeps_the_boundary_between_neighbouring_notes(self):
        from app.convert.infrastructure.acoustic_pitch_refiner import _rescue_consensus_voicing

        n, midi_min = 60, 24
        consensus = self._tracks(n, yin=np.full(n, 55.0), rmvpe=np.full(n, 55.0))
        for dip_level, expect_onset in ((0.02, True), (0.055, True)):
            result = np.full(n, 55 - midi_min, dtype=int)
            detected = np.ones(n, dtype=bool)
            detected[26:34] = False
            rms = np.full(n, 0.06, dtype=np.float32)
            rms[26:34] = dip_level
            forced = np.zeros(n, dtype=bool)
            rescued = _rescue_consensus_voicing(
                result, detected, rms, 0.0, consensus, midi_min, 72, forced_onsets=forced
            )
            self.assertTrue(rescued[26:34].all())
            self.assertEqual(bool(forced[26:35].any()), expect_onset)

    def test_anchor_restores_steady_note_moved_a_full_semitone(self):
        from app.convert.infrastructure.acoustic_pitch_refiner import _anchor_plateaus_to_measured_pitch

        n, midi_min = 80, 24
        detected = np.ones(n, dtype=bool)
        result = np.r_[np.full(20, 52), np.full(20, 53), np.full(20, 45), np.full(20, 50)] - midi_min
        result[5:7] = 64 - midi_min  # few-frame octave glitch inside the first note
        measured = np.r_[
            np.full(20, 51.05),  # calibrated to 52 but held at 51: restore
            np.full(20, 52.45),  # between semitones: leave to calibration
            np.linspace(43.0, 45.5, 20),  # glide: not steady, leave
            np.full(20, 50.1),  # already right
        ]
        consensus = self._tracks(n, yin=measured, rmvpe=measured)
        _anchor_plateaus_to_measured_pitch(result, detected, consensus, 0.0, midi_min, 72)
        np.testing.assert_array_equal(result[:20] + midi_min, 51)
        np.testing.assert_array_equal(result[20:40] + midi_min, 53)
        np.testing.assert_array_equal(result[40:60] + midi_min, 45)
        np.testing.assert_array_equal(result[60:] + midi_min, 50)

    def test_new_options_are_off_by_default(self):
        import inspect

        params = inspect.signature(refine_hybrid_acoustic).parameters
        self.assertFalse(params["consensus_voicing_rescue"].default)
        self.assertFalse(params["anchor_measured_pitch"].default)


class ApproachSlideTests(unittest.TestCase):
    """Opt-in folding of a slide into the note it arrives at (note-level rule)."""

    HOP = 256 / 22050

    def _run(self, first, second, notes=None):
        from app.convert.infrastructure.acoustic_pitch_refiner import absorb_approach_slides

        midi_min = 24
        consensus = np.r_[first, second].astype(np.float32)
        n1, n = len(first), len(first) + len(second)
        pitch = np.r_[np.full(n1, 54), np.full(n - n1, 55)] - midi_min
        voiced = np.ones(n, dtype=bool)
        onset = np.zeros(n, dtype=bool)
        onset[0] = onset[n1] = True
        notes = notes or [(54, 0.0, n1 * self.HOP), (55, n1 * self.HOP, n * self.HOP)]
        count = absorb_approach_slides(pitch, voiced, onset, consensus, notes, self.HOP, midi_min)
        return count, pitch + midi_min, onset, n1

    def test_slide_that_has_arrived_is_folded_into_next_note(self):
        count, pitch, onset, n1 = self._run(np.linspace(53.6, 54.6, 14), np.full(30, 55.0))
        self.assertEqual(count, 1)
        np.testing.assert_array_equal(pitch, 55)
        self.assertTrue(onset[0])
        self.assertFalse(onset[1:].any())

    def test_separate_notes_with_a_jump_between_them_are_kept(self):
        # The first frame of the next note is still mid-jump (more than 0.5 st away).
        count, pitch, onset, n1 = self._run(np.full(14, 54.0), np.r_[54.3, 54.8, np.full(28, 55.0)])
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(pitch[:n1], 54)
        self.assertTrue(onset[n1])

    def test_consecutive_candidates_are_not_chained(self):
        from app.convert.infrastructure.acoustic_pitch_refiner import absorb_approach_slides

        midi_min = 24
        consensus = np.r_[np.linspace(53.6, 54.6, 14), np.linspace(54.6, 55.6, 14), np.full(30, 56.0)].astype(np.float32)
        pitch = np.r_[np.full(14, 54), np.full(14, 55), np.full(30, 56)] - midi_min
        before = pitch.copy()
        onset = np.zeros(58, dtype=bool)
        notes = [(54, 0.0, 14 * self.HOP), (55, 14 * self.HOP, 28 * self.HOP), (56, 28 * self.HOP, 58 * self.HOP)]
        count = absorb_approach_slides(pitch, np.ones(58, dtype=bool), onset, consensus, notes, self.HOP, midi_min)
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(pitch, before)

    def test_rescue_does_not_create_short_standalone_notes(self):
        from app.convert.infrastructure.acoustic_pitch_refiner import _rescue_consensus_voicing

        n, midi_min = 60, 24
        consensus = np.full(n, np.nan, dtype=np.float32)
        consensus[30:38] = 50.0  # 8 frames (~93 ms), touching no existing note
        result = np.zeros(n, dtype=int)
        detected = np.zeros(n, dtype=bool)
        detected[5:20] = True
        rms = np.full(n, 0.05, dtype=np.float32)
        rescued = _rescue_consensus_voicing(result, detected, rms, 0.0, consensus, midi_min, 72)
        self.assertFalse(rescued.any())


class CueAgreementRearticulationTests(unittest.TestCase):
    """Opt-in split of a repeated hummed note where three weak cues coincide."""

    def _signals(self, n=80, at=40):
        pitch = np.full(n, 31)
        voiced = np.ones(n, dtype=bool)
        onsets = np.zeros(n, dtype=bool)
        onsets[0] = True
        rms = np.full(n, 0.10, dtype=np.float32)
        probability = np.full(n, 0.02, dtype=np.float32)
        bounds = np.zeros(n, dtype=np.float32)
        return pitch, voiced, onsets, rms, probability, bounds, at

    def _detect(self, pitch, voiced, onsets, rms, probability, bounds):
        from app.convert.infrastructure.acoustic_pitch_refiner import detect_cue_agreement_rearticulations

        return detect_cue_agreement_rearticulations(pitch, voiced, onsets, rms, probability, bounds)

    def test_three_coinciding_cues_split_a_repeated_note(self):
        pitch, voiced, onsets, rms, probability, bounds, at = self._signals()
        rms[at - 2] = 0.07          # shallow dip: 70% of the surrounding level
        probability[at] = 0.5       # below the 0.9 onset threshold
        bounds[at + 1] = 0.35
        out = self._detect(pitch, voiced, onsets, rms, probability, bounds)
        self.assertEqual(int(out.sum()), 2)
        self.assertTrue(out[at - 2 : at + 3].any())
        self.assertTrue(out[0])

    def test_two_cues_are_not_enough(self):
        pitch, voiced, onsets, rms, probability, bounds, at = self._signals()
        rms[at - 2] = 0.07
        bounds[at + 1] = 0.35
        out = self._detect(pitch, voiced, onsets, rms, probability, bounds)
        np.testing.assert_array_equal(out, onsets)

    def test_cues_far_apart_do_not_combine(self):
        pitch, voiced, onsets, rms, probability, bounds, at = self._signals()
        rms[at - 12] = 0.07
        probability[at] = 0.5
        bounds[at + 12] = 0.35
        out = self._detect(pitch, voiced, onsets, rms, probability, bounds)
        np.testing.assert_array_equal(out, onsets)

    def test_pitch_change_is_left_to_the_segmenter(self):
        pitch, voiced, onsets, rms, probability, bounds, at = self._signals()
        pitch[at + 1 :] = 33
        rms[at - 2] = 0.07
        probability[at] = 0.5
        bounds[at + 1] = 0.35
        out = self._detect(pitch, voiced, onsets, rms, probability, bounds)
        np.testing.assert_array_equal(out, onsets)

    def test_existing_onset_nearby_is_not_duplicated(self):
        pitch, voiced, onsets, rms, probability, bounds, at = self._signals()
        onsets[at - 1] = True
        rms[at - 2] = 0.07
        probability[at] = 0.5
        bounds[at + 1] = 0.35
        out = self._detect(pitch, voiced, onsets, rms, probability, bounds)
        np.testing.assert_array_equal(out, onsets)

    def test_option_is_off_by_default(self):
        import inspect
        from app.convert.infrastructure.neural_pitch_extractor import NeuralPitchExtractor

        params = inspect.signature(NeuralPitchExtractor.__init__).parameters
        self.assertIsNone(params["cue_agreement_rearticulation"].default)

    def test_interior_dual_cue_splits_steady_plateau_without_edge_splits(self):
        from app.convert.infrastructure.acoustic_pitch_refiner import detect_cue_agreement_rearticulations

        pitch, voiced, onsets, rms, probability, bounds, at = self._signals(n=80, at=40)
        # Dual-cue without SOME boundary: strong onset peak (>=0.54) + RMS valley <= 0.79
        rms[at - 1] = 0.075
        probability[at] = 0.62
        out = detect_cue_agreement_rearticulations(pitch, voiced, onsets, rms, probability, bounds)
        self.assertTrue(out[at])

        # Edge transition (pitch changes within +-8 frames) must NOT be split by interior dual-cue
        pitch_edge = pitch.copy()
        pitch_edge[:36] = 29
        out_edge = detect_cue_agreement_rearticulations(pitch_edge, voiced, onsets, rms, probability, bounds)
        self.assertFalse(out_edge[at])


class AppReadyRefinerSafetyTests(unittest.TestCase):
    def test_subharmonic_guard_in_fusion_and_low_register_decoder(self):
        from app.convert.infrastructure.acoustic_pitch_refiner import (
            _decode_low_register_run,
            fuse_acoustic_estimators,
        )

        n = 30
        pesto = np.full(n, 48.0, dtype=np.float32)
        pesto_conf = np.full(n, 0.96, dtype=np.float32)
        yin = np.full(n, 29.0, dtype=np.float32)  # period-3 subharmonic (-19 st)
        yin_conf = np.full(n, 0.85, dtype=np.float32)
        rmvpe = np.full(n, 36.0, dtype=np.float32)
        rmvpe_conf = np.full(n, 0.50, dtype=np.float32)
        some = np.full(n, 48.1, dtype=np.float32)
        some_conf = np.full(n, 0.75, dtype=np.float32)

        fused_m, _ = fuse_acoustic_estimators(yin, yin_conf, pesto, pesto_conf, rmvpe, rmvpe_conf, some, some_conf)
        self.assertTrue(np.all(fused_m > 47.0))

        midi_min = 24
        result = np.full(n, 48 - midi_min, dtype=int)
        detected = np.ones(n, dtype=bool)
        _decode_low_register_run(
            result=result,
            detected=detected,
            v4_midi=np.full(n, 48.0, dtype=np.float32),
            onsets=np.zeros(n, dtype=bool),
            yin=yin,
            yin_conf=yin_conf,
            pesto=pesto,
            pesto_conf=pesto_conf,
            rms_arr=np.full(n, 0.08, dtype=np.float32),
            tuning_curve=np.zeros(n, dtype=np.float32),
            seg_agree_low=np.zeros(n, dtype=bool),
            s=0,
            e=n,
            midi_min=midi_min,
            midi_max=96,
            max_idx=72,
        )
        np.testing.assert_array_equal(result + midi_min, np.full(n, 48))

    def test_suppress_unvoiced_hallucinations_clears_breath_squeak_and_vocal_fry(self):
        n, midi_min = 90, 24
        pitch = np.full(n, 48 - midi_min, dtype=int)
        voiced = np.zeros(n, dtype=bool)
        voiced[10:40] = True   # genuine mid phrase
        voiced[50:58] = True   # unvoiced breath hallucination (no tracker support)
        voiced[65:75] = True   # +24 whistle squeak
        voiced[80:88] = True   # brief -12 subharmonic vocal-fry drop (SOME hears octave above)

        pitch[50:58] = 57 - midi_min
        pitch[65:75] = 74 - midi_min
        pitch[80:88] = 36 - midi_min

        yin_m = np.full(n, np.nan, dtype=np.float32)
        yin_c = np.zeros(n, dtype=np.float32)
        yin_m[10:40], yin_c[10:40] = 48.0, 0.95
        yin_m[80:88], yin_c[80:88] = 36.0, 0.80

        pesto_m = np.full(n, np.nan, dtype=np.float32)
        pesto_c = np.zeros(n, dtype=np.float32)
        pesto_m[10:40], pesto_c[10:40] = 48.0, 0.95
        pesto_m[80:88], pesto_c[80:88] = 36.0, 0.90

        rmvpe_m = np.full(n, np.nan, dtype=np.float32)
        rmvpe_c = np.zeros(n, dtype=np.float32)
        rmvpe_m[10:40], rmvpe_c[10:40] = 48.0, 0.92
        rmvpe_c[80:88] = 0.25

        some_m = np.full(n, np.nan, dtype=np.float32)
        some_c = np.zeros(n, dtype=np.float32)
        some_m[10:40], some_c[10:40] = 48.0, 0.90
        some_m[80:88], some_c[80:88] = 49.0, 0.30

        rms = np.full(n, 0.05, dtype=np.float32)
        _, det = refine_hybrid_acoustic(
            pitch,
            voiced,
            np.where(voiced, 0.8, 0.05).astype(np.float32),
            np.zeros(n, dtype=bool),
            yin_m, yin_c,
            pesto_m, pesto_c,
            rms,
            midi_min,
            96,
            rmvpe_midi=rmvpe_m,
            rmvpe_confidence=rmvpe_c,
            some_midi=some_m,
            some_confidence=some_c,
            suppress_unvoiced_hallucinations=True,
            consensus_voicing_rescue=True,
        )
        self.assertTrue(np.all(det[10:40]))
        self.assertFalse(np.any(det[50:58]))
        self.assertFalse(np.any(det[65:75]))
        self.assertFalse(np.any(det[80:88]))

    def test_multi_tracker_rescue_extends_short_quiet_tails_only_with_three_trackers(self):
        from app.convert.infrastructure.acoustic_pitch_refiner import (
            _rescue_consensus_voicing,
            _tracker_agreement_counts,
        )

        n, midi_min = 50, 24
        yin_m = np.full(n, 50.0, dtype=np.float32)
        yin_c = np.full(n, 0.90, dtype=np.float32)
        rmvpe_m = np.full(n, 50.0, dtype=np.float32)
        rmvpe_c = np.full(n, 0.90, dtype=np.float32)
        some_m = np.full(n, 50.0, dtype=np.float32)
        some_c = np.full(n, 0.90, dtype=np.float32)
        pesto_m = np.full(n, np.nan, dtype=np.float32)
        pesto_c = np.zeros(n, dtype=np.float32)

        cons, counts = _tracker_agreement_counts(
            yin_m, yin_c, pesto_m, pesto_c, rmvpe_m, rmvpe_c, some_m, some_c, midi_min, 96
        )
        result = np.zeros(n, dtype=int)
        result[10:20] = 50 - midi_min
        detected = np.zeros(n, dtype=bool)
        detected[10:20] = True
        cons[:10] = np.nan
        cons[24:] = np.nan  # only 4-frame adjacent tail (20..24) has consensus

        rescued = _rescue_consensus_voicing(
            result,
            detected,
            np.full(n, 0.05, dtype=np.float32),
            0.0,
            cons,
            midi_min,
            72,
            tracker_counts=counts,
            some_conf=some_c,
        )
        self.assertTrue(np.all(rescued[20:24]))

    def test_extractor_flags_follow_multi_tracker_defaults_and_explicit_overrides(self):
        from pathlib import Path
        from types import SimpleNamespace
        import torch
        import app.convert.infrastructure.neural_pitch_extractor as npe
        from app.convert.domain.models import AudioBuffer

        n_frames = 32
        dummy_logits = (
            torch.zeros((1, n_frames, 73)),
            torch.full((1, n_frames), 2.0),
            torch.zeros((1, n_frames)),
        )
        ext = npe.NeuralPitchExtractor.__new__(npe.NeuralPitchExtractor)
        ext.device = "cpu"
        ext._torch = torch
        ext.config = SimpleNamespace(sample_rate=22050, hop_length=256, n_fft=2048, n_mels=64, fmin=50, fmax=2000, midi_min=24, midi_max=96)
        ext.decoder_config = npe.SequenceDecoderConfig(pitch_smoothing_frames=1, voicing_smoothing_frames=1, voicing_threshold=0.5)
        ext.model = lambda x: dummy_logits
        ext.voicing_refiner = None
        ext.octave_fusion = None
        ext.onset_threshold = 0.5
        ext.hybrid_refinement = True
        ext.low_register_refinement = False
        ext.normalize_quiet_input = False
        ext.use_rmvpe = True
        ext.use_some = True
        ext.absorb_approach_slides = False
        ext.consensus_voicing_rescue = None
        ext.suppress_unvoiced_hallucinations = None
        ext.melodic_scale_calibration = None
        ext.melodic_interval_refinement = None
        ext.cue_agreement_rearticulation = None
        ext.anchor_measured_pitch = None
        ext.note_boundary_calibration = None
        ext.note_level_calibration = None
        ext.note_rearticulation_calibration = None

        import functools

        captured_refine: list[dict] = []
        captured_cue: list[dict] = []
        orig_refine = npe.refine_hybrid_acoustic

        @functools.wraps(orig_refine)
        def rec_refine(*args, **kwargs):
            captured_refine.append(kwargs)
            return np.zeros(n_frames, dtype=int), np.ones(n_frames, dtype=bool)

        @functools.wraps(npe.detect_acoustic_rearticulations)
        def rec_reart(*args, **kwargs):
            return args[4]

        @functools.wraps(npe.detect_cue_agreement_rearticulations)
        def rec_cue(*args, **kwargs):
            captured_cue.append(kwargs)
            return args[2]

        zero_t = np.zeros(n_frames, dtype=np.float32)
        buf = AudioBuffer(samples=(0.1,) * (256 * (n_frames - 1)), sample_rate=22050, duration_seconds=0.35)
        fake_ckpt = Path(__file__)

        with (
            patch.object(npe, "log_mel_spectrogram", return_value=np.zeros((n_frames, 64), dtype=np.float32)),
            patch.object(npe, "default_pesto_checkpoint_path", return_value=fake_ckpt),
            patch.object(npe, "default_rmvpe_checkpoint_path", return_value=fake_ckpt),
            patch.object(npe, "default_some_checkpoint_path", return_value=fake_ckpt),
            patch.object(npe, "extract_normalized_acoustic_tracks", return_value=(zero_t, zero_t, zero_t, zero_t)),
            patch.object(npe, "extract_rmvpe_track", return_value=(zero_t, zero_t, zero_t)),
            patch.object(npe, "extract_some_track", return_value=(zero_t, zero_t, zero_t)),
            patch.object(npe, "detect_acoustic_rearticulations", rec_reart),
            patch.object(npe, "detect_cue_agreement_rearticulations", rec_cue),
            patch.object(npe, "refine_hybrid_acoustic", rec_refine),
        ):
            ext.extract(buf)
            self.assertTrue(captured_refine[-1].get("consensus_voicing_rescue"))
            self.assertTrue(captured_refine[-1].get("suppress_unvoiced_hallucinations"))
            self.assertTrue(captured_refine[-1].get("melodic_scale_calibration"))
            self.assertTrue(captured_refine[-1].get("melodic_interval_refinement"))
            self.assertEqual(1, len(captured_cue))
            self.assertIsNotNone(captured_cue[-1].get("voicing_probability"))
            self.assertTrue(captured_cue[-1].get("causal_rearticulation"))

            ext.consensus_voicing_rescue = False
            ext.suppress_unvoiced_hallucinations = False
            ext.melodic_scale_calibration = False
            ext.melodic_interval_refinement = False
            ext.cue_agreement_rearticulation = False
            ext.extract(buf)
            self.assertFalse(captured_refine[-1].get("consensus_voicing_rescue", False))
            self.assertFalse(captured_refine[-1].get("suppress_unvoiced_hallucinations", False))
            self.assertFalse(captured_refine[-1].get("melodic_scale_calibration", False))
            self.assertFalse(captured_refine[-1].get("melodic_interval_refinement", False))
            self.assertEqual(1, len(captured_cue))

            # Production default (v4 + YIN + PESTO without RMVPE/SOME checkpoints):
            ext.consensus_voicing_rescue = None
            ext.suppress_unvoiced_hallucinations = None
            ext.melodic_scale_calibration = None
            ext.melodic_interval_refinement = None
            ext.cue_agreement_rearticulation = None
            ext.use_rmvpe = False
            ext.use_some = False
            ext.extract(buf)
            self.assertFalse(captured_refine[-1].get("consensus_voicing_rescue", False))
            self.assertTrue(captured_refine[-1].get("suppress_unvoiced_hallucinations"))
            self.assertTrue(captured_refine[-1].get("melodic_scale_calibration"))
            self.assertTrue(captured_refine[-1].get("melodic_interval_refinement"))
            self.assertEqual(2, len(captured_cue))

    def test_wide_neural_tuning_offset_recovers_flat_singing_without_circular_sign_flip(self):
        # Hummer singing -0.62 semitones flat of v4's intended MIDI notes (48, 50, 52, 55):
        n = 48
        v4_m = np.array([48.0] * 12 + [50.0] * 12 + [52.0] * 12 + [55.0] * 12, dtype=np.float32)
        ac_m = v4_m - 0.62
        p_c = np.full(n, 0.95, dtype=np.float32)
        y_c = np.full(n, 0.92, dtype=np.float32)
        voiced = np.ones(n, dtype=bool)

        off = estimate_tuning_offset(ac_m, p_c, ac_m, y_c, v4_m, voiced, allow_wide_neural_offset=True)
        self.assertLess(off, -0.50)
        self.assertAlmostEqual(-0.62, off, places=1)

        curve = estimate_dynamic_tuning_curve(ac_m, p_c, ac_m, y_c, v4_m, voiced, allow_wide_neural_offset=True)
        self.assertTrue(np.all(curve < -0.45))  # never wraps mod 1.0 to positive!

    def test_tonic_cadence_scale_disambiguation_and_monotonic_scoop_consolidation(self):
        # G major melody ending on G (55), where flat D4 (61.2) could falsely favor D major without tonic weighting,
        # plus an unarticulated monotonic upward attack scoop (62 -> 64).
        # Plateaus: 62 (12 fr) -> 64 (16 fr, scoop folded into 64), 60 (12 fr), 62 (14 fr), 61 (16 fr @ 61.18), 55 (18 fr)
        midi_min = 24
        pitch = np.array(([62] * 12 + [64] * 16 + [60] * 12 + [62] * 14 + [61] * 16 + [55] * 18), dtype=int) - midi_min
        n = len(pitch)
        detected = np.ones(n, dtype=bool)
        onsets = np.zeros(n, dtype=bool)
        onsets[0] = True
        yin = np.concatenate([
            np.linspace(62.0, 64.0, 12, dtype=np.float32),
            np.full(16, 64.0, dtype=np.float32),
            np.full(12, 60.0, dtype=np.float32),
            np.full(14, 62.0, dtype=np.float32),
            np.full(16, 61.22, dtype=np.float32),
            np.full(18, 55.0, dtype=np.float32),
        ])
        _calibrate_melodic_plateaus(
            pitch,
            detected,
            onsets,
            yin,
            np.full(n, 0.95, dtype=np.float32),
            yin,
            np.full(n, 0.95, dtype=np.float32),
            midi_min,
            72,
            0.0,
            melodic_scale_calibration=True,
        )
        decoded = pitch + midi_min
        self.assertTrue(np.all(decoded[:28] == 64))      # upward attack scoop folded into target 64
        self.assertTrue(np.all(decoded[54:70] == 62))     # flat 61.22 snapped to G-major D4 (62) via adj_match + tonic

    def test_low_register_pesto_harmonic_guard_and_deep_bass_yin_rmvpe_rescue(self):
        from app.convert.infrastructure.acoustic_pitch_refiner import _decode_low_register_run

        n, midi_min = 24, 24
        pesto = np.full(n, 48.2, dtype=np.float32)  # +12 2nd harmonic jump
        pesto_conf = np.full(n, 0.92, dtype=np.float32)
        yin = np.full(n, 36.2, dtype=np.float32)
        yin_conf = np.full(n, 0.85, dtype=np.float32)
        some = np.full(n, 36.3, dtype=np.float32)   # SOME confirms low fundamental!
        some_conf = np.full(n, 0.78, dtype=np.float32)
        result = np.full(n, 48 - midi_min, dtype=int)
        detected = np.ones(n, dtype=bool)
        _decode_low_register_run(
            result, detected, np.full(n, 48.0, dtype=np.float32), np.zeros(n, dtype=bool),
            yin, yin_conf, pesto, pesto_conf, np.full(n, 0.08, dtype=np.float32),
            np.zeros(n, dtype=np.float32), np.zeros(n, dtype=bool),
            0, n, midi_min, 96, 72, some_midi=some, some_conf=some_conf,
        )
        np.testing.assert_array_equal(result + midi_min, np.full(n, 36))

        # Deep-bass (< 43 MIDI) tail note after breath gap, supported by YIN + RMVPE only (PESTO & SOME unvoiced)
        m, mmin = 40, 24
        v4_p = np.full(m, 50 - mmin, dtype=int)
        v4_v = np.zeros(m, dtype=bool)
        v4_v[2:20] = True
        y_m = np.full(m, np.nan, dtype=np.float32); y_m[2:20] = 50.0; y_m[25:35] = 38.0
        y_c = np.zeros(m, dtype=np.float32); y_c[2:20] = 0.92; y_c[25:35] = 0.92
        p_m = np.full(m, np.nan, dtype=np.float32); p_m[2:20] = 50.0
        p_c = np.zeros(m, dtype=np.float32); p_c[2:20] = 0.90; p_c[25:35] = 0.05
        r_m = np.full(m, np.nan, dtype=np.float32); r_m[2:20] = 50.0; r_m[25:35] = 38.0
        r_c = np.zeros(m, dtype=np.float32); r_c[2:20] = 0.88; r_c[25:35] = 0.75
        s_m = np.full(m, np.nan, dtype=np.float32); s_m[2:20] = 50.0
        s_c = np.zeros(m, dtype=np.float32); s_c[2:20] = 0.90; s_c[25:35] = 0.05
        p_out, det_out = refine_hybrid_acoustic(
            v4_p, v4_v, np.where(v4_v, 0.85, 0.05).astype(np.float32), np.zeros(m, dtype=bool),
            y_m, y_c, p_m, p_c, np.full(m, 0.08, dtype=np.float32), mmin, 96,
            rmvpe_midi=r_m, rmvpe_confidence=r_c, some_midi=s_m, some_confidence=s_c,
            consensus_voicing_rescue=True, melodic_scale_calibration=True,
        )
        self.assertTrue(np.all(det_out[25:35]))
        np.testing.assert_array_equal(p_out[25:35] + mmin, np.full(10, 38))

    def test_cue_rearticulation_uses_neural_voicing_dip_cue(self):
        from app.convert.infrastructure.acoustic_pitch_refiner import detect_cue_agreement_rearticulations

        n = 60
        pitch = np.full(n, 31, dtype=int)
        voiced = np.ones(n, dtype=bool)
        onsets = np.zeros(n, dtype=bool); onsets[0] = True
        rms = np.full(n, 0.12, dtype=np.float32)  # steady RMS (no 20% dip)
        onset_prob = np.full(n, 0.02, dtype=np.float32); onset_prob[30] = 0.45  # "onset"
        bounds = np.zeros(n, dtype=np.float32); bounds[30] = 0.35              # "bound"
        vprob = np.full(n, 0.90, dtype=np.float32); vprob[29] = 0.40           # "vdip" (< 0.52 * 0.90)

        out = detect_cue_agreement_rearticulations(
            pitch, voiced, onsets, rms, onset_prob, bounds, voicing_probability=vprob
        )
        self.assertTrue(out[30])

    def test_viterbi_align_v4_octaves_applies_only_above_threshold(self):
        n = 12
        onsets = np.zeros(n, dtype=bool)
        onsets[0] = True
        conf = np.full(n, 0.35, dtype=np.float32)

        # Above 52.5 MIDI: +12 octave v4 chroma guides tie-break from 55 -> 56 when aligned.
        hi_contour = np.full(n, 55.45, dtype=np.float32)
        hi_v4 = np.full(n, 68.0, dtype=np.float32)
        off_hi = viterbi_decode_pitch_contour(
            hi_contour, conf, hi_v4, onsets, midi_min=36, midi_max=84, align_v4_octaves=False
        )
        on_hi = viterbi_decode_pitch_contour(
            hi_contour, conf, hi_v4, onsets, midi_min=36, midi_max=84, align_v4_octaves=True
        )
        self.assertTrue(np.all(off_hi == 55))
        self.assertTrue(np.all(on_hi == 56))

        # Below 52.5 MIDI: +12 octave v4 is left untouched.
        lo_contour = np.full(n, 48.45, dtype=np.float32)
        lo_v4 = np.full(n, 61.0, dtype=np.float32)
        on_lo = viterbi_decode_pitch_contour(
            lo_contour, conf, lo_v4, onsets, midi_min=36, midi_max=84, align_v4_octaves=True
        )
        self.assertTrue(np.all(on_lo == 48))

    def test_round3_preserves_flat_eighth_notes_and_resolves_arched_peaks(self):
        midi_min = 24

        # (a) Steady flat phrase-opening eighth note (12 frames @ 55) + SOME boundary >= 0.30 before 57 (14 frames)
        p_a = np.array([55] * 12 + [57] * 14, dtype=int) - midi_min
        n_a = len(p_a)
        on_a = np.zeros(n_a, dtype=bool)
        on_a[0] = True
        yin_a = np.array([55.02] * 12 + [57.0] * 14, dtype=np.float32)
        sb_a = np.zeros(n_a, dtype=np.float32)
        sb_a[12] = 0.36
        _calibrate_melodic_plateaus(
            p_a,
            np.ones(n_a, dtype=bool),
            on_a,
            yin_a,
            np.full(n_a, 0.95, dtype=np.float32),
            yin_a,
            np.full(n_a, 0.95, dtype=np.float32),
            midi_min,
            72,
            0.0,
            some_bounds=sb_a,
            melodic_scale_calibration=True,
            melodic_interval_refinement=True,
        )
        self.assertTrue(np.all((p_a + midi_min)[:12] == 55))
        self.assertTrue(np.all((p_a + midi_min)[12:] == 57))

        # Whereas a genuine monotonic glissando scoop without flat boundary STILL folds into 57:
        p_g = np.array([55] * 12 + [57] * 14, dtype=int) - midi_min
        yin_g = np.concatenate([np.linspace(54.8, 56.9, 12, dtype=np.float32), np.full(14, 57.0, dtype=np.float32)])
        _calibrate_melodic_plateaus(
            p_g,
            np.ones(n_a, dtype=bool),
            on_a,
            yin_g,
            np.full(n_a, 0.95, dtype=np.float32),
            yin_g,
            np.full(n_a, 0.95, dtype=np.float32),
            midi_min,
            72,
            0.0,
            some_bounds=np.zeros(n_a, dtype=np.float32),
            melodic_scale_calibration=True,
            melodic_interval_refinement=True,
        )
        self.assertTrue(np.all((p_g + midi_min) == 57))

        # (b) Arched local melodic peak [45 (20fr), 47 (12fr), 45 (14fr), 43 (14fr)] resolves to [45, 48, 45, 43] via Pass 5
        p_b = np.array([45] * 20 + [47] * 12 + [45] * 14 + [43] * 14, dtype=int) - midi_min
        n_b = len(p_b)
        on_b = np.zeros(n_b, dtype=bool)
        on_b[0] = True
        yin_b = np.concatenate([
            np.full(20, 45.0, dtype=np.float32),
            np.array([46.3, 46.7, 47.0, 47.4, 47.9, 48.0, 48.0, 48.0, 48.0, 47.6, 47.2, 46.8], dtype=np.float32),
            np.full(14, 45.0, dtype=np.float32),
            np.full(14, 43.0, dtype=np.float32),
        ])
        _calibrate_melodic_plateaus(
            p_b,
            np.ones(n_b, dtype=bool),
            on_b,
            yin_b,
            np.full(n_b, 0.95, dtype=np.float32),
            yin_b,
            np.full(n_b, 0.95, dtype=np.float32),
            midi_min,
            72,
            0.0,
            melodic_scale_calibration=True,
            melodic_interval_refinement=True,
        )
        decoded_b = p_b + midi_min
        self.assertTrue(np.all(decoded_b[:20] == 45))
        self.assertTrue(np.all(decoded_b[20:32] == 48))
        self.assertTrue(np.all(decoded_b[32:46] == 45))
        self.assertTrue(np.all(decoded_b[46:] == 43))

    def test_causal_cue_rearticulation_guards_scoops_and_detects_flux_repeats(self):
        from app.convert.infrastructure.acoustic_pitch_refiner import detect_cue_agreement_rearticulations

        # (a) False internal split inside a phrase-head upward glissando scoop (>= 0.95 st rise) is suppressed
        n = 40
        pitch = np.full(n, 40, dtype=int)
        voiced = np.ones(n, dtype=bool)
        onsets = np.zeros(n, dtype=bool)
        onsets[0] = True
        rms = np.full(n, 0.12, dtype=np.float32)
        rms[12] = 0.09
        oprob = np.full(n, 0.02, dtype=np.float32)
        oprob[12] = 0.45
        bounds = np.zeros(n, dtype=np.float32)
        bounds[12] = 0.35
        vprob = np.full(n, 0.90, dtype=np.float32)
        scoop_ac = np.concatenate([
            np.linspace(61.3, 62.3, 12, dtype=np.float32),
            np.full(n - 12, 63.6, dtype=np.float32),
        ])
        out_scoop = detect_cue_agreement_rearticulations(
            pitch,
            voiced,
            onsets,
            rms,
            oprob,
            bounds,
            voicing_probability=vprob,
            acoustic_midi=scoop_ac,
            causal_rearticulation=True,
        )
        self.assertFalse(out_scoop[12])

        # (b) Genuine flat same-pitch repeat with causal flux+bound+onset+shallow dip is detected,
        # while a pure sustained vibrato+tremor plateau with zero spikes stays single-note.
        m = 48
        pitch_f = np.full(m, 31, dtype=int)
        voiced_f = np.ones(m, dtype=bool)
        onsets_f = np.zeros(m, dtype=bool)
        onsets_f[0] = True
        rms_f = np.full(m, 0.14, dtype=np.float32)
        rms_f[22] = 0.115  # ~82% (shallower than 80% base cue, <= 85% causal threshold)
        oprob_f = np.full(m, 0.05, dtype=np.float32)
        oprob_f[24] = 0.45
        bounds_f = np.zeros(m, dtype=np.float32)
        bounds_f[24] = 0.38
        flux_f = np.full(m, 0.20, dtype=np.float32)
        flux_f[23] = 1.45
        flat_ac = np.full(m, 55.0, dtype=np.float32)
        out_rep = detect_cue_agreement_rearticulations(
            pitch_f,
            voiced_f,
            onsets_f,
            rms_f,
            oprob_f,
            bounds_f,
            voicing_probability=np.full(m, 0.95, dtype=np.float32),
            salience_flux=flux_f,
            acoustic_midi=flat_ac,
            causal_rearticulation=True,
        )
        self.assertTrue(bool(out_rep[23:25].any()))

        # Vibrato + tremor guard: no onset spikes -> 0 extra splits
        t_v = np.arange(m, dtype=np.float32)
        rms_tremor = (0.14 * (1.0 - 0.16 * (1.0 - np.cos(2.0 * np.pi * t_v / 12.0)))).astype(np.float32)
        vib_ac = (55.0 + 0.25 * np.sin(2.0 * np.pi * t_v / 10.0)).astype(np.float32)
        out_vib = detect_cue_agreement_rearticulations(
            pitch_f,
            voiced_f,
            onsets_f,
            rms_tremor,
            np.full(m, 0.04, dtype=np.float32),
            np.zeros(m, dtype=np.float32),
            voicing_probability=np.full(m, 0.95, dtype=np.float32),
            salience_flux=np.full(m, 0.15, dtype=np.float32),
            acoustic_midi=vib_ac,
            causal_rearticulation=True,
        )
        self.assertFalse(out_vib[1:].any())

    def test_calibrate_note_boundaries_trims_reverb_tail_and_closure_valley(self):
        n = 85
        hop = 0.01
        voiced = np.zeros(n, dtype=bool)
        vprob = np.zeros(n, dtype=np.float32)
        oprob = np.full(n, 0.05, dtype=np.float32)
        rms = np.full(n, 0.001, dtype=np.float32)
        yin_m = np.full(n, np.nan, dtype=np.float32)
        yin_c = np.zeros(n, dtype=np.float32)
        pesto_m = np.full(n, np.nan, dtype=np.float32)
        pesto_c = np.full(n, 0.1, dtype=np.float32)

        # Note 0 [0.00..0.30]: strong core [0..26), over-rescued reverb tail [26..30)
        voiced[0:30] = True
        vprob[0:26] = 0.90
        rms[0:26] = 0.20
        pesto_c[0:26] = 0.95
        vprob[26:30] = 0.10
        rms[26:30] = 0.015
        pesto_c[26:30] = 0.25

        # Note 1 [0.50..0.70] -> Note 2 [0.70..0.82]: Note 1 bridged an unvoiced closure valley [64..68)
        voiced[50:64] = True
        voiced[68:82] = True
        vprob[50:64] = 0.90
        vprob[68:82] = 0.90
        rms[50:64] = 0.20
        rms[64:68] = 0.010
        rms[68:82] = 0.20
        pesto_c[50:82] = 0.90

        notes = [(60, 0.00, 0.30), (62, 0.50, 0.70), (64, 0.70, 0.82)]
        out = calibrate_note_boundaries(
            notes, voiced, vprob, oprob, rms, yin_m, yin_c, pesto_m, pesto_c,
            0.0, hop, n * hop,
        )
        self.assertEqual(3, len(out))
        self.assertEqual([60, 62, 64], [p for p, _, _ in out])
        self.assertAlmostEqual(0.26, out[0][2], places=3)
        self.assertAlmostEqual(0.64, out[1][2], places=3)
        self.assertAlmostEqual(0.82, out[2][2], places=3)

    def test_calibrate_note_boundaries_connects_voiced_legato_and_rejects_plosive_gap(self):
        n = 135
        hop = 0.01
        voiced = np.zeros(n, dtype=bool)
        vprob = np.zeros(n, dtype=np.float32)
        oprob = np.full(n, 0.05, dtype=np.float32)
        rms = np.full(n, 0.002, dtype=np.float32)
        yin_m = np.full(n, np.nan, dtype=np.float32)
        yin_c = np.zeros(n, dtype=np.float32)
        pesto_m = np.full(n, np.nan, dtype=np.float32)
        pesto_c = np.full(n, 0.1, dtype=np.float32)
        some_m = np.full(n, np.nan, dtype=np.float32)
        some_c = np.zeros(n, dtype=np.float32)
        flux = np.full(n, 0.20, dtype=np.float32)

        # Note 0 [0.00..0.20] -> [0.20..0.30] flat nasal murmur -> Note 1 [0.30..0.50]
        voiced[0:20] = True
        vprob[0:20] = 0.90
        rms[0:30] = 0.16
        rms[20:30] = 0.12
        pesto_c[0:20] = 0.95
        some_m[0:30] = 55.0
        some_c[0:30] = 0.93

        # Note 1 [0.30..0.50] -> [0.50..0.62] plosive closure dip -> Note 2 [0.62..0.80]
        voiced[30:50] = True
        vprob[30:50] = 0.90
        rms[30:50] = 0.18
        rms[50:54] = 0.14
        rms[54:59] = 0.010
        rms[59:62] = 0.14
        oprob[62] = 0.90
        flux[62] = 2.10
        some_m[30:62] = 57.0
        some_c[30:54] = 0.90
        some_c[54:62] = 0.30

        # Note 2 [0.62..0.80] -> repeated Note 3 [0.86..1.05] (same pitch: keep >= 25ms separation)
        voiced[62:80] = True
        vprob[62:80] = 0.90
        rms[62:80] = 0.18
        voiced[86:105] = True
        vprob[86:105] = 0.90
        rms[86:105] = 0.18
        yin_m[80:86] = 60.0
        yin_c[80:86] = 0.90
        pesto_m[80:86] = 60.0
        pesto_c[80:86] = 0.85

        notes = [
            (55, 0.00, 0.20),
            (57, 0.30, 0.50),
            (60, 0.62, 0.80),
            (60, 0.86, 1.05),
        ]
        out = calibrate_note_boundaries(
            notes, voiced, vprob, oprob, rms, yin_m, yin_c, pesto_m, pesto_c,
            0.0, hop, n * hop, some_midi=some_m, some_confidence=some_c, salience_flux=flux,
        )
        self.assertAlmostEqual(0.30, out[0][2], places=3)
        self.assertLess(out[1][2], 0.55)
        self.assertLessEqual(out[2][2], 0.86 - 0.024)

    def test_calibrate_note_boundaries_extends_harmonic_sustain_not_some_silence(self):
        n = 75
        hop = 0.01
        voiced = np.zeros(n, dtype=bool)
        vprob = np.zeros(n, dtype=np.float32)
        oprob = np.full(n, 0.05, dtype=np.float32)
        rms = np.full(n, 0.001, dtype=np.float32)
        yin_m = np.full(n, np.nan, dtype=np.float32)
        yin_c = np.zeros(n, dtype=np.float32)
        pesto_m = np.full(n, np.nan, dtype=np.float32)
        pesto_c = np.full(n, 0.1, dtype=np.float32)
        some_m = np.full(n, np.nan, dtype=np.float32)
        some_c = np.zeros(n, dtype=np.float32)

        # Note 0 [0.00..0.20]: physical harmonic tail [20..25) supported by YIN+PESTO + decaying RMS
        voiced[0:20] = True
        vprob[0:20] = 0.90
        rms[0:20] = 0.20
        rms[20:25] = np.array([0.15, 0.13, 0.11, 0.09, 0.075], dtype=np.float32)
        yin_m[20:25] = 51.6
        yin_c[20:25] = 0.91
        pesto_m[20:25] = 51.7
        pesto_c[20:25] = 0.65

        # Note 1 [0.40..0.55]: SOME coasts at c=0.95 into digital silence (rms=0.001) -> must NOT extend!
        voiced[40:55] = True
        vprob[40:55] = 0.90
        rms[40:55] = 0.20
        some_m[40:65] = 55.0
        some_c[40:65] = 0.95

        notes = [(52, 0.00, 0.20), (55, 0.40, 0.55)]
        out = calibrate_note_boundaries(
            notes, voiced, vprob, oprob, rms, yin_m, yin_c, pesto_m, pesto_c,
            0.0, hop, n * hop, some_midi=some_m, some_confidence=some_c,
        )
        self.assertAlmostEqual(0.25, out[0][2], places=3)
        self.assertAlmostEqual(0.55, out[1][2], places=3)

    def test_calibrate_note_pitches_fixes_stale_merge_and_merges_restored_stairstep(self) -> None:
        hop = 256 / 22050
        n = 80
        oprob = np.zeros(n, dtype=np.float32)
        yin_m = np.full(n, 43.0, dtype=np.float32)
        yin_m[:20] = 50.25
        yin_c = np.full(n, 0.95, dtype=np.float32)
        pesto_m = yin_m.copy()
        pesto_c = np.full(n, 0.95, dtype=np.float32)
        rmvpe_m = yin_m.copy()
        rmvpe_c = np.full(n, 0.95, dtype=np.float32)
        some_m = np.full(n, 43.0, dtype=np.float32)
        some_m[:20] = 50.22
        some_c = np.full(n, 0.95, dtype=np.float32)
        some_b = np.zeros(n, dtype=np.float32)
        v4_m = np.full(n, 43.0, dtype=np.float32)
        v4_m[:20] = 49.0
        # Stair-step second half has higher acoustic vibrato peak (~43.4), while v4 + SOME hold 43.0.
        yin_m[38:62] = 43.35
        pesto_m[38:62] = 43.45
        rmvpe_m[38:62] = 43.40

        notes = [(49, 0.00, 0.20), (43, 0.20, 0.44), (44, 0.44, 0.70)]
        out = calibrate_note_pitches_and_scoops(
            notes, oprob, yin_m, yin_c, pesto_m, pesto_c, 0.0, v4_m, hop,
            rmvpe_midi=rmvpe_m, rmvpe_confidence=rmvpe_c,
            some_midi=some_m, some_confidence=some_c, some_bounds=some_b,
        )
        self.assertEqual([(50, 0.00, 0.20), (43, 0.20, 0.70)], out)

    def test_calibrate_note_pitches_restores_v4_some_consensus_with_diatonic_guard(self) -> None:
        hop = 0.01
        n = 100
        oprob = np.full(n, 0.5, dtype=np.float32)
        yin_c = np.full(n, 0.95, dtype=np.float32)
        pesto_c = np.full(n, 0.95, dtype=np.float32)
        some_c = np.full(n, 0.95, dtype=np.float32)
        some_b = np.full(n, 0.5, dtype=np.float32)

        # C major phrase ending on C4 (60): both 65 (F4) and 64 (E4) are diatonic -> P2 fixes 65 -> 64.
        yin_m = np.full(n, 60.0, dtype=np.float32)
        yin_m[25:50] = 64.4
        yin_m[50:75] = 62.0
        pesto_m = yin_m.copy()
        v4_m = yin_m.copy()
        v4_m[25:50] = 64.0
        some_m = v4_m.copy()
        notes = [(60, 0.00, 0.25), (65, 0.25, 0.50), (62, 0.50, 0.75), (60, 0.75, 1.00)]
        out_fix = calibrate_note_pitches_and_scoops(
            notes, oprob, yin_m, yin_c, pesto_m, pesto_c, 0.0, v4_m, hop,
            some_midi=some_m, some_confidence=some_c, some_bounds=some_b,
        )
        self.assertEqual([60, 64, 62, 60], [p for p, _, _ in out_fix])

        # G major phrase with high scale confidence (1.0 >= 0.93): guard blocks reverting in-scale 62 -> 61.
        sc, conf = _infer_note_diatonic_scale([(67, 0.0, 0.25), (64, 0.25, 0.50), (62, 0.50, 0.75), (67, 0.75, 1.00)])
        self.assertIsNotNone(sc)
        self.assertGreaterEqual(conf, 0.93)
        yin_guard = np.full(n, 67.0, dtype=np.float32)
        yin_guard[25:50] = 64.0
        yin_guard[50:75] = 61.3
        pesto_guard = yin_guard.copy()
        v4_guard = yin_guard.copy()
        v4_guard[50:75] = 61.0
        some_guard = v4_guard.copy()
        notes_guard = [(67, 0.00, 0.25), (64, 0.25, 0.50), (62, 0.50, 0.75), (67, 0.75, 1.00)]
        out_guard = calibrate_note_pitches_and_scoops(
            notes_guard, oprob, yin_guard, yin_c, pesto_guard, pesto_c, 0.0, v4_guard, hop,
            some_midi=some_guard, some_confidence=some_c, some_bounds=some_b,
        )
        self.assertEqual([67, 64, 62, 67], [p for p, _, _ in out_guard])

    def test_calibrate_note_pitches_folds_post_leap_some_scoop(self) -> None:
        hop = 0.01
        n = 60
        oprob = np.full(n, 0.05, dtype=np.float32)
        yin_m = np.full(n, 43.0, dtype=np.float32)
        yin_m[20:30] = 52.0
        yin_m[30:55] = 54.0
        yin_c = np.full(n, 0.95, dtype=np.float32)
        pesto_m = yin_m.copy()
        pesto_c = np.full(n, 0.95, dtype=np.float32)
        v4_m = yin_m.copy()
        some_m = yin_m.copy()
        some_m[20:55] = 54.0
        some_c = np.full(n, 0.95, dtype=np.float32)
        some_b = np.zeros(n, dtype=np.float32)

        notes = [(43, 0.00, 0.20), (52, 0.20, 0.30), (54, 0.30, 0.55)]
        out = calibrate_note_pitches_and_scoops(
            notes, oprob, yin_m, yin_c, pesto_m, pesto_c, 0.0, v4_m, hop,
            some_midi=some_m, some_confidence=some_c, some_bounds=some_b,
        )
        self.assertEqual([(43, 0.00, 0.20), (54, 0.20, 0.55)], out)

    def test_calibrate_note_rearticulations_splits_corroborated_some_repeats_not_sustained_tone(self) -> None:
        hop = 0.01
        n = 70
        v4_m = np.full(n, 55.0, dtype=np.float32)
        yin_m = v4_m.copy()
        pesto_m = v4_m.copy()
        rmvpe_m = v4_m.copy()
        conf = np.full(n, 0.95, dtype=np.float32)
        some_m = np.full(n, 54.72, dtype=np.float32)
        some_m[30:] = 54.78
        some_b = np.zeros(n, dtype=np.float32)
        some_b[29:32] = 0.36
        sf = np.full(n, 0.10, dtype=np.float32)

        # Case A: Clean sustained tone without acoustic valley -> must NOT split even with SOME boundary.
        rms_flat = np.full(n, 0.20, dtype=np.float32)
        vprob_flat = np.full(n, 0.98, dtype=np.float32)
        oprob_flat = np.full(n, 0.01, dtype=np.float32)
        out_flat = calibrate_note_rearticulations_and_legato(
            [(55, 0.00, 0.60)], vprob_flat, oprob_flat, rms_flat,
            yin_m, conf, pesto_m, conf, 0.0, v4_m, hop,
            rmvpe_midi=rmvpe_m, rmvpe_confidence=conf,
            some_midi=some_m, some_confidence=conf, some_bounds=some_b, salience_flux=sf,
        )
        self.assertEqual([(55, 0.00, 0.60)], out_flat)

        # Case B: Voicing dip + RMS valley-and-rise + mild onset valley -> splits into two notes.
        rms_dip = rms_flat.copy()
        rms_dip[24:29] = 0.14
        vprob_dip = vprob_flat.copy()
        vprob_dip[22:28] = 0.65
        oprob_dip = oprob_flat.copy()
        oprob_dip[25] = 0.10
        out_split = calibrate_note_rearticulations_and_legato(
            [(55, 0.00, 0.60)], vprob_dip, oprob_dip, rms_dip,
            yin_m, conf, pesto_m, conf, 0.0, v4_m, hop,
            rmvpe_midi=rmvpe_m, rmvpe_confidence=conf,
            some_midi=some_m, some_confidence=conf, some_bounds=some_b, salience_flux=sf,
        )
        self.assertEqual(2, len(out_split))
        self.assertEqual((55, 55), (out_split[0][0], out_split[1][0]))
        self.assertLessEqual(abs(out_split[0][2] - 0.30), 0.015)
        self.assertAlmostEqual(out_split[0][2], out_split[1][1], places=6)

    def test_calibrate_note_rearticulations_splits_three_family_step_and_blocks_disagreed_scoop(self) -> None:
        hop = 0.01
        n = 60
        yin_m = np.full(n, 60.0, dtype=np.float32)
        yin_m[25:] = 62.0
        pesto_m = yin_m.copy()
        rmvpe_m = yin_m.copy()
        conf = np.full(n, 0.95, dtype=np.float32)
        some_m = np.full(n, 60.0, dtype=np.float32)
        some_m[26:] = 62.0
        some_b = np.zeros(n, dtype=np.float32)
        some_b[24:27] = 0.36
        rms = np.full(n, 0.20, dtype=np.float32)
        vprob = np.full(n, 0.95, dtype=np.float32)
        oprob = np.full(n, 0.10, dtype=np.float32)

        # Case A: All 3 families (v4, SOME, physical) step +2.0 -> splits cleanly.
        v4_step = yin_m.copy()
        out_step = calibrate_note_rearticulations_and_legato(
            [(62, 0.00, 0.50)], vprob, oprob, rms,
            yin_m, conf, pesto_m, conf, 0.0, v4_step, hop,
            rmvpe_midi=rmvpe_m, rmvpe_confidence=conf,
            some_midi=some_m, some_confidence=conf, some_bounds=some_b,
        )
        self.assertEqual([(60, 0.00, 0.25), (62, 0.25, 0.50)], [(p, round(s, 2), round(e, 2)) for p, s, e in out_step])

        # Case B: v4 holds target pitch 62.0 continuously (scoop) -> split blocked.
        v4_flat = np.full(n, 62.0, dtype=np.float32)
        out_scoop = calibrate_note_rearticulations_and_legato(
            [(62, 0.00, 0.50)], vprob, oprob, rms,
            yin_m, conf, pesto_m, conf, 0.0, v4_flat, hop,
            rmvpe_midi=rmvpe_m, rmvpe_confidence=conf,
            some_midi=some_m, some_confidence=conf, some_bounds=some_b,
        )
        self.assertEqual([(62, 0.00, 0.50)], out_scoop)

    def test_calibrate_note_rearticulations_folds_post_rest_scoop_and_bridges_crossover_legato(self) -> None:
        hop = 0.01
        n = 90
        rms = np.full(n, 0.20, dtype=np.float32)
        rms[:8] = 0.001
        rms[-8:] = 0.001
        vprob = np.full(n, 0.95, dtype=np.float32)
        oprob = np.full(n, 0.05, dtype=np.float32)
        yin_m = np.full(n, 45.0, dtype=np.float32)
        yin_m[10:20] = 43.0
        yin_m[51:75] = 48.0
        yin_m[45:51] = 46.2
        pesto_m = yin_m.copy()
        rmvpe_m = yin_m.copy()
        v4_m = yin_m.copy()
        conf = np.full(n, 0.95, dtype=np.float32)
        some_m = np.full(n, 45.0, dtype=np.float32)
        some_m[45:51] = 46.5
        some_m[51:] = 48.0
        some_c = np.full(n, 0.95, dtype=np.float32)
        some_c[45:51] = np.array([0.65, 0.82, 0.90, 0.92, 0.92, 0.92], dtype=np.float32)
        some_b = np.full(n, 0.05, dtype=np.float32)

        notes = [(43, 0.10, 0.20), (45, 0.20, 0.45), (48, 0.51, 0.75)]
        out = calibrate_note_rearticulations_and_legato(
            notes, vprob, oprob, rms,
            yin_m, conf, pesto_m, conf, 0.0, v4_m, hop,
            rmvpe_midi=rmvpe_m, rmvpe_confidence=conf,
            some_midi=some_m, some_confidence=some_c, some_bounds=some_b,
        )
        self.assertEqual(
            [(45, 0.10, 0.51), (48, 0.51, 0.75)],
            [(p, round(s, 2), round(e, 2)) for p, s, e in out],
        )

    def test_extract_pesto_rmvpe_some_return_safe_empty_on_short_audio_and_missing_checkpoints(self) -> None:
        sr = 22_050
        hop = 256
        short_60ms = (0.25 * np.sin(2.0 * np.pi * 220.0 * np.arange(1_323, dtype=np.float32) / sr)).astype(np.float32)
        boundary_93ms = (0.25 * np.sin(2.0 * np.pi * 220.0 * np.arange(2_048, dtype=np.float32) / sr)).astype(np.float32)
        for wav in (short_60ms, boundary_93ms):
            fc = 1 + len(wav) // hop
            pm, pc = extract_pesto_track(wav, sr, fc, hop, device="cpu")
            self.assertEqual(fc, len(pm))
            self.assertFalse(np.isfinite(pm).any())
            self.assertTrue(np.all(pc == 0.0))

        normal = (0.25 * np.sin(2.0 * np.pi * 220.0 * np.arange(8_192, dtype=np.float32) / sr)).astype(np.float32)
        missing = default_pesto_checkpoint_path().parent / "__missing_ckpt__.pt"
        for fn in (extract_rmvpe_track, extract_some_track):
            m, c, aux = fn(normal, sr, 33, hop, device="cpu", checkpoint_path=missing)
            self.assertEqual(33, len(m))
            self.assertFalse(np.isfinite(m).any())
            self.assertTrue(np.all(c == 0.0))
            self.assertTrue(np.all(aux == 0.0))

    def test_neural_pitch_extractor_skips_hybrid_under_93ms_and_falls_back_on_refiner_error(self) -> None:
        from pathlib import Path
        import torch
        import app.convert.infrastructure.neural_pitch_extractor as npe
        from app.convert.domain.models import AudioBuffer

        ext = npe.NeuralPitchExtractor.__new__(npe.NeuralPitchExtractor)
        ext._torch = torch
        ext.device = "cpu"
        ext.config = npe.TrainingConfig(sample_rate=22_050, hop_length=256, n_fft=2048, n_mels=64, midi_min=36, midi_max=84)
        ext.decoder_config = npe.SequenceDecoderConfig(pitch_smoothing_frames=1, voicing_smoothing_frames=1, voicing_threshold=0.5)
        ext.voicing_refiner = None
        ext.octave_fusion = None
        ext.onset_threshold = 0.5
        ext.hybrid_refinement = True
        ext.low_register_refinement = False
        ext.normalize_quiet_input = False
        ext.use_rmvpe = False
        ext.use_some = False
        ext.absorb_approach_slides = False
        ext.consensus_voicing_rescue = None
        ext.suppress_unvoiced_hallucinations = None
        ext.melodic_scale_calibration = None
        ext.melodic_interval_refinement = None
        ext.cue_agreement_rearticulation = None
        ext.anchor_measured_pitch = None
        ext.note_boundary_calibration = None
        ext.note_level_calibration = None
        ext.note_rearticulation_calibration = None
        ext.name = "hti-vocal-neural-v4"

        def dummy_model(tensor):
            nf = tensor.shape[1]
            p_logits = torch.full((1, nf, 49), -10.0)
            p_logits[:, :, 24] = 10.0  # MIDI 60
            v_logits = torch.full((1, nf), 5.0)
            o_logits = torch.full((1, nf), -5.0)
            o_logits[:, 0] = 5.0
            return p_logits, v_logits, o_logits

        ext.model = dummy_model
        # 60ms short audio (1,323 samples <= 2,048): must succeed via v4 without calling PESTO.
        short_buf = AudioBuffer(samples=(0.15,) * 1_323, sample_rate=22_050, duration_seconds=0.06)
        with patch.object(
            npe,
            "extract_normalized_acoustic_tracks",
            side_effect=AssertionError("PESTO should be skipped below 2049 samples"),
        ):
            track_short = ext.extract(short_buf)
        self.assertGreater(len(track_short.frames), 0)
        self.assertTrue(all(round(f.midi_pitch) == 60 for f in track_short.frames if f.midi_pitch is not None))

        # Longer audio where hybrid refinement raises unexpectedly: must fall back cleanly to v4.
        long_buf = AudioBuffer(samples=(0.15,) * 4_410, sample_rate=22_050, duration_seconds=0.20)
        fake_ckpt = Path(__file__)
        with (
            patch.object(npe, "default_pesto_checkpoint_path", return_value=fake_ckpt),
            patch.object(npe, "extract_normalized_acoustic_tracks", side_effect=RuntimeError("boom")),
        ):
            track_fb = ext.extract(long_buf)
        self.assertGreater(len(track_fb.frames), 0)
        self.assertIsNone(track_fb.calibrated_notes)
        self.assertIsNone(track_fb.calibrated_note_ends)
        self.assertTrue(all(round(f.midi_pitch) == 60 for f in track_fb.frames if f.midi_pitch is not None))

    def test_pedal_jitter_preserves_true_semitone_alternation_and_fur_elise(self) -> None:
        midi_min = 36
        # Pure alternation [60, 61, 60, 61, 60] and [64, 65]x3 must never collapse into one note.
        for seq in ([60, 61, 60, 61, 60], [64, 65, 64, 65, 64, 65], [64, 63, 64, 63, 64, 59, 62, 60, 57]):
            pitches = np.repeat(seq, 18)
            acoustic = pitches.astype(np.float32)
            result = (pitches - midi_min).astype(int)
            n = len(result)
            onsets = np.zeros(n, dtype=bool)
            onsets[::18] = True
            _calibrate_melodic_plateaus(
                result=result,
                detected=np.ones(n, dtype=bool),
                onsets=onsets,
                yin=acoustic,
                yin_conf=np.full(n, 0.95, dtype=np.float32),
                pesto=acoustic,
                pesto_conf=np.full(n, 0.95, dtype=np.float32),
                midi_min=midi_min,
                max_idx=48,
                tuning_offset=0.0,
                melodic_scale_calibration=True,
                melodic_interval_refinement=True,
            )
            recovered = [int(result[i * 18] + midi_min) for i in range(len(seq))]
            self.assertEqual(seq, recovered)

    def test_tuning_offset_ignores_in_tune_and_erratic_wrong_key_neural_predictions(self) -> None:
        # In-tune B major physical F0 (47, 49, 51, 52) with +0.5/+1 erratic neural predictions
        # must NOT be transposed out of B major.
        n = 64
        ac = np.repeat([47.02, 48.99, 51.01, 52.00], 16).astype(np.float32)
        v4_err = np.repeat([48.0, 49.0, 52.0, 52.0], 16).astype(np.float32)
        p_c = np.full(n, 0.94, dtype=np.float32)
        y_c = np.full(n, 0.92, dtype=np.float32)
        voiced = np.ones(n, dtype=bool)
        off_b = estimate_tuning_offset(ac, p_c, ac, y_c, v4_err, voiced, allow_wide_neural_offset=True)
        self.assertLessEqual(abs(off_b), 0.18)

        # Erratic scattered neural disagreement even when physical notes sit away from integer centers.
        ac_drift = np.repeat([45.28, 50.72, 52.26, 54.73], 16).astype(np.float32)
        v4_wild = np.repeat([46.0, 50.0, 53.0, 54.0], 16).astype(np.float32)
        off_wild = estimate_tuning_offset(ac_drift, p_c, ac_drift, y_c, v4_wild, voiced, allow_wide_neural_offset=True)
        self.assertLessEqual(abs(off_wild), 0.30)

    def test_melodic_plateaus_physical_center_lock_preserves_sharp_keys(self) -> None:
        # D major melody [50, 52, 54(F#), 50, 54(F#), 52] with centered physical pitches (<= 0.12st):
        # Pass 3 must keep F#3 (54) even if earlier notes or chromatic accidentals bias C major.
        midi_min = 36
        seq = [50, 52, 54, 55, 52, 50]
        pitches = np.repeat(seq, 12)
        acoustic = pitches.astype(np.float32) + np.tile([0.04, -0.05, 0.06, -0.04, 0.03, -0.03], 12).astype(np.float32)
        # Also test non-C-major physical note 54.08 right next to 55 in a C-major phrase -> kept at 54.
        pitches_c = np.repeat([48, 52, 55, 54, 55, 52, 48], 12)
        ac_c = pitches_c.astype(np.float32)
        ac_c[36:48] = 54.08
        res_c = (pitches_c - midi_min).astype(int)
        _calibrate_melodic_plateaus(
            result=res_c,
            detected=np.ones(len(res_c), dtype=bool),
            onsets=np.zeros(len(res_c), dtype=bool),
            yin=ac_c,
            yin_conf=np.full(len(res_c), 0.94, dtype=np.float32),
            pesto=ac_c,
            pesto_conf=np.full(len(res_c), 0.92, dtype=np.float32),
            midi_min=midi_min,
            max_idx=48,
            tuning_offset=0.0,
            melodic_scale_calibration=True,
        )
        self.assertEqual(54, int(res_c[42] + midi_min))

    def test_three_plus_tracker_consensus_rescues_wide_3_to_10_semitone_errors(self) -> None:
        midi_min = 36
        n = 24
        res = np.full(n, 52 - midi_min, dtype=int)  # 7-semitone fifth error vs sung 45 (A2)
        det = np.ones(n, dtype=bool)
        ac = np.full(n, 45.05, dtype=np.float32)
        _refine_plateau_consensus(
            result=res,
            detected=det,
            yin_midi=ac,
            yin_conf=np.full(n, 0.92, dtype=np.float32),
            pesto_midi=ac,
            pesto_conf=np.full(n, 0.90, dtype=np.float32),
            start=0,
            end=n,
            midi_min=midi_min,
            midi_max=84,
            tuning_offset=0.0,
        )
        self.assertTrue(np.all(res + midi_min == 45))

        hop = 0.01
        notes = [(57, 0.00, 0.24)]  # 5 semitones wrong vs agreed physical 52 (E3)
        track = np.full(24, 52.04, dtype=np.float32)
        out = calibrate_note_pitches_and_scoops(
            notes,
            np.zeros(24, dtype=np.float32),
            track,
            np.full(24, 0.94, dtype=np.float32),
            track,
            np.full(24, 0.90, dtype=np.float32),
            0.0,
            np.full(24, 57.0, dtype=np.float32),
            hop,
            rmvpe_midi=track,
            rmvpe_confidence=np.full(24, 0.88, dtype=np.float32),
            some_midi=track,
            some_confidence=np.full(24, 0.90, dtype=np.float32),
            some_bounds=np.zeros(24, dtype=np.float32),
        )
        self.assertEqual([(52, 0.00, 0.24)], out)

    def test_calibrate_note_pitches_absorbs_decay_tail_clone_and_protects_phys_held_note(self) -> None:
        hop = 0.01
        n = 50
        yin_m = np.full(n, 50.04, dtype=np.float32)
        pesto_m = np.full(n, 50.02, dtype=np.float32)
        rmvpe_m = np.full(n, 50.05, dtype=np.float32)
        some_m = np.full(n, 51.00, dtype=np.float32)
        v4_m = np.full(n, 51.00, dtype=np.float32)
        rms = np.full(n, 0.14, dtype=np.float32)
        rms[40:] = 0.04  # <= 52% decay tail
        notes = [(50, 0.00, 0.40), (50, 0.40, 0.49)]
        out = calibrate_note_pitches_and_scoops(
            notes,
            np.zeros(n, dtype=np.float32),
            yin_m,
            np.full(n, 0.94, dtype=np.float32),
            pesto_m,
            np.full(n, 0.92, dtype=np.float32),
            0.0,
            v4_m,
            hop,
            rmvpe_midi=rmvpe_m,
            rmvpe_confidence=np.full(n, 0.90, dtype=np.float32),
            some_midi=some_m,
            some_confidence=np.full(n, 0.85, dtype=np.float32),
            some_bounds=np.zeros(n, dtype=np.float32),
            rms=rms,
        )
        # Physical trackers hold 50 (not overwritten by P2 to 51) AND dying 90ms tail merges into 50!
        self.assertEqual([(50, 0.00, 0.49)], out)
