import unittest
from unittest.mock import patch
import numpy as np
from app.tool.hti_refinement import (
    _bounded_pitch_runs,
    _calibrate_melodic_plateaus,
    _plateau_interior_pitch,
    _refine_plateau_consensus,
    detect_acoustic_rearticulations,
    estimate_dynamic_tuning_curve,
    estimate_tuning_offset,
    quantize_low_register_plateaus,
    refine_hybrid_acoustic,
    refine_low_register,
    viterbi_decode_pitch_contour,
)
from app.tool.pesto import extract_pesto_track

class AcousticRefinerTests(unittest.TestCase):
    def test_low_pitch_decoder_rearticulates_only_on_a_deep_dip(self):
        import app.tool.hti_refinement as refiner

        n = 48
        rms = np.full(n, 0.05, dtype=np.float32)
        # A shallow dip is not a re-articulation; a strong dip is.
        for dip, expected in ((0.032, False), (0.025, True)):
            with self.subTest(dip=dip):
                rms[24] = dip
                with patch.object(refiner, "_decode_low_register_run",
                                  wraps=refiner._decode_low_register_run) as decode:
                    pitch, voiced = refiner.refine_hybrid_acoustic(
                        np.full(n, 55 - 24), np.ones(n, dtype=bool),
                        np.full(n, 0.9), np.zeros(n, dtype=bool),
                        np.full(n, 43.), np.full(n, 0.99),
                        np.full(n, 43.), np.full(n, 0.9), rms, 24, 96,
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


class MeasuredPitchAnchorTests(unittest.TestCase):
    """Opt-in anchoring of steadily held notes to the pitch YIN and PESTO measured."""

    def _tracks(self, n, yin=None, pesto=None):
        from app.tool.hti_refinement import _consensus_pitch_track

        def track(value, confidence):
            if value is None:
                return np.full(n, np.nan, dtype=np.float32), np.zeros(n, dtype=np.float32)
            return np.asarray(value, dtype=np.float32), np.full(n, confidence, dtype=np.float32)

        y, yc = track(yin, 0.9)
        p, pc = track(pesto, 0.9)
        return _consensus_pitch_track([(y, yc, 0.78), (p, pc, 0.45)], n, 24.0, 96.0)

    def test_single_tracker_or_disagreement_gives_no_consensus(self):
        n = 40
        only_yin = self._tracks(n, yin=np.full(n, 45.0))
        self.assertFalse(np.isfinite(only_yin).any())
        disagree = self._tracks(n, yin=np.full(n, 45.0), pesto=np.full(n, 57.0))
        self.assertFalse(np.isfinite(disagree).any())

    def test_anchor_restores_steady_note_moved_a_full_semitone(self):
        from app.tool.hti_refinement import _anchor_plateaus_to_measured_pitch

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
        consensus = self._tracks(n, yin=measured, pesto=measured)
        _anchor_plateaus_to_measured_pitch(result, detected, consensus, 0.0, midi_min, 72)
        np.testing.assert_array_equal(result[:20] + midi_min, 51)
        np.testing.assert_array_equal(result[20:40] + midi_min, 53)
        np.testing.assert_array_equal(result[40:60] + midi_min, 45)
        np.testing.assert_array_equal(result[60:] + midi_min, 50)

    def test_new_options_are_off_by_default(self):
        import inspect

        params = inspect.signature(refine_hybrid_acoustic).parameters
        self.assertFalse(params["anchor_measured_pitch"].default)


class ApproachSlideTests(unittest.TestCase):
    """Opt-in folding of a slide into the note it arrives at (note-level rule)."""

    HOP = 256 / 22050

    def _run(self, first, second, notes=None):
        from app.tool.hti_refinement import absorb_approach_slides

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
        from app.tool.hti_refinement import absorb_approach_slides

        midi_min = 24
        consensus = np.r_[np.linspace(53.6, 54.6, 14), np.linspace(54.6, 55.6, 14), np.full(30, 56.0)].astype(np.float32)
        pitch = np.r_[np.full(14, 54), np.full(14, 55), np.full(30, 56)] - midi_min
        before = pitch.copy()
        onset = np.zeros(58, dtype=bool)
        notes = [(54, 0.0, 14 * self.HOP), (55, 14 * self.HOP, 28 * self.HOP), (56, 28 * self.HOP, 58 * self.HOP)]
        count = absorb_approach_slides(pitch, np.ones(58, dtype=bool), onset, consensus, notes, self.HOP, midi_min)
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(pitch, before)


class CueAgreementRearticulationTests(unittest.TestCase):
    """Opt-in split of a repeated hummed note where three weak cues coincide."""

    def _signals(self, n=80, at=40):
        pitch = np.full(n, 31)
        voiced = np.ones(n, dtype=bool)
        onsets = np.zeros(n, dtype=bool)
        onsets[0] = True
        rms = np.full(n, 0.10, dtype=np.float32)
        probability = np.full(n, 0.02, dtype=np.float32)
        return pitch, voiced, onsets, rms, probability, at

    def _detect(self, pitch, voiced, onsets, rms, probability):
        from app.tool.hti_refinement import detect_cue_agreement_rearticulations

        return detect_cue_agreement_rearticulations(pitch, voiced, onsets, rms, probability)

    def test_three_coinciding_cues_split_a_repeated_note(self):
        pitch, voiced, onsets, rms, probability, at = self._signals()
        rms[at - 2] = 0.07          # shallow dip: 70% of the surrounding level
        probability[at] = 0.5       # below the 0.9 onset threshold
        voiced[at - 1 : at + 1] = False  # two-frame voicing gap
        out = self._detect(pitch, voiced, onsets, rms, probability)
        self.assertEqual(int(out.sum()), 2)
        self.assertTrue(out[at - 2 : at + 3].any())
        self.assertTrue(out[0])

    def test_two_cues_are_not_enough(self):
        pitch, voiced, onsets, rms, probability, at = self._signals()
        rms[at - 2] = 0.07
        voiced[at - 1 : at + 1] = False
        out = self._detect(pitch, voiced, onsets, rms, probability)
        np.testing.assert_array_equal(out, onsets)

    def test_cues_far_apart_do_not_combine(self):
        pitch, voiced, onsets, rms, probability, at = self._signals()
        rms[at - 12] = 0.07
        probability[at] = 0.5
        voiced[at + 10 : at + 12] = False
        out = self._detect(pitch, voiced, onsets, rms, probability)
        np.testing.assert_array_equal(out, onsets)

    def test_pitch_change_is_left_to_the_segmenter(self):
        pitch, voiced, onsets, rms, probability, at = self._signals()
        pitch[at + 1 :] = 33
        rms[at - 2] = 0.07
        probability[at] = 0.5
        voiced[at - 1 : at + 1] = False
        out = self._detect(pitch, voiced, onsets, rms, probability)
        np.testing.assert_array_equal(out, onsets)

    def test_existing_onset_nearby_is_not_duplicated(self):
        pitch, voiced, onsets, rms, probability, at = self._signals()
        onsets[at - 1] = True
        rms[at - 2] = 0.07
        probability[at] = 0.5
        voiced[at - 1 : at + 1] = False
        out = self._detect(pitch, voiced, onsets, rms, probability)
        np.testing.assert_array_equal(out, onsets)

    def test_option_is_off_by_default(self):
        import inspect
        from app.tool.hti_vocal import NeuralPitchExtractor

        params = inspect.signature(NeuralPitchExtractor.__init__).parameters
        self.assertIsNone(params["cue_agreement_rearticulation"].default)

    def test_interior_dual_cue_splits_steady_plateau_without_edge_splits(self):
        from app.tool.hti_refinement import detect_cue_agreement_rearticulations

        pitch, voiced, onsets, rms, probability, at = self._signals(n=80, at=40)
        # Dual-cue: strong onset peak (>=0.54) + RMS valley <= 0.79
        rms[at - 1] = 0.075
        probability[at] = 0.62
        out = detect_cue_agreement_rearticulations(pitch, voiced, onsets, rms, probability)
        self.assertTrue(out[at])

        # Edge transition (pitch changes within +-8 frames) must NOT be split by interior dual-cue
        pitch_edge = pitch.copy()
        pitch_edge[:36] = 29
        out_edge = detect_cue_agreement_rearticulations(pitch_edge, voiced, onsets, rms, probability)
        self.assertFalse(out_edge[at])


class AppReadyRefinerSafetyTests(unittest.TestCase):
    def test_subharmonic_guard_in_low_register_decoder(self):
        from app.tool.hti_refinement import _decode_low_register_run

        n = 30
        pesto = np.full(n, 48.0, dtype=np.float32)
        pesto_conf = np.full(n, 0.96, dtype=np.float32)
        yin = np.full(n, 29.0, dtype=np.float32)  # period-3 subharmonic (-19 st)
        yin_conf = np.full(n, 0.85, dtype=np.float32)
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

    def test_extractor_flags_follow_defaults_and_explicit_overrides(self):
        from pathlib import Path
        from types import SimpleNamespace
        import torch
        import app.tool.hti_vocal as npe
        from app.pipeline.types import AudioBuffer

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
        ext.absorb_approach_slides = False
        ext.melodic_scale_calibration = None
        ext.melodic_interval_refinement = None
        ext.cue_agreement_rearticulation = None
        ext.anchor_measured_pitch = None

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
            patch.object(npe, "extract_normalized_acoustic_tracks", return_value=(zero_t, zero_t, zero_t, zero_t)),
            patch.object(npe, "detect_acoustic_rearticulations", rec_reart),
            patch.object(npe, "detect_cue_agreement_rearticulations", rec_cue),
            patch.object(npe, "refine_hybrid_acoustic", rec_refine),
        ):
            ext.extract(buf)
            self.assertTrue(captured_refine[-1].get("melodic_scale_calibration"))
            self.assertTrue(captured_refine[-1].get("melodic_interval_refinement"))
            self.assertEqual(1, len(captured_cue))
            self.assertIsNotNone(captured_cue[-1].get("voicing_probability"))
            self.assertTrue(captured_cue[-1].get("causal_rearticulation"))

            ext.melodic_scale_calibration = False
            ext.melodic_interval_refinement = False
            ext.cue_agreement_rearticulation = False
            ext.extract(buf)
            self.assertFalse(captured_refine[-1].get("melodic_scale_calibration", False))
            self.assertFalse(captured_refine[-1].get("melodic_interval_refinement", False))
            self.assertEqual(1, len(captured_cue))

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

    def test_cue_rearticulation_uses_neural_voicing_dip_cue(self):
        from app.tool.hti_refinement import detect_cue_agreement_rearticulations

        n = 60
        pitch = np.full(n, 31, dtype=int)
        voiced = np.ones(n, dtype=bool)
        onsets = np.zeros(n, dtype=bool); onsets[0] = True
        rms = np.full(n, 0.12, dtype=np.float32); rms[31] = 0.09  # shallow 25% "dip"
        onset_prob = np.full(n, 0.02, dtype=np.float32); onset_prob[30] = 0.45  # "onset"
        vprob = np.full(n, 0.90, dtype=np.float32); vprob[29] = 0.40           # "vdip" (< 0.52 * 0.90)

        out = detect_cue_agreement_rearticulations(
            pitch, voiced, onsets, rms, onset_prob, voicing_probability=vprob
        )
        self.assertTrue(out[31])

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

    def test_round3_folds_glissando_scoop_and_resolves_arched_peaks(self):
        midi_min = 24

        # (a) An unarticulated monotonic glissando scoop folds into 57:
        p_g = np.array([55] * 12 + [57] * 14, dtype=int) - midi_min
        n_a = len(p_g)
        on_a = np.zeros(n_a, dtype=bool)
        on_a[0] = True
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

    def test_causal_cue_rearticulation_guards_scoops_and_ignores_vibrato(self):
        from app.tool.hti_refinement import detect_cue_agreement_rearticulations

        # (a) False internal split inside a phrase-head upward glissando scoop (>= 0.95 st rise) is suppressed
        n = 40
        pitch = np.full(n, 40, dtype=int)
        voiced = np.ones(n, dtype=bool)
        onsets = np.zeros(n, dtype=bool)
        onsets[0] = True
        rms = np.full(n, 0.12, dtype=np.float32)
        rms[12] = 0.09
        oprob = np.full(n, 0.02, dtype=np.float32)
        oprob[12] = 0.60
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
            voicing_probability=vprob,
            acoustic_midi=scoop_ac,
            causal_rearticulation=True,
        )
        self.assertFalse(out_scoop[12])

        # (b) A sustained vibrato+tremor plateau with no onset spikes stays a single note.
        m = 48
        pitch_f = np.full(m, 31, dtype=int)
        voiced_f = np.ones(m, dtype=bool)
        onsets_f = np.zeros(m, dtype=bool)
        onsets_f[0] = True
        t_v = np.arange(m, dtype=np.float32)
        rms_tremor = (0.14 * (1.0 - 0.16 * (1.0 - np.cos(2.0 * np.pi * t_v / 12.0)))).astype(np.float32)
        vib_ac = (55.0 + 0.25 * np.sin(2.0 * np.pi * t_v / 10.0)).astype(np.float32)
        out_vib = detect_cue_agreement_rearticulations(
            pitch_f,
            voiced_f,
            onsets_f,
            rms_tremor,
            np.full(m, 0.04, dtype=np.float32),
            voicing_probability=np.full(m, 0.95, dtype=np.float32),
            acoustic_midi=vib_ac,
            causal_rearticulation=True,
        )
        self.assertFalse(out_vib[1:].any())

    def test_extract_pesto_returns_safe_empty_on_short_audio(self) -> None:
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

    def test_neural_pitch_extractor_skips_hybrid_under_93ms_and_falls_back_on_refiner_error(self) -> None:
        from pathlib import Path
        import torch
        import app.tool.hti_vocal as npe
        from app.pipeline.types import AudioBuffer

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
        ext.absorb_approach_slides = False
        ext.melodic_scale_calibration = None
        ext.melodic_interval_refinement = None
        ext.cue_agreement_rearticulation = None
        ext.anchor_measured_pitch = None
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

    def test_plateau_consensus_rescues_wide_3_to_10_semitone_errors(self) -> None:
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
