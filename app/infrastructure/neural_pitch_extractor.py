from __future__ import annotations

import logging
import os
from pathlib import Path
from app.infrastructure.acoustic_pitch_refiner import (
    default_pesto_checkpoint_path,
    default_rmvpe_checkpoint_path,
    default_some_checkpoint_path,
    absorb_approach_slides,
    calibrate_note_boundaries,
    calibrate_note_pitches_and_scoops,
    calibrate_note_rearticulations_and_legato,
    consensus_pitch_track,
    detect_acoustic_rearticulations,
    detect_cue_agreement_rearticulations,
    estimate_dynamic_tuning_curve,
    extract_normalized_acoustic_tracks,
    extract_pesto_track,
    extract_rmvpe_track,
    extract_some_track,
    refine_hybrid_acoustic,
    refine_low_register,
)

import numpy as np

from app.domain.models import AudioBuffer, PitchFrame, PitchTrack
from app.infrastructure.audio_enhancer import (
    ENHANCEMENT_MODES,
    enhance_audio,
    warmup_gtcrn,
)
from app.infrastructure.vocal_model.config import TrainingConfig
from app.infrastructure.vocal_model.features import log_mel_spectrogram
from app.infrastructure.vocal_model.model import build_vocal_model
from app.infrastructure.vocal_model.octave_fusion import OctaveFusionConfig, apply_octave_fusion
from app.infrastructure.vocal_model.periodicity import centered_rms, yin_periodicity_track
from app.infrastructure.vocal_model.sequence_decoder import SequenceDecoderConfig, decode_sequence
from app.infrastructure.vocal_model.voicing_refiner import apply_voicing_refiner
from app.infrastructure.vocal_model.yin_track import centered_yin_track

LOGGER = logging.getLogger(__name__)
# PESTO HCQT uses 2,048-sample reflect padding at 22,050 Hz (~93 ms).
_MIN_HYBRID_SAMPLES = 2_049


def _resolve_flag(attr: bool | None, env_name: str, default: bool) -> bool:
    if attr is not None:
        return bool(attr)
    return os.getenv(env_name, "true" if default else "false").lower() == "true"


class NeuralPitchExtractor:
    """Run the trained monophonic vocal model and its calibrated sequence decoder."""

    name = "hti-vocal-neural-v4"
    enhancement_mode: str | None = None

    def __init__(self, checkpoint_path: str | Path, device: str = "auto", *,
                 hybrid_refinement: bool | None = None,
                 low_register_refinement: bool | None = None,
                 normalize_quiet_input: bool = True,
                 use_rmvpe: bool | None = None,
                 use_some: bool | None = None,
                 consensus_voicing_rescue: bool | None = None,
                 anchor_measured_pitch: bool | None = None,
                 absorb_approach_slides: bool | None = None,
                 cue_agreement_rearticulation: bool | None = None,
                 suppress_unvoiced_hallucinations: bool | None = None,
                 melodic_scale_calibration: bool | None = None,
                 melodic_interval_refinement: bool | None = None,
                 note_boundary_calibration: bool | None = None,
                 note_level_calibration: bool | None = None,
                 note_rearticulation_calibration: bool | None = None,
                 enhancement_mode: str | None = None) -> None:
        self.absorb_approach_slides = absorb_approach_slides
        self.cue_agreement_rearticulation = cue_agreement_rearticulation
        self.consensus_voicing_rescue = consensus_voicing_rescue
        self.anchor_measured_pitch = anchor_measured_pitch
        self.suppress_unvoiced_hallucinations = suppress_unvoiced_hallucinations
        self.melodic_scale_calibration = melodic_scale_calibration
        self.melodic_interval_refinement = melodic_interval_refinement
        self.note_boundary_calibration = note_boundary_calibration
        self.note_level_calibration = note_level_calibration
        self.note_rearticulation_calibration = note_rearticulation_calibration
        self.normalize_quiet_input = normalize_quiet_input
        self.hybrid_refinement = hybrid_refinement
        self.low_register_refinement = low_register_refinement
        self.use_rmvpe = use_rmvpe
        self.use_some = use_some
        self.enhancement_mode = enhancement_mode
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for neural transcription") from exc

        self._torch = torch
        self.checkpoint_path = Path(checkpoint_path).resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"model checkpoint not found: {self.checkpoint_path}")
        self.device = self._select_device(device)
        checkpoint = torch.load(
            self.checkpoint_path, map_location=self.device, weights_only=True
        )
        self.voicing_refiner = checkpoint.get("voicingRefiner")
        self.octave_fusion = (
            OctaveFusionConfig.from_payload(checkpoint["octaveFusion"])
            if checkpoint.get("octaveFusion")
            else None
        )
        self.config = TrainingConfig(**checkpoint["config"])
        decoder_payload = checkpoint.get("sequenceDecoder", {})
        self.decoder_config = SequenceDecoderConfig(
            pitch_smoothing_frames=int(
                decoder_payload.get("pitchSmoothingFrames", 3)
            ),
            voicing_smoothing_frames=int(
                decoder_payload.get("voicingSmoothingFrames", 3)
            ),
            voicing_threshold=float(
                decoder_payload.get(
                    "voicingThreshold", self.config.voicing_threshold
                )
            ),
            voicing_off_threshold=(
                float(decoder_payload["voicingOffThreshold"])
                if "voicingOffThreshold" in decoder_payload
                else None
            ),
            periodicity_threshold=float(
                decoder_payload.get("periodicityThreshold", 0.0)
            ),
            periodicity_bypass_threshold=float(
                decoder_payload.get("periodicityBypassThreshold", 1.01)
            ),
            rms_db_margin=float(decoder_payload.get("rmsDbMargin", 0.0)),
            noise_floor_percentile=float(
                decoder_payload.get("noiseFloorPercentile", 20.0)
            ),
            min_voiced_frames=int(decoder_payload.get("minVoicedFrames", 1)),
            min_rms=float(decoder_payload.get("minRms", 1e-4)),
            min_periodicity=float(
                decoder_payload.get(
                    "minPeriodicity",
                    0.35
                    if float(decoder_payload.get("periodicityThreshold", 0.0)) > 0
                    else 0.0,
                )
            ),
        )
        self.onset_threshold = self.config.onset_threshold
        self.model = build_vocal_model(self.config).to(self.device)
        self.model.load_state_dict(checkpoint["modelState"])
        self.model.eval()
        self._warmup_hybrid_models()

    def _warmup_hybrid_models(self) -> None:
        """Preload PESTO (and GTCRN enhancer when enabled) during startup."""
        enh_mode = (
            self.enhancement_mode
            if self.enhancement_mode is not None
            else os.getenv("HTI_ENHANCEMENT_MODE", "auto")
        ).strip().lower()
        if enh_mode != "off":
            warmup_gtcrn()
        hybrid_enabled = _resolve_flag(self.hybrid_refinement, "HTI_HYBRID_REFINEMENT", True)
        pesto_ckpt = default_pesto_checkpoint_path()
        if not (hybrid_enabled and pesto_ckpt.is_file()):
            return
        try:
            warmup_len = max(4_096, 2 * self.config.hop_length)
            warmup_wave = np.full(warmup_len, 0.05, dtype=np.float32)
            warmup_frames = 1 + warmup_len // self.config.hop_length
            extract_pesto_track(
                warmup_wave,
                sample_rate=self.config.sample_rate,
                frame_count=warmup_frames,
                hop_length=self.config.hop_length,
                device="cpu",
                checkpoint_path=pesto_ckpt,
            )
        except Exception:
            LOGGER.warning("PESTO preload failed; hybrid warmup skipped", exc_info=True)

    def _select_device(self, requested: str) -> str:
        if requested != "auto":
            return requested
        if self._torch.cuda.is_available():
            return "cuda"
        mps = getattr(self._torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"

    def extract(
        self,
        audio: AudioBuffer,
        *,
        min_note_seconds: float = 0.08,
        enhance: str | None = None,
    ) -> PitchTrack:
        if audio.sample_rate != self.config.sample_rate:
            raise ValueError(
                f"neural model expects {self.config.sample_rate} Hz audio, "
                f"received {audio.sample_rate} Hz"
            )
        samples = np.asarray(audio.samples, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError("pitch extractor expects mono audio")
        eff_enhance = (
            enhance
            if enhance is not None
            else (
                self.enhancement_mode
                if self.enhancement_mode is not None
                else os.getenv("HTI_ENHANCEMENT_MODE", "auto")
            )
        ).strip().lower()
        if eff_enhance not in ENHANCEMENT_MODES:
            raise ValueError(
                f"enhance must be one of {sorted(ENHANCEMENT_MODES)}, received {eff_enhance!r}"
            )
        enhancement_applied = "none"
        if eff_enhance != "off":
            try:
                enh_report = enhance_audio(samples, audio.sample_rate, mode=eff_enhance)
                samples = enh_report.samples
                enhancement_applied = enh_report.applied
            except Exception:
                LOGGER.warning("Audio enhancement failed; using original audio", exc_info=True)
        if self.normalize_quiet_input:
            from app.infrastructure.humming_input import normalize_quiet_humming
            samples = normalize_quiet_humming(samples, audio.sample_rate)
        features = log_mel_spectrogram(samples, self.config)
        tensor = self._torch.from_numpy(features).unsqueeze(0).to(self.device)
        with self._torch.inference_mode():
            pitch_logits, voicing_logits, onset_logits = self.model(tensor)
        pitch_logits_np = pitch_logits[0].float().cpu().numpy()
        voicing_logits_np = voicing_logits[0].float().cpu().numpy()
        onset_probability = self._torch.sigmoid(onset_logits[0]).float().cpu().numpy()
        rms = centered_rms(
            samples,
            len(features),
            self.config.hop_length,
            self.config.n_fft,
        )
        periodicity = None
        if self.decoder_config.periodicity_threshold > 0 or self.voicing_refiner:
            periodicity = yin_periodicity_track(
                samples,
                self.config.sample_rate,
                len(features),
                self.config.hop_length,
            )
        if self.voicing_refiner:
            base_probability = 1.0 / (
                1.0 + np.exp(-np.clip(voicing_logits_np, -30.0, 30.0))
            )
            refined_probability = apply_voicing_refiner(
                self.voicing_refiner,
                pitch_logits_np,
                base_probability,
                periodicity,
                rms,
            )
            refined_probability = np.clip(refined_probability, 1e-6, 1.0 - 1e-6)
            voicing_logits_np = np.log(
                refined_probability / (1.0 - refined_probability)
            )
        pitch, voiced, voicing_probability = decode_sequence(
            pitch_logits_np,
            voicing_logits_np,
            self.decoder_config,
            periodicity=periodicity,
            rms=rms,
        )
        if self.octave_fusion is not None:
            yin_midi, yin_confidence = centered_yin_track(
                samples,
                self.config.sample_rate,
                len(features),
                self.config,
            )
            pitch = apply_octave_fusion(
                pitch_logits_np,
                yin_midi,
                yin_confidence,
                self.config.midi_min,
                self.config.midi_max,
                self.octave_fusion,
            )
        onset = self._onset_peaks(onset_probability, voiced)
        base_pitch = pitch.copy()
        base_voiced = voiced.copy()
        base_onset = onset.copy()

        hybrid_enabled = _resolve_flag(self.hybrid_refinement, "HTI_HYBRID_REFINEMENT", True)
        low_register_enabled = _resolve_flag(
            self.low_register_refinement, "HTI_LOW_REGISTER_REFINEMENT", False
        )
        can_run_hybrid = (
            hybrid_enabled
            and len(samples) >= _MIN_HYBRID_SAMPLES
            and default_pesto_checkpoint_path().is_file()
        )
        calibrated_ends: tuple[float, ...] | None = None
        calibrated_notes: tuple[tuple[int, float, float], ...] | None = None
        calibrated_min_note: float | None = None

        try:
            rmvpe_midi = rmvpe_confidence = salience_flux = None
            some_midi = some_confidence = some_bounds = None
            yin_midi = yin_confidence = pesto_midi = pesto_confidence = None
            raw_v4_midi: np.ndarray | None = None
            boundary_enabled = note_level_enabled = reart_cal_enabled = False

            if can_run_hybrid:
                yin_midi, yin_confidence, pesto_midi, pesto_confidence = extract_normalized_acoustic_tracks(
                    samples,
                    self.config.sample_rate,
                    len(features),
                    self.config,
                    device="cpu",
                )
                rmvpe_enabled = _resolve_flag(self.use_rmvpe, "HTI_USE_RMVPE", True)
                if rmvpe_enabled and default_rmvpe_checkpoint_path().is_file():
                    rmvpe_midi, rmvpe_confidence, salience_flux = extract_rmvpe_track(
                        samples,
                        self.config.sample_rate,
                        len(features),
                        self.config.hop_length,
                        device="cpu",
                    )
                some_enabled = _resolve_flag(self.use_some, "HTI_USE_SOME", True)
                if some_enabled and default_some_checkpoint_path().is_file():
                    some_midi, some_confidence, some_bounds = extract_some_track(
                        samples,
                        self.config.sample_rate,
                        len(features),
                        self.config.hop_length,
                        device="cpu",
                    )

                has_multi = rmvpe_midi is not None and some_midi is not None
                rescue_enabled = _resolve_flag(
                    self.consensus_voicing_rescue, "HTI_CONSENSUS_VOICING_RESCUE", has_multi
                )
                suppress_enabled = _resolve_flag(
                    self.suppress_unvoiced_hallucinations,
                    "HTI_SUPPRESS_UNVOICED_HALLUCINATIONS",
                    True,
                )
                scale_enabled = _resolve_flag(
                    self.melodic_scale_calibration, "HTI_MELODIC_SCALE_CALIBRATION", True
                )
                interval_enabled = _resolve_flag(
                    self.melodic_interval_refinement, "HTI_MELODIC_INTERVAL_REFINEMENT", True
                )
                anchor_enabled = _resolve_flag(
                    self.anchor_measured_pitch, "HTI_ANCHOR_MEASURED_PITCH", False
                )
                cue_enabled = _resolve_flag(
                    self.cue_agreement_rearticulation, "HTI_CUE_AGREEMENT_REARTICULATION", True
                )
                slides_enabled = _resolve_flag(
                    self.absorb_approach_slides, "HTI_ABSORB_APPROACH_SLIDES", False
                )
                boundary_enabled = _resolve_flag(
                    self.note_boundary_calibration, "HTI_NOTE_BOUNDARY_CALIBRATION", has_multi
                )
                note_level_enabled = _resolve_flag(
                    self.note_level_calibration, "HTI_NOTE_LEVEL_CALIBRATION", has_multi
                )
                reart_cal_enabled = _resolve_flag(
                    self.note_rearticulation_calibration,
                    "HTI_NOTE_REARTICULATION_CALIBRATION",
                    has_multi,
                )

                forced_onsets = np.zeros(len(features), dtype=bool)
                raw_ac_midi = np.where(
                    np.isfinite(pesto_midi) & np.isfinite(yin_midi),
                    0.55 * pesto_midi + 0.45 * yin_midi,
                    pesto_midi,
                )
                raw_v4_midi = pitch.astype(np.float32) + float(self.config.midi_min)
                pitch, voiced = refine_hybrid_acoustic(
                    pitch,
                    voiced,
                    voicing_probability,
                    onset,
                    yin_midi,
                    yin_confidence,
                    pesto_midi,
                    pesto_confidence,
                    rms,
                    self.config.midi_min,
                    self.config.midi_max,
                    consensus_voicing_rescue=rescue_enabled,
                    anchor_measured_pitch=anchor_enabled,
                    rmvpe_midi=rmvpe_midi,
                    rmvpe_confidence=rmvpe_confidence,
                    salience_flux=salience_flux,
                    some_midi=some_midi,
                    some_confidence=some_confidence,
                    some_bounds=some_bounds,
                    suppress_unvoiced_hallucinations=suppress_enabled,
                    melodic_scale_calibration=scale_enabled,
                    melodic_interval_refinement=interval_enabled,
                    forced_onsets=forced_onsets,
                )
                onset = self._onset_peaks(onset_probability, voiced)
                onset = detect_acoustic_rearticulations(
                    rms,
                    pesto_confidence,
                    yin_confidence,
                    voiced,
                    onset,
                    salience_flux=salience_flux,
                    some_bounds=some_bounds,
                )
                onset = onset | (forced_onsets & voiced)
                if cue_enabled:
                    onset = detect_cue_agreement_rearticulations(
                        pitch,
                        voiced,
                        onset,
                        rms,
                        onset_probability,
                        some_bounds,
                        voicing_probability=voicing_probability,
                        salience_flux=salience_flux,
                        acoustic_midi=raw_ac_midi,
                        causal_rearticulation=interval_enabled,
                    )
                if slides_enabled:
                    self._absorb_slides(
                        pitch,
                        voiced,
                        onset,
                        voicing_probability,
                        rms,
                        consensus_pitch_track(
                            yin_midi,
                            yin_confidence,
                            pesto_midi,
                            pesto_confidence,
                            rmvpe_midi,
                            rmvpe_confidence,
                            some_midi,
                            some_confidence,
                            self.config.midi_min,
                            self.config.midi_max,
                        ),
                        audio.duration_seconds,
                    )
            elif low_register_enabled and len(samples) >= _MIN_HYBRID_SAMPLES:
                yin_midi, yin_confidence = centered_yin_track(
                    samples, self.config.sample_rate, len(features), self.config,
                )
                pitch, voiced = refine_low_register(
                    pitch, voiced, voicing_probability, yin_midi,
                    yin_confidence, rms, self.config.midi_min,
                )
                onset = self._onset_peaks(onset_probability, voiced)
                onset = detect_acoustic_rearticulations(
                    rms, np.zeros_like(yin_confidence), yin_confidence, voiced, onset
                )

            frames = self._frames(pitch, voiced, voicing_probability, rms, onset)
            if can_run_hybrid and (boundary_enabled or note_level_enabled or reart_cal_enabled):
                from app.application.transcribe import TranscribeAudio

                prov_segs = TranscribeAudio._segment(
                    frames, audio.duration_seconds, min_note_seconds, preserve_short_repeats=True
                )
                working_notes = [
                    (round(TranscribeAudio._core_pitch(seg.pitches)), seg.start_seconds, seg.end_seconds)
                    for seg in prov_segs
                ]
                if working_notes:
                    v4_midi = (
                        raw_v4_midi
                        if raw_v4_midi is not None
                        else (pitch.astype(np.float32) + float(self.config.midi_min))
                    )
                    tuning_curve = estimate_dynamic_tuning_curve(
                        pesto_midi,
                        pesto_confidence,
                        yin_midi,
                        yin_confidence,
                        v4_midi,
                        voiced,
                        allow_wide_neural_offset=True,
                    )
                    hop_seconds = self.config.hop_length / self.config.sample_rate
                    if boundary_enabled:
                        cal_boundary_notes = calibrate_note_boundaries(
                            working_notes,
                            voiced,
                            voicing_probability,
                            onset_probability,
                            rms,
                            yin_midi,
                            yin_confidence,
                            pesto_midi,
                            pesto_confidence,
                            tuning_curve,
                            hop_seconds,
                            audio.duration_seconds,
                            rmvpe_midi=rmvpe_midi,
                            rmvpe_confidence=rmvpe_confidence,
                            some_midi=some_midi,
                            some_confidence=some_confidence,
                            some_bounds=some_bounds,
                            salience_flux=salience_flux,
                            min_note_seconds=min_note_seconds,
                        )
                        calibrated_ends = tuple(note[2] for note in cal_boundary_notes)
                        clamped_working: list[tuple[int, float, float]] = []
                        for idx, (p_int, s_sec, _) in enumerate(working_notes):
                            upper = (
                                working_notes[idx + 1][1]
                                if idx + 1 < len(working_notes)
                                else audio.duration_seconds
                            )
                            e_sec = max(s_sec + min_note_seconds, min(upper, cal_boundary_notes[idx][2]))
                            clamped_working.append((p_int, s_sec, e_sec))
                        working_notes = clamped_working
                        calibrated_min_note = float(min_note_seconds)
                    if note_level_enabled:
                        working_notes = calibrate_note_pitches_and_scoops(
                            working_notes,
                            onset_probability,
                            yin_midi,
                            yin_confidence,
                            pesto_midi,
                            pesto_confidence,
                            tuning_curve,
                            v4_midi,
                            hop_seconds,
                            rmvpe_midi=rmvpe_midi,
                            rmvpe_confidence=rmvpe_confidence,
                            some_midi=some_midi,
                            some_confidence=some_confidence,
                            some_bounds=some_bounds,
                            rms=rms,
                        )
                    if reart_cal_enabled:
                        working_notes = calibrate_note_rearticulations_and_legato(
                            working_notes,
                            voicing_probability,
                            onset_probability,
                            rms,
                            yin_midi,
                            yin_confidence,
                            pesto_midi,
                            pesto_confidence,
                            tuning_curve,
                            v4_midi,
                            hop_seconds,
                            rmvpe_midi=rmvpe_midi,
                            rmvpe_confidence=rmvpe_confidence,
                            some_midi=some_midi,
                            some_confidence=some_confidence,
                            some_bounds=some_bounds,
                            salience_flux=salience_flux,
                        )
                    if note_level_enabled or reart_cal_enabled:
                        calibrated_notes = tuple(working_notes)
                        calibrated_min_note = float(min_note_seconds)
        except Exception:
            LOGGER.exception("Hybrid pitch refinement failed; returning v4 predictions")
            frames = self._frames(base_pitch, base_voiced, voicing_probability, rms, base_onset)
            calibrated_ends = None
            calibrated_notes = None
            calibrated_min_note = None

        return PitchTrack(
            frames,
            audio.duration_seconds,
            self.name,
            calibrated_note_ends=calibrated_ends,
            calibrated_notes=calibrated_notes,
            calibrated_min_note_seconds=calibrated_min_note,
            enhancement_applied=enhancement_applied,
        )

    def _frames(self, pitch, voiced, voicing_probability, rms, onset) -> tuple[PitchFrame, ...]:
        return tuple(
            PitchFrame(
                time_seconds=index * self.config.hop_length / self.config.sample_rate,
                midi_pitch=(
                    float(pitch[index] + self.config.midi_min) if voiced[index] else None
                ),
                confidence=(1.0 if voiced[index] else float(voicing_probability[index])),
                rms=float(rms[index]),
                onset=bool(onset[index]),
            )
            for index in range(len(pitch))
        )

    def _absorb_slides(self, pitch, voiced, onset, voicing_probability, rms, consensus,
                       duration_seconds: float) -> None:
        # The slide test is defined on notes, so segment once provisionally with the same
        # segmenter the service uses, then fold slides back into the frame track.
        from app.application.transcribe import TranscribeAudio

        segments = TranscribeAudio._segment(
            self._frames(pitch, voiced, voicing_probability, rms, onset), duration_seconds, 0.08
        )
        notes = [
            (round(TranscribeAudio._core_pitch(seg.pitches)), seg.start_seconds, seg.end_seconds)
            for seg in segments
        ]
        absorb_approach_slides(
            pitch, voiced, onset, consensus, notes,
            self.config.hop_length / self.config.sample_rate, self.config.midi_min,
        )

    def _onset_peaks(self, probability: np.ndarray, voiced: np.ndarray) -> np.ndarray:
        onset = probability >= self.onset_threshold
        if len(onset) > 1:
            left = np.r_[probability[0], probability[:-1]]
            right = np.r_[probability[1:], probability[-1]]
            onset &= (probability >= left) & (probability >= right)
        onset &= voiced
        unvoiced_run = 0
        for index in range(len(voiced)):
            if not voiced[index]:
                unvoiced_run += 1
            else:
                if index == 0 or unvoiced_run >= 6:
                    onset[index] = True
                elif unvoiced_run > 0:
                    window = probability[
                        max(0, index - unvoiced_run - 1) : min(len(probability), index + 2)
                    ]
                    if float(window.max()) >= self.onset_threshold:
                        onset[index] = True
                unvoiced_run = 0
        return onset
