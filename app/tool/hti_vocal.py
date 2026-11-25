"""HTI vocal tool: the v4 network's frame pitch with its PESTO/YIN refinement, and
``HtiVocal``, the pipeline's humming branch (pitch extractor + note builder)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from app.models.hti_vocal.config import TrainingConfig
from app.models.hti_vocal.features import log_mel_spectrogram
from app.models.hti_vocal.model import build_vocal_model
from app.models.hti_vocal.octave_fusion import OctaveFusionConfig, apply_octave_fusion
from app.models.hti_vocal.periodicity import centered_rms, yin_periodicity_track
from app.models.hti_vocal.sequence_decoder import SequenceDecoderConfig, decode_sequence
from app.models.hti_vocal.voicing_refiner import build_refiner_features, build_voicing_refiner
from app.models.hti_vocal.yin_track import centered_yin_track
from app.pipeline.types import (
    AudioBuffer,
    PitchExtractor,
    PitchFrame,
    PitchTrack,
    TranscriptionOptions,
    TranscriptionResult,
)
from app.tool.device import torch_device
from app.tool.hti_refinement import (
    absorb_approach_slides,
    consensus_pitch_track,
    detect_acoustic_rearticulations,
    detect_cue_agreement_rearticulations,
    extract_normalized_acoustic_tracks,
    refine_hybrid_acoustic,
    refine_low_register,
)
from app.tool.humming_input import normalize_quiet_humming
from app.tool.notes import NoteBuilder
from app.tool.pesto import default_pesto_checkpoint_path, extract_pesto_track

LOGGER = logging.getLogger(__name__)
# PESTO HCQT uses 2,048-sample reflect padding at 22,050 Hz (~93 ms).
_MIN_HYBRID_SAMPLES = 2_049


def _resolve_flag(attr: bool | None, default: bool) -> bool:
    """A refinement step's setting: the caller's choice, else the step's default."""
    return default if attr is None else bool(attr)


class NeuralPitchExtractor:
    """Run the trained monophonic vocal model and its calibrated sequence decoder."""

    name = "hti-vocal-neural-v4"

    def __init__(self, checkpoint_path: str | Path, device: str = "auto", *,
                 hybrid_refinement: bool | None = None,
                 low_register_refinement: bool | None = None,
                 normalize_quiet_input: bool = True,
                 anchor_measured_pitch: bool | None = None,
                 absorb_approach_slides: bool | None = None,
                 cue_agreement_rearticulation: bool | None = None,
                 melodic_scale_calibration: bool | None = None,
                 melodic_interval_refinement: bool | None = None) -> None:
        self.absorb_approach_slides = absorb_approach_slides
        self.cue_agreement_rearticulation = cue_agreement_rearticulation
        self.anchor_measured_pitch = anchor_measured_pitch
        self.melodic_scale_calibration = melodic_scale_calibration
        self.melodic_interval_refinement = melodic_interval_refinement
        self.normalize_quiet_input = normalize_quiet_input
        self.hybrid_refinement = hybrid_refinement
        self.low_register_refinement = low_register_refinement
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for neural transcription") from exc

        self._torch = torch
        self.checkpoint_path = Path(checkpoint_path).resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"model checkpoint not found: {self.checkpoint_path}")
        self.device = torch_device() if device == "auto" else device
        checkpoint = torch.load(
            self.checkpoint_path, map_location=self.device, weights_only=True
        )
        refiner_payload = checkpoint.get("voicingRefiner")
        self.voicing_refiner = (
            build_voicing_refiner(refiner_payload, self.device) if refiner_payload else None
        )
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
        """Preload PESTO during startup."""
        hybrid_enabled = _resolve_flag(self.hybrid_refinement, True)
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
                device=self.device,
                checkpoint_path=pesto_ckpt,
            )
        except Exception:
            LOGGER.warning("PESTO preload failed; hybrid warmup skipped", exc_info=True)

    def extract(self, audio: AudioBuffer) -> PitchTrack:
        if audio.sample_rate != self.config.sample_rate:
            raise ValueError(
                f"neural model expects {self.config.sample_rate} Hz audio, "
                f"received {audio.sample_rate} Hz"
            )
        samples = np.asarray(audio.samples, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError("pitch extractor expects mono audio")
        if self.normalize_quiet_input:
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
        if self.decoder_config.periodicity_threshold > 0 or self.voicing_refiner is not None:
            periodicity = yin_periodicity_track(
                samples,
                self.config.sample_rate,
                len(features),
                self.config.hop_length,
            )
        if self.voicing_refiner is not None:
            base_probability = 1.0 / (
                1.0 + np.exp(-np.clip(voicing_logits_np, -30.0, 30.0))
            )
            refiner_features = build_refiner_features(
                pitch_logits_np, base_probability, periodicity, rms
            )
            with self._torch.inference_mode():
                refined_probability = self.voicing_refiner(
                    self._torch.from_numpy(refiner_features).to(self.device)
                ).cpu().numpy()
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

        hybrid_enabled = _resolve_flag(self.hybrid_refinement, True)
        low_register_enabled = _resolve_flag(self.low_register_refinement, False)
        can_run_hybrid = (
            hybrid_enabled
            and len(samples) >= _MIN_HYBRID_SAMPLES
            and default_pesto_checkpoint_path().is_file()
        )

        try:
            if can_run_hybrid:
                yin_midi, yin_confidence, pesto_midi, pesto_confidence = extract_normalized_acoustic_tracks(
                    samples,
                    self.config.sample_rate,
                    len(features),
                    self.config,
                    device=self.device,
                )
                scale_enabled = _resolve_flag(self.melodic_scale_calibration, True)
                interval_enabled = _resolve_flag(self.melodic_interval_refinement, True)
                anchor_enabled = _resolve_flag(self.anchor_measured_pitch, False)
                cue_enabled = _resolve_flag(self.cue_agreement_rearticulation, True)
                slides_enabled = _resolve_flag(self.absorb_approach_slides, False)

                raw_ac_midi = np.where(
                    np.isfinite(pesto_midi) & np.isfinite(yin_midi),
                    0.55 * pesto_midi + 0.45 * yin_midi,
                    pesto_midi,
                )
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
                    anchor_measured_pitch=anchor_enabled,
                    melodic_scale_calibration=scale_enabled,
                    melodic_interval_refinement=interval_enabled,
                )
                onset = self._onset_peaks(onset_probability, voiced)
                onset = detect_acoustic_rearticulations(
                    rms,
                    pesto_confidence,
                    yin_confidence,
                    voiced,
                    onset,
                )
                if cue_enabled:
                    onset = detect_cue_agreement_rearticulations(
                        pitch,
                        voiced,
                        onset,
                        rms,
                        onset_probability,
                        voicing_probability=voicing_probability,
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
        except Exception:
            LOGGER.exception("Hybrid pitch refinement failed; returning v4 predictions")
            frames = self._frames(base_pitch, base_voiced, voicing_probability, rms, base_onset)

        return PitchTrack(frames, audio.duration_seconds, self.name)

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
        segments = NoteBuilder.segment(
            self._frames(pitch, voiced, voicing_probability, rms, onset), duration_seconds, 0.08
        )
        notes = [
            (round(NoteBuilder.core_pitch(seg.pitches)), seg.start_seconds, seg.end_seconds)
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


class HtiVocal:
    """The humming branch: frame pitch from the extractor (v4, or YIN), then MIDI notes."""

    def __init__(self, extractor: PitchExtractor, notes: NoteBuilder) -> None:
        self.extractor = extractor
        self.notes = notes

    @property
    def name(self) -> str:
        return self.extractor.name

    def execute(self, audio: AudioBuffer, options: TranscriptionOptions) -> TranscriptionResult:
        track = self.extractor.extract(audio)
        return self.notes.build(track, options)
