from __future__ import annotations

from pathlib import Path

import numpy as np

from app.domain.models import AudioBuffer, PitchFrame, PitchTrack
from training.config import TrainingConfig
from training.features import log_mel_spectrogram
from training.hybrid import _centered_yin_track
from training.model import build_vocal_model
from training.octave_fusion import OctaveFusionConfig, apply_octave_fusion
from training.periodicity import centered_rms, yin_periodicity_track
from training.sequence_decoder import SequenceDecoderConfig, decode_sequence
from training.voicing_refiner import apply_voicing_refiner


class NeuralPitchExtractor:
    """Run the trained monophonic vocal model and its calibrated sequence decoder."""

    name = "hti-vocal-neural-v4"

    def __init__(self, checkpoint_path: str | Path, device: str = "auto") -> None:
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
        )
        self.onset_threshold = self.config.onset_threshold
        self.model = build_vocal_model(self.config).to(self.device)
        self.model.load_state_dict(checkpoint["modelState"])
        self.model.eval()

    def _select_device(self, requested: str) -> str:
        if requested != "auto":
            return requested
        if self._torch.cuda.is_available():
            return "cuda"
        mps = getattr(self._torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"

    def extract(self, audio: AudioBuffer) -> PitchTrack:
        if audio.sample_rate != self.config.sample_rate:
            raise ValueError(
                f"neural model expects {self.config.sample_rate} Hz audio, "
                f"received {audio.sample_rate} Hz"
            )
        samples = np.asarray(audio.samples, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError("pitch extractor expects mono audio")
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
            yin_midi, yin_confidence = _centered_yin_track(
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
        frames = tuple(
            PitchFrame(
                time_seconds=index * self.config.hop_length / self.config.sample_rate,
                midi_pitch=(
                    float(pitch[index] + self.config.midi_min) if voiced[index] else None
                ),
                confidence=(1.0 if voiced[index] else float(voicing_probability[index])),
                rms=float(rms[index]),
                onset=bool(onset[index]),
            )
            for index in range(len(features))
        )
        return PitchTrack(frames, audio.duration_seconds, self.name)

    def _onset_peaks(self, probability: np.ndarray, voiced: np.ndarray) -> np.ndarray:
        onset = probability >= self.onset_threshold
        if len(onset) > 1:
            left = np.r_[probability[0], probability[:-1]]
            right = np.r_[probability[1:], probability[-1]]
            onset &= (probability >= left) & (probability >= right)
        onset &= voiced
        onset[0] = bool(voiced[0])
        onset[1:] |= voiced[1:] & ~voiced[:-1]
        return onset
