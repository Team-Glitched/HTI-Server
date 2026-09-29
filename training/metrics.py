from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _safe_divide(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else 0.0


@dataclass
class FrameMetricAccumulator:
    voiced_true_positive: int = 0
    voiced_false_positive: int = 0
    voiced_false_negative: int = 0
    reference_voiced: int = 0
    correct_pitch_when_voiced: int = 0
    correct_raw_pitch: int = 0
    onset_true_positive: int = 0
    onset_false_positive: int = 0
    onset_false_negative: int = 0

    def update(
        self,
        predicted_pitch: np.ndarray,
        predicted_voiced: np.ndarray,
        predicted_onset: np.ndarray,
        reference_pitch: np.ndarray,
        reference_voiced: np.ndarray,
        reference_onset: np.ndarray,
        lengths: np.ndarray,
        onset_tolerance_frames: int,
    ) -> None:
        for row, length_value in enumerate(lengths):
            length = int(length_value)
            pred_v = predicted_voiced[row, :length].astype(bool)
            ref_v = reference_voiced[row, :length].astype(bool)
            pitch_equal = predicted_pitch[row, :length] == reference_pitch[row, :length]
            self.voiced_true_positive += int(np.sum(pred_v & ref_v))
            self.voiced_false_positive += int(np.sum(pred_v & ~ref_v))
            self.voiced_false_negative += int(np.sum(~pred_v & ref_v))
            self.reference_voiced += int(np.sum(ref_v))
            self.correct_pitch_when_voiced += int(np.sum(pitch_equal & pred_v & ref_v))
            self.correct_raw_pitch += int(np.sum(pitch_equal & pred_v & ref_v))

            pred_positions = list(np.flatnonzero(predicted_onset[row, :length]))
            ref_positions = list(np.flatnonzero(reference_onset[row, :length]))
            used: set[int] = set()
            matches = 0
            for predicted in pred_positions:
                candidates = [
                    (abs(predicted - reference), index)
                    for index, reference in enumerate(ref_positions)
                    if index not in used and abs(predicted - reference) <= onset_tolerance_frames
                ]
                if candidates:
                    _, best_index = min(candidates)
                    used.add(best_index)
                    matches += 1
            self.onset_true_positive += matches
            self.onset_false_positive += len(pred_positions) - matches
            self.onset_false_negative += len(ref_positions) - matches

    def summary(self) -> dict[str, float]:
        voiced_precision = _safe_divide(
            self.voiced_true_positive,
            self.voiced_true_positive + self.voiced_false_positive,
        )
        voiced_recall = _safe_divide(
            self.voiced_true_positive,
            self.voiced_true_positive + self.voiced_false_negative,
        )
        onset_precision = _safe_divide(
            self.onset_true_positive,
            self.onset_true_positive + self.onset_false_positive,
        )
        onset_recall = _safe_divide(
            self.onset_true_positive,
            self.onset_true_positive + self.onset_false_negative,
        )
        return {
            "voicingPrecision": voiced_precision,
            "voicingRecall": voiced_recall,
            "voicingF1": _safe_divide(
                2 * voiced_precision * voiced_recall, voiced_precision + voiced_recall
            ),
            "rawPitchAccuracy": _safe_divide(self.correct_raw_pitch, self.reference_voiced),
            "pitchAccuracyOnVoiced": _safe_divide(
                self.correct_pitch_when_voiced, self.voiced_true_positive
            ),
            "onsetPrecision": onset_precision,
            "onsetRecall": onset_recall,
            "onsetF1": _safe_divide(
                2 * onset_precision * onset_recall, onset_precision + onset_recall
            ),
        }
