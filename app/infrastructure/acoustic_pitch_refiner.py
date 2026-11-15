"""Acoustic pitch refinement and multi-estimator consensus helpers."""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
from typing import Any

import numpy as np

from training.hybrid import _centered_yin_track


_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_PESTO_CHECKPOINT = _REPO_ROOT / "third_party" / "pesto" / "weights" / "mir-1k_g7.ckpt"
_DEFAULT_RMVPE_CHECKPOINT = _REPO_ROOT / "artifacts" / "checkpoints" / "rmvpe" / "rmvpe.pt"
_DEFAULT_SOME_CHECKPOINT = _REPO_ROOT / "artifacts" / "checkpoints" / "some" / "model.ckpt"


def default_pesto_checkpoint_path() -> Path:
    """Return the default bundled PESTO checkpoint path."""
    return _DEFAULT_PESTO_CHECKPOINT


def default_rmvpe_checkpoint_path() -> Path:
    """Return the default RMVPE checkpoint path."""
    return _DEFAULT_RMVPE_CHECKPOINT


def default_some_checkpoint_path() -> Path:
    """Return the default SOME checkpoint path."""
    return _DEFAULT_SOME_CHECKPOINT


def _median_smooth_nearest(values: np.ndarray, size: int) -> np.ndarray:
    """Apply a 1-D median filter with edge clamping using pure NumPy."""
    arr = np.asarray(values, dtype=np.float32)
    if len(arr) <= 1 or size <= 1:
        return arr.copy()
    win = int(size)
    if win % 2 == 0:
        win = max(1, win - 1)
    win = min(win, len(arr) if len(arr) % 2 == 1 else max(1, len(arr) - 1))
    if win <= 1:
        return arr.copy()
    radius = win // 2
    padded = np.pad(arr, (radius, radius), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, win)
    return np.median(windows, axis=-1).astype(np.float32)


def refine_low_register(pitch, voiced, probability, yin_midi, confidence, rms, midi_min):
    """Conservative low-register correction from persistent YIN evidence."""
    result = np.asarray(pitch).copy()
    detected = np.asarray(voiced).copy()
    yin = np.asarray(yin_midi)
    # Restrict to low monophonic input; do not rescue weak or unvoiced noise.
    eligible = (
        np.isfinite(yin)
        & (yin >= midi_min)
        & (yin < 60)
        & (confidence >= 0.95)
        & (rms >= 0.004)
        & (np.asarray(voiced) | (probability >= 0.1))
    )
    start = 0
    while start < len(result):
        if not eligible[start]:
            start += 1
            continue
        end = start + 1
        while end < len(result) and eligible[end] and abs(yin[end] - yin[end - 1]) <= 0.75:
            end += 1
        # About 80 ms at the default hop; reject isolated periodic artifacts.
        if end - start >= 7:
            values = yin[start:end]
            smooth = np.array([np.median(values[max(0, i - 2) : i + 3]) for i in range(len(values))])
            result[start:end] = np.rint(smooth).astype(int) - midi_min
            detected[start:end] = True
        start = end
    return result, detected


def estimate_tuning_offset(
    pesto_midi: np.ndarray,
    pesto_conf: np.ndarray,
    yin_midi: np.ndarray,
    yin_conf: np.ndarray,
    v4_midi: np.ndarray | None = None,
    voiced: np.ndarray | None = None,
) -> float:
    """Estimate recording-level fractional semitone tuning offset for unaccompanied humming."""
    pesto = np.asarray(pesto_midi, dtype=np.float32)
    p_conf = np.asarray(pesto_conf, dtype=np.float32)
    yin = np.asarray(yin_midi, dtype=np.float32)
    y_conf = np.asarray(yin_conf, dtype=np.float32)
    ac = 0.55 * pesto + 0.45 * yin
    valid = (
        np.isfinite(ac)
        & (p_conf >= 0.70)
        & (y_conf >= 0.80)
        & (np.abs(pesto - yin) <= 0.8)
    )
    if int(np.sum(valid)) < 8:
        return 0.0
    vel = np.abs(np.gradient(np.where(np.isfinite(ac), ac, 0.0)))
    stable = valid & (vel <= 0.25)
    if int(np.sum(stable)) < 6:
        stable = valid
    if v4_midi is not None and voiced is not None:
        v4_ok = stable & np.asarray(voiced, dtype=bool)
        if int(np.sum(v4_ok)) >= 8:
            diff_mod12 = (ac[v4_ok] - np.asarray(v4_midi, dtype=np.float32)[v4_ok] + 6.0) % 12.0 - 6.0
            close = np.abs(diff_mod12) <= 0.85
            if float(np.mean(close)) >= 0.80:
                return float(np.clip(np.median(diff_mod12[close]), -0.35, 0.35))
    angles = 2.0 * np.pi * ac[stable]
    w = p_conf[stable] * y_conf[stable]
    w_sum = float(np.sum(w))
    if w_sum <= 1e-8:
        return 0.0
    sin_m = float(np.sum(w * np.sin(angles)) / w_sum)
    cos_m = float(np.sum(w * np.cos(angles)) / w_sum)
    r_conc = float(np.hypot(sin_m, cos_m))
    if r_conc < 0.65:
        return 0.0
    delta = float(np.arctan2(sin_m, cos_m) / (2.0 * np.pi))
    scale = float(np.clip((r_conc - 0.65) / 0.25, 0.0, 1.0))
    return float(np.clip(delta * scale, -0.30, 0.30))


def estimate_dynamic_tuning_curve(
    pesto_midi: np.ndarray,
    pesto_conf: np.ndarray,
    yin_midi: np.ndarray,
    yin_conf: np.ndarray,
    v4_midi: np.ndarray | None = None,
    voiced: np.ndarray | None = None,
    window_radius: int = 65,
) -> np.ndarray:
    """Estimate smoothed per-frame semitone tuning drift around the global tuning offset."""
    pesto = np.asarray(pesto_midi, dtype=np.float32)
    p_conf = np.asarray(pesto_conf, dtype=np.float32)
    yin = np.asarray(yin_midi, dtype=np.float32)
    y_conf = np.asarray(yin_conf, dtype=np.float32)
    n = len(pesto)
    base_off = estimate_tuning_offset(pesto, p_conf, yin, y_conf, v4_midi, voiced)
    curve = np.full(n, base_off, dtype=np.float32)
    if n == 0:
        return curve

    ac = 0.55 * pesto + 0.45 * yin
    valid = (
        np.isfinite(ac)
        & (p_conf >= 0.68)
        & (y_conf >= 0.78)
        & (np.abs(pesto - yin) <= 0.85)
    )
    if int(np.sum(valid)) < 12:
        return curve

    ac_fill = np.where(np.isfinite(ac), ac, 0.0)
    vel = np.abs(np.gradient(ac_fill)) if n > 1 else np.zeros(n, dtype=np.float32)
    vel = np.nan_to_num(vel, nan=2.0)
    stable = valid & (vel <= 0.22)
    if int(np.sum(stable)) < 10:
        return curve

    weights = np.where(
        stable,
        np.maximum(p_conf, 0.0) * np.maximum(y_conf, 0.0) * np.exp(-3.0 * np.clip(vel, 0.0, 2.0)),
        0.0,
    ).astype(np.float64)
    angles = np.where(stable, 2.0 * np.pi * ac_fill, 0.0).astype(np.float64)
    w_sin = weights * np.sin(angles)
    w_cos = weights * np.cos(angles)

    # Prefix sums give exact sliding-window totals in O(n) frames.
    cs_w = np.concatenate(([0.0], np.cumsum(weights)))
    cs_s = np.concatenate(([0.0], np.cumsum(w_sin)))
    cs_c = np.concatenate(([0.0], np.cumsum(w_cos)))

    radius = max(1, int(window_radius))
    for i in range(n):
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        w_sum = cs_w[hi] - cs_w[lo]
        if w_sum >= 4.0:
            sm = (cs_s[hi] - cs_s[lo]) / w_sum
            cm = (cs_c[hi] - cs_c[lo]) / w_sum
            r_c = float(np.hypot(sm, cm))
            if r_c >= 0.62:
                loc_delta = float(np.arctan2(sm, cm) / (2.0 * np.pi))
                blend = float(np.clip((r_c - 0.62) / 0.25, 0.0, 0.75))
                curve[i] = float(np.clip((1.0 - blend) * base_off + blend * loc_delta, -0.35, 0.35))
    return curve


def detect_acoustic_rearticulations(
    rms: np.ndarray,
    pesto_conf: np.ndarray,
    yin_conf: np.ndarray,
    voiced: np.ndarray,
    existing_onsets: np.ndarray,
    min_spacing: int = 5,
    salience_flux: np.ndarray | None = None,
    some_bounds: np.ndarray | None = None,
) -> np.ndarray:
    """Detect repeated-note / syllable re-articulations from energy dips, flux, and SOME bounds."""
    out = np.asarray(existing_onsets, dtype=bool).copy()
    rms_arr = np.asarray(rms, dtype=np.float32)
    p_conf = np.asarray(pesto_conf, dtype=np.float32)
    y_conf = np.asarray(yin_conf, dtype=np.float32)
    voiced_arr = np.asarray(voiced, dtype=bool)
    n = len(out)
    if n < 10:
        return out

    spacing = max(2, int(min_spacing))
    flux = (
        np.asarray(salience_flux, dtype=np.float32)
        if salience_flux is not None and len(salience_flux) == n
        else None
    )
    bounds = (
        np.asarray(some_bounds, dtype=np.float32)
        if some_bounds is not None and len(some_bounds) == n
        else None
    )

    def _can_place(idx: int) -> bool:
        lo = max(0, idx - spacing + 1)
        hi = min(n, idx + spacing)
        if np.any(out[lo:hi]):
            return False
        if not np.any(voiced_arr[idx : min(n, idx + 3)]):
            return False
        has_ac = (
            float(np.max(p_conf[idx : min(n, idx + 3)])) >= 0.38
            or float(np.max(y_conf[idx : min(n, idx + 3)])) >= 0.65
        )
        return has_ac

    for t in range(4, n - 4):
        if not (voiced_arr[t - 1] and voiced_arr[t + 1]):
            continue
        cur = float(rms_arr[t])
        pre_peak = float(np.max(rms_arr[t - 4 : t]))
        post_peak = float(np.max(rms_arr[t + 1 : t + 5]))
        is_local_min = cur <= float(np.min(rms_arr[t - 2 : t + 3])) + 1e-7
        b_peak = (
            float(np.max(bounds[max(0, t - 2) : min(n, t + 3)]))
            if bounds is not None
            else 0.0
        )
        if is_local_min and pre_peak > 0.0 and post_peak >= 0.004:
            # When SOME boundaries are available, moderate tremor dips (~0.43..0.62) require
            # boundary or flux corroboration so held vowels are not falsely split.
            deep_dip = cur < (0.42 if bounds is not None else 0.58) * pre_peak and cur < (
                0.42 if bounds is not None else 0.58
            ) * post_peak
            corroborated_dip = (
                bounds is not None
                and b_peak >= 0.22
                and cur < 0.65 * pre_peak
                and cur < 0.65 * post_peak
            )
            if deep_dip or corroborated_dip:
                cand = t + 1
                if cand + 1 < n and float(rms_arr[cand]) < 0.72 * float(rms_arr[cand + 1]) and voiced_arr[cand + 1]:
                    cand += 1
                if _can_place(cand):
                    out[cand] = True
                    continue

        if flux is not None and float(flux[t]) >= float(flux[t - 1]) and float(flux[t]) > float(flux[t + 1]):
            local_med = float(np.median(flux[max(0, t - 12) : min(n, t + 13)]))
            if float(flux[t]) >= max(0.90, 3.5 * local_med) and is_local_min and pre_peak > 0.0 and post_peak >= 0.005:
                if cur < 0.68 * pre_peak and cur < 0.68 * post_peak and _can_place(t + 1):
                    out[t + 1] = True
                    continue

        if (
            bounds is not None
            and float(bounds[t]) >= 0.36
            and float(bounds[t]) >= float(bounds[t - 1])
            and float(bounds[t]) >= float(bounds[t + 1])
            and pre_peak >= 0.005
            and post_peak >= 0.005
            and cur < 0.72 * pre_peak
            and cur < 0.72 * post_peak
            and _can_place(t + 1)
        ):
            out[t + 1] = True
    return out


_DIATONIC_BASE = np.array([0, 2, 4, 5, 7, 9, 11], dtype=int)
_DIATONIC_SCALES: tuple[set[int], ...] = tuple(
    set(int(x) for x in ((_DIATONIC_BASE + root) % 12)) for root in range(12)
)


def _plateau_interior_pitch(segment: np.ndarray, fallback: float) -> int:
    """Estimate a plateau's integer pitch from its trimmed interior frames."""
    if len(segment) >= 6:
        trim = min(3, len(segment) // 4)
        core = segment[trim : len(segment) - trim]
        if len(core) >= 2:
            return int(round(float(np.median(core))))
    return int(round(fallback))


def viterbi_decode_pitch_contour(
    contour: np.ndarray,
    conf: np.ndarray,
    v4_midi: np.ndarray | None,
    onset_mask: np.ndarray,
    midi_min: int = 36,
    midi_max: int = 84,
    step_penalty: float = 1.85,
    onset_step_penalty: float = 0.50,
) -> np.ndarray:
    """Decode a continuous MIDI contour into discrete note states via Viterbi dynamic programming."""
    f_arr = np.asarray(contour, dtype=np.float32)
    t_len = len(f_arr)
    if t_len == 0:
        return np.zeros(0, dtype=int)

    lo_midi = int(midi_min)
    hi_midi = int(midi_max)
    if hi_midi < lo_midi:
        hi_midi = lo_midi
    k_states = hi_midi - lo_midi + 1
    states = np.arange(lo_midi, hi_midi + 1, dtype=np.float32)

    conf_arr = np.asarray(conf, dtype=np.float32) if conf is not None else np.ones(t_len, dtype=np.float32)
    onsets = np.asarray(onset_mask, dtype=bool)
    v4_arr = np.asarray(v4_midi, dtype=np.float32) if v4_midi is not None else None

    finite_idx = np.flatnonzero(np.isfinite(f_arr))
    if len(finite_idx) > 0:
        f_interp = np.interp(np.arange(t_len), finite_idx, f_arr[finite_idx]).astype(np.float32)
        vel = np.abs(np.gradient(f_interp)) if t_len > 1 else np.zeros(t_len, dtype=np.float32)
    else:
        vel = np.zeros(t_len, dtype=np.float32)
    # Downweight fast attack scoops and release slides rather than deleting short notes.
    stab = np.exp(-2.2 * np.square(np.clip(vel, 0.0, 1.5))).astype(np.float32)

    emit_all = np.zeros((t_len, k_states), dtype=np.float32)
    for t in range(t_len):
        has_ac = bool(np.isfinite(f_arr[t]))
        has_v4 = v4_arr is not None and bool(np.isfinite(v4_arr[t]))
        if has_ac:
            w_ac = float(np.clip(conf_arr[t], 0.0, 1.0) * stab[t])
            diff_ac = np.minimum(np.square(f_arr[t] - states), 6.25)
            emit = w_ac * diff_ac
            if has_v4:
                w_v4 = 0.22 if abs(float(v4_arr[t]) - float(f_arr[t])) <= 1.5 else 0.03
                emit = emit + w_v4 * np.minimum(np.square(v4_arr[t] - states), 4.0)
        elif has_v4:
            emit = 0.70 * np.minimum(np.square(v4_arr[t] - states), 4.0)
        else:
            emit = np.zeros(k_states, dtype=np.float32)

        if t_len >= 7 and (t < 2 or t >= t_len - 2):
            emit = emit * 0.55
        emit_all[t] = emit

    idx_k = np.arange(k_states, dtype=np.float32)
    dist = np.abs(idx_k[:, None] - idx_k[None, :])
    same = dist == 0
    step_dist = np.minimum(dist, 5.0)
    trans_base = np.where(same, 0.0, step_penalty + 0.10 * step_dist)
    trans_on = np.where(same, 0.0, onset_step_penalty + 0.06 * step_dist)
    trans_base = np.where(dist > 5.0, trans_base + 0.45, trans_base).astype(np.float32)
    trans_on = np.where(dist > 5.0, trans_on + 0.25, trans_on).astype(np.float32)

    dp = np.zeros((t_len, k_states), dtype=np.float32)
    back = np.zeros((t_len, k_states), dtype=np.int32)
    dp[0] = emit_all[0]
    state_indices = np.arange(k_states)

    for t in range(1, t_len):
        is_on = bool(onsets[t]) or bool(onsets[t - 1])
        scores = dp[t - 1][:, None] + (trans_on if is_on else trans_base)
        best_prev = np.argmin(scores, axis=0)
        dp[t] = scores[best_prev, state_indices] + emit_all[t]
        back[t] = best_prev

    path = np.zeros(t_len, dtype=int)
    path[t_len - 1] = int(np.argmin(dp[t_len - 1]))
    for t in range(t_len - 2, -1, -1):
        path[t] = int(back[t + 1, path[t + 1]])
    return path + lo_midi


def quantize_low_register_plateaus(
    sm_contour: np.ndarray,
    onset_mask: np.ndarray,
    step_thresh: float = 0.85,
    min_hold: int = 4,
) -> np.ndarray:
    """Quantize a continuous MIDI contour into stable integer plateaus via Viterbi decoding."""
    contour = np.asarray(sm_contour, dtype=np.float32)
    onsets = np.asarray(onset_mask, dtype=bool)
    n = len(contour)
    if n == 0:
        return np.zeros(0, dtype=int)

    finite = contour[np.isfinite(contour)]
    if len(finite) == 0:
        return np.zeros(n, dtype=int)
    lo_midi = min(36, int(np.floor(float(np.min(finite)))) - 2)
    hi_midi = max(84, int(np.ceil(float(np.max(finite)))) + 2)
    # Derive transition barrier from step_thresh so default 0.85 prevents ±0.3 vibrato splits.
    step_pen = max(1.85, float(step_thresh) * 2.45)
    raw_q = viterbi_decode_pitch_contour(
        contour=contour,
        conf=np.ones(n, dtype=np.float32),
        v4_midi=None,
        onset_mask=onsets,
        midi_min=lo_midi,
        midi_max=hi_midi,
        step_penalty=step_pen,
        onset_step_penalty=0.50,
    )

    plateaus: list[list[int]] = []
    idx = 0
    while idx < n:
        s = idx
        p_val = int(raw_q[idx])
        idx += 1
        while idx < n and int(raw_q[idx]) == p_val and not bool(onsets[idx]):
            idx += 1
        plateaus.append([s, idx, p_val])

    # Conservative post-pass: only remove unarticulated brief glitches and passing steps.
    changed = True
    while changed and len(plateaus) > 2:
        changed = False
        for k in range(1, len(plateaus) - 1):
            s_k, e_k, p_k = plateaus[k]
            dur_k = e_k - s_k
            has_onset = bool(np.any(onsets[s_k : min(e_k, s_k + 2)]))
            if has_onset:
                continue
            p_prev = plateaus[k - 1][2]
            p_next = plateaus[k + 1][2]
            dur_prev = plateaus[k - 1][1] - plateaus[k - 1][0]
            dur_next = plateaus[k + 1][1] - plateaus[k + 1][0]
            if dur_k <= 3 and p_prev == p_next and abs(p_k - p_prev) == 1:
                plateaus[k - 1][1] = plateaus[k + 1][1]
                plateaus.pop(k + 1)
                plateaus.pop(k)
                changed = True
                break
            is_monotonic = (p_prev < p_k < p_next) or (p_prev > p_k > p_next)
            if (
                dur_k <= max(4, int(min_hold))
                and is_monotonic
                and abs(p_next - p_prev) <= 4
                and min(dur_prev, dur_next) >= 8
            ):
                if dur_prev >= dur_next:
                    plateaus[k - 1][1] = e_k
                else:
                    plateaus[k + 1][0] = s_k
                plateaus.pop(k)
                changed = True
                break

    out = np.zeros(n, dtype=int)
    for start, end, pitch_val in plateaus:
        out[start:end] = pitch_val
    return out


def _chroma_distance_semitones(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = np.mod(a - b, 12.0)
    return np.minimum(diff, 12.0 - diff)


def _bounded_pitch_runs(track: np.ndarray, max_gap: int = 5) -> list[tuple[int, int, np.ndarray]]:
    """Bridge brief internal dropouts, never extrapolate into another register.

    Missing acoustic evidence must not carry a low note across an entire phrase.
    At the current hop, five frames are approximately 58 ms.
    """
    valid = np.flatnonzero(np.isfinite(track))
    if len(valid) == 0:
        return []
    groups = np.split(valid, np.flatnonzero(np.diff(valid) > max_gap + 1) + 1)
    result = []
    for indices in groups:
        if len(indices) < 3:
            continue
        start, end = int(indices[0]), int(indices[-1]) + 1
        values = np.interp(np.arange(start, end), indices, track[indices]).astype(np.float32)
        result.append((start, end, values))
    return result


def _correct_plateau_octaves(
    result: np.ndarray,
    detected: np.ndarray,
    v4_midi: np.ndarray,
    yin_midi: np.ndarray,
    yin_conf: np.ndarray,
    pesto_midi: np.ndarray,
    pesto_conf: np.ndarray,
    start: int,
    end: int,
    max_idx: int,
) -> None:
    """Shift constant-pitch v4 plateaus by ±12/-24 semitones when PESTO+YIN consensus agrees."""
    v_seg = result[start:end]
    changes = np.flatnonzero(np.diff(v_seg) != 0) + 1
    sub_bounds = np.r_[0, changes, end - start]
    for b_idx in range(len(sub_bounds) - 1):
        a = start + int(sub_bounds[b_idx])
        b = start + int(sub_bounds[b_idx + 1])
        if b - a < 3:
            continue
        p_m = pesto_midi[a:b]
        y_m = yin_midi[a:b]
        det_ab = detected[a:b]
        both_ok = (
            det_ab
            & np.isfinite(p_m)
            & (pesto_conf[a:b] >= 0.45)
            & np.isfinite(y_m)
            & (yin_conf[a:b] >= 0.72)
            & (np.abs(p_m - y_m) <= 1.5)
        )
        if int(np.sum(both_ok)) < max(2, int(0.45 * int(np.sum(det_ab)))):
            continue
        ac_m = 0.5 * (p_m[both_ok] + y_m[both_ok])
        diff = float(np.median(v4_midi[a:b][both_ok] - ac_m))
        oct_shift = 0
        if 10.2 <= diff <= 13.8:
            oct_shift = -12
        elif 22.2 <= diff <= 25.8:
            oct_shift = -24
        elif -13.8 <= diff <= -10.2:
            oct_shift = 12
        if oct_shift != 0:
            result[a:b] = np.where(det_ab, np.clip(result[a:b] + oct_shift, 0, max_idx), result[a:b])


def _resolve_tuning_slice(
    tuning_offset: float | np.ndarray, start: int, end: int
) -> float | np.ndarray:
    """Slice a per-frame tuning curve or return a scalar tuning offset."""
    if np.ndim(tuning_offset) == 0:
        return float(tuning_offset)
    return np.asarray(tuning_offset, dtype=np.float32)[start:end]


def _refine_plateau_consensus(
    result: np.ndarray,
    detected: np.ndarray,
    yin_midi: np.ndarray,
    yin_conf: np.ndarray,
    pesto_midi: np.ndarray,
    pesto_conf: np.ndarray,
    start: int,
    end: int,
    midi_min: int,
    midi_max: int,
    tuning_offset: float | np.ndarray,
) -> None:
    """Correct 1-2 semitone neural errors on stable plateaus where PESTO+YIN strongly agree."""
    v_seg = result[start:end]
    changes = np.flatnonzero(np.diff(v_seg) != 0) + 1
    sub_bounds = np.r_[0, changes, end - start]
    for b_idx in range(len(sub_bounds) - 1):
        pa = start + int(sub_bounds[b_idx])
        pb = start + int(sub_bounds[b_idx + 1])
        if pb - pa < 6:
            continue
        det_ab = detected[pa:pb]
        strong_mid = (
            det_ab
            & np.isfinite(pesto_midi[pa:pb])
            & np.isfinite(yin_midi[pa:pb])
            & (pesto_conf[pa:pb] >= 0.80)
            & (yin_conf[pa:pb] >= 0.88)
            & (np.abs(pesto_midi[pa:pb] - yin_midi[pa:pb]) <= 0.65)
        )
        if int(np.sum(strong_mid)) < max(5, int(0.75 * (pb - pa))):
            continue
        t_slice = _resolve_tuning_slice(tuning_offset, pa, pb)
        t_vals = t_slice[strong_mid] if isinstance(t_slice, np.ndarray) else t_slice
        ac_vals = 0.55 * pesto_midi[pa:pb][strong_mid] + 0.45 * yin_midi[pa:pb][strong_mid] - t_vals
        ac_med = float(np.median(ac_vals))
        ac_target = int(round(ac_med))
        curr_target = int(result[pa] + midi_min)
        if (
            midi_min <= ac_target <= midi_max
            and 1 <= abs(ac_target - curr_target) <= 2
            and abs(ac_med - ac_target) <= 0.30
            and float(np.quantile(np.abs(ac_vals - ac_med), 0.85)) <= 0.40
        ):
            result[pa:pb] = np.where(det_ab, ac_target - midi_min, result[pa:pb])


def _rescue_mid_register_consensus(
    result: np.ndarray,
    detected: np.ndarray,
    onsets: np.ndarray,
    yin: np.ndarray,
    yin_conf: np.ndarray,
    pesto: np.ndarray,
    pesto_conf: np.ndarray,
    midi_min: int,
    max_idx: int,
    tuning_offset: float | np.ndarray,
    some_midi: np.ndarray | None = None,
    some_conf: np.ndarray | None = None,
) -> None:
    """Replace mid/high-register neural errors when acoustic estimators strongly agree."""
    det_idx = np.flatnonzero(detected)
    if len(det_idx) == 0:
        return
    midi_hi = float(midi_min + max_idx)
    s_arr = (
        np.asarray(some_midi, dtype=np.float32)
        if some_midi is not None and len(some_midi) == len(result)
        else None
    )
    sc_arr = (
        np.asarray(some_conf, dtype=np.float32)
        if some_conf is not None and len(some_conf) == len(result)
        else None
    )
    for run in np.split(det_idx, np.where(np.diff(det_idx) > 1)[0] + 1):
        if len(run) < 6:
            continue
        s, e = int(run[0]), int(run[-1]) + 1
        seg_len = e - s
        strong_ac = (
            np.isfinite(pesto[s:e])
            & np.isfinite(yin[s:e])
            & (pesto_conf[s:e] >= 0.68)
            & (yin_conf[s:e] >= 0.78)
            & (np.abs(pesto[s:e] - yin[s:e]) <= 0.90)
            & (pesto[s:e] >= 53.5)
            & (pesto[s:e] <= midi_hi)
        )
        if int(np.sum(strong_ac)) < max(5, int(0.35 * seg_len)):
            continue
        t_slice = _resolve_tuning_slice(tuning_offset, s, e)
        ac_m = 0.55 * pesto[s:e] + 0.45 * yin[s:e] - t_slice
        if s_arr is not None and sc_arr is not None:
            s_slice = s_arr[s:e]
            sc_slice = sc_arr[s:e]
            s_agrees = (
                strong_ac
                & np.isfinite(s_slice)
                & (sc_slice >= 0.65)
                & (np.abs(s_slice - ac_m) <= 0.75)
            )
            ac_m = np.where(s_agrees, 0.70 * ac_m + 0.30 * s_slice, ac_m).astype(np.float32)
        cur_m = result[s:e].astype(np.float32) + float(midi_min)
        err_thresh = np.where(pesto[s:e] < 60.5, 1.25, 2.25)
        bad_frames = strong_ac & (np.abs(cur_m - ac_m) >= err_thresh)
        if s_arr is not None and sc_arr is not None:
            s_slice = s_arr[s:e]
            sc_slice = sc_arr[s:e]
            some_agrees_cur = (
                np.isfinite(s_slice)
                & (sc_slice >= 0.65)
                & (np.abs(cur_m - s_slice) <= 0.85)
            )
            bad_frames = bad_frames & (~some_agrees_cur)
        if int(np.sum(bad_frames)) < 4:
            continue
        track = np.where(strong_ac, ac_m, np.nan).astype(np.float32)
        for a, b, interp_track in _bounded_pitch_runs(track, max_gap=4):
            if b - a >= 6 and int(np.sum(bad_frames[a:b])) >= 3:
                sm = _median_smooth_nearest(interp_track, size=3)
                snapped = quantize_low_register_plateaus(
                    sm, onsets[s + a : s + b], step_thresh=0.72, min_hold=4
                )
                sub_cur = cur_m[a:b]
                sub_pesto = pesto[s + a : s + b]
                apply_sub = (sub_pesto < 60.5) | (np.abs(sub_cur - snapped) >= 1.0)
                cur_slice = result[s + a : s + b]
                result[s + a : s + b] = np.where(
                    apply_sub, np.clip(snapped - midi_min, 0, max_idx), cur_slice
                )


def _calibrate_melodic_plateaus(
    result: np.ndarray,
    detected: np.ndarray,
    onsets: np.ndarray,
    yin: np.ndarray,
    yin_conf: np.ndarray,
    pesto: np.ndarray,
    pesto_conf: np.ndarray,
    midi_min: int,
    max_idx: int,
    tuning_offset: float | np.ndarray,
    some_midi: np.ndarray | None = None,
    some_conf: np.ndarray | None = None,
    some_bounds: np.ndarray | None = None,
) -> None:
    """Apply phrase-level arch, pedal-jitter, diatonic scale, scoop, and passing-slide calibration."""
    n = len(result)
    if n < 12 or not np.any(detected):
        return
    ac_valid = (
        np.isfinite(pesto)
        & np.isfinite(yin)
        & (pesto_conf >= 0.45)
        & (yin_conf >= 0.70)
        & (np.abs(pesto - yin) <= 1.8)
    )
    ac_track = np.where(ac_valid, 0.55 * pesto + 0.45 * yin - tuning_offset, np.nan)
    s_arr = (
        np.asarray(some_midi, dtype=np.float32)
        if some_midi is not None and len(some_midi) == n
        else None
    )
    sc_arr = (
        np.asarray(some_conf, dtype=np.float32)
        if some_conf is not None and len(some_conf) == n
        else None
    )
    sb_arr = (
        np.asarray(some_bounds, dtype=np.float32)
        if some_bounds is not None and len(some_bounds) == n
        else None
    )

    plateaus: list[list[Any]] = []
    i = 0
    while i < n:
        if not detected[i]:
            i += 1
            continue
        s = i
        p_val = int(result[i] + midi_min)
        has_on = bool(onsets[s])
        i += 1
        while i < n and detected[i] and int(result[i] + midi_min) == p_val:
            i += 1
        e = i
        ac_seg = ac_track[s:e]
        fin = ac_seg[np.isfinite(ac_seg)]
        if len(fin) >= max(3, (e - s) // 3):
            if len(fin) >= 6:
                tr = min(3, len(fin) // 4)
                c_med = float(np.median(fin[tr : len(fin) - tr]))
            else:
                c_med = float(np.median(fin))
        else:
            c_med = float(p_val)
        plateaus.append([s, e, p_val, has_on, c_med])

    if not plateaus:
        return

    # Pass 1: Collapse unarticulated [p, p±1, p] arches, unarticulated phrase scoops, and pre-glide dips.
    changed = True
    while changed and len(plateaus) >= 3:
        changed = False
        for k in range(1, len(plateaus) - 1):
            s1, e1, p1, on1, _ = plateaus[k - 1]
            s2, e2, p2, on2, c_med_2 = plateaus[k]
            s3, e3, p3, on3, _ = plateaus[k + 1]
            dur2 = e2 - s2
            b_mid = (
                float(np.max(sb_arr[max(0, s2 - 1) : min(n, e2 + 2)]))
                if sb_arr is not None
                else 0.0
            )
            some_holds_p1 = False
            if s_arr is not None and sc_arr is not None:
                sm_win = s_arr[s1:e3]
                sc_win = sc_arr[s1:e3]
                sm_ok = np.isfinite(sm_win) & (sc_win >= 0.65)
                if int(np.sum(sm_ok)) >= max(6, (e3 - s1) // 2):
                    some_holds_p1 = abs(float(np.median(sm_win[sm_ok])) - p1) <= 0.45
            max_arch = 13 if (sb_arr is not None and b_mid < 0.28) or some_holds_p1 else 9
            is_arch_glitch = dur2 <= max_arch or (dur2 <= 12 and abs(c_med_2 - p1) <= 0.45)
            if (
                e1 == s2
                and e2 == s3
                and not on2
                and not on3
                and p1 == p3
                and abs(p2 - p1) == 1
                and is_arch_glitch
            ):
                ac_seg = ac_track[s1:e3]
                fin = ac_seg[np.isfinite(ac_seg)]
                if len(fin) >= 6:
                    tr = min(3, len(fin) // 4)
                    c_med = float(np.median(fin[tr : len(fin) - tr]))
                    new_p = int(round(c_med))
                else:
                    c_med = float(p1)
                    new_p = p1
                plateaus[k - 1] = [s1, e3, new_p, on1, c_med]
                plateaus.pop(k + 1)
                plateaus.pop(k)
                changed = True
                break
            if (
                e1 == s2
                and e2 == s3
                and not on2
                and not on3
                and p2 == p1 - 1
                and p3 >= p1 + 1
                and dur2 <= 9
                and (e1 - s1) <= 10
            ):
                plateaus[k - 1][1] = e2
                plateaus.pop(k)
                changed = True
                break

    if s_arr is not None and sb_arr is not None and len(plateaus) >= 2:
        k = 0
        while k < len(plateaus) - 1:
            s1, e1, p1, on1, _ = plateaus[k]
            s2, e2, p2, on2, c_med_2 = plateaus[k + 1]
            dur1, dur2 = e1 - s1, e2 - s2
            at_phrase_start = k == 0 or (s1 - plateaus[k - 1][1]) >= 8
            b_edge = float(np.max(sb_arr[max(0, e1 - 2) : min(n, e1 + 3)]))
            s1_fin = s_arr[s1:e1][np.isfinite(s_arr[s1:e1])]
            s2_fin = s_arr[s1:e2][np.isfinite(s_arr[s1:e2])]
            some_backs_p2 = (
                len(s2_fin) >= max(6, (e2 - s1) // 2)
                and abs(float(np.median(s2_fin)) - p2) <= 0.55
                and (len(s1_fin) == 0 or abs(float(np.median(s1_fin)) - p1) >= 0.55)
            )
            if (
                at_phrase_start
                and e1 == s2
                and not on2
                and dur1 <= 12
                and dur2 >= max(16, int(1.6 * dur1))
                and 1 <= abs(p2 - p1) <= 2
                and b_edge < 0.28
                and some_backs_p2
            ):
                plateaus[k + 1][0] = s1
                plateaus[k + 1][3] = on1
                plateaus.pop(k)
                continue
            k += 1

    # Pass 2: Stabilize repeated-note pedal boundary jitter.
    stabilized_pedals: dict[int, int] = {}
    idx_start = 0
    while idx_start < len(plateaus):
        p_base = plateaus[idx_start][2]
        grp = [idx_start]
        j = idx_start + 1
        while j < len(plateaus):
            if plateaus[j][0] - plateaus[j - 1][1] > 20:
                break
            if plateaus[j][2] in (p_base, p_base + 1, p_base - 1):
                p_set = {plateaus[x][2] for x in grp} | {plateaus[j][2]}
                if max(p_set) - min(p_set) <= 1:
                    grp.append(j)
                    j += 1
                    continue
            break
        if len(grp) >= 4:
            p_vals = [plateaus[x][2] for x in grp]
            c_vals = [
                plateaus[x][4] for x in grp if abs(plateaus[x][4] - plateaus[x][2]) <= 0.85
            ]
            if (
                len(set(p_vals)) == 2
                and len(c_vals) == len(grp)
                and (max(c_vals) - min(c_vals) <= 1.10)
            ):
                med_c = float(np.median(c_vals))
                p_lo, p_hi = min(p_vals), max(p_vals)
                target_p = p_hi if med_c >= (p_lo + 0.38) else p_lo
                other_p = p_lo if target_p == p_hi else p_hi
                stabilized_pedals[other_p] = target_p
                for x in grp:
                    plateaus[x][2] = target_p
                idx_start = grp[-1] + 1
                continue
        idx_start += 1

    if stabilized_pedals:
        for pl in plateaus:
            if pl[2] in stabilized_pedals and abs(pl[4] - stabilized_pedals[pl[2]]) <= 1.25:
                pl[2] = stabilized_pedals[pl[2]]

    # Pass 3: Diatonic scale estimation and unaccompanied drift calibration.
    valid_pl = [pl for pl in plateaus if (pl[1] - pl[0]) >= 6]
    total_dur = sum(pl[1] - pl[0] for pl in valid_pl)
    if total_dur >= 40 and len(valid_pl) >= 4:
        best_scale = None
        best_score = -1.0
        for sc in _DIATONIC_SCALES:
            score = 0.0
            for s, e, p_val, _, c_med in valid_pl:
                dur = e - s
                if (p_val % 12) in sc:
                    score += dur * 1.0
                nearest_in = min(
                    abs(c_med - (p_val + d)) for d in (-1, 0, 1) if ((p_val + d) % 12) in sc
                )
                score += dur * max(0.0, 1.0 - nearest_in) * 0.5
            if score > best_score:
                best_score = score
                best_scale = sc

        if best_scale is not None:
            in_scale_dur = sum((pl[1] - pl[0]) for pl in valid_pl if (pl[2] % 12) in best_scale)
            scale_conf = in_scale_dur / max(1, total_dur)
        else:
            scale_conf = 0.0

        if scale_conf >= 0.68 and best_scale is not None:
            for idx_p, pl in enumerate(plateaus):
                s, e, p_val, _, c_med = pl
                if (e - s) < 6 or (p_val % 12) in best_scale or abs(c_med - p_val) > 0.85:
                    continue
                if (
                    0 < idx_p < len(plateaus) - 1
                    and plateaus[idx_p - 1][2] == p_val + 1
                    and plateaus[idx_p + 1][2] == p_val + 1
                    and (e - s) >= 20
                    and abs(c_med - p_val) <= 0.25
                ):
                    continue

                local_res = []
                for j in range(max(0, idx_p - 3), min(len(plateaus), idx_p + 4)):
                    if j == idx_p:
                        continue
                    sj, ej, pj, _, cj = plateaus[j]
                    if (ej - sj) >= 8 and (pj % 12) in best_scale and abs(cj - pj) <= 0.75:
                        local_res.append(cj - pj)
                drift = float(np.median(local_res)) if local_res else 0.0
                corr_c = c_med - 0.65 * drift

                candidates = []
                for step in (-1, 1):
                    cand = p_val + step
                    if (cand % 12) not in best_scale:
                        continue
                    raw_dist = abs(c_med - cand)
                    corr_dist = abs(corr_c - cand)
                    eff_dist = min(raw_dist, corr_dist)
                    adj_match = any(
                        0 <= j < len(plateaus)
                        and plateaus[j][2] == cand
                        and (plateaus[j][1] - plateaus[j][0]) >= 8
                        for j in (idx_p - 1, idx_p + 1)
                    )
                    if (
                        (raw_dist <= 0.72 and step * (c_med - p_val) >= 0.15)
                        or (eff_dist <= 0.78 and len(local_res) >= 2 and step * (corr_c - p_val) >= 0.08)
                        or (adj_match and raw_dist <= 0.88 and step * (c_med - p_val) >= 0.0)
                    ):
                        candidates.append((eff_dist, cand))
                if candidates:
                    candidates.sort()
                    pl[2] = candidates[0][1]

    # Pass 4: Consolidate adjacent same-pitch plateaus and absorb unarticulated passing slides.
    consolidated: list[list[Any]] = []
    for pl in plateaus:
        if (
            consolidated
            and consolidated[-1][1] == pl[0]
            and consolidated[-1][2] == pl[2]
            and not pl[3]
        ):
            consolidated[-1][1] = pl[1]
        else:
            consolidated.append(pl)
    plateaus = consolidated

    changed = True
    while changed and len(plateaus) >= 3:
        changed = False
        for k in range(1, len(plateaus) - 1):
            s1, e1, p1, _, _ = plateaus[k - 1]
            s2, e2, p2, on2, _ = plateaus[k]
            s3, e3, p3, on3, _ = plateaus[k + 1]
            dur1, dur2, dur3 = e1 - s1, e2 - s2, e3 - s3
            if (
                (s2 - e1) <= 2
                and (s3 - e2) <= 2
                and not on2
                and not on3
                and abs(p3 - p1) == 2
                and p2 == (p1 + p3) // 2
                and dur2 <= 16
                and max(dur1, dur3) >= 24
                and dur2 <= 0.55 * max(dur1, dur3)
            ):
                if dur1 >= dur3:
                    plateaus[k - 1][1] = e2
                else:
                    plateaus[k + 1][0] = s2
                plateaus.pop(k)
                changed = True
                break

    for s, e, p_val, _, _ in plateaus:
        result[s:e] = np.clip(p_val - midi_min, 0, max_idx)


def _decode_low_register_run(
    result: np.ndarray,
    detected: np.ndarray,
    v4_midi: np.ndarray,
    onsets: np.ndarray,
    yin: np.ndarray,
    yin_conf: np.ndarray,
    pesto: np.ndarray,
    pesto_conf: np.ndarray,
    rms_arr: np.ndarray,
    tuning_curve: np.ndarray,
    seg_agree_low: np.ndarray,
    s: int,
    e: int,
    midi_min: int,
    midi_max: int,
    max_idx: int,
) -> None:
    """Decode a low/mid-low phrase run from continuous F0 via Viterbi HMM."""
    seg_len = e - s
    track = np.full(seg_len, np.nan, dtype=np.float32)
    conf_track = np.full(seg_len, np.nan, dtype=np.float32)
    for k in range(seg_len):
        i = s + k
        pk = np.isfinite(pesto[i]) and midi_min <= pesto[i] < 55.5 and pesto_conf[i] >= 0.35
        yk = np.isfinite(yin[i]) and midi_min <= yin[i] < 55.5 and yin_conf[i] >= 0.65
        if pk and yk and abs(pesto[i] - yin[i]) <= 2.0:
            track[k] = 0.55 * pesto[i] + 0.45 * yin[i] - tuning_curve[i]
            conf_track[k] = min(1.0, 0.55 * pesto_conf[i] + 0.45 * yin_conf[i] + 0.10)
        elif yk and (not pk or yin_conf[i] >= 0.82):
            track[k] = yin[i] - tuning_curve[i]
            conf_track[k] = 0.75 * yin_conf[i]
        elif pk:
            track[k] = pesto[i] - tuning_curve[i]
            conf_track[k] = 0.75 * pesto_conf[i]

    valid_k = np.flatnonzero(np.isfinite(track))
    if len(valid_k) < 3:
        return

    for a, b, interp_track in _bounded_pitch_runs(track):
        sm = _median_smooth_nearest(interp_track, size=3)
        sub_conf = np.where(np.isfinite(conf_track[a:b]), conf_track[a:b], 0.30).astype(np.float32)
        v4_sub = np.where(detected[s + a : s + b], v4_midi[s + a : s + b], np.nan).astype(np.float32)
        decoded = viterbi_decode_pitch_contour(
            contour=sm,
            conf=sub_conf,
            v4_midi=v4_sub,
            onset_mask=onsets[s + a : s + b],
            midi_min=midi_min,
            midi_max=midi_max,
            step_penalty=1.85,
            onset_step_penalty=0.50,
        )
        active = (detected[s + a : s + b] | seg_agree_low[a:b]) & (
            rms_arr[s + a : s + b] >= 0.001
        )
        result[s + a : s + b][active] = np.clip(decoded[active] - midi_min, 0, max_idx)
        detected[s + a : s + b][active] = True


def fuse_acoustic_estimators(
    yin_midi: np.ndarray,
    yin_conf: np.ndarray,
    pesto_midi: np.ndarray,
    pesto_conf: np.ndarray,
    rmvpe_midi: np.ndarray | None = None,
    rmvpe_conf: np.ndarray | None = None,
    some_midi: np.ndarray | None = None,
    some_conf: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Use RMVPE and SOME as outlier referees while preserving agreed PESTO+YIN estimates."""
    y = np.asarray(yin_midi, dtype=np.float32)
    y_conf = np.asarray(yin_conf, dtype=np.float32)
    p = np.asarray(pesto_midi, dtype=np.float32)
    p_conf = np.asarray(pesto_conf, dtype=np.float32)

    p_ok = np.isfinite(p) & (p_conf >= 0.35)
    y_ok = np.isfinite(y) & (y_conf >= 0.60)

    if rmvpe_midi is None and some_midi is None:
        fused_m = np.where(np.isfinite(p), p, y).astype(np.float32)
        fused_c = np.where(np.isfinite(p), p_conf, y_conf).astype(np.float32)
        both = p_ok & y_ok & (np.abs(p - y) <= 1.5)
        fused_m[both] = 0.55 * p[both] + 0.45 * y[both]
        fused_c[both] = 0.55 * p_conf[both] + 0.45 * y_conf[both]
        return fused_m, fused_c

    fused_m = p.copy()
    fused_c = p_conf.copy()
    fixed = np.zeros(len(p), dtype=bool)

    r_ok = np.zeros(len(p), dtype=bool)
    r = np.full_like(p, np.nan)
    r_conf = np.zeros_like(p_conf)
    if rmvpe_midi is not None and rmvpe_conf is not None:
        r = np.asarray(rmvpe_midi, dtype=np.float32)
        r_conf = np.asarray(rmvpe_conf, dtype=np.float32)
        r_ok = np.isfinite(r) & (r_conf >= 0.45)
        # Replace PESTO when PESTO disagrees with YIN (or drops/lowers confidence) while RMVPE & YIN agree.
        ry_fix = (
            ((~p_ok) | (p_conf < 0.70) | (np.abs(p - y) > 1.5))
            & r_ok
            & y_ok
            & (np.abs(r - y) <= 1.0)
        )
        fused_m[ry_fix] = 0.55 * r[ry_fix] + 0.45 * y[ry_fix]
        fused_c[ry_fix] = np.maximum(
            p_conf[ry_fix],
            np.minimum(0.88, 0.5 * (r_conf[ry_fix] + y_conf[ry_fix])),
        )
        fixed |= ry_fix

    if some_midi is not None and some_conf is not None:
        s = np.asarray(some_midi, dtype=np.float32)
        s_conf = np.asarray(some_conf, dtype=np.float32)
        s_ok = np.isfinite(s) & (s_conf >= 0.45)
        need_p_fix = (~fixed) & ((~p_ok) | (p_conf < 0.70) | (np.abs(fused_m - y) > 1.5))
        sy_fix = need_p_fix & s_ok & y_ok & (np.abs(s - y) <= 1.0)
        fused_m[sy_fix] = 0.60 * y[sy_fix] + 0.40 * s[sy_fix]
        fused_c[sy_fix] = np.maximum(
            p_conf[sy_fix],
            np.minimum(0.86, 0.5 * (s_conf[sy_fix] + y_conf[sy_fix])),
        )
        fixed |= sy_fix
        if rmvpe_midi is not None and rmvpe_conf is not None:
            sr_fix = (~fixed) & (~p_ok) & s_ok & r_ok & (np.abs(s - r) <= 1.0)
            fused_m[sr_fix] = 0.60 * r[sr_fix] + 0.40 * s[sr_fix]
            fused_c[sr_fix] = np.maximum(
                p_conf[sr_fix],
                np.minimum(0.84, 0.5 * (s_conf[sr_fix] + r_conf[sr_fix])),
            )

    return fused_m.astype(np.float32), fused_c.astype(np.float32)


def refine_hybrid_acoustic(
    pitch: np.ndarray,
    voiced: np.ndarray,
    probability: np.ndarray,
    onset_mask: np.ndarray,
    yin_midi: np.ndarray,
    yin_confidence: np.ndarray,
    pesto_midi: np.ndarray,
    pesto_confidence: np.ndarray,
    rms: np.ndarray,
    midi_min: int,
    midi_max: int,
    *,
    rmvpe_midi: np.ndarray | None = None,
    rmvpe_confidence: np.ndarray | None = None,
    salience_flux: np.ndarray | None = None,
    some_midi: np.ndarray | None = None,
    some_confidence: np.ndarray | None = None,
    some_bounds: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine neural pitch/voicing with SOME+RMVPE+PESTO+YIN consensus and Viterbi decoding."""
    result = np.asarray(pitch, dtype=int).copy()
    detected = np.asarray(voiced, dtype=bool).copy()
    prob = np.asarray(probability, dtype=np.float32)
    onsets = np.asarray(onset_mask, dtype=bool)
    yin = np.asarray(yin_midi, dtype=np.float32).copy()
    yin_conf = np.asarray(yin_confidence, dtype=np.float32).copy()
    pesto = np.asarray(pesto_midi, dtype=np.float32)
    pesto_conf = np.asarray(pesto_confidence, dtype=np.float32)
    rms_arr = np.asarray(rms, dtype=np.float32)

    n = len(result)
    if n == 0:
        return result, detected

    if (rmvpe_midi is not None and rmvpe_confidence is not None) or (
        some_midi is not None and some_confidence is not None
    ):
        r_arr = (
            np.asarray(rmvpe_midi, dtype=np.float32)
            if rmvpe_midi is not None
            else None
        )
        r_conf_arr = (
            np.asarray(rmvpe_confidence, dtype=np.float32)
            if rmvpe_confidence is not None
            else None
        )
        s_arr = (
            np.asarray(some_midi, dtype=np.float32)
            if some_midi is not None
            else None
        )
        s_conf_arr = (
            np.asarray(some_confidence, dtype=np.float32)
            if some_confidence is not None
            else None
        )
        orig_pesto = pesto.copy()
        orig_pesto_conf = pesto_conf.copy()
        fused_p, fused_pc = fuse_acoustic_estimators(
            yin, yin_conf, orig_pesto, orig_pesto_conf, r_arr, r_conf_arr, s_arr, s_conf_arr
        )
        apply_p = detected | (np.isfinite(orig_pesto) & (orig_pesto_conf >= 0.45))
        pesto = np.where(apply_p, fused_p, orig_pesto).astype(np.float32)
        pesto_conf = np.where(apply_p, fused_pc, orig_pesto_conf).astype(np.float32)
        if r_arr is not None and r_conf_arr is not None:
            mid_rp = 0.5 * (r_arr + orig_pesto)
            rp_rescue = (
                detected
                & np.isfinite(r_arr)
                & np.isfinite(orig_pesto)
                & (r_conf_arr >= 0.72)
                & (orig_pesto_conf >= 0.72)
                & (np.abs(r_arr - orig_pesto) <= 0.75)
                & (mid_rp >= 50.0)
                & ((~np.isfinite(yin)) | (yin_conf < 0.72) | (np.abs(yin - mid_rp) >= 2.2))
            )
            yin[rp_rescue] = mid_rp[rp_rescue]
            yin_conf[rp_rescue] = np.maximum(yin_conf[rp_rescue], 0.84)
        if s_arr is not None and s_conf_arr is not None:
            mid_sp = 0.5 * (s_arr + orig_pesto)
            sp_rescue = (
                detected
                & np.isfinite(s_arr)
                & np.isfinite(orig_pesto)
                & (s_conf_arr >= 0.72)
                & (orig_pesto_conf >= 0.72)
                & (np.abs(s_arr - orig_pesto) <= 0.75)
                & (mid_sp >= 50.0)
                & ((~np.isfinite(yin)) | (yin_conf < 0.72) | (np.abs(yin - mid_sp) >= 2.2))
            )
            yin[sp_rescue] = mid_sp[sp_rescue]
            yin_conf[sp_rescue] = np.maximum(yin_conf[sp_rescue], 0.84)

    v4_midi = result.astype(np.float32) + float(midi_min)
    max_idx = int(midi_max - midi_min)
    tuning_curve = estimate_dynamic_tuning_curve(pesto, pesto_conf, yin, yin_conf, v4_midi, detected)

    p_ok_low = np.isfinite(pesto) & (pesto >= midi_min) & (pesto < 54.0) & (pesto_conf >= 0.45)
    y_ok_low = np.isfinite(yin) & (yin >= midi_min) & (yin < 54.0) & (yin_conf >= 0.78)
    strong_low_harmony = (
        p_ok_low
        & y_ok_low
        & (pesto_conf >= 0.70)
        & (yin_conf >= 0.85)
        & (np.abs(pesto - yin) <= 1.0)
        & (rms_arr >= 0.004)
    )
    agree_low = (
        p_ok_low
        & y_ok_low
        & (np.abs(pesto - yin) <= 1.5)
        & (rms_arr >= 0.002)
        & (detected | (prob >= 0.08) | strong_low_harmony)
    )

    rescue_mask = detected | agree_low
    idx = np.flatnonzero(rescue_mask)
    if len(idx) == 0:
        return result, detected

    aug_onsets = detect_acoustic_rearticulations(
        rms_arr,
        pesto_conf,
        yin_conf,
        rescue_mask,
        onsets,
        salience_flux=salience_flux,
    )
    if some_bounds is not None:
        # Keep established boundaries used by the pitch decoder. SOME can add
        # corroborated re-articulations without erasing the existing evidence.
        aug_onsets = detect_acoustic_rearticulations(
            rms_arr, pesto_conf, yin_conf, rescue_mask, aug_onsets,
            salience_flux=salience_flux, some_bounds=some_bounds,
        )
    splits = np.where(np.diff(idx) > 1)[0] + 1
    runs = np.split(idx, splits)

    total_agree_low = int(np.sum(agree_low))
    total_voiced = max(1, int(np.sum(detected)))
    low_chroma_mismatch = False
    if total_agree_low >= 6:
        ac_low_med = 0.5 * (pesto[agree_low] + yin[agree_low])
        det_low = agree_low & detected
        if int(np.sum(det_low)) < 0.5 * total_agree_low or float(np.median(ac_low_med)) < 48.0:
            low_chroma_mismatch = True
        else:
            v4_low = v4_midi[det_low]
            ac_det = 0.5 * (pesto[det_low] + yin[det_low])
            chroma_err = _chroma_distance_semitones(v4_low, ac_det)
            if (
                float(np.mean(chroma_err > 1.5)) >= 0.25
                or float(np.median(v4_low - ac_det)) >= 4.5
                or (
                    float(np.median(ac_det)) < 55.0
                    and float(np.mean(np.abs(v4_low - ac_det) >= 1.2)) >= 0.35
                )
            ):
                low_chroma_mismatch = True

    clip_is_low = (total_agree_low >= 6) and low_chroma_mismatch and (total_agree_low / total_voiced >= 0.20)

    for run in runs:
        if len(run) < 3:
            continue
        s, e = int(run[0]), int(run[-1]) + 1
        seg_len = e - s
        seg_agree_low = agree_low[s:e]
        n_agree_low = int(np.sum(seg_agree_low))

        is_low_seg = False
        if n_agree_low >= 4:
            det_in_seg = detected[s:e] & seg_agree_low
            if int(np.sum(det_in_seg)) < 0.5 * n_agree_low:
                is_low_seg = True
            else:
                ac_seg = 0.5 * (pesto[s:e][det_in_seg] + yin[s:e][det_in_seg])
                v4_seg = v4_midi[s:e][det_in_seg]
                c_err = _chroma_distance_semitones(v4_seg, ac_seg)
                if (
                    (
                        (float(np.mean(c_err > 1.5)) >= 0.25 or float(np.median(ac_seg)) < 50.0)
                        and float(np.median(v4_seg - ac_seg)) >= 4.5
                    )
                    or (
                        float(np.median(ac_seg)) < 55.0
                        and float(np.mean(np.abs(v4_seg - ac_seg) >= 1.2)) >= 0.35
                    )
                ):
                    is_low_seg = True

        if not is_low_seg and clip_is_low and (
            n_agree_low >= 3 or int(np.sum(p_ok_low[s:e] | y_ok_low[s:e])) >= max(3, seg_len // 3)
        ):
            is_low_seg = True

        _correct_plateau_octaves(
            result=result,
            detected=detected,
            v4_midi=v4_midi,
            yin_midi=yin,
            yin_conf=yin_conf,
            pesto_midi=pesto,
            pesto_conf=pesto_conf,
            start=s,
            end=e,
            max_idx=max_idx,
        )

        if is_low_seg:
            _decode_low_register_run(
                result=result,
                detected=detected,
                v4_midi=v4_midi,
                onsets=aug_onsets,
                yin=yin,
                yin_conf=yin_conf,
                pesto=pesto,
                pesto_conf=pesto_conf,
                rms_arr=rms_arr,
                tuning_curve=tuning_curve,
                seg_agree_low=seg_agree_low,
                s=s,
                e=e,
                midi_min=midi_min,
                midi_max=midi_max,
                max_idx=max_idx,
            )

        _refine_plateau_consensus(
            result=result,
            detected=detected,
            yin_midi=yin,
            yin_conf=yin_conf,
            pesto_midi=pesto,
            pesto_conf=pesto_conf,
            start=s,
            end=e,
            midi_min=midi_min,
            midi_max=midi_max,
            tuning_offset=tuning_curve,
        )

    _rescue_mid_register_consensus(
        result=result,
        detected=detected,
        onsets=aug_onsets,
        yin=yin,
        yin_conf=yin_conf,
        pesto=pesto,
        pesto_conf=pesto_conf,
        midi_min=midi_min,
        max_idx=max_idx,
        tuning_offset=tuning_curve,
        some_midi=some_midi,
        some_conf=some_confidence,
    )

    _calibrate_melodic_plateaus(
        result=result,
        detected=detected,
        onsets=aug_onsets,
        yin=yin,
        yin_conf=yin_conf,
        pesto=pesto,
        pesto_conf=pesto_conf,
        midi_min=midi_min,
        max_idx=max_idx,
        tuning_offset=tuning_curve,
        some_midi=some_midi,
        some_conf=some_confidence,
        some_bounds=some_bounds,
    )

    return result, detected


@lru_cache(maxsize=4)
def _load_cached_pesto_model(
    checkpoint_path: str,
    step_size_ms: float,
    sample_rate: int,
    device: str,
) -> Any:
    import torch
    from third_party.pesto.loader import load_model as load_pesto_model

    model = load_pesto_model(
        checkpoint_path,
        step_size=step_size_ms,
        sampling_rate=sample_rate,
        streaming=False,
    )
    return model.to(device).eval()


def extract_pesto_track(
    samples: np.ndarray,
    sample_rate: int,
    frame_count: int,
    hop_length: int,
    device: str = "cpu",
    checkpoint_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run bundled PESTO on a mono waveform and align predictions to frame_count."""
    if frame_count <= 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    arr = np.asarray(samples, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) > 0 else 0.0
    if peak < 5e-4:
        return np.full(frame_count, np.nan, dtype=np.float32), np.zeros(frame_count, dtype=np.float32)

    ckpt = Path(checkpoint_path) if checkpoint_path is not None else _DEFAULT_PESTO_CHECKPOINT
    if not ckpt.is_file():
        return np.full(frame_count, np.nan, dtype=np.float32), np.zeros(frame_count, dtype=np.float32)

    import torch

    step_size_ms = float(hop_length) * 1000.0 / float(sample_rate)
    pesto_device = "cpu" if device == "auto" else device
    model = _load_cached_pesto_model(str(ckpt.resolve()), step_size_ms, int(sample_rate), pesto_device)

    tensor = torch.from_numpy(arr).float().unsqueeze(0).to(pesto_device)
    with torch.inference_mode():
        preds, conf, _ = model(tensor, sr=int(sample_rate), convert_to_freq=True, return_activations=False)

    freqs = np.asarray(preds.detach().cpu(), dtype=np.float32).reshape(-1)
    confs = np.asarray(conf.detach().cpu(), dtype=np.float32).reshape(-1)
    midi = np.full_like(freqs, np.nan)
    pos = freqs > 0
    midi[pos] = 69.0 + 12.0 * np.log2(np.maximum(freqs[pos], 1e-5) / 440.0)
    if len(midi) != frame_count:
        idx = np.clip(
            np.round(np.linspace(0, len(midi) - 1, frame_count)).astype(int),
            0,
            max(0, len(midi) - 1),
        )
        midi = midi[idx]
        confs = confs[idx]
    return midi.astype(np.float32), confs.astype(np.float32)


def extract_normalized_acoustic_tracks(
    samples: np.ndarray,
    sample_rate: int,
    frame_count: int,
    config: Any,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Peak-normalize audible audio and extract aligned (yin_midi, yin_conf, pesto_midi, pesto_conf)."""
    if frame_count <= 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty, empty, empty

    arr = np.asarray(samples, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) > 0 else 0.0
    if peak < 5e-4:
        nan_track = np.full(frame_count, np.nan, dtype=np.float32)
        zero_track = np.zeros(frame_count, dtype=np.float32)
        return nan_track, zero_track, nan_track.copy(), zero_track.copy()

    norm_arr = arr * (0.5 / peak)
    yin_midi, yin_conf = _centered_yin_track(norm_arr, sample_rate, frame_count, config)
    pesto_midi, pesto_conf = extract_pesto_track(
        norm_arr,
        sample_rate=sample_rate,
        frame_count=frame_count,
        hop_length=config.hop_length,
        device=device,
    )
    return yin_midi, yin_conf, pesto_midi, pesto_conf


@lru_cache(maxsize=2)
def _load_cached_rmvpe_model(checkpoint_path: str, device: str) -> Any:
    from third_party.rmvpe.rvc import RMVPE

    return RMVPE(checkpoint_path, is_half=False, device=device)


def extract_rmvpe_track(
    samples: np.ndarray,
    sample_rate: int,
    frame_count: int,
    hop_length: int,
    device: str = "cpu",
    checkpoint_path: str | Path | None = None,
    threshold: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run RMVPE on a mono waveform and return aligned (midi, conf, salience_flux)."""
    if frame_count <= 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty, empty

    arr = np.asarray(samples, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) > 0 else 0.0
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else _DEFAULT_RMVPE_CHECKPOINT
    if peak < 5e-4 or not ckpt.is_file():
        nan_track = np.full(frame_count, np.nan, dtype=np.float32)
        zero_track = np.zeros(frame_count, dtype=np.float32)
        return nan_track, zero_track, zero_track.copy()

    import torch
    from scipy.signal import resample_poly

    norm_arr = arr * (0.5 / peak)
    sr = int(sample_rate)
    if sr != 16_000:
        divisor = math.gcd(sr, 16_000)
        arr_16k = resample_poly(norm_arr, 16_000 // divisor, sr // divisor).astype(np.float32)
    else:
        arr_16k = norm_arr.astype(np.float32)

    rmvpe_device = "cpu" if device == "auto" else device
    model = _load_cached_rmvpe_model(str(ckpt.resolve()), rmvpe_device)
    with torch.inference_mode():
        mel = model.extract_mel(arr_16k, center=True)
        hidden = model.mel2hidden(mel)
    salience = hidden.squeeze(0).detach().cpu().numpy().astype(np.float32)
    if len(salience) == 0:
        nan_track = np.full(frame_count, np.nan, dtype=np.float32)
        zero_track = np.zeros(frame_count, dtype=np.float32)
        return nan_track, zero_track, zero_track.copy()

    f0_hz = np.asarray(model.decode(salience, thred=threshold), dtype=np.float32).reshape(-1)
    midi_10ms = np.full(len(f0_hz), np.nan, dtype=np.float32)
    pos = f0_hz > 0
    midi_10ms[pos] = 69.0 + 12.0 * np.log2(np.maximum(f0_hz[pos], 1e-5) / 440.0)
    conf_10ms = np.where(pos, np.max(salience, axis=1), 0.0).astype(np.float32)
    flux_10ms = np.sum(
        np.maximum(0.0, np.diff(salience, axis=0, prepend=salience[:1])), axis=1
    ).astype(np.float32)

    t_target = np.arange(frame_count, dtype=np.float32) * (float(hop_length) / float(sr))
    idx = np.clip(np.round(t_target / 0.01).astype(int), 0, max(0, len(f0_hz) - 1))
    return (
        midi_10ms[idx].astype(np.float32),
        conf_10ms[idx].astype(np.float32),
        flux_10ms[idx].astype(np.float32),
    )


@lru_cache(maxsize=2)
def _load_cached_some_model(checkpoint_path: str, device: str) -> Any:
    from third_party.some import SOMEMidiExtractor

    return SOMEMidiExtractor(checkpoint_path, device=device)


def extract_some_track(
    samples: np.ndarray,
    sample_rate: int,
    frame_count: int,
    hop_length: int,
    device: str = "cpu",
    checkpoint_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run openvpi/SOME on mono audio and return aligned (midi, conf, bounds)."""
    if frame_count <= 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty, empty

    arr = np.asarray(samples, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) > 0 else 0.0
    ckpt = Path(checkpoint_path) if checkpoint_path is not None else _DEFAULT_SOME_CHECKPOINT
    if peak < 5e-4 or not ckpt.is_file():
        nan_track = np.full(frame_count, np.nan, dtype=np.float32)
        zero_track = np.zeros(frame_count, dtype=np.float32)
        return nan_track, zero_track, zero_track.copy()

    some_device = "cpu" if device == "auto" else device
    model = _load_cached_some_model(str(ckpt.resolve()), some_device)
    return model.extract(arr, int(sample_rate), frame_count, int(hop_length))
