"""Acoustic pitch refinement and multi-estimator consensus helpers."""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from app.infrastructure.vocal_model.yin_track import centered_yin_track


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
    allow_wide_neural_offset: bool = False,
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
        v4_arr = np.asarray(v4_midi, dtype=np.float32)
        med_frac_err = float(np.median(np.abs(ac[stable] - np.round(ac[stable]))))
        in_tune_phys = med_frac_err <= 0.21
        if allow_wide_neural_offset:
            v_stable = stable & np.asarray(voiced, dtype=bool)
            v4_ok_hi = v_stable & (ac >= 46.5)
            if int(np.sum(v4_ok_hi)) >= max(16, int(0.35 * int(np.sum(v_stable)))):
                diff_mod12 = (ac[v4_ok_hi] - v4_arr[v4_ok_hi] + 6.0) % 12.0 - 6.0
                if in_tune_phys:
                    close = np.abs(diff_mod12) <= 0.48
                    if float(np.mean(close)) >= 0.82 and float(np.std(diff_mod12[close])) <= 0.25:
                        return float(np.clip(np.median(diff_mod12[close]), -0.18, 0.18))
                else:
                    close = np.abs(diff_mod12) <= 0.90
                    if float(np.mean(close)) >= 0.85 and float(np.std(diff_mod12[close])) <= 0.335:
                        return float(np.clip(np.median(diff_mod12[close]), -0.65, 0.65))
        v4_ok = stable & np.asarray(voiced, dtype=bool)
        if int(np.sum(v4_ok)) >= 8:
            diff_mod12 = (ac[v4_ok] - v4_arr[v4_ok] + 6.0) % 12.0 - 6.0
            close = np.abs(diff_mod12) <= (0.55 if in_tune_phys else 0.85)
            if float(np.mean(close)) >= 0.85 and float(np.std(diff_mod12[close])) <= 0.335:
                lim = 0.18 if in_tune_phys else 0.35
                return float(np.clip(np.median(diff_mod12[close]), -lim, lim))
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
    allow_wide_neural_offset: bool = False,
) -> np.ndarray:
    """Estimate smoothed per-frame semitone tuning drift around the global tuning offset."""
    pesto = np.asarray(pesto_midi, dtype=np.float32)
    p_conf = np.asarray(pesto_conf, dtype=np.float32)
    yin = np.asarray(yin_midi, dtype=np.float32)
    y_conf = np.asarray(yin_conf, dtype=np.float32)
    n = len(pesto)
    base_off = estimate_tuning_offset(
        pesto, p_conf, yin, y_conf, v4_midi, voiced,
        allow_wide_neural_offset=allow_wide_neural_offset,
    )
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
    residual = (ac_fill - base_off) if allow_wide_neural_offset else ac_fill
    angles = np.where(stable, 2.0 * np.pi * residual, 0.0).astype(np.float64)
    w_sin = weights * np.sin(angles)
    w_cos = weights * np.cos(angles)

    # Prefix sums give exact sliding-window totals in O(n) frames.
    cs_w = np.concatenate(([0.0], np.cumsum(weights)))
    cs_s = np.concatenate(([0.0], np.cumsum(w_sin)))
    cs_c = np.concatenate(([0.0], np.cumsum(w_cos)))

    in_tune_stable = float(np.median(np.abs(ac_fill[stable] - np.round(ac_fill[stable])))) <= 0.21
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
                if allow_wide_neural_offset and not (in_tune_stable and abs(base_off) <= 0.18):
                    curve[i] = float(
                        np.clip(
                            np.clip(base_off + blend * loc_delta, base_off - 0.30, base_off + 0.30),
                            -0.65,
                            0.65,
                        )
                    )
                else:
                    lim = 0.22 if (in_tune_stable and abs(base_off) <= 0.18) else 0.35
                    curve[i] = float(np.clip((1.0 - blend) * base_off + blend * loc_delta, -lim, lim))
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
        if idx + 6 <= n and int(np.sum(voiced_arr[idx : idx + 6])) < 4:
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
            and post_peak >= max(0.005, 0.38 * pre_peak)
            and cur < 0.72 * pre_peak
            and cur < (0.68 if float(bounds[t]) < 0.50 else 0.72) * post_peak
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
    align_v4_octaves: bool = False,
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
    if align_v4_octaves and v4_arr is not None:
        v4_arr = v4_arr.copy()
        both = np.isfinite(f_arr) & np.isfinite(v4_arr) & (f_arr >= 52.5)
        v4_arr[both] = v4_arr[both] + 12.0 * np.round((f_arr[both] - v4_arr[both]) / 12.0)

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
            and 1 <= abs(ac_target - curr_target) <= 10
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
    melodic_scale_calibration: bool = False,
    melodic_interval_refinement: bool = False,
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
    ac_raw = np.where(ac_valid, 0.55 * pesto + 0.45 * yin, np.nan)
    ac_track = np.where(ac_valid, ac_raw - tuning_offset, np.nan)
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

    if len(plateaus) >= 2 and (melodic_scale_calibration or (s_arr is not None and sb_arr is not None)):
        k = 0
        while k < len(plateaus) - 1:
            s1, e1, p1, on1, _ = plateaus[k]
            s2, e2, p2, on2, _ = plateaus[k + 1]
            dur1, dur2 = e1 - s1, e2 - s2
            at_phrase_start = k == 0 or (s1 - plateaus[k - 1][1]) >= (6 if melodic_scale_calibration else 8)
            some_scoop = False
            if s_arr is not None and sb_arr is not None:
                b_edge = float(np.max(sb_arr[max(0, e1 - 2) : min(n, e1 + 3)]))
                s1_fin = s_arr[s1:e1][np.isfinite(s_arr[s1:e1])]
                s2_fin = s_arr[s1:e2][np.isfinite(s_arr[s1:e2])]
                some_backs_p2 = (
                    len(s2_fin) >= max(6, (e2 - s1) // 2)
                    and abs(float(np.median(s2_fin)) - p2) <= 0.55
                    and (len(s1_fin) == 0 or abs(float(np.median(s1_fin)) - p1) >= 0.55)
                )
                some_scoop = (
                    at_phrase_start
                    and e1 == s2
                    and not on2
                    and dur1 <= 12
                    and dur2 >= max(16, int(1.6 * dur1))
                    and 1 <= abs(p2 - p1) <= 2
                    and b_edge < 0.28
                    and some_backs_p2
                )
            is_monotonic_attack_scoop = False
            if (
                melodic_scale_calibration
                and at_phrase_start
                and e1 == s2
                and not on2
                and dur1 <= 17
                and dur2 >= 10
                and 1 <= (p2 - p1) <= 2
            ):
                is_flat_step = False
                if melodic_interval_refinement and dur1 >= 10 and sb_arr is not None:
                    b_edge_step = float(np.max(sb_arr[max(0, e1 - 2) : min(n, e1 + 3)]))
                    fg_in = ac_track[s1 : min(n, e1 + 1)]
                    fg_in = fg_in[np.isfinite(fg_in)]
                    if (
                        b_edge_step >= 0.30
                        and len(fg_in) >= 8
                        and float(np.percentile(fg_in[:-1], 75) - np.percentile(fg_in[:-1], 25)) <= 0.20
                        and abs(float(np.median(fg_in[:-1])) - p1) <= 0.25
                    ):
                        is_flat_step = True
                if not is_flat_step:
                    fg = ac_track[s1 : min(n, e1 + 3)]
                    fg = fg[np.isfinite(fg)]
                    if len(fg) >= 5 and float(np.median(fg[-3:]) - np.median(fg[:3])) >= 0.85:
                        is_monotonic_attack_scoop = True
            if some_scoop or is_monotonic_attack_scoop:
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
            p_lo_cand, p_hi_cand = min(p_vals), max(p_vals)
            lo_cs = [plateaus[x][4] for x in grp if plateaus[x][2] == p_lo_cand]
            hi_cs = [plateaus[x][4] for x in grp if plateaus[x][2] == p_hi_cand]
            if (
                len(set(p_vals)) == 2
                and len(c_vals) == len(grp)
                # Only collapse when continuous F0 hovers near the shared half-semitone
                # boundary rather than singing two distinct semitone targets.
                and (max(c_vals) - min(c_vals) <= 0.42)
                and all((p_lo_cand + 0.20) <= cv <= (p_hi_cand - 0.20) for cv in c_vals)
                and abs(float(np.mean(hi_cs)) - float(np.mean(lo_cs))) <= 0.35
            ):
                med_c = float(np.median(c_vals))
                target_p = p_hi_cand if med_c >= (p_lo_cand + 0.38) else p_lo_cand
                other_p = p_lo_cand if target_p == p_hi_cand else p_hi_cand
                stabilized_pedals[other_p] = target_p
                for x in grp:
                    plateaus[x][2] = target_p
                idx_start = grp[-1] + 1
                continue
        idx_start += 1

    if stabilized_pedals:
        for pl in plateaus:
            target = stabilized_pedals.get(pl[2])
            if target is not None and abs(pl[4] - target) < abs(pl[4] - pl[2]):
                pl[2] = target

    # Pass 3: Diatonic scale estimation and unaccompanied drift calibration.
    valid_pl = [pl for pl in plateaus if (pl[1] - pl[0]) >= 6]
    total_dur = sum(pl[1] - pl[0] for pl in valid_pl)
    best_scale = None
    scale_conf = 0.0
    if total_dur >= 40 and len(valid_pl) >= 4:
        def _vote_p(p_val: int, c_med: float) -> int:
            return int(round(c_med)) if abs(c_med - p_val) > 0.42 else p_val

        pc_dur = [0] * 12
        for s, e, p_val, _, c_med in valid_pl:
            pc_dur[_vote_p(p_val, c_med) % 12] += e - s
        dom_pc = int(np.argmax(pc_dur))
        cad_pl = [pl for pl in valid_pl if (pl[1] - pl[0]) >= 10] or valid_pl
        final_pc = _vote_p(cad_pl[-1][2], cad_pl[-1][4]) % 12

        best_score = -1.0
        for root, sc in enumerate(_DIATONIC_SCALES):
            score = 0.0
            for s, e, p_val, _, c_med in valid_pl:
                dur = e - s
                vp = _vote_p(p_val, c_med)
                if (vp % 12) in sc:
                    score += dur * 1.0
                nearest_in = min(
                    abs(c_med - (vp + d)) for d in (-1, 0, 1) if ((vp + d) % 12) in sc
                )
                score += dur * max(0.0, 1.0 - nearest_in) * 0.5
            if melodic_scale_calibration:
                if final_pc in (root, (root + 9) % 12):
                    score += total_dur * 0.05
                if dom_pc in (root, (root + 7) % 12, (root + 9) % 12):
                    score += total_dur * 0.03
            if score > best_score:
                best_score = score
                best_scale = sc

        if best_scale is not None:
            in_scale_dur = sum(
                (pl[1] - pl[0])
                for pl in valid_pl
                if (_vote_p(pl[2], pl[4]) % 12) in best_scale
            )
            scale_conf = in_scale_dur / max(1, total_dur)
        else:
            scale_conf = 0.0

        max_med_err = 0.85
        if scale_conf >= 0.70 and best_scale is not None:
            for idx_p, pl in enumerate(plateaus):
                s, e, p_val, _, c_med = pl
                if (
                    (e - s) < 6
                    or (p_val % 12) in best_scale
                    or abs(c_med - p_val) > max_med_err
                    or abs(c_med - p_val) <= 0.16
                ):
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
                        or (eff_dist <= 0.78 and len(local_res) >= 2 and step * (corr_c - p_val) >= 0.12)
                        or (adj_match and raw_dist <= 0.82 and step * (c_med - p_val) >= 0.15)
                        or (
                            melodic_scale_calibration
                            and adj_match
                            and eff_dist <= 0.72
                            and raw_dist <= 0.82
                            and step * (c_med - p_val) >= 0.15
                        )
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

    # Pass 5: Arched-peak apex and bidirectional relative-interval calibration.
    if melodic_interval_refinement and len(plateaus) >= 4:
        pl_raw: list[float] = []
        pl_cal: list[float] = []
        for idx_p, (s, e, p_val, _, _) in enumerate(plateaus):
            sr = ac_raw[s:e]
            sc_t = ac_track[s:e]
            fin = np.isfinite(sr)
            if int(np.sum(fin)) >= 3:
                vr = sr[fin]
                vc = sc_t[fin]
                if len(vr) >= 6:
                    tr = min(3, len(vr) // 4)
                    cr = vr[tr : len(vr) - tr]
                    cc = vc[tr : len(vc) - tr]
                    is_peak = (
                        0 < idx_p < len(plateaus) - 1
                        and p_val > plateaus[idx_p - 1][2]
                        and p_val > plateaus[idx_p + 1][2]
                    )
                    if (
                        is_peak
                        and len(vr) <= 24
                        and float(np.max(cr) - np.median(vr[:2])) >= 0.75
                        and int(np.sum(vr >= float(np.max(cr)) - 0.35)) >= 4
                    ):
                        pl_raw.append(float(np.percentile(cr, 75)))
                        pl_cal.append(float(np.percentile(cc, 75)))
                    else:
                        pl_raw.append(float(np.median(cr)))
                        pl_cal.append(float(np.median(cc)))
                else:
                    pl_raw.append(float(np.median(vr)))
                    pl_cal.append(float(np.median(vc)))
            else:
                pl_raw.append(np.nan)
                pl_cal.append(np.nan)

        for idx_p in range(len(plateaus)):
            s, e, pk, _, _ = plateaus[idx_p]
            if (e - s) < 6 or not np.isfinite(pl_cal[idx_p]):
                continue
            if (
                0 < idx_p < len(plateaus) - 1
                and pk > plateaus[idx_p - 1][2]
                and pk > plateaus[idx_p + 1][2]
                and (e - s) <= 26
                and np.isfinite(pl_raw[idx_p - 1])
                and np.isfinite(pl_raw[idx_p + 1])
            ):
                cand = pk + 1
                scale_ok = (
                    (best_scale is None)
                    or (scale_conf < 0.70)
                    or ((cand % 12) in best_scale)
                )
                df_in = pl_raw[idx_p] - pl_raw[idx_p - 1]
                df_out = pl_raw[idx_p + 1] - pl_raw[idx_p]
                err_cur = abs((pk - plateaus[idx_p - 1][2]) - df_in) + abs(
                    (plateaus[idx_p + 1][2] - pk) - df_out
                )
                err_cand = abs((cand - plateaus[idx_p - 1][2]) - df_in) + abs(
                    (plateaus[idx_p + 1][2] - cand) - df_out
                )
                if (
                    scale_ok
                    and abs(pl_cal[idx_p] - cand) <= 0.48
                    and err_cand + 0.35 < err_cur
                ) or (
                    abs(pl_cal[idx_p] - cand) <= 0.48
                    and err_cand + 0.65 < err_cur
                ):
                    plateaus[idx_p][2] = cand
                    continue
            if (
                best_scale is not None
                and scale_conf >= 0.72
                and (pk % 12) not in best_scale
                and abs(pl_cal[idx_p] - pk) > 0.22
            ):
                for step in (-1, 1):
                    cand = pk + step
                    if (
                        (cand % 12) in best_scale
                        and idx_p > 0
                        and (plateaus[idx_p - 1][2] % 12) in best_scale
                        and np.isfinite(pl_raw[idx_p - 1])
                        and np.isfinite(pl_raw[idx_p])
                        and (s - plateaus[idx_p - 1][1]) <= 30
                    ):
                        df_in = pl_raw[idx_p] - pl_raw[idx_p - 1]
                        if (
                            abs((cand - plateaus[idx_p - 1][2]) - df_in) + 0.25
                            < abs((pk - plateaus[idx_p - 1][2]) - df_in)
                            and abs(pl_cal[idx_p] - cand) <= 0.85
                        ):
                            plateaus[idx_p][2] = cand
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
    some_midi: np.ndarray | None = None,
    some_conf: np.ndarray | None = None,
    align_v4_octaves: bool = False,
) -> None:
    """Decode a low/mid-low phrase run from continuous F0 via Viterbi HMM."""
    seg_len = e - s
    track = np.full(seg_len, np.nan, dtype=np.float32)
    conf_track = np.full(seg_len, np.nan, dtype=np.float32)
    for k in range(seg_len):
        i = s + k
        pk = np.isfinite(pesto[i]) and midi_min <= pesto[i] < 55.5 and pesto_conf[i] >= 0.35
        yk = np.isfinite(yin[i]) and midi_min <= yin[i] < 55.5 and yin_conf[i] >= 0.65
        some_low = (
            some_midi is not None
            and some_conf is not None
            and i < len(some_midi)
            and np.isfinite(some_midi[i])
            and some_conf[i] >= 0.60
            and pk
            and (float(pesto[i]) - float(some_midi[i])) >= 8.5
        )
        if pk and yk and abs(pesto[i] - yin[i]) <= 2.0:
            track[k] = 0.55 * pesto[i] + 0.45 * yin[i] - tuning_curve[i]
            conf_track[k] = min(1.0, 0.55 * pesto_conf[i] + 0.45 * yin_conf[i] + 0.10)
        elif pk and yk and ((9.5 <= (pesto[i] - yin[i]) <= 14.5) or (17.5 <= (pesto[i] - yin[i]) <= 21.0)) and pesto_conf[i] >= 0.75 and not some_low:
            track[k] = pesto[i] - tuning_curve[i]
            conf_track[k] = 0.75 * pesto_conf[i]
        elif yk and (not pk or yin_conf[i] >= 0.82 or some_low):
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
            align_v4_octaves=align_v4_octaves,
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
        ps_octave_above = np.zeros(len(p), dtype=bool)
        if some_midi is not None and some_conf is not None:
            s_tmp = np.asarray(some_midi, dtype=np.float32)
            sc_tmp = np.asarray(some_conf, dtype=np.float32)
            ps_octave_above = (
                p_ok
                & (p_conf >= 0.85)
                & np.isfinite(s_tmp)
                & (sc_tmp >= 0.30)
                & (np.abs(s_tmp - p) <= 1.2)
                & ((p - r) >= 9.5)
                & ((p - r) <= 14.5)
            )
        # Replace PESTO when PESTO disagrees with YIN (or drops/lowers confidence) while RMVPE & YIN agree,
        # unless PESTO+SOME jointly support the octave above a subharmonic RMVPE/YIN dip.
        ry_fix = (
            ((~p_ok) | (p_conf < 0.70) | (np.abs(p - y) > 1.5))
            & (~ps_octave_above)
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
    consensus_voicing_rescue: bool = False,
    anchor_measured_pitch: bool = False,
    forced_onsets: np.ndarray | None = None,
    suppress_unvoiced_hallucinations: bool = False,
    melodic_scale_calibration: bool = False,
    melodic_interval_refinement: bool = False,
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
    tuning_curve = estimate_dynamic_tuning_curve(
        pesto, pesto_conf, yin, yin_conf, v4_midi, detected,
        allow_wide_neural_offset=melodic_scale_calibration,
    )

    p_ok_low = np.isfinite(pesto) & (pesto >= midi_min) & (pesto < 55.5) & (pesto_conf >= 0.45)
    y_ok_low = np.isfinite(yin) & (yin >= midi_min) & (yin < 55.5) & (yin_conf >= 0.78)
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
                    and float(np.mean(np.abs(v4_low - ac_det) >= 0.65)) >= 0.20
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
                        and (
                            float(np.mean(np.abs(v4_seg - ac_seg) >= 0.65)) >= 0.20
                            or (
                                len(v4_seg) > 0
                                and int(np.ptp(v4_seg)) >= 1
                                and float(np.std(ac_seg)) <= 0.48
                            )
                        )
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
                some_midi=some_midi if melodic_scale_calibration else None,
                some_conf=some_confidence if melodic_scale_calibration else None,
                align_v4_octaves=melodic_interval_refinement,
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
        melodic_scale_calibration=melodic_scale_calibration,
        melodic_interval_refinement=melodic_interval_refinement,
    )

    suppressed_mask = None
    if suppress_unvoiced_hallucinations:
        suppressed_mask = _suppress_unvoiced_hallucinations(
            result,
            detected,
            yin_confidence,
            pesto_confidence,
            rmvpe_confidence,
            some_confidence,
            midi_min,
            some_midi=some_midi,
        )

    if consensus_voicing_rescue or anchor_measured_pitch:
        consensus = consensus_pitch_track(
            yin_midi, yin_confidence, pesto_midi, pesto_confidence,
            rmvpe_midi, rmvpe_confidence, some_midi, some_confidence, midi_min, midi_max,
        )
        if anchor_measured_pitch:
            _anchor_plateaus_to_measured_pitch(
                result, detected, consensus, tuning_curve, midi_min, max_idx
            )
        if consensus_voicing_rescue:
            if rmvpe_midi is not None and some_midi is not None:
                cons_multi, tracker_counts = _tracker_agreement_counts(
                    yin_midi, yin_confidence, pesto_midi, pesto_confidence,
                    rmvpe_midi, rmvpe_confidence, some_midi, some_confidence, midi_min, midi_max,
                )
                if melodic_scale_calibration and rmvpe_confidence is not None:
                    r_c_arr = np.asarray(rmvpe_confidence, dtype=np.float32)
                    deep_ok = (
                        np.isfinite(cons_multi)
                        & (cons_multi < 43.0)
                        & (yin_confidence >= 0.82)
                        & (r_c_arr >= 0.58)
                        & (rms_arr >= 0.012)
                        & (tracker_counts >= 2)
                    )
                    tracker_counts = np.where(deep_ok, np.maximum(tracker_counts, 3), tracker_counts)
                if suppressed_mask is not None and suppressed_mask.any():
                    cons_multi = np.where(suppressed_mask, np.nan, cons_multi)
                _rescue_consensus_voicing(
                    result, detected, rms_arr, tuning_curve, cons_multi, midi_min, max_idx,
                    forced_onsets=forced_onsets,
                    tracker_counts=tracker_counts,
                    some_conf=some_confidence,
                )
            else:
                if suppressed_mask is not None and suppressed_mask.any():
                    consensus = np.where(suppressed_mask, np.nan, consensus)
                _rescue_consensus_voicing(
                    result, detected, rms_arr, tuning_curve, consensus, midi_min, max_idx,
                    forced_onsets=forced_onsets,
                )

    return result, detected


def _suppress_unvoiced_hallucinations(
    result: np.ndarray,
    detected: np.ndarray,
    yin_confidence: np.ndarray,
    pesto_confidence: np.ndarray,
    rmvpe_confidence: np.ndarray | None,
    some_confidence: np.ndarray | None,
    midi_min: int,
    some_midi: np.ndarray | None = None,
) -> np.ndarray:
    """Clear voiced runs that lack acoustic support or represent isolated squeaks/vocal-fry drops."""
    suppressed = np.zeros(len(result), dtype=bool)
    if rmvpe_confidence is None or some_confidence is None:
        return suppressed
    det_idx = np.flatnonzero(detected)
    if len(det_idx) == 0:
        return suppressed
    y_c = np.asarray(yin_confidence, dtype=np.float32)
    p_c = np.asarray(pesto_confidence, dtype=np.float32)
    r_c = np.asarray(rmvpe_confidence, dtype=np.float32)
    s_c = np.asarray(some_confidence, dtype=np.float32)
    s_m = np.asarray(some_midi, dtype=np.float32) if some_midi is not None else None
    clip_med = float(np.median(result[det_idx] + midi_min))
    for run in np.split(det_idx, np.flatnonzero(np.diff(det_idx) > 1) + 1):
        s, e = int(run[0]), int(run[-1]) + 1
        if (
            float(np.max(r_c[s:e])) < 0.30
            and float(np.max(s_c[s:e])) < 0.30
            and float(np.max(y_c[s:e])) < 0.60
            and float(np.max(p_c[s:e])) < 0.45
        ):
            detected[s:e] = False
            suppressed[s:e] = True
            continue
        run_med = float(np.median(result[s:e] + midi_min))
        if (
            (e - s) <= 30
            and (run_med - clip_med) >= 20.0
            and float(np.median(r_c[s:e])) < 0.25
            and float(np.median(s_c[s:e])) < 0.50
        ):
            detected[s:e] = False
            suppressed[s:e] = True
            continue
        if (
            (e - s) <= 16
            and (clip_med - run_med) >= 9.5
            and float(np.median(r_c[s:e])) < 0.42
            and float(np.median(s_c[s:e])) < 0.45
        ):
            fin_s = (
                s_m[s:e][np.isfinite(s_m[s:e])]
                if s_m is not None and len(s_m) == len(result)
                else np.empty(0, dtype=np.float32)
            )
            if len(fin_s) == 0 or float(np.median(fin_s)) >= run_med + 9.5:
                detected[s:e] = False
                suppressed[s:e] = True
                continue
    return suppressed


def _filter_usable_tracks(
    tracks: list[tuple[np.ndarray | None, np.ndarray | None, float]],
    n: int,
    midi_lo: float,
    midi_hi: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    usable = [
        (np.asarray(m, dtype=np.float32), np.asarray(c, dtype=np.float32), thr)
        for m, c, thr in tracks
        if m is not None and c is not None and len(m) == n
    ]
    if len(usable) < 2:
        return None
    stack = np.vstack([m for m, _, _ in usable])
    ok = np.vstack([np.isfinite(m) & (c >= thr) for m, c, thr in usable])
    ok &= (stack >= midi_lo) & (stack <= midi_hi)
    return stack, ok


def _consensus_pitch_track(
    tracks: list[tuple[np.ndarray | None, np.ndarray | None, float]],
    n: int,
    midi_lo: float,
    midi_hi: float,
) -> np.ndarray:
    """Per-frame pitch on which at least two independent trackers agree within one semitone."""
    consensus = np.full(n, np.nan, dtype=np.float32)
    filtered = _filter_usable_tracks(tracks, n, midi_lo, midi_hi)
    if filtered is None:
        return consensus
    stack, ok = filtered
    for i in np.flatnonzero(ok.sum(axis=0) >= 2):
        values = np.sort(stack[ok[:, i], i])
        gaps = np.diff(values)
        j = int(np.argmin(gaps))
        if gaps[j] <= 1.0:
            consensus[i] = 0.5 * (values[j] + values[j + 1])
    return consensus


def _tracker_agreement_counts(
    yin_midi: np.ndarray,
    yin_confidence: np.ndarray,
    pesto_midi: np.ndarray,
    pesto_confidence: np.ndarray,
    rmvpe_midi: np.ndarray | None,
    rmvpe_confidence: np.ndarray | None,
    some_midi: np.ndarray | None,
    some_confidence: np.ndarray | None,
    midi_min: int,
    midi_max: int,
    max_spread: float = 0.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-frame largest agreeing cluster (median MIDI, tracker count)."""
    n = len(yin_midi)
    consensus = np.full(n, np.nan, dtype=np.float32)
    counts = np.zeros(n, dtype=int)
    filtered = _filter_usable_tracks(
        [
            (yin_midi, yin_confidence, 0.78),
            (rmvpe_midi, rmvpe_confidence, 0.50),
            (some_midi, some_confidence, 0.60),
            (pesto_midi, pesto_confidence, 0.45),
        ],
        n,
        float(midi_min),
        float(midi_max),
    )
    if filtered is None:
        return consensus, counts
    stack, ok = filtered
    for i in np.flatnonzero(ok.sum(axis=0) >= 2):
        vals = np.sort(stack[ok[:, i], i])
        best_c = 0
        best_m = np.nan
        for a in range(len(vals)):
            for b in range(a + 1, len(vals)):
                if vals[b] - vals[a] <= max_spread and (b - a + 1) > best_c:
                    best_c = b - a + 1
                    best_m = float(np.median(vals[a : b + 1]))
        if best_c >= 2:
            counts[i] = best_c
            consensus[i] = best_m
    return consensus, counts


def _rescue_consensus_voicing(
    result: np.ndarray,
    detected: np.ndarray,
    rms: np.ndarray,
    tuning_offset: float | np.ndarray,
    consensus: np.ndarray,
    midi_min: int,
    max_idx: int,
    forced_onsets: np.ndarray | None = None,
    min_frames: int = 6,
    min_new_note_frames: int = 12,
    tracker_counts: np.ndarray | None = None,
    some_conf: np.ndarray | None = None,
) -> np.ndarray:
    """Voice frames the neural model left silent when independent pitch trackers agree.

    The v4 voicing head and PESTO both lose confidence on quiet, low hummed notes
    (typically phrase endings), while YIN, RMVPE and SOME still report the same pitch.
    When ``tracker_counts`` is provided, short (2..5 frame) neighbour extensions require
    3-tracker agreement and higher energy, while standalone notes require strong multi-tracker
    support so breath noise does not leak into transcriptions.
    """
    n = len(result)
    rescued = np.zeros(n, dtype=bool)
    rms_arr = np.asarray(rms, dtype=np.float32)
    loud = rms_arr[rms_arr >= 0.004]
    if n < 2 or len(loud) < min_frames:
        return rescued
    use_multi = tracker_counts is not None
    if not use_multi and n < min_frames:
        return rescued
    floor = (
        max(0.005, 0.12 * float(np.percentile(loud, 90)))
        if use_multi
        else max(0.004, 0.08 * float(np.percentile(loud, 90)))
    )
    idx = np.flatnonzero(np.isfinite(consensus) & (~detected) & (rms_arr >= floor))
    if len(idx) == 0:
        return rescued
    offset = np.broadcast_to(np.asarray(tuning_offset, dtype=np.float32), (n,))
    was_detected = detected.copy()
    sc_arr = np.asarray(some_conf, dtype=np.float32) if some_conf is not None else None
    for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        s, e = int(run[0]), int(run[-1]) + 1
        rlen = e - s
        adj_prev = s > 0 and was_detected[s - 1]
        adj_next = e < n and was_detected[e]
        if rlen < min_frames:
            if not (
                use_multi
                and rlen >= 2
                and (adj_prev or adj_next)
                and float(np.mean(tracker_counts[s:e])) >= 3.0
                and float(np.median(rms_arr[s:e])) >= 1.5 * floor
            ):
                continue
        contour = _median_smooth_nearest(consensus[s:e] - offset[s:e], size=3)
        if float(np.max(contour) - np.min(contour)) > (6.0 if use_multi else 7.0):
            continue
        snapped = quantize_low_register_plateaus(
            contour, np.zeros(rlen, dtype=bool), step_thresh=0.85, min_hold=4
        )
        bounds = np.r_[0, np.flatnonzero(np.diff(snapped) != 0) + 1, rlen]
        # Continue a neighbouring note rather than inventing a semitone step from its tail.
        if adj_prev:
            prev_pitch = int(result[s - 1] + midi_min)
            if abs(float(np.median(contour[bounds[0] : bounds[1]])) - prev_pitch) <= 0.75:
                snapped[bounds[0] : bounds[1]] = prev_pitch
        if adj_next:
            next_pitch = int(result[e] + midi_min)
            if abs(float(np.median(contour[bounds[-2] : bounds[-1]])) - next_pitch) <= 0.75:
                snapped[bounds[-2] : bounds[-1]] = next_pitch
        keep = np.ones(rlen, dtype=bool)
        for b_idx in range(len(bounds) - 1):
            a, b = int(bounds[b_idx]), int(bounds[b_idx + 1])
            joins_prev = a == 0 and adj_prev and int(snapped[a]) == int(result[s - 1] + midi_min)
            joins_next = b == rlen and adj_next and int(snapped[a]) == int(result[e] + midi_min)
            if joins_prev or joins_next:
                continue
            med_p = float(np.median(consensus[s + a : s + b]))
            sub_cnt = float(np.mean(tracker_counts[s + a : s + b])) if use_multi else 0.0
            eff_min_new = (
                8
                if use_multi and med_p < 43.0 and sub_cnt >= 2.9 and float(np.median(rms_arr[s + a : s + b])) >= 0.015
                else min_new_note_frames
            )
            if b - a < eff_min_new:
                keep[a:b] = False
                continue
            if use_multi:
                sub_sc = float(np.median(sc_arr[s + a : s + b])) if sc_arr is not None else 0.0
                if not (sub_cnt >= 2.8 or (med_p < 56.5 and sub_sc >= 0.80 and sub_cnt >= 2.0)):
                    keep[a:b] = False
        if not keep.any():
            continue
        result[s:e][keep] = np.clip(snapped[keep] - midi_min, 0, max_idx)
        detected[s:e][keep] = True
        rescued[s:e][keep] = True
        if (
            keep.all()
            and forced_onsets is not None
            and adj_prev
            and adj_next
        ):
            # This gap used to separate two notes, so it still does.
            dip = s + int(np.argmin(rms_arr[s:e]))
            forced_onsets[min(dip + 1, e)] = True
    return rescued


def _anchor_plateaus_to_measured_pitch(
    result: np.ndarray,
    detected: np.ndarray,
    consensus: np.ndarray,
    tuning_offset: float | np.ndarray,
    midi_min: int,
    max_idx: int,
    max_gap: int = 5,
    min_error: float = 0.8,
) -> None:
    """Undo calibration that moved a steadily held note away from the pitch that was sung.

    Scale, drift and pedal calibration may shift a note by a semitone. When two trackers
    agree that the whole note sat steadily at least ``min_error`` semitones away from the
    calibrated value (after tuning compensation), the measured semitone wins. Notes whose
    measured pitch lies between two semitones are left to the existing calibration, and
    a note is always judged as a whole so it is never broken into pieces.
    """
    n = len(result)
    offset = np.broadcast_to(np.asarray(tuning_offset, dtype=np.float32), (n,))
    measured_track = consensus - offset
    i = 0
    while i < n:
        if not detected[i]:
            i += 1
            continue
        s = i
        pitch_idx = result[s]
        e = s
        while i < n:
            if detected[i] and result[i] == pitch_idx:
                i += 1
                e = i
                continue
            # The note segmenter also bridges short unvoiced gaps and absorbs
            # few-frame pitch glitches, so they belong to the same note here.
            j = i
            while j < n and (not detected[j] or result[j] != pitch_idx) and j - i <= max_gap:
                j += 1
            if j > i and j < n and detected[j] and result[j] == pitch_idx:
                i = j
                continue
            break
        if e - s < 8:
            continue
        trim = min(3, (e - s) // 4)
        core = measured_track[s + trim : e - trim]
        fin = core[np.isfinite(core)]
        if len(fin) < max(5, int(0.6 * len(core))):
            continue
        measured = float(np.median(fin))
        if float(np.mean(np.abs(fin - measured) <= 0.5)) < 0.8:
            continue
        current = int(pitch_idx + midi_min)
        target = int(round(measured))
        if target != current and abs(measured - current) >= min_error and abs(target - current) <= 2:
            result[s:e][detected[s:e]] = int(np.clip(target - midi_min, 0, max_idx))


def consensus_pitch_track(
    yin_midi: np.ndarray,
    yin_confidence: np.ndarray,
    pesto_midi: np.ndarray,
    pesto_confidence: np.ndarray,
    rmvpe_midi: np.ndarray | None,
    rmvpe_confidence: np.ndarray | None,
    some_midi: np.ndarray | None,
    some_confidence: np.ndarray | None,
    midi_min: int,
    midi_max: int,
) -> np.ndarray:
    """Measured pitch per frame where two of YIN/RMVPE/SOME/PESTO agree (NaN elsewhere)."""
    return _consensus_pitch_track(
        [
            (np.asarray(yin_midi, dtype=np.float32), np.asarray(yin_confidence, dtype=np.float32), 0.78),
            (rmvpe_midi, rmvpe_confidence, 0.50),
            (some_midi, some_confidence, 0.60),
            (np.asarray(pesto_midi, dtype=np.float32), np.asarray(pesto_confidence, dtype=np.float32), 0.45),
        ],
        len(yin_midi),
        float(midi_min),
        float(midi_max),
    )


def absorb_approach_slides(
    pitch: np.ndarray,
    voiced: np.ndarray,
    onset: np.ndarray,
    consensus: np.ndarray,
    notes: list[tuple[int, float, float]],
    hop_seconds: float,
    midi_min: int,
    max_slide_seconds: float = 0.32,
    min_next_seconds: float = 0.12,
) -> int:
    """Fold a slide into the note it arrives at, so one hummed note is not two notes.

    ``notes`` are the provisional (midi pitch, start, end) notes the segmenter would emit.
    Hummers often reach a note from one to three semitones away, and the slide comes out
    as a separate note of up to ~0.3 s. It is treated as part of the following note only
    when the measured pitch has already arrived at that note (within half a semitone) at
    the frame where the next note starts. Between two genuinely separate notes that frame
    falls inside a quick jump, so the pitch is not there yet. On HumTrans validation
    labels this test picked 18 slides against 1 real note. Returns the number absorbed;
    ``pitch`` and ``onset`` are updated in place.
    """
    n = len(pitch)

    def is_slide(index: int) -> bool:
        q_pitch, q_start, q_end = notes[index]
        n_pitch, n_start, n_end = notes[index + 1]
        if not 1 <= abs(n_pitch - q_pitch) <= 3:
            return False
        if n_start - q_end > 0.035 or q_end - q_start > max_slide_seconds:
            return False
        if n_end - n_start < min_next_seconds:
            return False
        a = int(round(q_start / hop_seconds))
        b = int(round(q_end / hop_seconds))
        if b >= n or b <= a or not np.isfinite(consensus[b]):
            return False
        return abs(float(consensus[b]) - float(n_pitch)) <= 0.5

    slides = [is_slide(index) for index in range(len(notes) - 1)] + [False]
    absorbed = 0
    for index in range(len(notes) - 1):
        # Only an isolated slide is folded in. A run of consecutive candidates is a
        # moving line (ornament or run), and chaining would swallow real notes.
        if not slides[index] or slides[index + 1] or (index > 0 and slides[index - 1]):
            continue
        _, q_start, _ = notes[index]
        n_pitch, n_start, _ = notes[index + 1]
        a = int(round(q_start / hop_seconds))
        stop = min(n, int(round(n_start / hop_seconds)) + 1)
        span = voiced[a:stop]
        pitch[a:stop][span] = int(n_pitch - midi_min)
        onset[a + 1 : min(n, stop + 2)] = False
        absorbed += 1
    return absorbed


def detect_cue_agreement_rearticulations(
    pitch: np.ndarray,
    voiced: np.ndarray,
    onsets: np.ndarray,
    rms: np.ndarray,
    onset_probability: np.ndarray,
    some_bounds: np.ndarray | None = None,
    *,
    voicing_probability: np.ndarray | None = None,
    salience_flux: np.ndarray | None = None,
    acoustic_midi: np.ndarray | None = None,
    causal_rearticulation: bool = False,
    min_cues: int = 3,
    onset_probability_floor: float = 0.35,
    bound_floor: float = 0.28,
    dip_ratio: float = 0.80,
    radius: int = 4,
    spacing: int = 7,
) -> np.ndarray:
    """Split a repeated same-pitch note where several weak re-articulation cues coincide.

    Closed-mouth humming repeats a note without a consonant, so each cue is weak on its
    own: the model's onset probability stays under its threshold, the energy dip is
    shallow, the voicing gap is too short to count as silence. Used singly, each of them
    also fires inside held notes. A boundary is added only where ``min_cues`` different
    cues fall within ``radius`` frames of each other and the pitch is the same on both
    sides (a pitch change already splits the note). The cues are: a local peak of the
    model onset probability, a local peak of the SOME boundary track, an energy dip
    against the surrounding ~120 ms, a neural voicing-probability syllable dip, and a 2-5
    frame voicing gap. Existing onsets are kept.
    """
    orig_onsets = np.asarray(onsets, dtype=bool)
    out = orig_onsets.copy()
    voiced_arr = np.asarray(voiced, dtype=bool)
    rms_arr = np.asarray(rms, dtype=np.float64)
    prob = np.asarray(onset_probability, dtype=np.float64)
    n = len(out)
    if n < 24 or len(prob) != n:
        return out
    bounds = (
        np.asarray(some_bounds, dtype=np.float64)
        if some_bounds is not None and len(some_bounds) == n
        else None
    )
    vprob = (
        np.asarray(voicing_probability, dtype=np.float64)
        if voicing_probability is not None and len(voicing_probability) == n
        else None
    )
    cues: dict[int, set[str]] = {}
    for t in range(2, n - 2):
        if prob[t] >= onset_probability_floor and prob[t] >= prob[t - 1] and prob[t] > prob[t + 1]:
            cues.setdefault(t, set()).add("onset")
        if (
            bounds is not None
            and bounds[t] >= bound_floor
            and bounds[t] >= bounds[t - 1]
            and bounds[t] > bounds[t + 1]
        ):
            cues.setdefault(t, set()).add("bound")
        if 10 <= t < n - 11 and rms_arr[t] <= float(np.min(rms_arr[t - 2 : t + 3])) + 1e-9:
            pre_peak = float(np.max(rms_arr[t - 10 : t]))
            post_peak = float(np.max(rms_arr[t + 1 : t + 11]))
            if post_peak >= 0.005 and rms_arr[t] <= dip_ratio * min(pre_peak, post_peak):
                cues.setdefault(t, set()).add("dip")
        if (
            vprob is not None
            and 8 <= t < n - 8
            and voiced_arr[t]
            and vprob[t] <= float(np.min(vprob[t - 2 : t + 3])) + 1e-9
        ):
            vp_pre = float(np.max(vprob[t - 8 : t]))
            vp_post = float(np.max(vprob[t + 1 : t + 9]))
            if min(vp_pre, vp_post) >= 0.82 and vprob[t] <= 0.52 * min(vp_pre, vp_post):
                cues.setdefault(t, set()).add("vdip")
    t = 1
    while t < n:
        if not voiced_arr[t] and voiced_arr[t - 1]:
            end = t
            while end < n and not voiced_arr[end]:
                end += 1
            if end < n and 2 <= end - t <= 5:
                cues.setdefault(end, set()).add("gap")
            t = max(end, t + 1)
        else:
            t += 1
    frames = sorted(cues)
    i = 0
    while i < len(frames):
        j = i
        names = set(cues[frames[i]])
        while j + 1 < len(frames) and frames[j + 1] - frames[i] <= radius:
            j += 1
            names |= cues[frames[j]]
        if len(names) >= min_cues:
            at = frames[j]
            while at < n and not voiced_arr[at]:
                at += 1
            prev = at - 1
            while prev >= 0 and not voiced_arr[prev] and at - prev <= 6:
                prev -= 1
            if (
                at < n
                and prev >= 0
                and voiced_arr[prev]
                and pitch[prev] == pitch[at]
                and not np.any(out[max(0, at - spacing + 1) : min(n, at + spacing)])
            ):
                out[at] = True
        i = j + 1
    if vprob is not None:
        for t in range(8, n - 8):
            if not bool(np.all(voiced_arr[t - 6 : t + 6])):
                continue
            if not bool(np.all(pitch[t - 6 : t + 6] == pitch[t])):
                continue
            if prob[t] >= 0.52 and prob[t] >= prob[t - 1] and prob[t] > prob[t + 1]:
                dip_min = float(np.min(rms_arr[t - 2 : t + 2]))
                pre_pk = float(np.max(rms_arr[t - 8 : t - 1]))
                post_pk = float(np.max(rms_arr[t + 1 : t + 7]))
                if (
                    min(pre_pk, post_pk) >= 0.010
                    and post_pk >= 0.38 * pre_pk
                    and dip_min <= 0.795 * pre_pk
                    and dip_min <= 0.94 * post_pk
                    and not np.any(out[max(0, t - spacing + 1) : min(n, t + spacing)])
                ):
                    out[t] = True
    else:
        for t in range(10, n - 11):
            if not bool(np.all(voiced_arr[t - 8 : t + 8])):
                continue
            if not bool(np.all(pitch[t - 8 : t + 8] == pitch[t])):
                continue
            if prob[t] >= 0.54 and prob[t] >= prob[t - 1] and prob[t] > prob[t + 1]:
                dip_min = float(np.min(rms_arr[t - 2 : t + 2]))
                pre_pk = float(np.max(rms_arr[t - 9 : t - 2]))
                post_pk = float(np.max(rms_arr[t + 2 : t + 10]))
                if (
                    min(pre_pk, post_pk) >= 0.010
                    and dip_min <= 0.79 * min(pre_pk, post_pk)
                    and not np.any(out[max(0, t - spacing + 1) : min(n, t + spacing)])
                ):
                    out[t] = True
    if causal_rearticulation and acoustic_midi is not None and len(acoustic_midi) == n:
        ac_arr = np.asarray(acoustic_midi, dtype=np.float64)
        for idx_a in np.flatnonzero(out & (~orig_onsets)):
            ps = int(idx_a)
            while ps > 0 and voiced_arr[ps - 1] and pitch[ps - 1] == pitch[idx_a]:
                ps -= 1
            pe = int(idx_a)
            while pe < n and voiced_arr[pe] and pitch[pe] == pitch[idx_a]:
                pe += 1
            if (ps == 0 or not np.any(voiced_arr[max(0, ps - 6) : ps])) and (int(idx_a) - ps <= 18):
                pre_f = ac_arr[ps : idx_a]
                post_f = ac_arr[idx_a : min(pe, int(idx_a) + 10)]
                pre_f = pre_f[np.isfinite(pre_f)]
                post_f = post_f[np.isfinite(post_f)]
                if (
                    len(pre_f) >= 4
                    and len(post_f) >= 4
                    and (float(np.median(post_f)) - float(np.median(pre_f))) >= 0.95
                ):
                    out[idx_a] = False

        if n >= 28 and bounds is not None:
            flux_arr = (
                np.asarray(salience_flux, dtype=np.float64)
                if salience_flux is not None and len(salience_flux) == n
                else None
            )
            for t in range(12, n - 9):
                if not (
                    bool(np.all(voiced_arr[t - 8 : t + 6]))
                    and bool(np.all(pitch[t - 8 : t + 6] == pitch[t]))
                ):
                    continue
                pre_ac = ac_arr[t - 8 : t]
                post_ac = ac_arr[t : t + 6]
                pre_ac = pre_ac[np.isfinite(pre_ac)]
                post_ac = post_ac[np.isfinite(post_ac)]
                if (
                    len(pre_ac) < 4
                    or len(post_ac) < 4
                    or abs(float(np.median(post_ac)) - float(np.median(pre_ac))) > 0.55
                ):
                    continue
                if flux_arr is not None:
                    b_pk = float(np.max(bounds[t - 1 : t + 2]))
                    o_pk = float(np.max(prob[t - 1 : t + 2]))
                    fl_med = float(np.median(flux_arr[max(0, t - 12) : min(n, t + 13)]))
                    fl_pk = float(np.max(flux_arr[t - 3 : t + 2]))
                    dip_m = float(np.min(rms_arr[t - 4 : t + 1]))
                    pre_p = float(np.max(rms_arr[t - 9 : t - 2]))
                    post_p = float(np.max(rms_arr[t + 1 : t + 8]))
                    if (
                        b_pk >= 0.35
                        and o_pk >= 0.40
                        and fl_pk >= max(1.10, 3.2 * fl_med)
                        and min(pre_p, post_p) >= 0.02
                        and dip_m <= 0.85 * min(pre_p, post_p)
                        and not np.any(out[max(0, t - spacing + 1) : min(n, t + spacing)])
                    ):
                        out[t] = True
                        continue
                if vprob is not None:
                    b_pk2 = float(np.max(bounds[t - 1 : t + 2]))
                    o_pk2 = float(np.max(prob[t - 1 : t + 2]))
                    vp_min = float(np.min(vprob[t - 6 : t]))
                    vp_pre = float(np.max(vprob[max(0, t - 12) : t - 4]))
                    vp_post = float(np.max(vprob[t : t + 7]))
                    dip_m2 = float(np.min(rms_arr[t - 6 : t + 1]))
                    pre_p2 = float(np.max(rms_arr[max(0, t - 12) : t - 3]))
                    post_p2 = float(np.max(rms_arr[t + 1 : t + 8]))
                    if (
                        b_pk2 >= 0.33
                        and o_pk2 >= 0.38
                        and min(vp_pre, vp_post) >= 0.82
                        and vp_min <= 0.52 * min(vp_pre, vp_post)
                        and min(pre_p2, post_p2) >= 0.015
                        and dip_m2 <= 0.88 * min(pre_p2, post_p2)
                        and not np.any(out[max(0, t - spacing + 1) : min(n, t + spacing)])
                    ):
                        out[t] = True
    return out


def _infer_note_diatonic_scale(
    notes: Sequence[tuple[int, float, float]],
) -> tuple[Any, float]:
    """Infer the phrase's most likely diatonic pitch-class scale and coverage confidence."""
    valid = [(int(p), float(e - s)) for p, s, e in notes if (e - s) >= 0.08]
    tot_d = sum(d for _, d in valid)
    if tot_d < 0.50 or len(valid) < 4:
        return None, 0.0
    pc_dur = [0.0] * 12
    for p, d in valid:
        pc_dur[p % 12] += d
    dom_pc = int(np.argmax(pc_dur))
    cad = [p for p, d in valid if d >= 0.12] or [p for p, _ in valid]
    final_pc = cad[-1] % 12
    best_sc: Any = None
    best_score = -1.0
    for root, sc in enumerate(_DIATONIC_SCALES):
        score = sum(d for p, d in valid if (p % 12) in sc)
        if final_pc in (root, (root + 9) % 12):
            score += tot_d * 0.05
        if dom_pc in (root, (root + 7) % 12, (root + 9) % 12):
            score += tot_d * 0.03
        if score > best_score:
            best_score = score
            best_sc = sc
    conf = sum(d for p, d in valid if (p % 12) in best_sc) / max(1e-6, tot_d)
    return best_sc, conf


def _masked_track_median(
    values: np.ndarray,
    conf: np.ndarray,
    sl: slice,
    min_conf: float,
) -> float | None:
    """Return the median of finite values inside `sl` meeting `min_conf`, or None."""
    sub_v = values[sl]
    sub_c = conf[sl]
    mask = np.isfinite(sub_v) & np.isfinite(sub_c) & (sub_c >= min_conf)
    if not np.any(mask):
        return None
    return float(np.median(sub_v[mask]))


def calibrate_note_pitches_and_scoops(
    notes: Sequence[tuple[int, float, float]],
    onset_probability: np.ndarray,
    yin_midi: np.ndarray,
    yin_confidence: np.ndarray,
    pesto_midi: np.ndarray,
    pesto_confidence: np.ndarray,
    tuning_offset: float | np.ndarray,
    v4_midi: np.ndarray,
    hop_seconds: float,
    *,
    rmvpe_midi: np.ndarray | None = None,
    rmvpe_confidence: np.ndarray | None = None,
    some_midi: np.ndarray | None = None,
    some_confidence: np.ndarray | None = None,
    some_bounds: np.ndarray | None = None,
    merge_unarticulated_same: bool = True,
    rms: np.ndarray | None = None,
) -> list[tuple[int, float, float]]:
    """Refine quantized notes at the note level using multi-tracker consensus and scoop folding."""
    if not notes or hop_seconds <= 0.0:
        return [(int(p), float(s), float(e)) for p, s, e in notes]
    n_f = len(yin_midi)
    if n_f == 0:
        return [(int(p), float(s), float(e)) for p, s, e in notes]

    ns: list[list[Any]] = [[int(p), float(s), float(e)] for p, s, e in notes]
    orig_pitches = [int(p) for p, _, _ in notes]
    best_sc, sc_conf = _infer_note_diatonic_scale(notes)

    onset_p = np.asarray(onset_probability, dtype=np.float32)
    yin_m = np.asarray(yin_midi, dtype=np.float32)
    yin_c = np.asarray(yin_confidence, dtype=np.float32)
    pesto_m = np.asarray(pesto_midi, dtype=np.float32)
    pesto_c = np.asarray(pesto_confidence, dtype=np.float32)
    v4_arr = np.asarray(v4_midi, dtype=np.float32)
    r_m = np.asarray(rmvpe_midi, dtype=np.float32) if rmvpe_midi is not None and len(rmvpe_midi) == n_f else None
    r_c = (
        np.asarray(rmvpe_confidence, dtype=np.float32)
        if rmvpe_confidence is not None and len(rmvpe_confidence) == n_f
        else None
    )
    s_m = np.asarray(some_midi, dtype=np.float32) if some_midi is not None and len(some_midi) == n_f else None
    s_c = (
        np.asarray(some_confidence, dtype=np.float32)
        if some_confidence is not None and len(some_confidence) == n_f
        else None
    )
    s_b = np.asarray(some_bounds, dtype=np.float32) if some_bounds is not None and len(some_bounds) == n_f else None
    rms_arr = np.asarray(rms, dtype=np.float32) if rms is not None and len(rms) == n_f else None
    tc_arr = np.broadcast_to(np.asarray(tuning_offset, dtype=np.float32), (n_f,))

    # 1) Fold short post-rest upward/downward approach scoops or brief monotonic chromatic glide ticks.
    if len(ns) >= 3 and s_m is not None and s_c is not None and s_b is not None:
        k = 1
        while k < len(ns) - 1:
            p_prev = ns[k - 1][0]
            p1, s1, e1 = ns[k]
            p2, s2, e2 = ns[k + 1]
            fa1 = max(0, int(round(s1 / hop_seconds)))
            fa2 = max(0, int(round(s2 / hop_seconds)))
            fb2 = min(n_f, int(round(e2 / hop_seconds)))
            win_sb = s_b[max(0, fa2 - 2) : min(n_f, fa2 + 2)]
            win_op = onset_p[max(0, fa2 - 1) : min(n_f, fa2 + 2)]
            if (
                abs(s2 - e1) <= 0.020
                and (e1 - s1) <= 0.175
                and (e2 - s2) >= 0.110
                and (p1 - p_prev) >= 5
                and 1 <= (p2 - p1) <= 3
                and win_sb.size > 0
                and float(np.max(win_sb)) < 0.18
                and win_op.size > 0
                and float(np.max(win_op)) < 0.30
            ):
                sm_both = s_m[fa1:fb2]
                sc_both = s_c[fa1:fb2]
                ok_s = np.isfinite(sm_both) & (sc_both >= 0.75)
                if (
                    int(np.sum(ok_s)) >= 0.75 * max(1, fb2 - fa1)
                    and abs(float(np.median(sm_both[ok_s])) - p2) <= 0.42
                ):
                    ns[k + 1][1] = s1
                    ns.pop(k)
                    orig_pitches.pop(k)
                    continue
            if (
                abs(s1 - ns[k - 1][2]) <= 0.015
                and abs(s2 - e1) <= 0.015
                and (e1 - s1) <= 0.092
                and (ns[k - 1][2] - ns[k - 1][1]) >= 0.130
                and (e2 - s2) >= 0.130
                and ((p_prev < p1 < p2) or (p_prev > p1 > p2))
                and abs(p2 - p_prev) <= 3
            ):
                w1_op = onset_p[max(0, fa1 - 1) : min(n_f, fa1 + 2)]
                w1_sb = s_b[max(0, fa1 - 1) : min(n_f, fa1 + 2)]
                if (
                    (w1_op.size == 0 or float(np.max(w1_op)) < 0.32)
                    and (win_op.size == 0 or float(np.max(win_op)) < 0.32)
                    and (w1_sb.size == 0 or float(np.max(w1_sb)) < 0.22)
                    and (win_sb.size == 0 or float(np.max(win_sb)) < 0.22)
                ):
                    ns[k - 1][2] = e1
                    ns.pop(k)
                    orig_pitches.pop(k)
                    continue
            k += 1

    def breaks_scale(old_p: int, new_p: int) -> bool:
        return (
            best_sc is not None
            and sc_conf >= 0.93
            and (old_p % 12) in best_sc
            and (new_p % 12) not in best_sc
        )

    # 2) Note-level multi-tracker & neural-SOME consensus pitch calibration.
    for idx_n in range(len(ns)):
        p, s, e = ns[idx_n]
        fa = max(0, int(round(s / hop_seconds)))
        fb = min(n_f, max(fa + 1, int(round(e / hop_seconds))))
        trim = min(3, (fb - fa) // 4)
        sl = slice(fa + trim, fb - trim) if (fb - fa) >= 6 else slice(fa, fb)
        tc_med = float(np.median(tc_arr[sl]))

        raw_est: list[float] = []
        cal_est: list[float] = []
        phys_raw: list[float] = []
        phys_cal: list[float] = []
        yv = _masked_track_median(yin_m, yin_c, sl, 0.80)
        if yv is not None:
            raw_est.append(yv)
            cal_est.append(yv - tc_med)
            phys_raw.append(yv)
            phys_cal.append(yv - tc_med)
        pv = _masked_track_median(pesto_m, pesto_c, sl, 0.65)
        if pv is not None:
            raw_est.append(pv)
            cal_est.append(pv - tc_med)
            phys_raw.append(pv)
            phys_cal.append(pv - tc_med)
        if r_m is not None and r_c is not None:
            rv = _masked_track_median(r_m, r_c, sl, 0.60)
            if rv is not None:
                raw_est.append(rv)
                cal_est.append(rv - tc_med)
                phys_raw.append(rv)
                phys_cal.append(rv - tc_med)
        sm_raw: float | None = None
        if s_m is not None and s_c is not None:
            sm_raw = _masked_track_median(s_m, s_c, sl, 0.72)
            if sm_raw is not None:
                raw_est.append(sm_raw)
                cal_est.append(sm_raw - 0.5 * tc_med)
        v4_med = float(np.median(v4_arr[sl]))

        # P1: Consensus error across >= 3 agreeing trackers (fixes both stale merges and 3..14 st key/octave misses).
        if len(cal_est) >= 3 and (max(raw_est) - min(raw_est)) <= 0.45:
            med_c = float(np.median(cal_est))
            med_r = float(np.median(raw_est))
            cand = int(round(med_c))
            if (
                cand == int(round(med_r))
                and 0.85 <= abs(med_c - p) <= 14.5
                and abs(med_c - cand) <= 0.35
                and (not breaks_scale(p, cand) or abs(med_c - p) >= 1.15)
            ):
                ns[idx_n][0] = cand
                continue

        # P2: Undo false +/-1 overwrite when near-A440 v4 (in same octave) and SOME both agree on cand,
        # unless physical F0 trackers tightly hold p.
        phys_holds_p = (
            len(phys_cal) >= 2
            and abs(float(np.median(phys_cal)) - p) <= 0.20
            and abs(float(np.median(phys_raw)) - p) <= 0.22
        )
        if sm_raw is not None and abs(tc_med) <= 0.20 and not phys_holds_p:
            v4_int = int(round(v4_med))
            if (
                abs(v4_med - p) <= 1.2
                and v4_int != p
                and abs(v4_int - p) == 1
                and abs(sm_raw - v4_int) <= 0.42
            ):
                med_c = float(np.median(cal_est)) if cal_est else v4_med
                if abs(med_c - v4_int) <= 0.62 and not breaks_scale(p, v4_int):
                    ns[idx_n][0] = v4_int
                    continue

        # P3: Out-of-register v4 (|v4 - med_raw| >= 6.0) where all 4 trackers tightly agree on cand_r.
        if len(raw_est) == 4 and sm_raw is not None and (max(raw_est) - min(raw_est)) <= 0.38:
            med_r = float(np.median(raw_est))
            cand_r = int(round(med_r))
            if (
                abs(v4_med - med_r) >= 6.0
                and abs(p - cand_r) == 1
                and abs(med_r - cand_r) <= 0.28
                and abs(sm_raw - cand_r) <= 0.30
                and abs(tc_med) <= 0.18
                and not breaks_scale(p, cand_r)
            ):
                ns[idx_n][0] = cand_r
                continue

    # 3) Consolidate unarticulated restored same-pitch splits and decaying micro release tails.
    if merge_unarticulated_same and len(ns) >= 2:
        k = 0
        while k < len(ns) - 1:
            same_p = ns[k][0] == ns[k + 1][0] and abs(ns[k + 1][1] - ns[k][2]) <= 0.015
            if same_p:
                fa2 = max(0, int(round(ns[k + 1][1] / hop_seconds)))
                win_op = onset_p[max(0, fa2 - 1) : min(n_f, fa2 + 2)]
                op2 = float(np.max(win_op)) if win_op.size > 0 else 0.0
                if s_b is not None:
                    win_sb = s_b[max(0, fa2 - 1) : min(n_f, fa2 + 2)]
                    sb2 = float(np.max(win_sb)) if win_sb.size > 0 else 0.0
                else:
                    sb2 = 0.0
                stairstep_merge = (
                    orig_pitches[k] != orig_pitches[k + 1]
                    and abs(ns[k + 1][1] - ns[k][2]) <= 0.005
                    and op2 < 0.25
                    and sb2 < 0.18
                )
                decay_tail_clone = False
                if (
                    not stairstep_merge
                    and rms_arr is not None
                    and (ns[k][2] - ns[k][1]) >= 0.16
                    and (ns[k + 1][2] - ns[k + 1][1]) <= 0.105
                    and op2 < 0.25
                    and sb2 < 0.20
                ):
                    fa1 = max(0, int(round(ns[k][1] / hop_seconds)))
                    fb2 = min(n_f, max(fa2 + 1, int(round(ns[k + 1][2] / hop_seconds))))
                    r1 = float(np.median(rms_arr[fa1 : max(fa1 + 1, fa2)]))
                    r2 = float(np.median(rms_arr[fa2:fb2]))
                    if r1 > 0.0 and r2 <= 0.52 * r1:
                        decay_tail_clone = True
                if stairstep_merge or decay_tail_clone:
                    ns[k][2] = ns[k + 1][2]
                    ns.pop(k + 1)
                    orig_pitches.pop(k + 1)
                    continue
            k += 1

    return [(int(p), float(s), float(e)) for p, s, e in ns]


def _fold_post_rest_scoops(
    notes: Sequence[tuple[int, float, float]],
    onset_p: np.ndarray,
    s_m: np.ndarray | None,
    s_c: np.ndarray | None,
    s_b: np.ndarray | None,
    hop_seconds: float,
    n_f: int,
) -> list[tuple[int, float, float]]:
    """Fold short post-rest 1..2 st upward attack scoops when SOME holds the target pitch."""
    ns = [[int(p), float(s), float(e)] for p, s, e in notes]
    if len(ns) < 2 or s_m is None or s_c is None or s_b is None:
        return [(int(p), float(s), float(e)) for p, s, e in ns]
    k = 0
    while k < len(ns) - 1:
        at_rest = (k == 0) or ((ns[k][1] - ns[k - 1][2]) >= 0.08)
        p1, s1, e1 = ns[k]
        p2, s2, e2 = ns[k + 1]
        fa1 = max(0, int(round(s1 / hop_seconds)))
        fa2 = max(0, int(round(s2 / hop_seconds)))
        fb2 = min(n_f, int(round(e2 / hop_seconds)))
        win_sb = s_b[max(0, fa2 - 2) : min(n_f, fa2 + 2)]
        win_op = onset_p[max(0, fa2 - 1) : min(n_f, fa2 + 2)]
        if (
            at_rest
            and abs(s2 - e1) <= 0.018
            and (e1 - s1) <= 0.135
            and (e2 - s2) >= 0.110
            and 1 <= (p2 - p1) <= 2
            and fb2 > fa1
            and win_sb.size > 0
            and float(np.max(win_sb)) < 0.18
            and win_op.size > 0
            and float(np.max(win_op)) < 0.25
        ):
            sm_both = s_m[fa1:fb2]
            sc_both = s_c[fa1:fb2]
            ok_s = np.isfinite(sm_both) & np.isfinite(sc_both) & (sc_both >= 0.75)
            if (
                int(np.sum(ok_s)) >= 0.75 * max(1, fb2 - fa1)
                and abs(float(np.median(sm_both[ok_s])) - p2) <= 0.42
            ):
                ns[k + 1][1] = s1
                ns.pop(k)
                continue
        k += 1
    return [(int(p), float(s), float(e)) for p, s, e in ns]


def _plateau_split_stats(
    f0: int,
    f1: int,
    yin_m: np.ndarray,
    yin_c: np.ndarray,
    pesto_m: np.ndarray,
    pesto_c: np.ndarray,
    r_m: np.ndarray | None,
    r_c: np.ndarray | None,
    s_m: np.ndarray | None,
    s_c: np.ndarray | None,
    tc_arr: np.ndarray,
    *,
    trim_tail: bool = False,
) -> tuple[list[float], float, slice]:
    """Compute calibrated multi-tracker medians and stable interior IQR on `[f0:f1]`."""
    tr_l = min(3, max(1, (f1 - f0) // 5))
    tr_r = min(4 if trim_tail else 3, max(1, (f1 - f0) // (3 if trim_tail else 5)))
    sl = slice(f0 + tr_l, max(f0 + tr_l + 2, f1 - tr_r)) if (f1 - f0) >= 9 else slice(f0, f1)
    tcm = float(np.median(tc_arr[sl]))
    ests: list[float] = []
    for arr, carr, th, w in (
        (yin_m, yin_c, 0.80, 1.0),
        (pesto_m, pesto_c, 0.65, 1.0),
        (r_m, r_c, 0.60, 1.0),
        (s_m, s_c, 0.72, 0.5),
    ):
        if arr is not None and carr is not None:
            mv = _masked_track_median(arr, carr, sl, th)
            if mv is not None:
                ests.append(mv - w * tcm)
    ref_tr = (
        r_m[sl][np.isfinite(r_m[sl]) & np.isfinite(r_c[sl]) & (r_c[sl] >= 0.60)]
        if (r_m is not None and r_c is not None)
        else np.empty(0, dtype=np.float32)
    )
    if len(ref_tr) < 4:
        ref_tr = pesto_m[sl][np.isfinite(pesto_m[sl]) & np.isfinite(pesto_c[sl]) & (pesto_c[sl] >= 0.65)]
    iqr = float(np.percentile(ref_tr, 75) - np.percentile(ref_tr, 25)) if len(ref_tr) >= 4 else 9.9
    return ests, iqr, sl


def calibrate_note_rearticulations_and_legato(
    notes: Sequence[tuple[int, float, float]],
    voicing_probability: np.ndarray,
    onset_probability: np.ndarray,
    rms: np.ndarray,
    yin_midi: np.ndarray,
    yin_confidence: np.ndarray,
    pesto_midi: np.ndarray,
    pesto_confidence: np.ndarray,
    tuning_offset: float | np.ndarray,
    v4_midi: np.ndarray,
    hop_seconds: float,
    *,
    rmvpe_midi: np.ndarray | None = None,
    rmvpe_confidence: np.ndarray | None = None,
    some_midi: np.ndarray | None = None,
    some_confidence: np.ndarray | None = None,
    some_bounds: np.ndarray | None = None,
    salience_flux: np.ndarray | None = None,
) -> list[tuple[int, float, float]]:
    """Recover SOME-corroborated internal splits, fold post-rest scoops, and bridge crossover legato."""
    if not notes or hop_seconds <= 0.0:
        return [(int(p), float(s), float(e)) for p, s, e in notes]
    n_f = len(yin_midi)
    rms_arr = np.asarray(rms, dtype=np.float32)
    if n_f == 0 or len(rms_arr) != n_f:
        return [(int(p), float(s), float(e)) for p, s, e in notes]

    vprob = np.asarray(voicing_probability, dtype=np.float32)
    onset_p = np.asarray(onset_probability, dtype=np.float32)
    yin_m = np.asarray(yin_midi, dtype=np.float32)
    yin_c = np.asarray(yin_confidence, dtype=np.float32)
    pesto_m = np.asarray(pesto_midi, dtype=np.float32)
    pesto_c = np.asarray(pesto_confidence, dtype=np.float32)
    v4_arr = np.asarray(v4_midi, dtype=np.float32)
    r_m = np.asarray(rmvpe_midi, dtype=np.float32) if rmvpe_midi is not None and len(rmvpe_midi) == n_f else None
    r_c = (
        np.asarray(rmvpe_confidence, dtype=np.float32)
        if rmvpe_confidence is not None and len(rmvpe_confidence) == n_f
        else None
    )
    s_m = np.asarray(some_midi, dtype=np.float32) if some_midi is not None and len(some_midi) == n_f else None
    s_c = (
        np.asarray(some_confidence, dtype=np.float32)
        if some_confidence is not None and len(some_confidence) == n_f
        else None
    )
    s_b = np.asarray(some_bounds, dtype=np.float32) if some_bounds is not None and len(some_bounds) == n_f else None
    sf_arr = (
        np.asarray(salience_flux, dtype=np.float32)
        if salience_flux is not None and len(salience_flux) == n_f
        else None
    )
    tc_arr = np.broadcast_to(np.asarray(tuning_offset, dtype=np.float32), (n_f,))

    # 1) Fold short post-rest 1..2 st upward attack scoops when SOME already holds target pitch.
    notes_s1 = _fold_post_rest_scoops(notes, onset_p, s_m, s_c, s_b, hop_seconds, n_f)

    # 2) Recover SOME-corroborated internal splits (3-family interval agreement or same-pitch re-attack).
    out: list[tuple[int, float, float]] = []
    if s_m is not None and s_b is not None and s_c is not None:
        for idx_n, (p, s, e) in enumerate(notes_s1):
            if (e - s) < 0.22:
                out.append((p, s, e))
                continue
            fa = max(0, int(round(s / hop_seconds)))
            fb = min(n_f, int(round(e / hop_seconds)))
            next_gap = (notes_s1[idx_n + 1][1] - e) if idx_n + 1 < len(notes_s1) else 9.9
            best_split: tuple[int, int, int] | None = None
            best_score = -1.0
            for f in range(fa + 8, fb - 8 + 1):
                if f - 2 < 0 or f + 1 >= n_f:
                    continue
                if not (
                    np.isfinite(s_m[f - 2])
                    and np.isfinite(s_m[f + 1])
                    and abs(float(s_m[f + 1]) - float(s_m[f - 2])) > 1e-4
                ):
                    continue
                sb_win = s_b[max(fa + 4, f - 2) : min(fb - 4, f + 2)]
                if sb_win.size == 0:
                    continue
                sb_pk = float(np.max(sb_win))
                if sb_pk < 0.25:
                    continue
                op_win = onset_p[max(fa + 4, f - 2) : min(fb - 4, f + 2)]
                op_pk = float(np.max(op_win)) if op_win.size > 0 else 0.0
                ests1, iqr1, sl1 = _plateau_split_stats(
                    fa, f, yin_m, yin_c, pesto_m, pesto_c, r_m, r_c, s_m, s_c, tc_arr, trim_tail=False
                )
                ests2, iqr2, sl2 = _plateau_split_stats(
                    f, fb, yin_m, yin_c, pesto_m, pesto_c, r_m, r_c, s_m, s_c, tc_arr, trim_tail=(next_gap >= 0.05)
                )
                if len(ests1) < 3 or len(ests2) < 3:
                    continue
                m1, m2 = float(np.median(ests1)), float(np.median(ests2))
                p1, p2 = int(round(m1)), int(round(m2))
                ac_step = m2 - m1

                if (
                    p1 != p2
                    and abs(ac_step) >= 0.85
                    and abs(m1 - p1) <= 0.34
                    and abs(m2 - p2) <= 0.34
                    and iqr1 <= 0.36
                    and iqr2 <= 0.36
                ):
                    sm_step = float(s_m[f + 1]) - float(s_m[f - 2])
                    v4_step = float(np.median(v4_arr[sl2])) - float(np.median(v4_arr[sl1]))
                    if (
                        abs(sm_step) >= 0.80
                        and 0.75 <= abs(v4_step) <= 5.5
                        and (sm_step * ac_step > 0)
                        and (v4_step * ac_step > 0)
                        and abs(v4_step - ac_step) <= 0.75
                        and abs(sm_step - ac_step) <= 0.75
                    ):
                        sc_val = sb_pk + op_pk + 0.25 * abs(ac_step)
                        if sc_val > best_score:
                            best_score = sc_val
                            best_split = (f, p1, p2)
                elif (f - fa) >= 12 and (fb - f) >= 12 and sb_pk >= 0.34 and abs(ac_step) <= 0.45:
                    sf_win = sf_arr[max(fa + 4, f - 4) : min(fb - 4, f + 2)] if sf_arr is not None else np.empty(0)
                    sf_pk = float(np.max(sf_win)) if sf_win.size > 0 else 0.0
                    pre_rms = float(np.max(rms_arr[max(fa + 2, f - 24) : max(fa + 3, f - 5)]))
                    dip_rms = float(np.min(rms_arr[max(fa + 3, f - 14) : f + 1]))
                    post_rms = float(np.max(rms_arr[f : min(fb, f + 10)]))
                    pre_vp = float(np.max(vprob[max(fa + 2, f - 24) : max(fa + 3, f - 5)]))
                    dip_vp = float(np.min(vprob[max(fa + 3, f - 14) : f + 1]))
                    op_val_w = onset_p[max(fa + 4, f - 9) : min(fb - 4, f + 2)]
                    op_valley = float(np.max(op_val_w)) if op_val_w.size > 0 else 0.0
                    cue_op_sf = (
                        op_pk >= 0.35
                        and sf_pk >= 1.15
                        and post_rms >= 0.40 * pre_rms
                        and ((e - f * hop_seconds) >= 0.105 or post_rms >= 0.72 * pre_rms)
                        and dip_rms <= 0.86 * min(pre_rms, post_rms)
                        and iqr1 <= 0.65
                        and iqr2 <= 0.50
                    )
                    cue_vp_rms = (
                        pre_vp >= 0.94
                        and dip_vp <= 0.72 * pre_vp
                        and dip_rms <= 0.80 * pre_rms
                        and post_rms >= max(1.12 * dip_rms, 0.42 * pre_rms)
                        and ((e - f * hop_seconds) >= 0.105 or post_rms >= 0.72 * pre_rms)
                        and op_valley >= 0.08
                        and iqr1 <= 0.26
                        and iqr2 <= 0.26
                    )
                    if cue_op_sf or cue_vp_rms:
                        sc_val = sb_pk + op_valley
                        if sc_val > best_score:
                            best_score = sc_val
                            best_split = (f, p, p)
            if best_split is not None:
                f_sp, p1, p2 = best_split
                t_sp = f_sp * hop_seconds
                if t_sp - s >= 0.085 and e - t_sp >= 0.085:
                    out.append((p1, s, t_sp))
                    out.append((p2, t_sp, e))
                    continue
            out.append((p, s, e))
    else:
        out = list(notes_s1)

    # 3) Bridge crossover-dip legato gaps where vocal energy & multi-tracker F0 remain active.
    noise_rms = float(np.percentile(rms_arr, 15))
    ns = [[int(p), float(s), float(e)] for p, s, e in out]
    for i in range(len(ns) - 1):
        p_cur, s_cur, e_cur = ns[i]
        p_nxt, s_nxt, e_nxt = ns[i + 1]
        gap = s_nxt - e_cur
        if not (0.010 < gap <= 0.185 and p_cur != p_nxt):
            continue
        fa = max(0, int(round(s_cur / hop_seconds)))
        fb = min(n_f, max(fa + 1, int(round(e_cur / hop_seconds))))
        fc = min(n_f, max(fb, int(round(s_nxt / hop_seconds))))
        fd = min(n_f, max(fc + 1, int(round(e_nxt / hop_seconds))))
        if fc <= fb:
            continue
        tail_ref = float(np.median(rms_arr[max(fa, fb - 6) : fb]))
        next_ref = float(np.median(rms_arr[fc : min(fd, fc + 6)]))
        ref_both = min(tail_ref, next_ref)
        gap_rms = rms_arr[fb:fc]
        min_g, med_g = float(np.min(gap_rms)), float(np.median(gap_rms))
        op_win = onset_p[max(fb, fc - 1) : min(n_f, fc + 2)]
        op_fc = float(np.max(op_win)) if op_win.size > 0 else 0.0
        fl_win = sf_arr[max(fb, fc - 2) : min(n_f, fc + 2)] if sf_arr is not None else np.empty(0)
        fl_fc = float(np.max(fl_win)) if fl_win.size > 0 else 0.0
        sb_int = float(np.max(s_b[fb : max(fb + 1, fc - 2)])) if (s_b is not None and (fc - fb) > 2) else 0.0
        if not (
            min_g >= max(0.0048, 3.6 * noise_rms, 0.20 * ref_both)
            and med_g >= max(0.0068, 4.5 * noise_rms, 0.32 * ref_both)
            and min_g >= 0.48 * med_g
            and (op_fc < 0.70 or fl_fc <= 1.35)
            and sb_int < 0.28
        ):
            continue
        p_lo, p_hi = min(p_cur, p_nxt) - 1.3, max(p_cur, p_nxt) + 1.3
        some_xover = (
            s_c is not None
            and s_m is not None
            and bool(np.all(np.isfinite(s_m[fb:fc])))
            and float(np.min(s_c[fb:fc])) >= 0.60
            and float(np.percentile(s_c[fb:fc], 25)) >= 0.80
            and float(np.median(s_c[fb:fc])) >= 0.88
            and p_lo <= float(np.median(s_m[fb:fc] - 0.5 * tc_arr[fb:fc])) <= p_hi
        )
        harm_ok = sum(
            1
            for f in range(fb, fc)
            if (
                int(np.isfinite(yin_m[f]) and yin_c[f] >= 0.75 and p_lo <= (yin_m[f] - tc_arr[f]) <= p_hi)
                + int(
                    np.isfinite(pesto_m[f]) and pesto_c[f] >= 0.65 and p_lo <= (pesto_m[f] - tc_arr[f]) <= p_hi
                )
                + int(
                    r_m is not None
                    and r_c is not None
                    and np.isfinite(r_m[f])
                    and r_c[f] >= 0.55
                    and p_lo <= (r_m[f] - tc_arr[f]) <= p_hi
                )
            )
            >= 2
        )
        if some_xover or (harm_ok == (fc - fb)):
            ns[i][2] = s_nxt

    return [(int(p), float(s), float(e)) for p, s, e in ns]


def _trim_overextended_note_ends(
    ns: list[list[Any]],
    voiced_arr: np.ndarray,
    vprob: np.ndarray,
    onset_p: np.ndarray,
    rms_arr: np.ndarray,
    pesto_c: np.ndarray,
    s_b: np.ndarray | None,
    hop_seconds: float,
    min_note_seconds: float,
) -> set[int]:
    """Pass A: trim absorbed closure valleys, internal re-attack scoops, and low-confidence reverb tails."""
    n_f = len(rms_arr)
    m = len(ns)
    trimmed: set[int] = set()
    for i in range(m):
        fa = max(0, int(round(ns[i][1] / hop_seconds)))
        fb = min(n_f, max(fa + 1, int(round(ns[i][2] / hop_seconds))))
        if fb - fa < 9:
            continue
        peak_rms = float(np.max(rms_arr[fa:fb]))
        if i + 1 < m:
            fc = min(n_f, max(fb, int(round(ns[i + 1][1] / hop_seconds))))
            if (ns[i + 1][1] - ns[i][2]) <= 0.015 and ns[i][0] != ns[i + 1][0]:
                if (fb - fa) >= 16:
                    win_s = max(fa + 8, fb - 18)
                    unv_idx = np.flatnonzero(~voiced_arr[win_s : max(win_s, fb - 2)])
                    if len(unv_idx) >= 2:
                        u_start = win_s + int(unv_idx[0])
                        u_end = win_s + int(unv_idx[-1]) + 1
                        if float(np.min(rms_arr[u_start:u_end])) <= 0.35 * peak_rms:
                            ns[i][2] = max(ns[i][1] + min_note_seconds, u_start * hop_seconds)
                            fb = int(round(ns[i][2] / hop_seconds))
                            trimmed.add(i)
                    else:
                        sub_s = max(fa + 7, fb - 14)
                        sub_r = rms_arr[sub_s:fb]
                        if len(sub_r) >= 2:
                            d_rel = int(np.argmin(sub_r))
                            d_f = sub_s + d_rel
                            if sub_r[d_rel] <= 0.22 * peak_rms and vprob[d_f] <= 0.24:
                                cut_f = d_f
                                while (
                                    cut_f > fa + 7
                                    and rms_arr[cut_f - 1] <= 0.30 * peak_rms
                                    and vprob[cut_f - 1] <= 0.28
                                ):
                                    cut_f -= 1
                                ns[i][2] = max(ns[i][1] + min_note_seconds, cut_f * hop_seconds)
                                fb = cut_f
                                trimmed.add(i)
                if (
                    i not in trimmed
                    and (fb - fa) >= 26
                    and 1 <= abs(ns[i + 1][0] - ns[i][0]) <= 3
                    and s_b is not None
                ):
                    if float(np.max(onset_p[max(0, fc - 2) : min(n_f, fc + 2)])) < 0.35:
                        for t in range(max(fa + 14, fb - 24), fb - 4):
                            if (
                                onset_p[t] >= 0.65
                                and float(np.max(s_b[max(0, t - 1) : min(n_f, t + 2)])) >= 0.30
                            ):
                                dip_s = max(fa + 10, t - 6)
                                dip_f = dip_s + int(np.argmin(rms_arr[dip_s : t + 1]))
                                if (
                                    rms_arr[dip_f] <= 0.82 * peak_rms
                                    and float(np.min(vprob[dip_s : t + 1])) <= 0.50
                                ):
                                    ns[i][2] = max(ns[i][1] + min_note_seconds, dip_f * hop_seconds)
                                    fb = dip_f
                                    trimmed.add(i)
                                    break
        gap_after = (ns[i + 1][1] - ns[i][2]) if i + 1 < m else 999.0
        if gap_after >= 0.070 and (fb - fa) >= 11:
            min_f_keep = fa + 8
            trim_f = fb
            while trim_f > min_f_keep:
                f_chk = trim_f - 1
                if (
                    vprob[f_chk] < 0.35
                    and rms_arr[f_chk] < max(0.0045, 0.28 * peak_rms)
                    and (pesto_c[f_chk] < 0.50 or rms_arr[f_chk] < 0.20 * peak_rms)
                ):
                    trim_f -= 1
                else:
                    break
            if trim_f < fb:
                ns[i][2] = max(ns[i][1] + min_note_seconds, trim_f * hop_seconds)
                trimmed.add(i)
    return trimmed


def calibrate_note_boundaries(
    notes: Sequence[tuple[int, float, float]],
    voiced: np.ndarray,
    voicing_probability: np.ndarray,
    onset_probability: np.ndarray,
    rms: np.ndarray,
    yin_midi: np.ndarray,
    yin_confidence: np.ndarray,
    pesto_midi: np.ndarray,
    pesto_confidence: np.ndarray,
    tuning_offset: float | np.ndarray,
    hop_seconds: float,
    duration_seconds: float,
    *,
    rmvpe_midi: np.ndarray | None = None,
    rmvpe_confidence: np.ndarray | None = None,
    some_midi: np.ndarray | None = None,
    some_confidence: np.ndarray | None = None,
    some_bounds: np.ndarray | None = None,
    salience_flux: np.ndarray | None = None,
    min_note_seconds: float = 0.08,
) -> list[tuple[int, float, float]]:
    """Bidirectionally calibrate note end times without changing note count, pitches, or onsets.

    Pass A trims over-extended ends caused by backwards pre-transition merging across unvoiced/closure
    valleys, absorbed internal re-attack scoops, or low-confidence reverb/breath release tails.
    Pass B bridges early-cutoff phonated legato transitions (preserving plosive/articulated rests) and
    extends active harmonic vocal sustains supported by physical F0 trackers (YIN/PESTO/RMVPE).
    """
    ns = [[int(p), float(s), float(e)] for p, s, e in notes]
    if not ns or len(rms) == 0 or hop_seconds <= 0:
        return [(int(p), float(s), float(e)) for p, s, e in ns]

    rms_arr = np.asarray(rms, dtype=np.float32)
    n_f = len(rms_arr)
    vprob = np.asarray(voicing_probability, dtype=np.float32)
    onset_p = np.asarray(onset_probability, dtype=np.float32)
    voiced_arr = np.asarray(voiced, dtype=bool)
    yin_m = np.asarray(yin_midi, dtype=np.float32)
    yin_c = np.asarray(yin_confidence, dtype=np.float32)
    pesto_m = np.asarray(pesto_midi, dtype=np.float32)
    pesto_c = np.asarray(pesto_confidence, dtype=np.float32)
    r_m = np.asarray(rmvpe_midi, dtype=np.float32) if rmvpe_midi is not None and len(rmvpe_midi) == n_f else None
    r_c = np.asarray(rmvpe_confidence, dtype=np.float32) if rmvpe_confidence is not None and len(rmvpe_confidence) == n_f else None
    s_m = np.asarray(some_midi, dtype=np.float32) if some_midi is not None and len(some_midi) == n_f else None
    s_c = np.asarray(some_confidence, dtype=np.float32) if some_confidence is not None and len(some_confidence) == n_f else None
    s_b = np.asarray(some_bounds, dtype=np.float32) if some_bounds is not None and len(some_bounds) == n_f else None
    flux = np.asarray(salience_flux, dtype=np.float32) if salience_flux is not None and len(salience_flux) == n_f else None
    tc_arr = np.broadcast_to(np.asarray(tuning_offset, dtype=np.float32), (n_f,))

    noise_rms = float(np.percentile(rms_arr, 15))
    loud = rms_arr[rms_arr >= 0.004]
    p90 = float(np.percentile(loud, 90)) if len(loud) >= 4 else 0.05

    trimmed_i = _trim_overextended_note_ends(
        ns, voiced_arr, vprob, onset_p, rms_arr, pesto_c, s_b, hop_seconds, min_note_seconds
    )

    m = len(ns)
    for i in range(m):
        if i in trimmed_i:
            continue
        p_cur = float(ns[i][0])
        fa = max(0, int(round(ns[i][1] / hop_seconds)))
        fb = min(n_f, max(fa + 1, int(round(ns[i][2] / hop_seconds))))
        peak_rms = float(np.max(rms_arr[fa:fb]))
        tail_ref_rms = float(np.median(rms_arr[max(fa, fb - 6) : fb]))

        if i + 1 < m:
            p_nxt = float(ns[i + 1][0])
            gap = ns[i + 1][1] - ns[i][2]
            fc = min(n_f, max(fb, int(round(ns[i + 1][1] / hop_seconds))))
            fd = min(n_f, max(fc + 1, int(round(ns[i + 1][2] / hop_seconds))))
            next_ref_rms = float(np.median(rms_arr[fc : min(fd, fc + 6)]))
            ref_both = min(tail_ref_rms, next_ref_rms)

            if 0.0 < gap <= 0.185 and ns[i][0] != ns[i + 1][0]:
                if fc <= fb:
                    ns[i][2] = ns[i + 1][1]
                    continue
                gap_rms = rms_arr[fb:fc]
                min_g, med_g = float(np.min(gap_rms)), float(np.median(gap_rms))
                op_fc = float(np.max(onset_p[max(fb, fc - 1) : min(n_f, fc + 2)]))
                fl_fc = float(np.max(flux[max(fb, fc - 2) : min(n_f, fc + 2)])) if flux is not None else 0.0
                some_all = (
                    s_c is not None
                    and s_m is not None
                    and bool(np.all(np.isfinite(s_m[fb:fc])))
                    and float(np.min(s_c[fb:fc])) >= 0.80
                    and float(np.median(s_c[fb:fc])) >= 0.88
                    and (
                        abs(float(np.median(s_m[fb:fc] - 0.5 * tc_arr[fb:fc])) - p_cur) <= 1.6
                        or abs(float(np.median(s_m[fb:fc] - 0.5 * tc_arr[fb:fc])) - p_nxt) <= 1.6
                    )
                )
                micro_conn = (
                    gap <= 0.058
                    and min_g >= max(0.0045, 3.5 * noise_rms, 0.34 * ref_both)
                    and min_g >= 0.65 * med_g
                )
                flat_murmur = (
                    gap <= 0.185
                    and min_g >= max(0.0048, 3.6 * noise_rms, 0.20 * ref_both)
                    and med_g >= max(0.0068, 4.5 * noise_rms, 0.32 * ref_both)
                    and min_g >= 0.50 * med_g
                    and some_all
                    and (op_fc < 0.70 or fl_fc <= 1.35)
                )
                if micro_conn or flat_murmur:
                    ns[i][2] = ns[i + 1][1]
                    continue

            hard_stop_s = ns[i + 1][1] - (0.025 if ns[i][0] == ns[i + 1][0] else 0.012)
            max_f = min(n_f, fb + 8, int(np.floor(hard_stop_s / hop_seconds)))
        else:
            hard_stop_s = duration_seconds
            max_f = min(n_f, fb + 9)

        if max_f > fb:
            min_active_rms = max(0.0050, 3.8 * noise_rms, 0.06 * p90, 0.28 * peak_rms)
            ext_f = fb
            for f in range(fb, max_f):
                if rms_arr[f] < min_active_rms:
                    break
                if f > fb and rms_arr[f] > 1.20 * rms_arr[f - 1]:
                    break
                ym = float(yin_m[f] - tc_arr[f]) if np.isfinite(yin_m[f]) else np.nan
                pm = float(pesto_m[f] - tc_arr[f]) if np.isfinite(pesto_m[f]) else np.nan
                rm = float(r_m[f] - 0.5 * tc_arr[f]) if (r_m is not None and np.isfinite(r_m[f])) else np.nan
                y_ok = np.isfinite(ym) and yin_c[f] >= 0.86 and (-1.50 <= (ym - p_cur) <= 1.00)
                p_ok = np.isfinite(pm) and pesto_c[f] >= 0.52 and (-1.45 <= (pm - p_cur) <= 1.00)
                r_ok = r_c is not None and np.isfinite(rm) and r_c[f] >= 0.45 and (-1.50 <= (rm - p_cur) <= 1.00)
                if (int(y_ok) + int(p_ok) + int(r_ok)) >= 2:
                    ext_f = f + 1
                else:
                    break
            if ext_f > fb:
                ns[i][2] = min(hard_stop_s, max(ns[i][2], ext_f * hop_seconds))

    return [(int(p), float(s), float(e)) for p, s, e in ns]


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
    if peak < 5e-4 or len(arr) <= 2_048:
        return np.full(frame_count, np.nan, dtype=np.float32), np.zeros(frame_count, dtype=np.float32)

    ckpt = Path(checkpoint_path) if checkpoint_path is not None else _DEFAULT_PESTO_CHECKPOINT
    if not ckpt.is_file():
        return np.full(frame_count, np.nan, dtype=np.float32), np.zeros(frame_count, dtype=np.float32)

    import torch

    step_size_ms = float(hop_length) * 1000.0 / float(sample_rate)
    pesto_device = "cpu" if device == "auto" else device
    model = _load_cached_pesto_model(str(ckpt.resolve()), step_size_ms, int(sample_rate), pesto_device)
    max_pad = max(
        (
            cqt.conv.padding[0]
            for cqt in model.preprocessor.hcqt_kernels.cqt_kernels
            if hasattr(cqt, "conv") and hasattr(cqt.conv, "padding")
        ),
        default=2_048,
    )
    if len(arr) <= max_pad:
        return np.full(frame_count, np.nan, dtype=np.float32), np.zeros(frame_count, dtype=np.float32)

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
    yin_midi, yin_conf = centered_yin_track(norm_arr, sample_rate, frame_count, config)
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
    if peak < 5e-4 or len(arr) < 1_024 or not ckpt.is_file():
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
    if peak < 5e-4 or len(arr) < 1_024 or not ckpt.is_file():
        nan_track = np.full(frame_count, np.nan, dtype=np.float32)
        zero_track = np.zeros(frame_count, dtype=np.float32)
        return nan_track, zero_track, zero_track.copy()

    some_device = "cpu" if device == "auto" else device
    model = _load_cached_some_model(str(ckpt.resolve()), some_device)
    return model.extract(arr, int(sample_rate), frame_count, int(hop_length))
