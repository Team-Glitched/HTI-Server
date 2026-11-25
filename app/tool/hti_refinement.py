"""HTI v4 refinement: corrects the network's pitch, voicing and note boundaries with the consensus
of the acoustic estimators (PESTO and YIN)."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.models.hti_vocal.yin_track import centered_yin_track
from app.tool.pesto import extract_pesto_track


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
) -> np.ndarray:
    """Detect repeated-note / syllable re-articulations from energy dips."""
    out = np.asarray(existing_onsets, dtype=bool).copy()
    rms_arr = np.asarray(rms, dtype=np.float32)
    p_conf = np.asarray(pesto_conf, dtype=np.float32)
    y_conf = np.asarray(yin_conf, dtype=np.float32)
    voiced_arr = np.asarray(voiced, dtype=bool)
    n = len(out)
    if n < 10:
        return out

    spacing = max(2, int(min_spacing))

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
        if is_local_min and pre_peak > 0.0 and post_peak >= 0.004:
            deep_dip = cur < 0.58 * pre_peak and cur < 0.58 * post_peak
            if deep_dip:
                cand = t + 1
                if cand + 1 < n and float(rms_arr[cand]) < 0.72 * float(rms_arr[cand + 1]) and voiced_arr[cand + 1]:
                    cand += 1
                if _can_place(cand):
                    out[cand] = True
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
) -> None:
    """Replace mid/high-register neural errors when acoustic estimators strongly agree."""
    det_idx = np.flatnonzero(detected)
    if len(det_idx) == 0:
        return
    midi_hi = float(midi_min + max_idx)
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
        cur_m = result[s:e].astype(np.float32) + float(midi_min)
        err_thresh = np.where(pesto[s:e] < 60.5, 1.25, 2.25)
        bad_frames = strong_ac & (np.abs(cur_m - ac_m) >= err_thresh)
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
            is_arch_glitch = dur2 <= 9 or (dur2 <= 12 and abs(c_med_2 - p1) <= 0.45)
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

    if len(plateaus) >= 2 and melodic_scale_calibration:
        k = 0
        while k < len(plateaus) - 1:
            s1, e1, p1, on1, _ = plateaus[k]
            s2, e2, p2, on2, _ = plateaus[k + 1]
            dur1, dur2 = e1 - s1, e2 - s2
            at_phrase_start = k == 0 or (s1 - plateaus[k - 1][1]) >= (6 if melodic_scale_calibration else 8)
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
                fg = ac_track[s1 : min(n, e1 + 3)]
                fg = fg[np.isfinite(fg)]
                if len(fg) >= 5 and float(np.median(fg[-3:]) - np.median(fg[:3])) >= 0.85:
                    is_monotonic_attack_scoop = True
            if is_monotonic_attack_scoop:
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
        if pk and yk and abs(pesto[i] - yin[i]) <= 2.0:
            track[k] = 0.55 * pesto[i] + 0.45 * yin[i] - tuning_curve[i]
            conf_track[k] = min(1.0, 0.55 * pesto_conf[i] + 0.45 * yin_conf[i] + 0.10)
        elif pk and yk and ((9.5 <= (pesto[i] - yin[i]) <= 14.5) or (17.5 <= (pesto[i] - yin[i]) <= 21.0)) and pesto_conf[i] >= 0.75:
            track[k] = pesto[i] - tuning_curve[i]
            conf_track[k] = 0.75 * pesto_conf[i]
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
            align_v4_octaves=align_v4_octaves,
        )
        active = (detected[s + a : s + b] | seg_agree_low[a:b]) & (
            rms_arr[s + a : s + b] >= 0.001
        )
        result[s + a : s + b][active] = np.clip(decoded[active] - midi_min, 0, max_idx)
        detected[s + a : s + b][active] = True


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
    anchor_measured_pitch: bool = False,
    melodic_scale_calibration: bool = False,
    melodic_interval_refinement: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine neural pitch/voicing with PESTO+YIN consensus and Viterbi decoding."""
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
        melodic_scale_calibration=melodic_scale_calibration,
        melodic_interval_refinement=melodic_interval_refinement,
    )

    if anchor_measured_pitch:
        consensus = consensus_pitch_track(
            yin_midi, yin_confidence, pesto_midi, pesto_confidence, midi_min, midi_max,
        )
        _anchor_plateaus_to_measured_pitch(
            result, detected, consensus, tuning_curve, midi_min, max_idx
        )

    return result, detected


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
    midi_min: int,
    midi_max: int,
) -> np.ndarray:
    """Measured pitch per frame where YIN and PESTO agree (NaN elsewhere)."""
    return _consensus_pitch_track(
        [
            (np.asarray(yin_midi, dtype=np.float32), np.asarray(yin_confidence, dtype=np.float32), 0.78),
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
    *,
    voicing_probability: np.ndarray | None = None,
    acoustic_midi: np.ndarray | None = None,
    causal_rearticulation: bool = False,
    min_cues: int = 3,
    onset_probability_floor: float = 0.35,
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
    model onset probability, an energy dip against the surrounding ~120 ms, a neural
    voicing-probability syllable dip, and a 2-5 frame voicing gap. Existing onsets are kept.
    """
    orig_onsets = np.asarray(onsets, dtype=bool)
    out = orig_onsets.copy()
    voiced_arr = np.asarray(voiced, dtype=bool)
    rms_arr = np.asarray(rms, dtype=np.float64)
    prob = np.asarray(onset_probability, dtype=np.float64)
    n = len(out)
    if n < 24 or len(prob) != n:
        return out
    vprob = (
        np.asarray(voicing_probability, dtype=np.float64)
        if voicing_probability is not None and len(voicing_probability) == n
        else None
    )
    cues: dict[int, set[str]] = {}
    for t in range(2, n - 2):
        if prob[t] >= onset_probability_floor and prob[t] >= prob[t - 1] and prob[t] > prob[t + 1]:
            cues.setdefault(t, set()).add("onset")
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
    return out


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

