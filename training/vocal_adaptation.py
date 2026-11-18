"""Direct neural weight adaptation for VocalTranscriberV4 on male low/mid humming."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from app.infrastructure.acoustic_pitch_refiner import (
    estimate_tuning_offset,
    extract_normalized_acoustic_tracks,
)
from app.infrastructure.ffmpeg_audio_decoder import FfmpegAudioDecoder
from app.infrastructure.humming_input import normalize_quiet_humming
from training.config import TrainingConfig
from training.engine import _aggregate_pitch_logits, _pitch_shift_features, select_device
from training.features import log_mel_spectrogram
from training.model import build_vocal_model
from training.periodicity import centered_rms


_TRAINABLE_PREFIXES = (
    "temporal.4",
    "post",
    "pitch_head",
    "octave_head",
    "voicing_head",
)


@dataclass
class AdaptationExample:
    """Prepared frame-aligned feature sequence with pitch/voicing supervision."""

    name: str
    features: np.ndarray  # [T, n_mels]
    pitch_cont: np.ndarray  # [T] continuous target MIDI (nan if unlabelled)
    voiced_target: np.ndarray  # [T] in {0.0, 1.0, -1.0 (ignore)}
    is_anchor: bool = False


def gaussian_pitch_targets(
    cont_midi: torch.Tensor,
    valid_mask: torch.Tensor,
    midi_min: int,
    pitch_classes: int,
    sigma: float = 0.40,
) -> torch.Tensor:
    """Build soft Gaussian target distributions over MIDI classes."""
    classes = torch.arange(
        midi_min,
        midi_min + pitch_classes,
        device=cont_midi.device,
        dtype=torch.float32,
    )
    diff = classes.view(1, 1, -1) - cont_midi.unsqueeze(-1)
    logits = -0.5 * (diff / sigma).square()
    probs = torch.softmax(logits, dim=-1)
    return torch.where(valid_mask.unsqueeze(-1), probs, torch.zeros_like(probs))


def synthesize_formant_humming(
    midi_phrases: list[tuple[float, float, float]],
    duration_seconds: float,
    sample_rate: int,
    rng: np.random.Generator,
    vibrato_depth: float = 0.14,
    vibrato_hz: float = 5.2,
    formant_hz: float = 520.0,
    noise_level: float = 0.002,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize realistic multi-harmonic humming with vocal formant shaping."""
    n_samples = round(duration_seconds * sample_rate)
    samples = rng.normal(0.0, noise_level, size=n_samples).astype(np.float64)
    hop = 256
    n_frames = 1 + n_samples // hop
    times = np.arange(n_frames) * hop / sample_rate
    pitch_cont = np.full(n_frames, np.nan, dtype=np.float32)
    voiced = np.zeros(n_frames, dtype=np.float32)

    for midi_val, start_s, end_s in midi_phrases:
        a = max(0, round(start_s * sample_rate))
        b = min(n_samples, round(end_s * sample_rate))
        if b - a < round(0.05 * sample_rate):
            continue
        t = np.arange(b - a, dtype=np.float64) / sample_rate
        dur = (b - a) / sample_rate
        f0_hz = 440.0 * (2.0 ** ((midi_val - 69.0) / 12.0))
        inst_midi = midi_val + vibrato_depth * np.sin(2.0 * math.pi * vibrato_hz * t)
        inst_hz = 440.0 * (2.0 ** ((inst_midi - 69.0) / 12.0))
        phase = 2.0 * math.pi * np.cumsum(inst_hz) / sample_rate

        wave = np.zeros_like(t)
        for harmonic in range(1, 9):
            harm_hz = harmonic * f0_hz
            if harm_hz >= sample_rate * 0.45:
                break
            formant_gain = math.exp(-0.5 * ((harm_hz - formant_hz) / (0.65 * formant_hz)) ** 2)
            rolloff = 1.0 / (harmonic**1.15)
            weight = (0.55 * rolloff + 0.65 * formant_gain * rolloff)
            wave += weight * np.sin(harmonic * phase + rng.uniform(0.0, 2.0 * math.pi))

        wave /= max(float(np.max(np.abs(wave))), 1e-6)
        atk = np.minimum(1.0, t / 0.032)
        rel = np.minimum(1.0, (dur - t) / 0.045)
        env = np.minimum(atk, rel)
        amp = float(rng.uniform(0.18, 0.36))
        samples[a:b] += amp * env * wave

        fa = int(np.searchsorted(times, start_s))
        fb = int(np.searchsorted(times, end_s))
        if fb > fa:
            pitch_cont[fa:fb] = float(midi_val)
            voiced[fa:fb] = 1.0

    # Mark transition frames around phrase boundaries as ignore for pitch loss.
    trans = np.zeros(n_frames, dtype=bool)
    for _, start_s, end_s in midi_phrases:
        for edge in (start_s, end_s):
            idx = int(round(edge * sample_rate / hop))
            trans[max(0, idx - 1) : min(n_frames, idx + 2)] = True
    pitch_cont[trans] = np.nan
    return samples.astype(np.float32), pitch_cont, voiced


def collect_user_humming_examples(
    config: TrainingConfig,
    recording_dirs: list[Path],
) -> list[AdaptationExample]:
    """Extract high-confidence PESTO+YIN consensus targets from real recordings."""
    decoder = FfmpegAudioDecoder()
    seen_hashes: set[str] = set()
    # 4f993c1f and d588047f represent the same clip encoded as wav/webm.
    skip_prefixes = {"d588047f"}
    examples: list[AdaptationExample] = []

    audio_paths: list[Path] = []
    for root in recording_dirs:
        if root.is_dir():
            audio_paths.extend(sorted(root.glob("*/input.*")))

    for path in audio_paths:
        prefix = path.parent.name[:8]
        if prefix in skip_prefixes:
            continue
        raw_bytes = path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()[:12]
        if sha in seen_hashes:
            continue
        seen_hashes.add(sha)

        audio = decoder.decode(raw_bytes, path.name)
        samples = normalize_quiet_humming(
            np.asarray(audio.samples, dtype=np.float32), audio.sample_rate
        )
        features = log_mel_spectrogram(samples, config)
        n_frames = len(features)
        rms = centered_rms(samples, n_frames, config.hop_length, config.n_fft)
        yin_m, yin_c, pesto_m, pesto_c = extract_normalized_acoustic_tracks(
            samples, audio.sample_rate, n_frames, config, device="cpu"
        )
        t_off = estimate_tuning_offset(pesto_m, pesto_c, yin_m, yin_c)
        ac_midi = 0.55 * pesto_m + 0.45 * yin_m - t_off

        confident_voiced = (
            np.isfinite(pesto_m)
            & np.isfinite(yin_m)
            & (pesto_c >= 0.68)
            & (yin_c >= 0.78)
            & (np.abs(pesto_m - yin_m) <= 0.85)
            & (rms >= 0.003)
            & (ac_midi >= config.midi_min)
            & (ac_midi <= config.midi_max)
        )
        confident_unvoiced = (
            (pesto_c < 0.25)
            & (yin_c < 0.35)
            & (rms < 0.002)
        )

        if int(np.sum(confident_voiced)) < 20:
            continue

        pitch_cont = np.where(confident_voiced, ac_midi, np.nan).astype(np.float32)
        voiced_target = np.full(n_frames, -1.0, dtype=np.float32)
        voiced_target[confident_voiced] = 1.0
        voiced_target[confident_unvoiced] = 0.0

        examples.append(
            AdaptationExample(
                name=f"user_{path.parent.name[:12]}",
                features=features,
                pitch_cont=pitch_cont,
                voiced_target=voiced_target,
                is_anchor=False,
            )
        )
    return examples


def generate_synthetic_examples(
    config: TrainingConfig,
    seed: int = 20261115,
    low_mid_count: int = 28,
    high_anchor_count: int = 28,
) -> list[AdaptationExample]:
    """Generate multi-register synthetic humming and high-register teacher anchors."""
    rng = np.random.default_rng(seed)
    examples: list[AdaptationExample] = []

    scales = [
        [0, 2, 4, 5, 7, 9, 11, 12],
        [0, 2, 3, 5, 7, 8, 10, 12],
        [0, 2, 4, 7, 9, 12],
    ]

    for idx in range(low_mid_count):
        base = int(rng.integers(38, 52))
        scale = scales[idx % len(scales)]
        phrases: list[tuple[float, float, float]] = []
        t = float(rng.uniform(0.15, 0.35))
        while t < 5.1:
            note = float(base + scale[int(rng.integers(0, len(scale)))])
            dur = float(rng.uniform(0.22, 0.58))
            gap = float(rng.choice([0.0, 0.04, 0.10, 0.22]))
            if t + dur > 5.75:
                break
            phrases.append((note, t, t + dur))
            t += dur + gap
        formant = float(rng.uniform(380.0, 720.0))
        samples, p_cont, v_targ = synthesize_formant_humming(
            phrases,
            6.0,
            config.sample_rate,
            rng,
            vibrato_depth=float(rng.uniform(0.06, 0.18)),
            formant_hz=formant,
            noise_level=float(rng.uniform(0.0005, 0.003)),
        )
        samples = normalize_quiet_humming(samples, config.sample_rate)
        feats = log_mel_spectrogram(samples, config)
        n = len(feats)
        examples.append(
            AdaptationExample(
                name=f"synth_low_{idx}",
                features=feats,
                pitch_cont=p_cont[:n],
                voiced_target=v_targ[:n],
                is_anchor=False,
            )
        )

    for idx in range(high_anchor_count):
        base = int(rng.integers(58, 74))
        scale = scales[idx % len(scales)]
        phrases = []
        t = float(rng.uniform(0.15, 0.35))
        while t < 5.1:
            note = float(base + scale[int(rng.integers(0, len(scale)))])
            dur = float(rng.uniform(0.22, 0.58))
            gap = float(rng.choice([0.02, 0.08, 0.20]))
            if t + dur > 5.75:
                break
            phrases.append((note, t, t + dur))
            t += dur + gap
        # Keep pure noise anchor on some examples to lock false-positive floor.
        if idx % 7 == 6:
            samples = rng.normal(0.0, 0.005, size=round(6.0 * config.sample_rate)).astype(np.float32)
            p_cont = np.full(1 + round(6.0 * config.sample_rate) // config.hop_length, np.nan, dtype=np.float32)
            v_targ = np.zeros_like(p_cont)
        else:
            samples, p_cont, v_targ = synthesize_formant_humming(
                phrases,
                6.0,
                config.sample_rate,
                rng,
                vibrato_depth=float(rng.uniform(0.05, 0.15)),
                formant_hz=float(rng.uniform(600.0, 1150.0)),
                noise_level=float(rng.uniform(0.0005, 0.004)),
            )
        feats = log_mel_spectrogram(samples, config)
        n = len(feats)
        examples.append(
            AdaptationExample(
                name=f"synth_anchor_{idx}",
                features=feats,
                pitch_cont=p_cont[:n],
                voiced_target=v_targ[:n],
                is_anchor=True,
            )
        )

    return examples


def _pad_and_shift_batch(
    batch_examples: list[AdaptationExample],
    shifts: list[int],
    config: TrainingConfig,
    device: str,
    rng: np.random.Generator,
    apply_specaug: bool,
) -> dict[str, Any]:
    max_len = max(len(ex.features) for ex in batch_examples)
    b = len(batch_examples)
    feats = torch.zeros(b, max_len, config.n_mels, dtype=torch.float32, device=device)
    pitch_cont = torch.full((b, max_len), float("nan"), dtype=torch.float32, device=device)
    voiced = torch.full((b, max_len), -1.0, dtype=torch.float32, device=device)
    lengths = torch.zeros(b, dtype=torch.long, device=device)
    is_anchor = torch.zeros(b, dtype=torch.bool, device=device)

    for row, (ex, shift) in enumerate(zip(batch_examples, shifts)):
        t_len = len(ex.features)
        lengths[row] = t_len
        is_anchor[row] = ex.is_anchor
        x = torch.from_numpy(ex.features).unsqueeze(0).to(device)
        if shift != 0:
            x = _pitch_shift_features(x, shift, config)
        if apply_specaug:
            x = (x + 0.008 * torch.randn_like(x)).clamp(0.0, 1.0)
            if rng.random() < 0.55 and config.n_mels > 8:
                width = int(rng.integers(1, 7))
                start = int(rng.integers(0, config.n_mels - width + 1))
                x[:, :, start : start + width] = 0.0
            if rng.random() < 0.55 and t_len > 24:
                width = int(rng.integers(1, 16))
                start = int(rng.integers(0, t_len - width + 1))
                x[:, start : start + width] = 0.0
        feats[row, :t_len] = x[0]

        p_arr = ex.pitch_cont + float(shift)
        p_t = torch.from_numpy(p_arr).to(device)
        out_of_range = (p_t < config.midi_min) | (p_t > config.midi_max)
        p_t = torch.where(out_of_range, torch.full_like(p_t, float("nan")), p_t)
        pitch_cont[row, :t_len] = p_t
        voiced[row, :t_len] = torch.from_numpy(ex.voiced_target).to(device)

    return {
        "features": feats,
        "pitch_cont": pitch_cont,
        "voiced": voiced,
        "lengths": lengths,
        "is_anchor": is_anchor,
    }


def _evaluate_raw_user_accuracy(
    model: torch.nn.Module,
    examples: list[AdaptationExample],
    config: TrainingConfig,
    device: str,
) -> dict[str, float]:
    model.eval()
    total = 0
    exact = 0
    chroma = 0
    octave_err = 0
    voiced_hit = 0
    with torch.inference_mode():
        for ex in examples:
            if not ex.name.startswith("user_"):
                continue
            x = torch.from_numpy(ex.features).unsqueeze(0).to(device)
            p_log, v_log, _ = model(x)
            pred_m = p_log[0].argmax(dim=-1).cpu().numpy() + config.midi_min
            pred_v = torch.sigmoid(v_log[0]).cpu().numpy() >= 0.4
            valid = np.isfinite(ex.pitch_cont) & (ex.voiced_target >= 0.5)
            targ_m = np.rint(np.nan_to_num(ex.pitch_cont, nan=60.0)).astype(int)
            n = int(np.sum(valid))
            total += n
            exact += int(np.sum(valid & (pred_m == targ_m)))
            same_c = (pred_m % 12) == (targ_m % 12)
            chroma += int(np.sum(valid & same_c))
            octave_err += int(np.sum(valid & same_c & (pred_m != targ_m)))
            voiced_hit += int(np.sum(valid & pred_v))
    return {
        "frames": float(total),
        "exactAcc": exact / max(1, total),
        "chromaAcc": chroma / max(1, total),
        "octaveErr": octave_err / max(1, total),
        "voicingRecall": voiced_hit / max(1, total),
    }


def _forward_heads(model: torch.nn.Module, hidden_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    hidden_3d = hidden_2d.unsqueeze(0)
    pitch_logits = (
        model.pitch_head(hidden_3d)
        + model.chroma_head(hidden_3d)[..., model.pitch_chroma]
        + model.octave_head(hidden_3d)[..., model.pitch_octave]
    )
    voicing_logits = model.voicing_head(hidden_3d).squeeze(-1)
    return pitch_logits[0], voicing_logits[0]


def calibrate_low_heads_subspace(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    user_examples: list[AdaptationExample],
    anchor_pool: list[AdaptationExample],
    config: TrainingConfig,
    device: str,
    steps: int = 250,
    learning_rate: float = 1.8e-3,
    low_midi_boundary: float = 49.5,
) -> None:
    """Refine low-register (< 50 MIDI) pitch and voicing heads while locking higher/unvoiced logits."""
    with torch.no_grad():
        student.voicing_head.weight.copy_(
            0.50 * teacher.voicing_head.weight + 0.50 * student.voicing_head.weight
        )
        student.voicing_head.bias.copy_(
            0.80 * teacher.voicing_head.bias + 0.20 * student.voicing_head.bias
        )

    student.eval()
    captured: list[torch.Tensor] = []
    hook = student.post.register_forward_hook(lambda _m, _inp, out: captured.append(out[0].detach()))
    try:
        def _extract_hidden(items: list[AdaptationExample]) -> list[torch.Tensor]:
            out_list: list[torch.Tensor] = []
            for ex in items:
                captured.clear()
                with torch.inference_mode():
                    student(torch.from_numpy(ex.features).unsqueeze(0).to(device))
                out_list.append(captured[0])
            return out_list

        user_hidden = _extract_hidden(user_examples)
        anchor_hidden = _extract_hidden(anchor_pool)
    finally:
        hook.remove()

    h_49_list: list[torch.Tensor] = []
    p_49_list: list[torch.Tensor] = []
    h_pres_list: list[torch.Tensor] = list(anchor_hidden)
    for ex, hidden in zip(user_examples, user_hidden):
        low_voiced = np.isfinite(ex.pitch_cont) & (ex.voiced_target >= 0.5) & (ex.pitch_cont < low_midi_boundary)
        pres_mask = (
            (np.isfinite(ex.pitch_cont) & (ex.voiced_target >= 0.5) & (ex.pitch_cont >= low_midi_boundary))
            | (ex.voiced_target == 0.0)
        )
        if np.any(low_voiced):
            h_49_list.append(hidden[low_voiced])
            p_49_list.append(torch.from_numpy(ex.pitch_cont[low_voiced]).to(device))
        if np.any(pres_mask):
            h_pres_list.append(hidden[pres_mask])

    if not h_49_list or not h_pres_list:
        return

    h_49 = torch.cat(h_49_list, dim=0)
    p_49 = torch.cat(p_49_list, dim=0)
    h_pres = torch.cat(h_pres_list, dim=0)

    with torch.no_grad():
        init_pl_pres, init_vl_pres = _forward_heads(student, h_pres)
        w_p0 = student.pitch_head.weight.detach().clone()
        w_v0 = student.voicing_head.weight.detach().clone()

    for param in student.parameters():
        param.requires_grad_(False)
    student.pitch_head.weight.requires_grad_(True)
    student.pitch_head.bias.requires_grad_(True)
    student.voicing_head.weight.requires_grad_(True)

    opt = torch.optim.AdamW(
        [student.pitch_head.weight, student.pitch_head.bias, student.voicing_head.weight],
        lr=learning_rate,
        weight_decay=0.0,
    )
    soft_49 = gaussian_pitch_targets(
        p_49.unsqueeze(0),
        torch.ones((1, len(p_49)), dtype=torch.bool, device=device),
        config.midi_min,
        config.pitch_classes,
        sigma=0.30,
    )[0]
    low_cutoff_idx = max(0, min(config.pitch_classes, int(math.ceil(low_midi_boundary)) - config.midi_min))

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        pl_49, vl_49 = _forward_heads(student, h_49)
        pl_pres, vl_pres = _forward_heads(student, h_pres)
        loss_p = -(soft_49 * F.log_softmax(pl_49, dim=-1)).sum(dim=-1).mean()
        loss_v = F.binary_cross_entropy_with_logits(vl_49, torch.ones_like(vl_49))
        loss_anch_p = (pl_pres - init_pl_pres).square().mean()
        loss_anch_v = (vl_pres - init_vl_pres).square().mean()
        loss_reg = (student.pitch_head.weight - w_p0).square().sum() + (student.voicing_head.weight - w_v0).square().sum()
        loss = loss_p + 0.6 * loss_v + 60.0 * loss_anch_p + 25.0 * loss_anch_v + 0.003 * loss_reg
        loss.backward()
        if student.pitch_head.weight.grad is not None and low_cutoff_idx < config.pitch_classes:
            student.pitch_head.weight.grad[low_cutoff_idx:] = 0.0
        if student.pitch_head.bias.grad is not None and low_cutoff_idx < config.pitch_classes:
            student.pitch_head.bias.grad[low_cutoff_idx:] = 0.0
        opt.step()


def adapt_vocal_weights(
    source_checkpoint: str | Path,
    output_checkpoint: str | Path,
    recording_dirs: list[Path],
    steps: int = 240,
    batch_size: int = 8,
    learning_rate: float = 3.5e-4,
    high_midi_cutoff: int = 59,
    requested_device: str = "auto",
    stage1_checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    """Fine-tune VocalTranscriberV4 weights on user low/mid humming + high-register anchors."""
    source_path = Path(source_checkpoint).resolve()
    dest_path = Path(output_checkpoint).resolve()
    checkpoint = torch.load(source_path, map_location="cpu", weights_only=True)
    config = TrainingConfig(**checkpoint["config"])
    device = select_device(requested_device)

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    rng = np.random.default_rng(config.seed)

    student = build_vocal_model(config).to(device)
    if stage1_checkpoint is not None:
        s1_ckpt = torch.load(Path(stage1_checkpoint).resolve(), map_location="cpu", weights_only=True)
        student.load_state_dict(s1_ckpt["modelState"])
    else:
        student.load_state_dict(checkpoint["modelState"])
    teacher = build_vocal_model(config).to(device)
    teacher.load_state_dict(checkpoint["modelState"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Freeze lower encoder & onset head; train upper temporal blocks + pitch/voicing heads.
    for name, p in student.named_parameters():
        trainable = any(name == pref or name.startswith(f"{pref}.") for pref in _TRAINABLE_PREFIXES)
        p.requires_grad_(trainable)

    initial_params = {
        name: p.detach().clone()
        for name, p in student.named_parameters()
        if p.requires_grad
    }

    # Preserve pitch_head rows >= high_midi_cutoff untouched.
    high_start_idx = high_midi_cutoff - config.midi_min
    high_row_mask = torch.zeros(config.pitch_classes, dtype=torch.bool, device=device)
    if 0 <= high_start_idx < config.pitch_classes:
        high_row_mask[high_start_idx:] = True

    user_examples = collect_user_humming_examples(config, recording_dirs)
    synth_examples = generate_synthetic_examples(config)
    low_mid_pool = user_examples + [e for e in synth_examples if not e.is_anchor]
    anchor_pool = [e for e in synth_examples if e.is_anchor]

    before_metrics = _evaluate_raw_user_accuracy(teacher, user_examples, config, device)
    print(f"[adaptation] user examples={len(user_examples)}, synth low/mid={len(low_mid_pool)-len(user_examples)}, anchors={len(anchor_pool)}")
    print(f"[adaptation] BEFORE raw user metrics: {before_metrics}")

    run_steps = 0 if stage1_checkpoint is not None else steps
    optimizer = torch.optim.AdamW(
        [p for p in student.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, run_steps), eta_min=learning_rate * 0.15)
    shift_choices = (-4, -3, -2, -1, 0, 0, 1, 2, 3, 4)

    for step in range(1, run_steps + 1):
        # Keep BatchNorm statistics fixed to preserve pre-trained calibration.
        student.eval()
        for module_name, module in student.named_modules():
            if isinstance(module, torch.nn.Dropout) and any(
                module_name.startswith(pref) for pref in _TRAINABLE_PREFIXES
            ):
                module.train()

        # Balanced batch: 4 augmented user clips, 2 synth low/mid clips, 2 high-register anchors.
        chosen: list[AdaptationExample] = []
        shifts: list[int] = []
        user_pick = rng.choice(len(user_examples), size=min(4, batch_size), replace=True)
        for u_i in user_pick:
            chosen.append(user_examples[int(u_i)])
            shifts.append(int(rng.choice(shift_choices)))

        low_only = [e for e in synth_examples if not e.is_anchor]
        synth_pick = rng.choice(len(low_only), size=2, replace=True)
        for s_i in synth_pick:
            chosen.append(low_only[int(s_i)])
            shifts.append(int(rng.choice((-2, 0, 2))))

        anch_pick = rng.choice(len(anchor_pool), size=max(1, batch_size - len(chosen)), replace=True)
        for a_i in anch_pick:
            chosen.append(anchor_pool[int(a_i)])
            shifts.append(0)

        batch = _pad_and_shift_batch(chosen, shifts, config, device, rng, apply_specaug=True)
        optimizer.zero_grad(set_to_none=True)

        p_logits, v_logits, _ = student(batch["features"])
        with torch.no_grad():
            t_p_logits, t_v_logits, _ = teacher(batch["features"])

        t_pos = torch.arange(p_logits.shape[1], device=device).unsqueeze(0)
        seq_mask = t_pos < batch["lengths"].unsqueeze(1)
        is_anchor = batch["is_anchor"].unsqueeze(1) & seq_mask
        is_sup = (~batch["is_anchor"]).unsqueeze(1) & seq_mask

        pitch_cont = batch["pitch_cont"]
        valid_pitch = is_sup & torch.isfinite(pitch_cont)
        # Focus pitch updates below high_midi_cutoff; preserve >= high_midi_cutoff via teacher KL.
        low_mid_pitch = valid_pitch & (pitch_cont < float(high_midi_cutoff))
        teacher_top = t_p_logits.argmax(dim=-1) + config.midi_min
        kl_preserve_mask = (
            is_anchor
            | (valid_pitch & (pitch_cont >= float(high_midi_cutoff)))
            | (seq_mask & (~valid_pitch) & (batch["voiced"] < 0.0) & (teacher_top >= high_midi_cutoff))
        )

        loss = p_logits.sum() * 0.0

        # 1. Soft Gaussian pitch CE + chroma/octave auxiliary losses on low/mid targets
        if torch.any(low_mid_pitch):
            soft_targets = gaussian_pitch_targets(
                torch.nan_to_num(pitch_cont, nan=60.0),
                low_mid_pitch,
                config.midi_min,
                config.pitch_classes,
                sigma=0.40,
            )
            log_probs = F.log_softmax(p_logits, dim=-1)
            ce_per_frame = -(soft_targets * log_probs).sum(dim=-1)
            pitch_loss = (ce_per_frame * low_mid_pitch).sum() / low_mid_pitch.sum().clamp_min(1)
            loss = loss + 1.5 * pitch_loss

            # Hard rounded target for auxiliary chroma and octave factorization
            hard_idx = torch.where(
                low_mid_pitch,
                torch.round(torch.nan_to_num(pitch_cont, nan=60.0)).long().clamp(config.midi_min, config.midi_max) - config.midi_min,
                torch.full_like(batch["lengths"].unsqueeze(1).expand_as(low_mid_pitch), -100, dtype=torch.long),
            )
            chroma_t = torch.where(low_mid_pitch, (hard_idx + config.midi_min) % 12, torch.full_like(hard_idx, -100))
            chroma_l = _aggregate_pitch_logits(p_logits, config, "chroma")
            loss = loss + 0.5 * F.cross_entropy(chroma_l.reshape(-1, 12), chroma_t.reshape(-1))

            min_oct = config.midi_min // 12
            oct_t = torch.where(low_mid_pitch, (hard_idx + config.midi_min) // 12 - min_oct, torch.full_like(hard_idx, -100))
            oct_l = _aggregate_pitch_logits(p_logits, config, "octave")
            loss = loss + 0.8 * F.cross_entropy(oct_l.reshape(-1, oct_l.shape[-1]), oct_t.reshape(-1))

        # 2. Voicing supervision on confirmed voiced/unvoiced low/mid frames
        valid_voiced = is_sup & (batch["voiced"] >= 0.0)
        if torch.any(valid_voiced):
            v_target = torch.where(valid_voiced, batch["voiced"], torch.zeros_like(batch["voiced"]))
            v_bce = F.binary_cross_entropy_with_logits(v_logits, v_target, reduction="none")
            v_weights = torch.where(v_target >= 0.5, torch.full_like(v_bce, 1.4), torch.full_like(v_bce, 1.0))
            v_loss = (v_bce * v_weights * valid_voiced).sum() / valid_voiced.sum().clamp_min(1)
            loss = loss + 0.85 * v_loss

        # 3. High-register KL distillation to teacher
        if torch.any(kl_preserve_mask):
            temp = 2.0
            kl = F.kl_div(
                F.log_softmax(p_logits / temp, dim=-1),
                F.softmax(t_p_logits / temp, dim=-1),
                reduction="none",
            ).sum(dim=-1)
            kl_loss = (kl * kl_preserve_mask).sum() / kl_preserve_mask.sum().clamp_min(1) * (temp**2)
            v_anch_loss = F.binary_cross_entropy_with_logits(
                v_logits,
                torch.sigmoid(t_v_logits),
                reduction="none",
            )
            v_anch = (v_anch_loss * kl_preserve_mask).sum() / kl_preserve_mask.sum().clamp_min(1)
            loss = loss + 3.0 * kl_loss + 1.5 * v_anch

        # 4. Elastic weight anchoring toward teacher initialization
        anchor_reg = p_logits.sum() * 0.0
        for name, param in student.named_parameters():
            if param.requires_grad:
                anchor_reg = anchor_reg + (param - initial_params[name]).square().sum()
        loss = loss + 0.015 * anchor_reg

        loss.backward()
        if student.pitch_head.weight.grad is not None:
            student.pitch_head.weight.grad[high_row_mask] = 0.0
        if student.pitch_head.bias.grad is not None:
            student.pitch_head.bias.grad[high_row_mask] = 0.0

        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=3.0)
        optimizer.step()
        scheduler.step()

        if step % 60 == 0 or step == run_steps:
            metrics = _evaluate_raw_user_accuracy(student, user_examples, config, device)
            print(f"[adaptation] step {step:3d}/{run_steps} loss={float(loss.detach().cpu()):.4f} user={metrics}", flush=True)

    calibrate_low_heads_subspace(
        student=student,
        teacher=teacher,
        user_examples=user_examples,
        anchor_pool=anchor_pool,
        config=config,
        device=device,
    )
    after_metrics = _evaluate_raw_user_accuracy(student, user_examples, config, device)
    print(f"[adaptation] AFTER subspace calibration: {after_metrics}", flush=True)
    updated_checkpoint = dict(checkpoint)
    updated_checkpoint["modelState"] = {k: v.cpu() for k, v in student.state_dict().items()}
    updated_checkpoint["adaptation"] = {
        "sourceSha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "steps": steps,
        "highMidiCutoff": high_midi_cutoff,
        "trainablePrefixes": list(_TRAINABLE_PREFIXES),
        "stage1Checkpoint": str(stage1_checkpoint) if stage1_checkpoint is not None else None,
        "beforeUserMetrics": before_metrics,
        "afterUserMetrics": after_metrics,
    }
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(updated_checkpoint, dest_path)
    return {"before": before_metrics, "after": after_metrics, "checkpoint": str(dest_path)}


if __name__ == "__main__":
    s1_default = Path("/tmp/narackrock-qa.Kf8sSJ/adapt_t4_light.pt")
    summary = adapt_vocal_weights(
        source_checkpoint="/Users/kimmingun/narackrock/outputs/hti-test/backup-stage-4/vocal-v4-final.orig.pt",
        output_checkpoint="/Users/kimmingun/narackrock/hti-server/artifacts/checkpoints/humtrans-max-v4-factorized/vocal-v4-final.pt",
        recording_dirs=[
            Path("/Users/kimmingun/narackrock/outputs/hti-test/recordings"),
            Path("/Users/kimmingun/narackrock/outputs/hti-test/recording-review/recordings"),
        ],
        stage1_checkpoint=s1_default if s1_default.is_file() else None,
    )
    print("Adaptation complete:", summary)
