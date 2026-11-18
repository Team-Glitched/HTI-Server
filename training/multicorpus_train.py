"""Train and calibrate a multi-corpus key/register-balanced VocalTranscriberV4 checkpoint."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from training.config import TrainingConfig
from training.engine import _aggregate_pitch_logits, _pitch_shift_features, select_device
from training.features import log_mel_spectrogram
from training.model import build_vocal_model
from training.vocal_adaptation import gaussian_pitch_targets, synthesize_formant_humming

_UNFROZEN_PREFIXES = (
    "temporal.3",
    "temporal.4",
    "post",
    "pitch_head",
    "chroma_head",
    "octave_head",
    "voicing_head",
)


def _load_shard_clips(
    shard_path: Path,
    meta_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    if not shard_path.is_file():
        return []
    clips: list[dict[str, Any]] = []
    with np.load(shard_path) as data:
        feats = data["features"]
        pitch = data["pitch"]
        voiced = data["voiced"]
        pitch_cont = data["pitch_cont"] if "pitch_cont" in data else None
        offsets = data["offsets"]
        ids = data["ids"]
        for i, cid_raw in enumerate(ids):
            cid = str(cid_raw)
            a, b = int(offsets[i]), int(offsets[i + 1])
            if b - a < 16:
                continue
            meta = meta_by_id.get(cid, {})
            pc = (
                pitch_cont[a:b].astype(np.float32)
                if pitch_cont is not None
                else np.where(pitch[a:b] >= 0, pitch[a:b].astype(np.float32) + 36.0, np.nan).astype(np.float32)
            )
            clips.append(
                {
                    "id": cid,
                    "features": feats[a:b],
                    "pitch": pitch[a:b],
                    "voiced": voiced[a:b],
                    "pitch_cont": pc,
                    "weight": float(meta.get("samplingWeight", 1.0)),
                    "medianMidi": float(meta.get("medianMidi", 55.0)),
                    "dataset": str(meta.get("dataset", shard_path.stem)),
                    "scoreLabeled": not str(meta.get("dataset", shard_path.stem)).lower().startswith("mir"),
                }
            )
    return clips


def _build_synthetic_anchors(config: TrainingConfig, seed: int = 20261117) -> list[dict[str, Any]]:
    """Create in-memory noise/silence negatives and extreme-register humming anchors."""
    rng = np.random.default_rng(seed)
    anchors: list[dict[str, Any]] = []
    sr = config.sample_rate
    scales = [[0, 2, 4, 5, 7, 9, 11], [0, 2, 3, 5, 7, 8, 10], [0, 2, 4, 7, 9]]

    # 80 varied silence, hum, pink-ish and broadband room-noise negative clips
    for i in range(80):
        dur = float(rng.uniform(2.5, 5.0))
        n_samp = round(dur * sr)
        amp = float(10.0 ** rng.uniform(-4.5, -1.7))
        if i % 4 == 0:
            wave = np.zeros(n_samp, dtype=np.float32)
        elif i % 4 == 1:
            wave = rng.normal(0.0, amp, size=n_samp).astype(np.float32)
        elif i % 4 == 2:
            white = rng.normal(0.0, 1.0, size=n_samp).astype(np.float64)
            pink = np.cumsum(white) * 0.03
            pink -= np.linspace(pink[0], pink[-1], n_samp)
            wave = (pink / max(float(np.std(pink)), 1e-6) * amp).astype(np.float32)
        else:
            t = np.arange(n_samp, dtype=np.float64) / sr
            wave = (amp * (0.6 * np.sin(2.0 * np.pi * 60.0 * t) + 0.4 * rng.normal(0.0, 1.0, n_samp))).astype(np.float32)
        feats = log_mel_spectrogram(wave, config).astype(np.float16)
        n_f = len(feats)
        anchors.append(
            {
                "id": f"anchor_neg_{i:03d}",
                "features": feats,
                "pitch": np.full(n_f, -100, dtype=np.int16),
                "voiced": np.zeros(n_f, dtype=np.uint8),
                "pitch_cont": np.full(n_f, np.nan, dtype=np.float32),
                "weight": 0.65,
                "medianMidi": 60.0,
                "dataset": "SynthNeg",
                "isNeg": True,
                "scoreLabeled": False,
            }
        )

    # 36 low/high register synthetic humming anchors covering extreme bounds (36..44, 70..82)
    for i in range(36):
        low = i < 20
        base = int(rng.integers(36, 44) if low else rng.integers(68, 76))
        sc = scales[i % len(scales)]
        phrases = []
        t_cur = float(rng.uniform(0.15, 0.35))
        while t_cur < 4.8:
            p = float(base + sc[int(rng.integers(0, len(sc)))])
            d = float(rng.uniform(0.22, 0.55))
            gap = float(rng.choice([0.02, 0.08, 0.20]))
            if t_cur + d > 5.4:
                break
            phrases.append((p, t_cur, t_cur + d))
            t_cur += d + gap
        wav, p_cont, v_targ = synthesize_formant_humming(
            phrases, 5.6, sr, rng,
            vibrato_depth=float(rng.uniform(0.05, 0.14)),
            formant_hz=float(rng.uniform(360.0, 560.0) if low else rng.uniform(750.0, 1150.0)),
            noise_level=float(rng.uniform(0.0005, 0.003)),
        )
        feats = log_mel_spectrogram(wav, config).astype(np.float16)
        n_f = len(feats)
        pc = p_cont[:n_f].astype(np.float32)
        p_int = np.where(np.isfinite(pc), np.rint(pc).astype(np.int64) - config.midi_min, -100)
        p_int = np.where((p_int >= 0) & (p_int < config.pitch_classes), p_int, -100).astype(np.int16)
        anchors.append(
            {
                "id": f"anchor_hum_{i:03d}",
                "features": feats,
                "pitch": p_int,
                "voiced": (v_targ[:n_f] > 0.5).astype(np.uint8),
                "pitch_cont": pc,
                "weight": 0.70,
                "medianMidi": float(base + 4),
                "dataset": "SynthAnchor",
                "scoreLabeled": True,
            }
        )
    return anchors


def _sample_batch(
    clips: list[dict[str, Any]],
    indices: np.ndarray,
    crop_frames: int,
    config: TrainingConfig,
    device: str,
    rng: np.random.Generator,
    *,
    augment: bool,
) -> dict[str, torch.Tensor]:
    b = len(indices)
    seqs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    max_len = 0
    for idx in indices:
        clip = clips[int(idx)]
        f = clip["features"].astype(np.float32)
        p = clip["pitch"].astype(np.int64)
        v = clip["voiced"].astype(np.float32)
        pc = clip["pitch_cont"].astype(np.float32)
        t_len = len(f)
        if augment and t_len > crop_frames:
            s0 = int(rng.integers(0, t_len - crop_frames + 1))
            f = f[s0 : s0 + crop_frames]
            p = p[s0 : s0 + crop_frames]
            v = v[s0 : s0 + crop_frames]
            pc = pc[s0 : s0 + crop_frames]
        seqs.append((f, p, v, pc))
        if len(f) > max_len:
            max_len = len(f)

    feats = torch.zeros(b, max_len, config.n_mels, dtype=torch.float32, device=device)
    pitch = torch.full((b, max_len), -100, dtype=torch.long, device=device)
    voiced = torch.zeros(b, max_len, dtype=torch.float32, device=device)
    pitch_cont = torch.full((b, max_len), float("nan"), dtype=torch.float32, device=device)
    lengths = torch.zeros(b, dtype=torch.long, device=device)

    for row, (f, p, v, pc) in enumerate(seqs):
        n = len(f)
        lengths[row] = n
        x = torch.from_numpy(f).unsqueeze(0).to(device)
        shift = 0
        if augment and rng.random() < 0.85:
            # Uniform key & register transposition while staying mostly inside [36, 84].
            med = float(clips[int(indices[row])].get("medianMidi", 56.0))
            lo_s = max(-6, int(round(39.0 - med)))
            hi_s = min(6, int(round(78.0 - med)))
            if lo_s <= hi_s:
                shift = int(rng.integers(lo_s, hi_s + 1))
                if shift != 0:
                    x = _pitch_shift_features(x, shift, config)
        if augment:
            x = (x + 0.008 * torch.randn_like(x)).clamp(0.0, 1.0)
            if rng.random() < 0.50:
                w = int(rng.integers(1, 7))
                a0 = int(rng.integers(0, config.n_mels - w + 1))
                x[:, :, a0 : a0 + w] = 0.0
            if rng.random() < 0.50 and n > 24:
                w = int(rng.integers(1, 15))
                a0 = int(rng.integers(0, n - w + 1))
                x[:, a0 : a0 + w] = 0.0
        feats[row, :n] = x[0]

        p_shifted = p + shift
        in_rng = (p >= 0) & (p_shifted >= 0) & (p_shifted < config.pitch_classes)
        p_t = torch.where(
            torch.from_numpy(in_rng).to(device),
            torch.from_numpy(p_shifted).to(device),
            torch.full((n,), -100, dtype=torch.long, device=device),
        )
        pitch[row, :n] = p_t

        pc_arr = pc + float(shift)
        pc_ok = np.isfinite(pc_arr) & (pc_arr >= config.midi_min) & (pc_arr <= config.midi_max)
        pitch_cont[row, :n] = torch.from_numpy(np.where(pc_ok, pc_arr, np.nan).astype(np.float32)).to(device)
        voiced[row, :n] = torch.from_numpy(v).to(device)

    return {
        "features": feats,
        "pitch": pitch,
        "voiced": voiced,
        "pitch_cont": pitch_cont,
        "lengths": lengths,
    }


def _evaluate_clips(
    model: torch.nn.Module,
    clips: list[dict[str, Any]],
    neg_clips: list[dict[str, Any]],
    config: TrainingConfig,
    device: str,
    voicing_threshold: float,
) -> dict[str, float]:
    model.eval()
    low_ok = low_tot = hi_ok = hi_tot = oct_err = 0
    v_tp = v_fp = v_tn = v_fn = 0

    with torch.inference_mode():
        for clip in clips:
            x = torch.from_numpy(clip["features"].astype(np.float32)).unsqueeze(0).to(device)
            p_log, v_log, _ = model(x)
            pred_p = p_log[0].argmax(dim=-1).cpu().numpy()
            pred_v = (torch.sigmoid(v_log[0]).cpu().numpy()) >= voicing_threshold

            ref_p = clip["pitch"].astype(np.int64)
            ref_v = clip["voiced"].astype(bool)
            n = min(len(pred_p), len(ref_p))
            pred_p, pred_v, ref_p, ref_v = pred_p[:n], pred_v[:n], ref_p[:n], ref_v[:n]

            valid = (ref_p >= 0) & ref_v
            if np.any(valid):
                abs_diff = np.abs(pred_p[valid] - ref_p[valid])
                chr_err = np.minimum((pred_p[valid] - ref_p[valid]) % 12, 12 - ((pred_p[valid] - ref_p[valid]) % 12))
                hits = int(np.sum(abs_diff <= 0))
                oct_e = int(np.sum((chr_err == 0) & (abs_diff >= 11)))
                tot = int(np.sum(valid))
                is_low = float(clip.get("medianMidi", 58.0)) < 54.0
                if is_low:
                    low_ok += hits
                    low_tot += tot
                else:
                    hi_ok += hits
                    hi_tot += tot
                oct_err += oct_e

            v_tp += int(np.sum(pred_v & ref_v))
            v_fp += int(np.sum(pred_v & ~ref_v))
            v_tn += int(np.sum(~pred_v & ~ref_v))
            v_fn += int(np.sum(~pred_v & ref_v))

        neg_fp = neg_tot = 0
        for nc in neg_clips:
            x = torch.from_numpy(nc["features"].astype(np.float32)).unsqueeze(0).to(device)
            _, v_log, _ = model(x)
            pv = (torch.sigmoid(v_log[0]).cpu().numpy()) >= voicing_threshold
            neg_fp += int(np.sum(pv))
            neg_tot += len(pv)

    low_acc = low_ok / max(1, low_tot)
    hi_acc = hi_ok / max(1, hi_tot)
    tot_v = low_tot + hi_tot
    all_acc = (low_ok + hi_ok) / max(1, tot_v)
    fpr = v_fp / max(1, v_fp + v_tn)
    neg_fpr = neg_fp / max(1, neg_tot)
    rec = v_tp / max(1, v_tp + v_fn)
    return {
        "lowPitchAcc": round(float(low_acc), 4),
        "highPitchAcc": round(float(hi_acc), 4),
        "balancedPitchAcc": round(float(0.5 * (low_acc + hi_acc)), 4),
        "overallPitchAcc": round(float(all_acc), 4),
        "octaveErrRate": round(float(oct_err / max(1, tot_v)), 4),
        "voicingRecall": round(float(rec), 4),
        "valFpr": round(float(fpr), 4),
        "synthNegFpr": round(float(neg_fpr), 4),
    }


def _train_step_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    config: TrainingConfig,
    anchor_params: list[tuple[torch.nn.Parameter, torch.Tensor]],
) -> torch.Tensor:
    pitch_logits, voicing_logits, _ = model(batch["features"])
    b, t_len, k = pitch_logits.shape
    pos = torch.arange(t_len, device=pitch_logits.device).unsqueeze(0)
    mask = pos < batch["lengths"].unsqueeze(1)

    cont = batch["pitch_cont"]
    valid_cont = torch.isfinite(cont) & mask & (cont >= config.midi_min) & (cont <= config.midi_max)
    hard_pitch = batch["pitch"]
    valid_hard = (hard_pitch >= 0) & mask

    pitch_loss = pitch_logits.sum() * 0.0
    if torch.any(valid_cont):
        soft_targets = gaussian_pitch_targets(
            torch.nan_to_num(cont, nan=float(config.midi_min)),
            valid_cont,
            config.midi_min,
            config.pitch_classes,
            sigma=0.38,
        )
        log_probs = F.log_softmax(pitch_logits, dim=-1)
        kl = -(soft_targets * log_probs).sum(dim=-1)
        kl_loss = kl[valid_cont].mean()
    else:
        kl_loss = pitch_logits.sum() * 0.0

    if torch.any(valid_hard):
        ce_loss = F.cross_entropy(
            pitch_logits.reshape(-1, k),
            hard_pitch.reshape(-1),
            ignore_index=-100,
            label_smoothing=0.05,
        )
        chroma_target = torch.where(
            valid_hard,
            (hard_pitch + config.midi_min) % 12,
            torch.full_like(hard_pitch, -100),
        )
        chroma_loss = F.cross_entropy(
            _aggregate_pitch_logits(pitch_logits, config, "chroma").reshape(-1, 12),
            chroma_target.reshape(-1),
            ignore_index=-100,
        )
        min_oct = config.midi_min // 12
        oct_target = torch.where(
            valid_hard,
            (hard_pitch + config.midi_min) // 12 - min_oct,
            torch.full_like(hard_pitch, -100),
        )
        oct_logits = _aggregate_pitch_logits(pitch_logits, config, "octave")
        oct_loss = F.cross_entropy(
            oct_logits.reshape(-1, oct_logits.shape[-1]),
            oct_target.reshape(-1),
            ignore_index=-100,
        )
        pitch_loss = 0.65 * kl_loss + 0.35 * ce_loss + 0.35 * chroma_loss + 0.45 * oct_loss
    else:
        pitch_loss = kl_loss

    v_loss_raw = F.binary_cross_entropy_with_logits(voicing_logits, batch["voiced"], reduction="none")
    v_w = torch.where(batch["voiced"] >= 0.5, 1.0, 2.5) * mask
    voicing_loss = (v_loss_raw * v_w).sum() / v_w.sum().clamp_min(1.0)

    anchor_loss = pitch_logits.sum() * 0.0
    for param, init_val in anchor_params:
        anchor_loss = anchor_loss + torch.mean((param - init_val).square())

    return pitch_loss + 0.50 * voicing_loss + 0.02 * anchor_loss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "artifacts/checkpoints/humtrans-max-v4-factorized/vocal-v4-final.pt",
    )
    parser.add_argument(
        "--external-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data/training/external",
    )
    parser.add_argument(
        "--output-checkpoint",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "artifacts/checkpoints/humtrans-multicorpus-v8/vocal-v4-multicorpus.pt",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "artifacts/reports/multicorpus-training-v8.json",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--crop-frames", type=int, default=384)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = select_device(args.device)
    ckpt = torch.load(args.base_checkpoint, map_location="cpu", weights_only=True)
    config = TrainingConfig(**ckpt["config"])
    ext_root = args.external_root.resolve()
    shards_dir = ext_root / "shards"

    meta_by_id: dict[str, dict[str, Any]] = {}
    for idx_name in ("train_index.jsonl", "val_index.jsonl", "unseen_test_index.jsonl"):
        p = ext_root / idx_name
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    meta_by_id[str(row["id"])] = row

    train_clips: list[dict[str, Any]] = []
    val_clips: list[dict[str, Any]] = []
    for corpus in ("mir_qbsh", "gtsinger", "humtrans"):
        train_clips.extend(_load_shard_clips(shards_dir / f"{corpus}_train.npz", meta_by_id))
        val_clips.extend(_load_shard_clips(shards_dir / f"{corpus}_val.npz", meta_by_id))

    if not train_clips or not val_clips:
        raise RuntimeError(f"Expected packed shards in {shards_dir}")

    anchors = _build_synthetic_anchors(config)
    neg_anchors = [a for a in anchors if a.get("isNeg")]
    val_negs = neg_anchors[:12]
    train_pool = train_clips + neg_anchors[12:] + [a for a in anchors if not a.get("isNeg")]

    weights = np.asarray([c["weight"] for c in train_pool], dtype=np.float64)
    probs = weights / np.sum(weights)

    model = build_vocal_model(config).to(device)
    model.load_state_dict(ckpt["modelState"])

    anchor_params: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    trainable: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if name.startswith(_UNFROZEN_PREFIXES):
            param.requires_grad_(True)
            trainable.append(param)
            anchor_params.append((param, param.detach().clone()))
        else:
            param.requires_grad_(False)

    base_v_thr = float(ckpt.get("sequenceDecoder", {}).get("voicingThreshold", config.voicing_threshold))
    base_metrics = _evaluate_clips(model, val_clips, val_negs, config, device, base_v_thr)
    print(f"[Base v4 on MultiCorpus Val] {base_metrics}", flush=True)

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = max(40, len(train_pool) // args.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * steps_per_epoch, eta_min=args.lr * 0.1
    )

    rng = np.random.default_rng(config.seed + 8)
    best_score = base_metrics["balancedPitchAcc"] - 0.5 * max(0.0, base_metrics["valFpr"] - 0.12)
    best_state = deepcopy(model.state_dict())
    best_metrics = dict(base_metrics)
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        model.encoder.eval()
        model.spectral_projection.eval()
        for blk_idx in (0, 1, 2):
            model.temporal[blk_idx].eval()
        losses: list[float] = []
        for _ in range(steps_per_epoch):
            chosen = rng.choice(len(train_pool), size=args.batch_size, replace=True, p=probs)
            batch = _sample_batch(
                train_pool, chosen, args.crop_frames, config, device, rng, augment=True
            )
            optimizer.zero_grad(set_to_none=True)
            loss = _train_step_loss(model, batch, config, anchor_params)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 2.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach().cpu()))

        val_m = _evaluate_clips(model, val_clips, val_negs, config, device, base_v_thr)
        score = val_m["balancedPitchAcc"] - 0.5 * max(0.0, val_m["valFpr"] - 0.12) - 0.5 * max(0.0, val_m["synthNegFpr"] - 0.03)
        rec_row = {"epoch": epoch, "loss": round(float(np.mean(losses)), 4), "score": round(score, 4), **val_m}
        history.append(rec_row)
        print(f"[Epoch {epoch:02d}/{args.epochs}] {rec_row}", flush=True)
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = dict(val_m)

    model.load_state_dict(best_state)
    out_payload = dict(ckpt)
    out_payload["modelState"] = best_state
    out_payload["multicorpusTraining"] = {
        "baseCheckpoint": str(args.base_checkpoint),
        "trainClips": len(train_clips),
        "valClips": len(val_clips),
        "epochs": args.epochs,
        "baseValMetrics": base_metrics,
        "bestValMetrics": best_metrics,
    }
    args.output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_payload, args.output_checkpoint)

    report = {
        "device": device,
        "baseCheckpoint": str(args.base_checkpoint),
        "outputCheckpoint": str(args.output_checkpoint),
        "trainCounts": {
            "total": len(train_clips),
            "MIR-QBSH": sum(1 for c in train_clips if c["dataset"] == "MIR-QBSH"),
            "GTSinger": sum(1 for c in train_clips if c["dataset"] == "GTSinger"),
            "HumTrans-OctFixed": sum(1 for c in train_clips if c["dataset"] == "HumTrans-OctFixed"),
        },
        "valCounts": len(val_clips),
        "baseValMetrics": base_metrics,
        "bestValMetrics": best_metrics,
        "history": history,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved multi-corpus checkpoint -> {args.output_checkpoint}", flush=True)


if __name__ == "__main__":
    main()
