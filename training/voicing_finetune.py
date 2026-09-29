from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from training.config import TrainingConfig
from training.dataset import build_dataloader
from training.engine import select_device
from training.model import build_vocal_model


def _torch():
    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for voicing fine-tuning") from exc
    return torch, functional


def _move_batch(batch: dict[str, Any], device: str) -> dict[str, Any]:
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in batch.items()
    }


def _hard_negative_loss(
    logits: Any,
    target: Any,
    lengths: Any,
    negative_weight: float,
    hard_negative_weight: float,
) -> Any:
    torch, functional = _torch()
    positions = torch.arange(logits.shape[1], device=logits.device).unsqueeze(0)
    mask = positions < lengths.unsqueeze(1)
    base = functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    confidence = torch.sigmoid(logits.detach()).square()
    negative_scale = negative_weight * (1.0 + hard_negative_weight * confidence)
    weights = torch.where(target >= 0.5, torch.ones_like(target), negative_scale)
    return (base * weights * mask).sum() / mask.sum().clamp_min(1)


def _validation_metrics(model: Any, loader: Any, device: str) -> dict[str, float]:
    torch, _ = _torch()
    probabilities: list[np.ndarray] = []
    predicted_pitch: list[np.ndarray] = []
    reference_pitch: list[np.ndarray] = []
    reference_voiced: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for source in loader:
            batch = _move_batch(source, device)
            pitch_logits, voicing_logits, _ = model(batch["features"])
            for row, length in enumerate(batch["lengths"].tolist()):
                probabilities.append(
                    torch.sigmoid(voicing_logits[row, :length]).cpu().numpy()
                )
                predicted_pitch.append(
                    pitch_logits[row, :length].argmax(dim=-1).cpu().numpy()
                )
                reference_pitch.append(batch["pitch"][row, :length].cpu().numpy())
                reference_voiced.append(
                    (batch["voiced"][row, :length] >= 0.5).cpu().numpy()
                )

    probability = np.concatenate(probabilities)
    predicted = np.concatenate(predicted_pitch)
    reference = np.concatenate(reference_pitch)
    voiced = np.concatenate(reference_voiced).astype(bool)
    best: dict[str, float] | None = None
    for threshold in np.arange(0.05, 0.951, 0.025):
        decoded = probability >= threshold
        true_positive = int((decoded & voiced).sum())
        false_positive = int((decoded & ~voiced).sum())
        false_negative = int((~decoded & voiced).sum())
        true_negative = int((~decoded & ~voiced).sum())
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        f1 = 2.0 * precision * recall / max(1e-12, precision + recall)
        overall = (
            int((decoded & voiced & (predicted == reference)).sum()) + true_negative
        ) / len(voiced)
        candidate = {
            "threshold": float(threshold),
            "voicingPrecision": float(precision),
            "voicingRecall": float(recall),
            "voicingF1": float(f1),
            "overallAccuracy": float(overall),
            "falsePositiveRate": float(false_positive / max(1, int((~voiced).sum()))),
        }
        if recall < 0.85:
            continue
        score = (overall, f1, precision)
        if best is None or score > (
            best["overallAccuracy"],
            best["voicingF1"],
            best["voicingPrecision"],
        ):
            best = candidate
    if best is None:
        raise RuntimeError("no validation threshold retained at least 85% voicing recall")
    return best


def fine_tune_voicing_head(
    checkpoint_path: str | Path,
    index_path: str | Path,
    output_dir: str | Path,
    epochs: int = 8,
    learning_rate: float = 1e-3,
    negative_weight: float = 3.0,
    hard_negative_weight: float = 2.0,
    requested_device: str = "auto",
) -> Path:
    if epochs <= 0 or learning_rate <= 0:
        raise ValueError("epochs and learning rate must be positive")
    if negative_weight <= 0 or hard_negative_weight < 0:
        raise ValueError("invalid voicing loss weights")

    torch, _ = _torch()
    checkpoint_file = Path(checkpoint_path).resolve()
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    config = TrainingConfig(**checkpoint["config"])
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = select_device(requested_device)
    model = build_vocal_model(config).to(device)
    model.load_state_dict(checkpoint["modelState"])
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.voicing_head.parameters():
        parameter.requires_grad = True

    train_loader = build_dataloader(index_path, "train", config, shuffle=True)
    validation_loader = build_dataloader(index_path, "validation", config, shuffle=False)
    optimizer = torch.optim.AdamW(
        model.voicing_head.parameters(), lr=learning_rate, weight_decay=0.0
    )
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    best_path = destination / "vocal-v3-voicing-best.pt"
    best_score = -1.0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        # Keep BatchNorm statistics and dropout in the frozen backbone unchanged.
        model.eval()
        model.voicing_head.train()
        losses: list[float] = []
        for source in train_loader:
            batch = _move_batch(source, device)
            optimizer.zero_grad(set_to_none=True)
            _, voicing_logits, _ = model(batch["features"])
            loss = _hard_negative_loss(
                voicing_logits,
                batch["voiced"],
                batch["lengths"],
                negative_weight,
                hard_negative_weight,
            )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        validation = _validation_metrics(model, validation_loader, device)
        record = {
            "epoch": epoch,
            "trainVoicingLoss": float(np.mean(losses)),
            "validation": validation,
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        score = validation["overallAccuracy"] + 0.1 * validation["voicingF1"]
        if score > best_score:
            best_score = score
            result = dict(checkpoint)
            result["modelState"] = model.state_dict()
            result["config"] = replace(
                config, voicing_threshold=validation["threshold"]
            ).as_dict()
            result["voicingFineTune"] = {
                "sourceCheckpoint": str(checkpoint_file),
                "epoch": epoch,
                "negativeWeight": negative_weight,
                "hardNegativeWeight": hard_negative_weight,
                "validation": validation,
            }
            torch.save(result, best_path)

    (destination / "voicing-history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return best_path
