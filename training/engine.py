from __future__ import annotations

import json
import random
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from training.config import TrainingConfig
from training.dataset import build_dataloader
from training.metrics import FrameMetricAccumulator
from training.model import build_vocal_model


def _torch():
    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as exc:
        raise RuntimeError("PyTorch is required; install the project with .[train]") from exc
    return torch, functional


def select_device(requested: str = "auto") -> str:
    torch, _ = _torch()
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _aggregate_pitch_logits(
    pitch_logits: Any, config: TrainingConfig, mode: str
) -> Any:
    torch, _ = _torch()
    absolute = torch.arange(
        config.midi_min, config.midi_max + 1, device=pitch_logits.device
    )
    if mode == "chroma":
        groups = range(12)
        selectors = [absolute % 12 == value for value in groups]
    elif mode == "octave":
        groups = range(config.midi_min // 12, config.midi_max // 12 + 1)
        selectors = [absolute // 12 == value for value in groups]
    else:
        raise ValueError(f"unsupported pitch aggregation: {mode}")
    return torch.stack(
        [torch.logsumexp(pitch_logits[..., selector], dim=-1) for selector in selectors],
        dim=-1,
    )


def _loss(
    outputs: tuple[Any, Any, Any],
    batch: dict[str, Any],
    config: TrainingConfig,
    pitch_class_weights: Any | None = None,
) -> Any:
    torch, functional = _torch()
    pitch_logits, voicing_logits, onset_logits = outputs
    max_length = pitch_logits.shape[1]
    positions = torch.arange(max_length, device=pitch_logits.device).unsqueeze(0)
    mask = positions < batch["lengths"].unsqueeze(1)
    valid_pitch = batch["pitch"] != -100
    if torch.any(valid_pitch):
        pitch_loss = functional.cross_entropy(
            pitch_logits.reshape(-1, pitch_logits.shape[-1]),
            batch["pitch"].reshape(-1),
            weight=pitch_class_weights,
            label_smoothing=config.pitch_label_smoothing,
        )
    else:
        pitch_loss = pitch_logits.sum() * 0.0
    voicing_loss = functional.binary_cross_entropy_with_logits(
        voicing_logits, batch["voiced"], reduction="none"
    )
    if config.model_version in {"v2", "v3"}:
        voicing_weights = torch.where(batch["voiced"] >= 0.5, 1.25, 1.0)
    else:
        voicing_weights = torch.where(batch["voiced"] >= 0.5, 1.0, 5.0)
    voicing_loss = voicing_loss * voicing_weights
    onset_loss = functional.binary_cross_entropy_with_logits(
        onset_logits,
        batch["onset"],
        reduction="none",
        pos_weight=torch.tensor(40.0, device=onset_logits.device),
    )
    normalizer = mask.sum().clamp_min(1)
    voicing_loss = (voicing_loss * mask).sum() / normalizer
    onset_loss = (onset_loss * mask).sum() / normalizer
    auxiliary = pitch_logits.sum() * 0.0
    if torch.any(valid_pitch) and config.chroma_loss_weight > 0:
        chroma_target = torch.where(
            valid_pitch,
            (batch["pitch"] + config.midi_min) % 12,
            torch.full_like(batch["pitch"], -100),
        )
        chroma_logits = _aggregate_pitch_logits(pitch_logits, config, "chroma")
        auxiliary = auxiliary + config.chroma_loss_weight * functional.cross_entropy(
            chroma_logits.reshape(-1, 12), chroma_target.reshape(-1)
        )
    if torch.any(valid_pitch) and config.octave_loss_weight > 0:
        minimum_octave = config.midi_min // 12
        octave_target = torch.where(
            valid_pitch,
            (batch["pitch"] + config.midi_min) // 12 - minimum_octave,
            torch.full_like(batch["pitch"], -100),
        )
        octave_logits = _aggregate_pitch_logits(pitch_logits, config, "octave")
        auxiliary = auxiliary + config.octave_loss_weight * functional.cross_entropy(
            octave_logits.reshape(-1, octave_logits.shape[-1]),
            octave_target.reshape(-1),
        )
    if torch.any(valid_pitch) and config.octave_margin_weight > 0:
        flat_logits = pitch_logits.reshape(-1, pitch_logits.shape[-1])
        flat_target = batch["pitch"].reshape(-1)
        valid_flat = flat_target != -100
        targets = flat_target[valid_flat]
        target_scores = flat_logits[valid_flat].gather(1, targets[:, None]).squeeze(1)
        wrong_octaves: list[Any] = []
        for shift in (-24, -12, 12, 24):
            candidate = targets + shift
            available = (candidate >= 0) & (candidate < config.pitch_classes)
            safe_candidate = candidate.clamp(0, config.pitch_classes - 1)
            score = flat_logits[valid_flat].gather(
                1, safe_candidate[:, None]
            ).squeeze(1)
            wrong_octaves.append(
                torch.where(available, score, torch.full_like(score, -torch.inf))
            )
        hardest_wrong = torch.stack(wrong_octaves, dim=1).amax(dim=1)
        has_wrong = torch.isfinite(hardest_wrong)
        if torch.any(has_wrong):
            margin_loss = functional.softplus(
                hardest_wrong[has_wrong]
                - target_scores[has_wrong]
                + config.octave_margin
            ).mean()
            auxiliary = auxiliary + config.octave_margin_weight * margin_loss
    voicing_coefficient = 0.35 if config.model_version in {"v2", "v3"} else 0.5
    return pitch_loss + auxiliary + voicing_coefficient * voicing_loss + 0.5 * onset_loss


def _distillation_loss(
    student_outputs: tuple[Any, Any, Any],
    teacher_outputs: tuple[Any, Any, Any],
    batch: dict[str, Any],
    config: TrainingConfig,
) -> Any:
    torch, functional = _torch()
    student_pitch = student_outputs[0]
    teacher_pitch = teacher_outputs[0].detach()
    temperature = config.distillation_temperature
    frame_count = student_pitch.shape[1]
    positions = torch.arange(frame_count, device=student_pitch.device).unsqueeze(0)
    valid = positions < batch["lengths"].unsqueeze(1)
    weights = batch["distillation_weights"].unsqueeze(1) * valid
    normalizer = weights.sum().clamp_min(1.0)
    divergence = functional.kl_div(
        functional.log_softmax(student_pitch / temperature, dim=-1),
        functional.softmax(teacher_pitch / temperature, dim=-1),
        reduction="none",
    ).sum(dim=-1)
    return (divergence * weights).sum() / normalizer * temperature**2


def _mel_warp_indices(config: TrainingConfig, semitones: int, device: Any):
    torch, _ = _torch()
    minimum_mel = 2_595.0 * np.log10(1.0 + config.fmin / 700.0)
    maximum_mel = 2_595.0 * np.log10(1.0 + config.fmax / 700.0)
    output_mel = torch.linspace(
        minimum_mel, maximum_mel, config.n_mels, device=device
    )
    output_hz = 700.0 * (torch.pow(10.0, output_mel / 2_595.0) - 1.0)
    ratio = 2.0 ** (semitones / 12.0)
    source_hz = output_hz / ratio
    source_mel = 2_595.0 * torch.log10(1.0 + source_hz / 700.0)
    source_index = (
        (source_mel - minimum_mel)
        / (maximum_mel - minimum_mel)
        * (config.n_mels - 1)
    )
    return source_index


def _pitch_shift_features(features: Any, semitones: int, config: TrainingConfig) -> Any:
    """Approximate a pitch shift by resampling the log-mel frequency axis."""

    torch, _ = _torch()
    if semitones == 0:
        return features.clone()
    source_index = _mel_warp_indices(config, semitones, features.device)
    lower = torch.floor(source_index).long()
    upper = lower + 1
    fraction = (source_index - lower).view(1, 1, -1)
    valid = (lower >= 0) & (upper < config.n_mels)
    lower = lower.clamp(0, config.n_mels - 1)
    upper = upper.clamp(0, config.n_mels - 1)
    shifted = features[..., lower] * (1.0 - fraction) + features[..., upper] * fraction
    return shifted * valid.view(1, 1, -1)


def _augment_features(
    features: Any,
    batch: dict[str, Any] | None = None,
    config: TrainingConfig | None = None,
) -> Any:
    torch, _ = _torch()
    augmented = features.clone()
    if (
        batch is not None
        and config is not None
        and config.pitch_shift_semitones > 0
        and config.pitch_shift_probability > 0
    ):
        for row in range(augmented.shape[0]):
            if torch.rand(()) >= config.pitch_shift_probability:
                continue
            maximum = config.pitch_shift_semitones
            shift = int(torch.randint(-maximum, maximum + 1, ()).item())
            if shift == 0:
                continue
            augmented[row : row + 1] = _pitch_shift_features(
                augmented[row : row + 1], shift, config
            )
            pitch = batch["pitch"][row]
            valid = pitch != -100
            shifted_pitch = pitch + shift
            in_range = valid & (shifted_pitch >= 0) & (
                shifted_pitch < config.pitch_classes
            )
            batch["pitch"][row] = torch.where(
                in_range, shifted_pitch, torch.full_like(pitch, -100)
            )
    augmented = (augmented + 0.01 * torch.randn_like(augmented)).clamp(0.0, 1.0)
    for row in range(augmented.shape[0]):
        if torch.rand(()) < 0.7:
            width = int(torch.randint(1, min(9, augmented.shape[2] + 1), ()).item())
            start = int(torch.randint(0, augmented.shape[2] - width + 1, ()).item())
            augmented[row, :, start : start + width] = 0.0
        if torch.rand(()) < 0.7:
            width = int(torch.randint(1, min(26, augmented.shape[1] + 1), ()).item())
            start = int(torch.randint(0, augmented.shape[1] - width + 1, ()).item())
            augmented[row, start : start + width] = 0.0
    return augmented


def _training_pitch_class_weights(
    index_path: str | Path, config: TrainingConfig, device: str
) -> Any | None:
    if config.pitch_class_weight_power <= 0 and config.low_pitch_loss_boost <= 0:
        return None
    torch, _ = _torch()
    index = Path(index_path).resolve()
    counts = np.zeros(config.pitch_classes, dtype=np.float64)
    for line in index.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["split"] != "train":
            continue
        with np.load(index.parent / record["path"]) as prepared:
            pitch = prepared["pitch"].astype(np.int64)
        valid = pitch[(pitch >= 0) & (pitch < config.pitch_classes)]
        counts += np.bincount(valid, minlength=config.pitch_classes)
    weights = np.ones(config.pitch_classes, dtype=np.float64)
    used = counts > 0
    if config.pitch_class_weight_power > 0 and np.any(used):
        reference = float(np.median(counts[used]))
        weights[used] *= np.power(
            reference / np.maximum(counts[used], 1.0),
            config.pitch_class_weight_power,
        )
        weights = np.clip(weights, 0.5, 4.0)
    midi = np.arange(config.midi_min, config.midi_max + 1)
    low_fraction = np.clip(
        (config.low_pitch_pivot_midi - midi) / 12.0, 0.0, 1.0
    )
    weights *= 1.0 + config.low_pitch_loss_boost * low_fraction
    if np.any(used):
        # Keep the average contribution of a real training frame at one. A plain
        # class mean would let extremely rare edge notes shrink common-note loss.
        frame_mean = float(np.sum(weights * counts) / np.sum(counts))
        weights /= max(frame_mean, 1e-12)
        weights = np.clip(weights, 0.5, 4.0)
        weights /= float(np.sum(weights * counts) / np.sum(counts))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _move_batch(batch: dict[str, Any], device: str) -> dict[str, Any]:
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in batch.items()
    }


def evaluate_model(model: Any, loader: Any, config: TrainingConfig, device: str) -> dict[str, float]:
    torch, _ = _torch()
    model.eval()
    metrics = FrameMetricAccumulator()
    losses: list[float] = []
    tolerance_frames = round(
        config.onset_tolerance_ms / 1_000.0 * config.sample_rate / config.hop_length
    )
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, device)
            outputs = model(batch["features"])
            losses.append(float(_loss(outputs, batch, config).detach().cpu()))
            pitch_logits, voicing_logits, onset_logits = outputs
            metrics.update(
                predicted_pitch=pitch_logits.argmax(dim=-1).cpu().numpy(),
                predicted_voiced=(
                    torch.sigmoid(voicing_logits) >= config.voicing_threshold
                ).cpu().numpy(),
                predicted_onset=(
                    torch.sigmoid(onset_logits) >= config.onset_threshold
                ).cpu().numpy(),
                reference_pitch=batch["pitch"].cpu().numpy(),
                reference_voiced=(batch["voiced"] >= 0.5).cpu().numpy(),
                reference_onset=(batch["onset"] >= 0.5).cpu().numpy(),
                lengths=batch["lengths"].cpu().numpy(),
                onset_tolerance_frames=tolerance_frames,
            )
    summary = metrics.summary()
    summary["loss"] = float(np.mean(losses)) if losses else 0.0
    return summary


def train_model(
    index_path: str | Path,
    config: TrainingConfig,
    output_dir: str | Path,
    requested_device: str = "auto",
    initial_checkpoint: str | Path | None = None,
) -> Path:
    torch, _ = _torch()
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = select_device(requested_device)
    train_loader = build_dataloader(index_path, "train", config, shuffle=True)
    validation_loader = build_dataloader(index_path, "validation", config, shuffle=False)
    model = build_vocal_model(config).to(device)
    pitch_class_weights = _training_pitch_class_weights(index_path, config, device)
    initialized_from: str | None = None
    teacher = None
    if initial_checkpoint is not None:
        initial_path = Path(initial_checkpoint).resolve()
        initial = torch.load(initial_path, map_location=device, weights_only=True)
        initial_config = TrainingConfig(**initial["config"])
        if initial_config.model_version == config.model_version:
            model.load_state_dict(initial["modelState"])
        elif initial_config.model_version == "v3" and config.model_version == "v4":
            compatible_fields = ("sample_rate", "n_mels", "midi_min", "midi_max")
            if any(
                getattr(initial_config, field) != getattr(config, field)
                for field in compatible_fields
            ):
                raise ValueError("v3 checkpoint dimensions do not match v4 config")
            incompatible = model.load_state_dict(initial["modelState"], strict=False)
            allowed_missing = {
                "chroma_head.weight",
                "chroma_head.bias",
                "octave_head.weight",
                "octave_head.bias",
            }
            if set(incompatible.missing_keys) != allowed_missing or incompatible.unexpected_keys:
                raise ValueError(
                    "v3 checkpoint is not compatible with v4 factorized heads: "
                    f"missing={incompatible.missing_keys}, "
                    f"unexpected={incompatible.unexpected_keys}"
                )
        else:
            raise ValueError("initial checkpoint model_version does not match config")
        initialized_from = str(initial_path)
        if config.distillation_loss_weight > 0:
            teacher = build_vocal_model(initial_config).to(device)
            teacher.load_state_dict(initial["modelState"])
            teacher.eval()
            for parameter in teacher.parameters():
                parameter.requires_grad_(False)
    elif config.distillation_loss_weight > 0:
        raise ValueError("distillation requires --initial-checkpoint")
    trainable_prefixes = tuple(
        part.strip() for part in config.trainable_modules.split(",") if part.strip()
    )
    if trainable_prefixes:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(
                any(
                    name == prefix or name.startswith(f"{prefix}.")
                    for prefix in trainable_prefixes
                )
            )
        if not any(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError(
                f"trainable_modules did not match model parameters: {trainable_prefixes}"
            )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    best_path = destination / f"vocal-{config.model_version}-best.pt"
    best_score = -1.0
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, config.epochs + 1):
        if trainable_prefixes:
            # Keep frozen BatchNorm statistics and dropout deterministic. Calling
            # model.train() globally would silently change supposedly frozen heads.
            model.eval()
            for name, module in model.named_modules():
                if any(
                    name == prefix or name.startswith(f"{prefix}.")
                    for prefix in trainable_prefixes
                ):
                    module.train()
        else:
            model.train()
        train_loss_sum = torch.zeros((), device=device)
        train_batch_count = 0
        epoch_started = time.perf_counter()
        total_batches = len(train_loader)
        for batch in train_loader:
            batch = _move_batch(batch, device)
            if config.augmentation:
                batch["features"] = _augment_features(
                    batch["features"], batch, config
                )
            optimizer.zero_grad(set_to_none=True)
            student_outputs = model(batch["features"])
            loss = _loss(
                student_outputs,
                batch,
                config,
                pitch_class_weights=pitch_class_weights,
            )
            if teacher is not None:
                with torch.no_grad():
                    teacher_outputs = teacher(batch["features"])
                loss = loss + config.distillation_loss_weight * _distillation_loss(
                    student_outputs, teacher_outputs, batch, config
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_loss_sum.add_(loss.detach())
            train_batch_count += 1
            if train_batch_count % 250 == 0:
                print(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "batches": train_batch_count,
                            "totalBatches": total_batches,
                            "elapsedSeconds": round(time.perf_counter() - epoch_started, 1),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
        validation = evaluate_model(model, validation_loader, config, device)
        if config.model_version == "v4":
            # V4 changes pitch factorization. Select its acoustic pitch quality
            # independently of a provisional voicing threshold; calibrate voicing later.
            score = (
                validation["pitchAccuracyOnVoiced"]
                + 0.1 * validation["voicingF1"]
                + 0.05 * validation["onsetF1"]
            )
        else:
            score = (
                validation["rawPitchAccuracy"]
                + 0.2 * validation["voicingF1"]
                + 0.1 * validation["onsetF1"]
            )
        epoch_record = {
            "epoch": epoch,
            "trainLoss": float((train_loss_sum / max(1, train_batch_count)).cpu()),
            "validation": validation,
        }
        history.append(epoch_record)
        print(json.dumps(epoch_record, ensure_ascii=False))
        if score > best_score:
            best_score = score
            epochs_without_improvement = 0
            torch.save(
                {
                    "modelState": model.state_dict(),
                    "config": config.as_dict(),
                    "epoch": epoch,
                    "validation": validation,
                    "engine": f"hti-vocal-neural-{config.model_version}",
                    "initializedFrom": initialized_from,
                },
                best_path,
            )
        else:
            epochs_without_improvement += 1
        if (
            config.early_stopping_patience
            and epochs_without_improvement >= config.early_stopping_patience
        ):
            print(
                json.dumps(
                    {"earlyStopping": True, "epoch": epoch}, ensure_ascii=False
                )
            )
            break

    (destination / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return best_path


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    index_path: str | Path,
    split: str = "test",
    requested_device: str = "auto",
) -> dict[str, float]:
    torch, _ = _torch()
    device = select_device(requested_device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = TrainingConfig(**checkpoint["config"])
    model = build_vocal_model(config).to(device)
    model.load_state_dict(checkpoint["modelState"])
    loader = build_dataloader(index_path, split, config, shuffle=False)
    return evaluate_model(model, loader, config, device)


def calibrate_checkpoint(
    checkpoint_path: str | Path,
    index_path: str | Path,
    output_path: str | Path,
    requested_device: str = "auto",
) -> tuple[Path, dict[str, float]]:
    torch, _ = _torch()
    device = select_device(requested_device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    base_config = TrainingConfig(**checkpoint["config"])
    model = build_vocal_model(base_config).to(device)
    model.load_state_dict(checkpoint["modelState"])
    loader = build_dataloader(index_path, "validation", base_config, shuffle=False)
    best_config = base_config
    best_metrics: dict[str, float] = {}
    best_score = -1.0
    for voicing_threshold in (0.3, 0.4, 0.5, 0.6, 0.7):
        for onset_threshold in (0.5, 0.6, 0.7, 0.8, 0.9):
            candidate = replace(
                base_config,
                voicing_threshold=voicing_threshold,
                onset_threshold=onset_threshold,
            )
            metrics = evaluate_model(model, loader, candidate, device)
            score = (
                metrics["rawPitchAccuracy"]
                + 0.2 * metrics["voicingF1"]
                + 0.1 * metrics["onsetF1"]
            )
            if score > best_score:
                best_score = score
                best_config = candidate
                best_metrics = metrics
    checkpoint["config"] = best_config.as_dict()
    checkpoint["calibration"] = {
        "split": "validation",
        "metrics": best_metrics,
        "score": best_score,
    }
    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, destination)
    return destination, best_metrics


def export_model(
    checkpoint_path: str | Path,
    output_path: str | Path,
) -> Path:
    torch, _ = _torch()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = TrainingConfig(**checkpoint["config"])
    model = build_vocal_model(config)
    model.load_state_dict(checkpoint["modelState"])
    model.eval()
    example = torch.zeros(1, config.frames_per_chunk, config.n_mels)
    exported = torch.export.export(model, (example,))
    destination = Path(output_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.export.save(exported, destination)
    return destination
