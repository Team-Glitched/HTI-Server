from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from training.config import TrainingConfig


class PreparedDataset:
    def __init__(self, index_path: str | Path, split: str, config: TrainingConfig) -> None:
        self.root = Path(index_path).resolve().parent
        self.config = config
        records = [
            json.loads(line)
            for line in Path(index_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.items: list[tuple[dict[str, Any], int, int]] = []
        for record in records:
            if record["split"] != split:
                continue
            frames = int(record["frames"])
            for start in range(0, frames, config.frames_per_chunk):
                self.items.append((record, start, min(frames, start + config.frames_per_chunk)))
        if not self.items:
            raise ValueError(f"prepared dataset has no items for split={split}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record, start, end = self.items[index]
        with np.load(self.root / record["path"]) as example:
            return {
                "id": record["id"],
                "features": example["features"][start:end].astype(np.float32),
                "pitch": example["pitch"][start:end].astype(np.int64),
                "voiced": example["voiced"][start:end].astype(np.float32),
                "onset": example["onset"][start:end].astype(np.float32),
                "distillation_weight": float(record.get("distillationWeight", 1.0)),
            }


def build_dataloader(
    index_path: str | Path,
    split: str,
    config: TrainingConfig,
    shuffle: bool,
):
    try:
        import torch
        from torch.utils.data import DataLoader, WeightedRandomSampler
    except ImportError as exc:
        raise RuntimeError("PyTorch is required; install the project with .[train]") from exc

    dataset = PreparedDataset(index_path, split, config)

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        lengths = [len(item["features"]) for item in batch]
        max_length = max(lengths)
        features = np.zeros((len(batch), max_length, config.n_mels), dtype=np.float32)
        pitch = np.full((len(batch), max_length), -100, dtype=np.int64)
        voiced = np.zeros((len(batch), max_length), dtype=np.float32)
        onset = np.zeros((len(batch), max_length), dtype=np.float32)
        for row, item in enumerate(batch):
            length = lengths[row]
            features[row, :length] = item["features"]
            pitch[row, :length] = item["pitch"]
            voiced[row, :length] = item["voiced"]
            onset[row, :length] = item["onset"]
        return {
            "ids": [item["id"] for item in batch],
            "features": torch.from_numpy(features),
            "pitch": torch.from_numpy(pitch),
            "voiced": torch.from_numpy(voiced),
            "onset": torch.from_numpy(onset),
            "lengths": torch.tensor(lengths, dtype=torch.long),
            "distillation_weights": torch.tensor(
                [item["distillation_weight"] for item in batch], dtype=torch.float32
            ),
        }

    sampler = None
    if shuffle and config.balanced_performer_sampling:
        performer_counts: dict[str, int] = {}
        for record, _, _ in dataset.items:
            performer = str(record["performerId"])
            performer_counts[performer] = performer_counts.get(performer, 0) + 1
        weights = [
            float(record.get("samplingWeight", 1.0))
            / performer_counts[str(record["performerId"])]
            ** config.performer_sampling_exponent
            for record, _, _ in dataset.items
        ]
        generator = torch.Generator().manual_seed(config.seed)
        sampler = WeightedRandomSampler(
            weights, num_samples=len(dataset), replacement=True, generator=generator
        )

    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        collate_fn=collate,
        num_workers=0,
    )
