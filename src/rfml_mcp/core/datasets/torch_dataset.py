"""Reproducible PyTorch Dataset and DataLoader builders with train-only augmentations."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from rfml_mcp.core.signals.dsp import apply_augmentations
from rfml_mcp.schemas import AugmentationConfig

from .manager import load_dataset_arrays


class RFDataset(Dataset):
    """In-memory RF tensor dataset with optional deterministic-seeded train-only augmentations."""

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        augmentations: AugmentationConfig | None = None,
        is_train: bool = False,
        seed: int = 42,
    ) -> None:
        self.x = np.ascontiguousarray(x, dtype=np.float32)
        self.y = np.ascontiguousarray(y, dtype=np.int64)
        self.augmentations = augmentations if is_train else None
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.x[idx]
        if self.augmentations is not None and sample.ndim == 2 and sample.shape[0] == 2:
            sample = apply_augmentations(sample, self.augmentations, self.rng)
        return torch.from_numpy(sample.copy()), torch.tensor(int(self.y[idx]), dtype=torch.long)


def make_dataloader(
    dataset_id: str,
    split: str,
    *,
    batch_size: int = 128,
    shuffle: bool = False,
    num_workers: int = 0,
    prefetch_factor: int | None = None,
    seed: int = 42,
    apply_train_aug: bool = True,
    workspace_root: Path | None = None,
) -> tuple[DataLoader, torch.Generator, dict[str, Any]]:
    """Build a reproducible PyTorch DataLoader and its RNG generator."""
    if num_workers == 0 and prefetch_factor is not None:
        raise ValueError("prefetch_factor cannot be specified when num_workers == 0")
    x, y, _, _, manifest = load_dataset_arrays(dataset_id, split, workspace_root=workspace_root)
    aug_cfg = None
    if split == "train" and apply_train_aug and manifest.get("augmentations"):
        if manifest["representation"]["type"] == "iq":
            aug_cfg = AugmentationConfig.model_validate(manifest["augmentations"])

    ds = RFDataset(x, y, augmentations=aug_cfg, is_train=(split == "train"), seed=seed)
    gen = torch.Generator()
    gen.manual_seed(seed)

    loader_kwargs: dict[str, Any] = {
        "dataset": ds,
        "batch_size": batch_size,
        "shuffle": shuffle and split == "train",
        "num_workers": num_workers,
        "generator": gen if (shuffle and split == "train") else None,
        "drop_last": False,
    }
    if num_workers > 0 and prefetch_factor is not None:
        loader_kwargs["prefetch_factor"] = prefetch_factor

    return DataLoader(**loader_kwargs), gen, manifest


def pipeline_benchmark(
    dataset_id: str,
    *,
    batch_size: int = 128,
    num_batches: int = 20,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Measure DataLoader iteration throughput for a dataset."""
    loader, _, manifest = make_dataloader(
        dataset_id, "train", batch_size=batch_size, shuffle=True, workspace_root=workspace_root
    )
    t0 = time.perf_counter()
    samples = 0
    batches = 0
    for xb, _ in loader:
        samples += int(xb.shape[0])
        batches += 1
        if batches >= num_batches:
            break
    elapsed = max(time.perf_counter() - t0, 1e-9)
    return {
        "dataset_id": dataset_id,
        "batch_size": batch_size,
        "batches_measured": batches,
        "samples_measured": samples,
        "elapsed_seconds": elapsed,
        "samples_per_second": float(samples / elapsed),
        "input_shape": manifest["input_shape"],
    }
