"""PyTorch Dataset and DataLoader factory for cached 100 Hz ECGs and sliced concept bottlenecks."""
from __future__ import annotations

from pathlib import Path
import random
from typing import Dict, Optional

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.concepts.schema import ConceptNormalizer, ConceptSchema, get_schema
from src.utils import AgeNormalizer


class ECGAgeSexDataset(Dataset):
    """Loads calibrated physical-mV `(12, 1000)` ECGs and concept vectors for a chosen schema."""

    def __init__(
        self,
        h5_path: str | Path,
        concept_set: str,
        normalizer_42: ConceptNormalizer,
        age_stats: AgeNormalizer,
        augment: bool = False,
        shift_max: Optional[int] = None,
        noise_std: float = 0.005,
    ) -> None:
        self.h5_path = Path(h5_path)
        self.schema: ConceptSchema = get_schema(concept_set)
        self.normalizer: ConceptNormalizer = (
            normalizer_42
            if normalizer_42.schema.name == self.schema.name
            else normalizer_42.slice_to_schema(self.schema)
        )
        self.age_stats = age_stats
        self.augment = augment
        self.noise_std = float(noise_std)

        with h5py.File(self.h5_path, "r") as f:
            self.signals = f["signals"][:]  # (N, 12, T) float16, calibrated mV
            raw42 = f["concepts_raw"][:].astype(np.float32)
            msk42 = f["concept_mask"][:].astype(np.float32)
            self.age = f["age"][:].astype(np.float32)
            self.age_bin = f["age_bin"][:].astype(np.int64)
            self.sex = f["sex"][:].astype(np.float32)
            self.is_clean = f["is_clean"][:].astype(np.uint8)
            self.superclass_mask = f["superclass_mask"][:].astype(np.uint8)
            self.patient_id = [
                x.decode("utf-8") if isinstance(x, bytes) else str(x)
                for x in f["patient_id"][:]
            ]
            self.record_id = [
                x.decode("utf-8") if isinstance(x, bytes) else str(x)
                for x in f["record_id"][:]
            ]

        self.signal_len = int(self.signals.shape[-1])
        self.sampling_rate = int(round(self.signal_len / 10.0))
        self.shift_max = int(round(0.25 * self.sampling_rate)) if shift_max is None else int(shift_max)
        self.concepts_raw = self.schema.slice_canonical(raw42)
        self.concept_mask = self.schema.slice_canonical(msk42)
        self.concepts_norm = self.normalizer.transform(self.concepts_raw, self.concept_mask)
        self.age_norm = self.age_stats.transform(self.age).astype(np.float32)

    def __len__(self) -> int:
        return len(self.age)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        sig = self.signals[idx].astype(np.float32)  # calibrated physical mV (NO per-record z-norm!)
        if self.augment:
            if self.shift_max > 0:
                shift = int(np.random.randint(-self.shift_max, self.shift_max + 1))
                if shift > 0:
                    sig = np.concatenate([np.zeros((12, shift), dtype=np.float32), sig[:, :-shift]], axis=1)
                elif shift < 0:
                    sig = np.concatenate([sig[:, -shift:], np.zeros((12, -shift), dtype=np.float32)], axis=1)
            if self.noise_std > 0:
                sig = sig + np.random.normal(0.0, self.noise_std, size=sig.shape).astype(np.float32)

        return {
            "signal": torch.from_numpy(sig),
            "concepts_norm": torch.from_numpy(self.concepts_norm[idx]),
            "concepts_raw": torch.from_numpy(self.concepts_raw[idx]),
            "concept_mask": torch.from_numpy(self.concept_mask[idx]),
            "age": torch.tensor(self.age[idx], dtype=torch.float32),
            "age_norm": torch.tensor(self.age_norm[idx], dtype=torch.float32),
            "age_bin": torch.tensor(self.age_bin[idx], dtype=torch.long),
            "sex": torch.tensor(self.sex[idx], dtype=torch.float32),
            "is_clean": torch.tensor(self.is_clean[idx], dtype=torch.uint8),
            "superclass_mask": torch.from_numpy(self.superclass_mask[idx]),
            "patient_id": self.patient_id[idx],
            "record_id": self.record_id[idx],
        }


def _seed_worker(worker_id: int) -> None:
    """Seed per-worker NumPy/Python RNGs deterministically so forked workers do not duplicate noise."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloader(
    dataset: ECGAgeSexDataset,
    batch_size: int = 128,
    shuffle: bool = False,
    num_workers: int = 4,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
    )
