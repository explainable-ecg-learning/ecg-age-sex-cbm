"""Shared utilities: seeding, harmonized demographic targets, age normalization, calibration & bootstrap CIs."""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Tuple

import numpy as np

CANONICAL_LEADS: Tuple[str, ...] = (
    "I", "II", "III", "AVR", "AVL", "AVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)

SUPERCLASS_NAMES: Tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")

AGE_BIN_LABELS: Tuple[str, ...] = ("<40", "40-49", "50-59", "60-69", "70-79", "80+")
NUM_AGE_BINS: int = len(AGE_BIN_LABELS)


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Set RNG seeds across Python, NumPy, and PyTorch (when installed) and enable TF32 on Ampere+ GPUs."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def parse_sex_is_male(raw: object, source: str) -> Optional[int]:
    """Map dataset-specific sex encodings to harmonized binary ``sex_is_male`` (1=Male, 0=Female).

    PTB-XL uses ``0 = Male, 1 = Female``.
    Georgia and Chapman-Shaoxing use ``M/Male`` and ``F/Female``.
    CODE-15% uses ``is_male`` boolean (``True = Male, False = Female``).
    """
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    src = source.strip().lower()
    if src == "ptbxl":
        try:
            v = int(float(raw))
        except (TypeError, ValueError):
            return None
        if v == 0:
            return 1
        if v == 1:
            return 0
        return None

    if src == "code15":
        if isinstance(raw, (bool, np.bool_)):
            return 1 if bool(raw) else 0
        s = str(raw).strip().lower()
        if s in {"true", "1", "1.0", "m", "male"}:
            return 1
        if s in {"false", "0", "0.0", "f", "female"}:
            return 0
        return None

    # Georgia, Chapman-Shaoxing, Combined
    s = str(raw).strip().lower()
    if s in {"m", "male"}:
        return 1
    if s in {"f", "female"}:
        return 0
    return None


def age_to_bin(age: float) -> int:
    """Map adult age (>=18) into 6 decade bins: <40, 40-49, 50-59, 60-69, 70-79, 80+."""
    a = float(age)
    if a < 40.0:
        return 0
    if a < 50.0:
        return 1
    if a < 60.0:
        return 2
    if a < 70.0:
        return 3
    if a < 80.0:
        return 4
    return 5


def ages_to_bins(ages: np.ndarray) -> np.ndarray:
    """Vectorized mapping of adult ages to 6 decade bins."""
    arr = np.asarray(ages, dtype=np.float32)
    bins = np.zeros(arr.shape, dtype=np.int64)
    bins[(arr >= 40.0) & (arr < 50.0)] = 1
    bins[(arr >= 50.0) & (arr < 60.0)] = 2
    bins[(arr >= 60.0) & (arr < 70.0)] = 3
    bins[(arr >= 70.0) & (arr < 80.0)] = 4
    bins[arr >= 80.0] = 5
    return bins


@dataclass
class AgeNormalizer:
    """Train-only standardization for continuous age targets."""

    mean_: float = 60.0
    std_: float = 15.0

    def fit(self, ages_train: Iterable[float]) -> "AgeNormalizer":
        arr = np.asarray(list(ages_train), dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            raise ValueError("Cannot fit AgeNormalizer on empty array.")
        self.mean_ = float(arr.mean())
        self.std_ = float(max(arr.std(), 1e-6))
        return self

    def transform(self, ages: np.ndarray | float) -> np.ndarray | float:
        return (ages - self.mean_) / self.std_

    def inverse_transform(self, ages_norm: np.ndarray | float) -> np.ndarray | float:
        return ages_norm * self.std_ + self.mean_

    def to_dict(self) -> dict:
        return {"mean": self.mean_, "std": self.std_}

    @classmethod
    def from_dict(cls, data: dict) -> "AgeNormalizer":
        return cls(mean_=float(data["mean"]), std_=float(data["std"]))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "AgeNormalizer":
        return cls.from_dict(json.loads(Path(path).read_text()))


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error for binary classification probabilities."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(targets, dtype=np.float64).ravel()
    if p.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(p.size)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        acc = float(y[mask].mean())
        conf = float(p[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 500,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute point estimate and 95% percentile bootstrap CI."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    point = float(metric_fn(yt, yp))
    n = len(yt)
    if n < 2 or n_boot <= 0:
        return point, point, point
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            v = float(metric_fn(yt[idx], yp[idx]))
            if np.isfinite(v):
                vals.append(v)
        except Exception:
            continue
    if not vals:
        return point, point, point
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)
