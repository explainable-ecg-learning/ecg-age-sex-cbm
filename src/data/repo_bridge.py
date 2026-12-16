"""Read-only bridge to `../ecg-data-repo` (PTB-XL + Combined OOD shards) and unified preprocessing."""
from __future__ import annotations

import ast
import os
from functools import lru_cache
from math import gcd
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, savgol_filter, sosfiltfilt

from src.utils import SUPERCLASS_NAMES, ages_to_bins, parse_sex_is_male


def resolve_ecg_data_repo(path: Optional[str | Path] = None) -> Path:
    """Resolve the read-only `ecg-data-repo` root directory."""
    if path is not None:
        return Path(path).resolve()
    return Path(os.environ.get("ECG_DATA_REPO", "../ecg-data-repo")).resolve()


@lru_cache(maxsize=8)
def _bandpass_sos(low_hz: float, high_hz: float, order: int, fs: float) -> np.ndarray:
    nyq = 0.5 * fs
    return butter(order, [low_hz / nyq, min(high_hz / nyq, 0.99)], btype="bandpass", output="sos")


@lru_cache(maxsize=16)
def _notch_ba(f0: float, q: float, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    return iirnotch(w0=f0, Q=q, fs=fs)


def _sanitize_nans(signal: np.ndarray) -> np.ndarray:
    if np.isfinite(signal).all():
        return signal
    out = signal.copy()
    t = np.arange(out.shape[1])
    for ch in range(out.shape[0]):
        fin = np.isfinite(out[ch])
        if not fin.any():
            out[ch] = 0.0
        elif not fin.all():
            out[ch, ~fin] = np.interp(t[~fin], t[fin], out[ch, fin])
    return out


def preprocess_ecg_500hz(signal: np.ndarray, orig_fs: int = 500) -> Optional[np.ndarray]:
    """Match `ecg-data-repo/combined/preprocessing.py` in calibrated physical mV at 500 Hz `(12, 5000)`."""
    if signal.ndim != 2 or signal.shape[0] != 12 or signal.shape[1] < 100:
        return None
    x = _sanitize_nans(signal.astype(np.float64, copy=True))
    x -= np.mean(x, axis=1, keepdims=True)
    if orig_fs != 500:
        g = gcd(int(orig_fs), 500)
        x = resample_poly(x, up=500 // g, down=int(orig_fs) // g, axis=1)
    sos = _bandpass_sos(0.5, 40.0, 4, 500.0)
    if x.shape[1] > 27:
        x = sosfiltfilt(sos, x, axis=1)
    for f0 in (50.0, 60.0):
        b, a = _notch_ba(f0, 30.0, 500.0)
        if x.shape[1] > 30:
            x = filtfilt(b, a, x, axis=1)
    win = 7  # ~14 ms at 500 Hz
    if x.shape[1] > win:
        x = savgol_filter(x, window_length=win, polyorder=3, axis=1)
    target_len = 5000
    cur = x.shape[1]
    if cur > target_len:
        s = (cur - target_len) // 2
        x = x[:, s : s + target_len]
    elif cur < target_len:
        pad = target_len - cur
        x = np.pad(x, ((0, 0), (pad // 2, pad - pad // 2)), mode="constant")
    x = np.clip(x, -20.0, 20.0)
    if not np.isfinite(x).all():
        return None
    return x.astype(np.float32)


def downsample_500_to_100(signal_500hz: np.ndarray) -> np.ndarray:
    """Polyphase anti-aliased downsampling `(12, 5000)` -> `(12, 1000)` preserving calibrated mV."""
    out = resample_poly(signal_500hz.astype(np.float64, copy=False), up=1, down=5, axis=1)
    if out.shape[1] > 1000:
        out = out[:, :1000]
    elif out.shape[1] < 1000:
        out = np.pad(out, ((0, 0), (0, 1000 - out.shape[1])), mode="constant")
    return out.astype(np.float32)


def _compute_superclass_matrix(scp_series: pd.Series, scp_df: pd.DataFrame) -> np.ndarray:
    diag_df = scp_df[scp_df["diagnostic"] == 1]
    code_to_super: Dict[str, int] = {}
    for code, row in diag_df.iterrows():
        dc = str(row["diagnostic_class"])
        if dc in SUPERCLASS_NAMES:
            code_to_super[str(code)] = SUPERCLASS_NAMES.index(dc)

    out = np.zeros((len(scp_series), len(SUPERCLASS_NAMES)), dtype=np.uint8)
    for i, raw in enumerate(scp_series):
        try:
            d = ast.literal_eval(str(raw)) if isinstance(raw, str) else {}
        except Exception:
            d = {}
        hit = False
        for code, likelihood in d.items():
            if float(likelihood) > 0 and code in code_to_super:
                out[i, code_to_super[code]] = 1
                hit = True
        if not hit:
            # Mirror PTB-XL 0-diagnostic-code NORM fallback
            out[i, 0] = 1
    return out


def load_ptbxl_table(
    repo_root: Path,
    max_error_severity: int = 2,
    exclude_error_flags: Sequence[str] = ("err_longitudinal_demo_conflict",),
    min_age: float = 18.0,
    max_age: float = 89.0,
) -> pd.DataFrame:
    """Load harmonized PTB-XL metadata table with patient-disjoint folds and zero leakage checks."""
    ptb_dir = repo_root / "ptbxl" / "data"
    err_csv = repo_root / "ptbxl" / "quality" / "error_labels.csv"

    db = pd.read_csv(ptb_dir / "ptbxl_database.csv", index_col="ecg_id")
    scp = pd.read_csv(ptb_dir / "scp_statements.csv", index_col=0)
    err = pd.read_csv(err_csv, index_col="ecg_id").reindex(db.index)

    sev = pd.to_numeric(err["severity_tier"].astype(str).str.slice(0, 1), errors="coerce").fillna(99).astype(int)
    keep = (
        db["age"].notna()
        & (db["age"] >= min_age)
        & (db["age"] <= max_age)
        & db["sex"].isin([0, 1])
        & (sev <= max_error_severity)
    )
    for flag in exclude_error_flags:
        if flag in err.columns:
            keep = keep & (err[flag].fillna(1) == 0)

    df = db.loc[keep].copy()
    df["ecg_id"] = df.index.astype(int)
    df["severity"] = sev.loc[df.index].astype(int)
    df["is_clean"] = (df["severity"] == 0).astype(np.uint8)
    df["sex_is_male"] = np.array([parse_sex_is_male(s, "ptbxl") for s in df["sex"]], dtype=np.float32)
    df["age"] = df["age"].astype(np.float32)
    df["age_bin"] = ages_to_bins(df["age"].to_numpy())
    df["patient_id_str"] = df["patient_id"].astype(int).astype(str)
    df["record_id_str"] = df["ecg_id"].astype(str)
    df["wf_path"] = [str(ptb_dir / fn) for fn in df["filename_hr"]]

    split = np.where(df["strat_fold"] == 10, "test", np.where(df["strat_fold"] == 9, "val", "train"))
    df["split"] = split

    sc_mat = _compute_superclass_matrix(df["scp_codes"], scp)
    for j, name in enumerate(SUPERCLASS_NAMES):
        df[f"sc_{name}"] = sc_mat[:, j]

    # Assert zero patient leakage across splits
    tr_p = set(df.loc[df["split"] == "train", "patient_id_str"])
    va_p = set(df.loc[df["split"] == "val", "patient_id_str"])
    te_p = set(df.loc[df["split"] == "test", "patient_id_str"])
    assert tr_p.isdisjoint(va_p) and tr_p.isdisjoint(te_p) and va_p.isdisjoint(te_p), "PTB-XL patient leakage detected!"

    return df.reset_index(drop=True)


def load_ood_table(
    repo_root: Path,
    cohorts: Sequence[str] = ("georgia_ecg", "chapman_shaoxing", "code15"),
    min_age: float = 18.0,
    max_age: float = 89.0,
) -> pd.DataFrame:
    """Load clean adult OOD records from `combined/data/metadata.csv.gz` sorted by shard."""
    meta_path = repo_root / "combined" / "data" / "metadata.csv.gz"
    df = pd.read_csv(meta_path, low_memory=False)
    df = df[df["source_dataset"].isin(list(cohorts))].copy()
    df = df[df["age"].notna() & (df["age"] >= min_age) & (df["age"] <= max_age)].copy()
    sex_vals = [parse_sex_is_male(s, src) for s, src in zip(df["sex"], df["source_dataset"])]
    df["sex_is_male"] = np.array([(-1 if v is None else v) for v in sex_vals], dtype=np.float32)
    df = df[df["sex_is_male"] >= 0].copy()
    df["age"] = df["age"].astype(np.float32)
    df["age_bin"] = ages_to_bins(df["age"].to_numpy())
    df["patient_id_str"] = df["patient_id"].astype(str)
    df["record_id_str"] = df["source_dataset"].astype(str) + ":" + df["source_record_id"].astype(str)
    df = df.sort_values(["source_dataset", "shard_file", "shard_idx"]).reset_index(drop=True)
    return df
