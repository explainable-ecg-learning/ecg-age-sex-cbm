"""Multiprocess cache builder for PTB-XL (train/val/test) and zero-shot OOD cohorts.

Usage:
    .venv/bin/python -m src.data.build_cache --preset dev --out-dir data/cache/dev
    .venv/bin/python -m src.data.build_cache --preset full --out-dir data/cache/full --workers 16
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import wfdb

from src.concepts.extractor import extract_concepts_500hz
from src.concepts.schema import CANONICAL_42, ConceptNormalizer, get_schema
from src.data.repo_bridge import (
    downsample_500_to_100,
    load_ood_table,
    load_ptbxl_table,
    preprocess_ecg_500hz,
    resolve_ecg_data_repo,
)
from src.utils import SUPERCLASS_NAMES, AgeNormalizer


def _decode_str(val: object) -> str:
    return val.decode("utf-8") if isinstance(val, (bytes, np.bytes_)) else str(val)


def _process_ptbxl_row(
    args: Tuple[int, str, int, bool],
) -> Tuple[int, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], bool]:
    row_i, wf_path, sampling_rate, extract_concepts = args
    sig_len = 5000 if sampling_rate == 500 else 1000
    try:
        sig, _ = wfdb.rdsamp(wf_path)
        sig500 = preprocess_ecg_500hz(sig.T, orig_fs=500)
        if sig500 is None:
            raise ValueError("Preprocess failed")
        if extract_concepts:
            vals, msk = extract_concepts_500hz(sig500, fs=500)
        else:
            vals, msk = None, None
        sig_out = (
            sig500.astype(np.float16)
            if sampling_rate == 500
            else downsample_500_to_100(sig500).astype(np.float16)
        )
        return row_i, sig_out, vals, msk, True
    except Exception:
        sig_out = np.zeros((12, sig_len), dtype=np.float16)
        vals = np.zeros(len(CANONICAL_42), dtype=np.float32) if extract_concepts else None
        msk = np.zeros(len(CANONICAL_42), dtype=np.float32) if extract_concepts else None
        return row_i, sig_out, vals, msk, False


def _process_ood_chunk(
    args: Tuple[str, np.ndarray, np.ndarray, int, bool],
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Read a slice of indices from a combined HDF5 shard, optionally extract concepts, and format at target SR."""
    shard_path, out_positions, shard_indices, sampling_rate, extract_concepts = args
    n = len(shard_indices)
    sig_len = 5000 if sampling_rate == 500 else 1000

    with h5py.File(shard_path, "r") as f:
        sigs_500 = f["signals"][shard_indices]  # (n, 12, 5000) float16

    if sampling_rate == 500 and not extract_concepts:
        return out_positions, np.asarray(sigs_500, dtype=np.float16), None, None

    sigs_out = np.zeros((n, 12, sig_len), dtype=np.float16)
    vals_42 = np.zeros((n, len(CANONICAL_42)), dtype=np.float32) if extract_concepts else None
    msks_42 = np.zeros((n, len(CANONICAL_42)), dtype=np.float32) if extract_concepts else None

    for j in range(n):
        s500 = sigs_500[j].astype(np.float32)
        if extract_concepts:
            v, m = extract_concepts_500hz(s500, fs=500)
            vals_42[j] = v  # type: ignore[index]
            msks_42[j] = m  # type: ignore[index]
        sigs_out[j] = (
            sigs_500[j].astype(np.float16)
            if sampling_rate == 500
            else downsample_500_to_100(s500).astype(np.float16)
        )

    return out_positions, sigs_out, vals_42, msks_42


def _write_h5_cache(
    h5_path: Path,
    signals: np.ndarray,
    concepts_raw: np.ndarray,
    concept_mask: np.ndarray,
    df: pd.DataFrame,
    has_superclass: bool,
    sampling_rate: int = 100,
) -> None:
    h5_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(df)
    sig_len = int(signals.shape[2])
    chunk_n = min(64 if sampling_rate == 500 else 128, max(n, 1))
    sc_mat = (
        df[[f"sc_{c}" for c in SUPERCLASS_NAMES]].to_numpy(dtype=np.uint8)
        if has_superclass
        else np.zeros((n, len(SUPERCLASS_NAMES)), dtype=np.uint8)
    )
    str_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(h5_path, "w") as f:
        f.attrs["sampling_rate"] = int(sampling_rate)
        f.create_dataset("signals", data=signals, dtype=np.float16, chunks=(chunk_n, 12, sig_len), compression="lzf")
        f.create_dataset("concepts_raw", data=concepts_raw, dtype=np.float32)
        f.create_dataset("concept_mask", data=concept_mask, dtype=np.float32)
        f.create_dataset("age", data=df["age"].to_numpy(dtype=np.float32), dtype=np.float32)
        f.create_dataset("age_bin", data=df["age_bin"].to_numpy(dtype=np.int64), dtype=np.int64)
        f.create_dataset("sex", data=df["sex_is_male"].to_numpy(dtype=np.float32), dtype=np.float32)
        is_clean = df["is_clean"].to_numpy(dtype=np.uint8) if "is_clean" in df.columns else np.ones(n, dtype=np.uint8)
        f.create_dataset("is_clean", data=is_clean, dtype=np.uint8)
        f.create_dataset("superclass_mask", data=sc_mat, dtype=np.uint8)
        f.create_dataset("patient_id", data=np.array(df["patient_id_str"].tolist(), dtype=object), dtype=str_dtype)
        f.create_dataset("record_id", data=np.array(df["record_id_str"].tolist(), dtype=object), dtype=str_dtype)


def _h5_matches_count(h5_path: Path, expected_n: int, expected_len: int) -> bool:
    if not h5_path.exists():
        return False
    try:
        with h5py.File(h5_path, "r") as f:
            shp = f["signals"].shape
            return int(shp[0]) == expected_n and int(shp[2]) == expected_len
    except Exception:
        return False


def _stratified_sample_df(df: pd.DataFrame, n_target: int, seed: int = 42) -> pd.DataFrame:
    if len(df) <= n_target:
        return df.reset_index(drop=True)
    if "sex_is_male" in df.columns and "age_bin" in df.columns:
        strata = df["sex_is_male"].round().astype(int).astype(str) + "_" + df["age_bin"].astype(int).astype(str)
        counts = strata.value_counts()
        if len(counts) > 1:
            # Largest-remainder proportional allocation across (sex, age_bin) strata
            exact = counts * (n_target / float(len(df)))
            alloc = exact.astype(int)
            rem = n_target - int(alloc.sum())
            if rem > 0:
                frac = (exact - alloc).sort_values(ascending=False)
                for key in frac.index[:rem]:
                    alloc[key] += 1
            parts = []
            for idx_stratum, (key, grp) in enumerate(df.groupby(strata, sort=True)):
                k = int(alloc.get(key, 0))
                if k > 0:
                    parts.append(grp.sample(n=min(k, len(grp)), random_state=seed + idx_stratum))
            if parts:
                sampled = pd.concat(parts, axis=0)
                if len(sampled) < n_target:
                    remaining = df.drop(sampled.index)
                    sampled = pd.concat(
                        [sampled, remaining.sample(n=n_target - len(sampled), random_state=seed)],
                        axis=0,
                    )
                return sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df.sample(n=n_target, random_state=seed).reset_index(drop=True)


def build_cache(
    preset: str,
    out_dir: Path,
    ecg_data_repo: Path,
    workers: int = 16,
    overwrite: bool = False,
    skip_ood: bool = False,
    ood_only: bool = False,
    cohorts: Sequence[str] = ("georgia_ecg", "chapman_shaoxing", "code15"),
    sampling_rate: int = 100,
    reuse_concepts_from: Optional[Path] = None,
    q_lo: float = 0.01,
    q_hi: float = 0.99,
    clip_z: float = 5.0,
) -> Dict[str, object]:
    sr = int(sampling_rate)
    if sr not in (100, 500):
        raise ValueError(f"Unsupported sampling_rate={sampling_rate}; expected 100 or 500.")
    sig_len = 5000 if sr == 500 else 1000
    extract_concepts = reuse_concepts_from is None

    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, object] = {
        "preset": preset,
        "sampling_rate": sr,
        "signal_len": sig_len,
        "reuse_concepts_from": str(reuse_concepts_from) if reuse_concepts_from else None,
        "splits": {},
        "ood": {},
    }

    if not ood_only:
        ptb_df = load_ptbxl_table(ecg_data_repo)
        dev_caps = {"train": 600, "val": 150, "test": 150}
        for split_name in ("train", "val", "test"):
            h5_path = out_dir / f"ptbxl_{split_name}.h5"
            src_h5 = (reuse_concepts_from / f"ptbxl_{split_name}.h5") if reuse_concepts_from is not None else None
            if src_h5 is not None:
                if not src_h5.exists():
                    raise FileNotFoundError(f"Missing source cache to reuse concepts from: {src_h5}")
                with h5py.File(src_h5, "r") as sf:
                    rec_ids = [_decode_str(x) for x in sf["record_id"][:]]
                    vals = sf["concepts_raw"][:].astype(np.float32)
                    msks = sf["concept_mask"][:].astype(np.float32)
                sub_pool = ptb_df.set_index("record_id_str")
                sub = sub_pool.loc[rec_ids].reset_index()
            else:
                sub = ptb_df[ptb_df["split"] == split_name].reset_index(drop=True)
                if preset == "dev":
                    sub = _stratified_sample_df(sub, dev_caps[split_name], seed=42)

            n = len(sub)
            if not overwrite and _h5_matches_count(h5_path, n, sig_len):
                print(f"[cache] Reusing existing {h5_path} (n={n}, sr={sr}Hz)")
            else:
                mode_str = "reusing concepts" if not extract_concepts else "extracting 500 Hz concepts"
                print(f"[cache] Building PTB-XL {split_name} @ {sr} Hz ({mode_str}, n={n}, workers={workers})...")
                signals = np.zeros((n, 12, sig_len), dtype=np.float16)
                if extract_concepts:
                    vals = np.zeros((n, len(CANONICAL_42)), dtype=np.float32)
                    msks = np.zeros((n, len(CANONICAL_42)), dtype=np.float32)
                tasks = [(i, p, sr, extract_concepts) for i, p in enumerate(sub["wf_path"])]
                failed_ids: List[str] = []
                with ProcessPoolExecutor(max_workers=workers) as ex:
                    for i, s_arr, v, m, ok in ex.map(_process_ptbxl_row, tasks, chunksize=32):
                        signals[i] = s_arr
                        if extract_concepts and v is not None and m is not None:
                            vals[i] = v
                            msks[i] = m
                        if not ok:
                            failed_ids.append(str(sub["record_id_str"].iloc[i]))
                if failed_ids:
                    raise RuntimeError(
                        f"[cache] {len(failed_ids)}/{n} PTB-XL {split_name} waveforms failed to load/preprocess "
                        f"(first IDs: {failed_ids[:10]})."
                    )
                _write_h5_cache(h5_path, signals, vals, msks, sub, has_superclass=True, sampling_rate=sr)
                del signals
            summary["splits"][split_name] = n

        # Persist train-only normalizers (copy when reusing concepts to guarantee bit-exact normalization)
        if reuse_concepts_from is not None and (reuse_concepts_from / "normalizer_42.json").exists() and (reuse_concepts_from / "age_stats.json").exists():
            shutil.copy2(reuse_concepts_from / "normalizer_42.json", out_dir / "normalizer_42.json")
            shutil.copy2(reuse_concepts_from / "age_stats.json", out_dir / "age_stats.json")
            age_norm = AgeNormalizer.load(out_dir / "age_stats.json")
        else:
            with h5py.File(out_dir / "ptbxl_train.h5", "r") as f:
                tr_vals = f["concepts_raw"][:]
                tr_msks = f["concept_mask"][:]
                tr_ages = f["age"][:]
            norm42 = ConceptNormalizer(get_schema("canonical"), q_lo=q_lo, q_hi=q_hi, clip_z=clip_z).fit(tr_vals, tr_msks)
            norm42.save(out_dir / "normalizer_42.json")
            age_norm = AgeNormalizer().fit(tr_ages)
            age_norm.save(out_dir / "age_stats.json")
        summary["age_stats"] = age_norm.to_dict()

    if not skip_ood:
        ood_df = load_ood_table(ecg_data_repo, cohorts=cohorts)
        combined_dir = ecg_data_repo / "combined" / "data"
        for cohort in cohorts:
            h5_path = out_dir / f"ood_{cohort}.h5"
            src_h5 = (reuse_concepts_from / f"ood_{cohort}.h5") if reuse_concepts_from is not None else None
            sub_cohort = ood_df[ood_df["source_dataset"] == cohort].reset_index(drop=True)

            if src_h5 is not None:
                if not src_h5.exists():
                    raise FileNotFoundError(f"Missing source OOD cache to reuse concepts from: {src_h5}")
                with h5py.File(src_h5, "r") as sf:
                    rec_ids = [_decode_str(x) for x in sf["record_id"][:]]
                    vals = sf["concepts_raw"][:].astype(np.float32)
                    msks = sf["concept_mask"][:].astype(np.float32)
                sub = sub_cohort.set_index("record_id_str").loc[rec_ids].reset_index()
            else:
                sub = sub_cohort
                if preset == "dev":
                    sub = _stratified_sample_df(sub, 120, seed=42).sort_values(["shard_file", "shard_idx"]).reset_index(drop=True)

            n = len(sub)
            if not overwrite and _h5_matches_count(h5_path, n, sig_len):
                print(f"[cache] Reusing existing {h5_path} (n={n}, sr={sr}Hz)")
            else:
                mode_str = "reusing concepts" if not extract_concepts else "extracting 500 Hz concepts"
                print(f"[cache] Building OOD {cohort} @ {sr} Hz ({mode_str}, n={n}, workers={workers})...")
                signals = np.zeros((n, 12, sig_len), dtype=np.float16)
                if extract_concepts:
                    vals = np.zeros((n, len(CANONICAL_42)), dtype=np.float32)
                    msks = np.zeros((n, len(CANONICAL_42)), dtype=np.float32)

                # Group by shard_file in chunks of 128 records (sorted by shard_idx inside shard for fast HDF5 reads)
                chunk_tasks: List[Tuple[str, np.ndarray, np.ndarray, int, bool]] = []
                for shard_name, grp in sub.groupby("shard_file", sort=False):
                    shard_path = str(combined_dir / str(shard_name))
                    grp_sorted = grp.assign(_out_pos=grp.index.to_numpy(dtype=np.int64)).sort_values("shard_idx")
                    pos_arr = grp_sorted["_out_pos"].to_numpy(dtype=np.int64)
                    idx_arr = grp_sorted["shard_idx"].to_numpy(dtype=np.int64)
                    for start in range(0, len(pos_arr), 128):
                        chunk_tasks.append(
                            (shard_path, pos_arr[start : start + 128], idx_arr[start : start + 128], sr, extract_concepts)
                        )

                with ProcessPoolExecutor(max_workers=workers) as ex:
                    for pos_c, s_c, v_c, m_c in ex.map(_process_ood_chunk, chunk_tasks):
                        signals[pos_c] = s_c
                        if extract_concepts and v_c is not None and m_c is not None:
                            vals[pos_c] = v_c
                            msks[pos_c] = m_c

                _write_h5_cache(h5_path, signals, vals, msks, sub, has_superclass=False, sampling_rate=sr)
                del signals
            summary["ood"][cohort] = n

    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 100 Hz or 500 Hz signal + 500 Hz concept HDF5 caches.")
    parser.add_argument("--preset", choices=("dev", "full"), default="dev")
    parser.add_argument("--sampling-rate", type=int, choices=(100, 500), default=100)
    parser.add_argument("--reuse-concepts-from", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--ecg-data-repo", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    parser.add_argument("--overwrite", "--force", dest="overwrite", action="store_true")
    parser.add_argument("--q-lo", type=float, default=0.01)
    parser.add_argument("--q-hi", type=float, default=0.99)
    parser.add_argument("--clip-z", type=float, default=5.0)
    parser.add_argument("--skip-ood", action="store_true")
    parser.add_argument("--ood-only", action="store_true")
    parser.add_argument("--cohorts", nargs="+", default=["georgia_ecg", "chapman_shaoxing", "code15"])
    args = parser.parse_args()

    default_suffix = "_500hz" if args.sampling_rate == 500 else ""
    out_dir = args.out_dir or Path(f"data/cache/{args.preset}{default_suffix}")
    repo = resolve_ecg_data_repo(args.ecg_data_repo)
    summary = build_cache(
        preset=args.preset,
        out_dir=out_dir,
        ecg_data_repo=repo,
        workers=args.workers,
        overwrite=args.overwrite,
        skip_ood=args.skip_ood,
        ood_only=args.ood_only,
        cohorts=args.cohorts,
        sampling_rate=args.sampling_rate,
        reuse_concepts_from=args.reuse_concepts_from,
        q_lo=args.q_lo,
        q_hi=args.q_hi,
        clip_z=args.clip_z,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
