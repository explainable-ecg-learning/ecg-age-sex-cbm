"""Benchmark the 500 Hz NeuroKit2 concept extractor against PTB-XL Zenodo 7610236 soft segmentations
and audit physiological sanity + expected age/sex correlations on non-Zenodo concepts.

Usage:
    .venv/bin/python -m src.concepts.validate_zenodo --max-records 500 --out-dir runs/validation/zenodo_extractor_audit
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import wfdb
from scipy.stats import pearsonr

from src.concepts.extractor import extract_concepts_500hz
from src.concepts.schema import CANONICAL_42
from src.data.repo_bridge import preprocess_ecg_500hz
from src.utils import parse_sex_is_male

_NAME_TO_IDX = {s.name: i for i, s in enumerate(CANONICAL_42)}


def _contiguous_spans(mask_1d: np.ndarray, min_len: int = 2) -> List[Tuple[int, int]]:
    idx = np.where(mask_1d)[0]
    if idx.size == 0:
        return []
    splits = np.where(np.diff(idx) > 1)[0] + 1
    groups = np.split(idx, splits)
    return [(int(g[0]), int(g[-1]) + 1) for g in groups if len(g) >= min_len]


def _extract_zenodo_lead2_reference(seg_1000x12x24: np.ndarray) -> Dict[str, Optional[float]]:
    """Derive wave presence fractions and intervals from Zenodo 7610236 100 Hz Lead II soft masks.

    Class indices (README_segmentations.txt):
      P: 0..4, PQ: 5, QRS: 6..14 (R_peak ~ 10), ST: 15..17, T: 18..22, TP: 23.
    """
    u8 = seg_1000x12x24.astype(np.float32)
    probs = u8 / np.maximum(u8.sum(axis=-1, keepdims=True), 1.0)
    lead2 = probs[:, 1, :]  # (1000, 24) @ 100 Hz -> 10 ms/sample

    p_prob = lead2[:, 0:5].sum(axis=-1)
    qrs_prob = lead2[:, 6:15].sum(axis=-1)
    t_prob = lead2[:, 18:23].sum(axis=-1)

    qrs_spans = _contiguous_spans(qrs_prob > 0.5, min_len=3)
    p_spans = _contiguous_spans(p_prob > 0.5, min_len=2)
    t_spans = _contiguous_spans(t_prob > 0.5, min_len=4)

    n_beats = len(qrs_spans)
    if n_beats < 2:
        return {}

    qrs_centers = [0.5 * (a + b) for a, b in qrs_spans]
    rr_s = np.diff(qrs_centers) * 0.01
    rr_valid = rr_s[(rr_s >= 0.30) & (rr_s <= 2.0)]
    med_rr_s = float(np.median(rr_valid)) if rr_valid.size > 0 else 0.85
    hr_bpm = 60.0 / med_rr_s if med_rr_s > 0.2 else None

    p_cnt = qrs_cnt = t_cnt = pr_cnt = st_cnt = qt_cnt = 0
    p_durs, qrs_durs, t_durs, pr_durs, st_durs, qt_durs = [], [], [], [], [], []

    for i, (qa, qb) in enumerate(qrs_spans):
        q_dur = (qb - qa) * 10.0
        if 40.0 <= q_dur <= 240.0:
            qrs_cnt += 1
            qrs_durs.append(q_dur)

        # Nearest preceding P span within 400 ms
        prev_lim = qrs_spans[i - 1][1] if i > 0 else 0
        cand_p = [sp for sp in p_spans if prev_lim <= sp[0] and sp[1] <= qa + 2 and (qa - sp[0]) <= 40]
        if cand_p:
            pa, pb = cand_p[-1]
            p_cnt += 1
            pd_ms = (pb - pa) * 10.0
            if 20.0 <= pd_ms <= 240.0:
                p_durs.append(pd_ms)
            pr_ms = (qa - pa) * 10.0
            if 60.0 <= pr_ms <= 400.0:
                pr_cnt += 1
                pr_durs.append(pr_ms)

        # Nearest following T span before next QRS
        next_lim = qrs_spans[i + 1][0] if i + 1 < n_beats else 1000
        cand_t = [sp for sp in t_spans if qb - 2 <= sp[0] and sp[1] <= next_lim and (sp[1] - qa) <= 70]
        if cand_t:
            ta, tb = cand_t[0]
            t_cnt += 1
            td_ms = (tb - ta) * 10.0
            if 60.0 <= td_ms <= 350.0:
                t_durs.append(td_ms)
            st_ms = (ta - qb) * 10.0
            if 15.0 <= st_ms <= 250.0:
                st_cnt += 1
                st_durs.append(st_ms)
            qt_ms = (tb - qa) * 10.0
            if 200.0 <= qt_ms <= 660.0:
                qt_cnt += 1
                qt_durs.append(qt_ms)

    qt_med = float(np.median(qt_durs)) if qt_durs else None
    qtc_f = (qt_med / (med_rr_s ** (1.0 / 3.0))) if (qt_med is not None and med_rr_s > 0.2) else None

    return {
        "P_present": p_cnt / float(n_beats),
        "QRS_present": qrs_cnt / float(n_beats),
        "T_present": t_cnt / float(n_beats),
        "PR_present": pr_cnt / float(n_beats),
        "ST_present": st_cnt / float(n_beats),
        "QT_present": qt_cnt / float(n_beats),
        "P_dur": float(np.median(p_durs)) if p_durs else None,
        "QRS_dur": float(np.median(qrs_durs)) if qrs_durs else None,
        "T_dur": float(np.median(t_durs)) if t_durs else None,
        "PR_dur": float(np.median(pr_durs)) if pr_durs else None,
        "ST_dur": float(np.median(st_durs)) if st_durs else None,
        "QT_dur": qt_med,
        "HR_bpm": hr_bpm,
        "QTc_Fridericia": qtc_f,
    }


def _worker_extract_ptbxl(args: Tuple[int, str]) -> Tuple[int, np.ndarray, np.ndarray]:
    ecg_id, wf_path = args
    sig, _ = wfdb.rdsamp(wf_path)
    sig_500 = preprocess_ecg_500hz(sig.T, orig_fs=500)
    if sig_500 is None:
        return ecg_id, np.zeros(len(CANONICAL_42), dtype=np.float32), np.zeros(len(CANONICAL_42), dtype=np.float32)
    vals, msk = extract_concepts_500hz(sig_500, fs=500)
    return ecg_id, vals, msk


def run_zenodo_audit(
    ecg_data_repo: Path,
    out_dir: Path,
    max_records: int = 500,
    workers: int = 8,
) -> Dict[str, object]:
    ptb_dir = ecg_data_repo / "ptbxl" / "data"
    err_csv = ecg_data_repo / "ptbxl" / "quality" / "error_labels.csv"
    seg_zip_path = ptb_dir / "ptbxl_segmentations_8bit.zip"

    db = pd.read_csv(ptb_dir / "ptbxl_database.csv", index_col="ecg_id")
    err = pd.read_csv(err_csv, index_col="ecg_id").reindex(db.index)
    sev = pd.to_numeric(err["severity_tier"].astype(str).str.slice(0, 1), errors="coerce").fillna(99).astype(int)
    valid = (
        db["age"].notna()
        & (db["age"] >= 18)
        & (db["age"] <= 89)
        & db["sex"].isin([0, 1])
        & (sev <= 2)
        & (err["err_longitudinal_demo_conflict"].fillna(1) == 0)
    )
    df = db.loc[valid].copy()
    df["sex_is_male"] = [parse_sex_is_male(s, "ptbxl") for s in df["sex"]]

    # Index zip members
    with zipfile.ZipFile(seg_zip_path, "r") as zf:
        member_map: Dict[int, str] = {}
        for info in zf.infolist():
            if not info.is_dir():
                m = re.match(r"^0*(\d+)(?:\..+)?$", Path(info.filename).name)
                if m:
                    member_map[int(m.group(1))] = info.filename

    df = df[df.index.isin(member_map)]
    # Prefer Fold 10 + deterministic stratified sample
    df_f10 = df[df["strat_fold"] == 10]
    df_rest = df[df["strat_fold"] != 10]
    chosen = pd.concat([df_f10, df_rest], axis=0).iloc[:max_records]

    tasks = [(int(eid), str(ptb_dir / row["filename_hr"])) for eid, row in chosen.iterrows()]
    ext_vals: Dict[int, np.ndarray] = {}
    ext_mask: Dict[int, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for eid, vals, msk in ex.map(_worker_extract_ptbxl, tasks, chunksize=16):
            ext_vals[eid] = vals
            ext_mask[eid] = msk

    zen_refs: Dict[int, Dict[str, Optional[float]]] = {}
    with zipfile.ZipFile(seg_zip_path, "r") as zf:
        for eid in chosen.index:
            raw = zf.read(member_map[int(eid)])
            arr = np.asarray(np.load(io.BytesIO(raw), allow_pickle=True))
            zen_refs[int(eid)] = _extract_zenodo_lead2_reference(arr)

    # 1. Zenodo-overlapping comparison
    overlap_concepts = [
        "P_present", "QRS_present", "T_present", "PR_present", "ST_present", "QT_present",
        "P_dur", "PR_dur", "QRS_dur", "ST_dur", "T_dur", "QT_dur", "HR_bpm", "QTc_Fridericia",
    ]
    overlap_metrics: Dict[str, Dict[str, object]] = {}
    for cname in overlap_concepts:
        cidx = _NAME_TO_IDX[cname]
        xs, ys = [], []
        for eid in chosen.index:
            eid_i = int(eid)
            zv = zen_refs[eid_i].get(cname)
            if zv is None or ext_mask[eid_i][cidx] < 0.5:
                continue
            xs.append(float(ext_vals[eid_i][cidx]))
            ys.append(float(zv))
        if len(xs) >= 10:
            x_arr, y_arr = np.asarray(xs), np.asarray(ys)
            mae = float(np.mean(np.abs(x_arr - y_arr)))
            bias = float(np.mean(x_arr - y_arr))
            r_val = float(pearsonr(x_arr, y_arr)[0]) if np.std(x_arr) > 1e-6 and np.std(y_arr) > 1e-6 else None
            entry: Dict[str, object] = {
                "n": len(xs),
                "mae": round(mae, 3),
                "bias": round(bias, 3),
                "pearson_r": round(r_val, 4) if r_val is not None else None,
            }
            if cname.endswith("_present"):
                xb = (x_arr >= 0.5).astype(int)
                yb = (y_arr >= 0.5).astype(int)
                tp = int(np.sum((xb == 1) & (yb == 1)))
                fp = int(np.sum((xb == 1) & (yb == 0)))
                fn = int(np.sum((xb == 0) & (yb == 1)))
                f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
                entry["presence_f1"] = round(float(f1), 4)
            overlap_metrics[cname] = entry

    # 2. Physiological sanity & demographic correlations across all 42 concepts
    ages = chosen["age"].to_numpy(dtype=np.float64)
    sexes = chosen["sex_is_male"].to_numpy(dtype=np.float64)
    mat_v = np.stack([ext_vals[int(eid)] for eid in chosen.index], axis=0)
    mat_m = np.stack([ext_mask[int(eid)] for eid in chosen.index], axis=0)

    sanity_metrics: Dict[str, Dict[str, object]] = {}
    for k, spec in enumerate(CANONICAL_42):
        obs_mask = mat_m[:, k] > 0.5
        cov = float(obs_mask.mean())
        obs_v = mat_v[obs_mask, k]
        if obs_v.size >= 10:
            r_age = float(pearsonr(obs_v, ages[obs_mask])[0]) if np.std(obs_v) > 1e-6 else 0.0
            r_sex = float(pearsonr(obs_v, sexes[obs_mask])[0]) if np.std(obs_v) > 1e-6 else 0.0
            sanity_metrics[spec.name] = {
                "coverage": round(cov, 4),
                "mean": round(float(obs_v.mean()), 4),
                "std": round(float(obs_v.std()), 4),
                "r_with_age": round(r_age, 4),
                "r_with_male": round(r_sex, 4),
            }
        else:
            sanity_metrics[spec.name] = {"coverage": round(cov, 4)}

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "n_records": len(chosen),
        "zenodo_overlap": overlap_metrics,
        "all_concepts_sanity": sanity_metrics,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        f"# Zenodo 7610236 Concept Extractor Audit (`n = {len(chosen)}` PTB-XL records)",
        "",
        "## 1. Zenodo-Overlapping Concepts (`500 Hz` NeuroKit2 vs `100 Hz` Zenodo Lead II)",
        "",
        "| Concept | N | MAE | Bias | Pearson r | Presence F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cname in overlap_concepts:
        m = overlap_metrics.get(cname, {})
        lines.append(
            f"| `{cname}` | {m.get('n', 0)} | {m.get('mae', '—')} | {m.get('bias', '—')} | "
            f"{m.get('pearson_r', '—')} | {m.get('presence_f1', '—')} |"
        )
    lines.extend([
        "",
        "## 2. All-42 Physiological Sanity & Demographic Correlations",
        "",
        "| Concept | Units | Coverage | Mean | Std | r(Age) | r(Male) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for spec in CANONICAL_42:
        m = sanity_metrics.get(spec.name, {})
        lines.append(
            f"| `{spec.name}` | {spec.unit} | {m.get('coverage', 0):.3f} | {m.get('mean', '—')} | "
            f"{m.get('std', '—')} | {m.get('r_with_age', '—')} | {m.get('r_with_male', '—')} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate 500 Hz NeuroKit2 concept extractor against Zenodo 7610236.")
    parser.add_argument("--ecg-data-repo", type=Path, default=Path(os.environ.get("ECG_DATA_REPO", "../ecg-data-repo")))
    parser.add_argument("--max-records", type=int, default=500)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/validation/zenodo_extractor_audit"))
    args = parser.parse_args()

    summary = run_zenodo_audit(args.ecg_data_repo, args.out_dir, max_records=args.max_records, workers=args.workers)
    print(f"Audited {summary['n_records']} records -> {args.out_dir}")
    for k in ("P_present", "PR_dur", "QRS_dur", "QT_dur", "HR_bpm", "QTc_Fridericia"):
        print(f"  {k:16s}: {summary['zenodo_overlap'].get(k)}")


if __name__ == "__main__":
    main()
