"""Aggregate PTB-XL Fold-10 and Zero-Shot OOD evaluation JSONs into summary.{json,md}.

Usage:
    .venv/bin/python experiments/collect_results.py --runs-dir runs/full --out-dir experiments/results --cache-dir data/cache/full
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

try:
    import h5py
except ImportError:  # pragma: no cover
    h5py = None  # type: ignore[assignment]

from src.utils import SUPERCLASS_NAMES


def _fmt(val: Any, ndigits: int = 4) -> str:
    """Safely format a numeric metric or return an em-dash for missing values."""
    if val is None:
        return "—"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not np.isfinite(f):
        return "—"
    return f"{f:.{ndigits}f}"


def _fmt_signed(val: Optional[float], ndigits: int = 4) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    return f"{val:+.{ndigits}f}"


def _fmt_ci(val: Any, ci: Any, ndigits: int = 3) -> str:
    if val is None:
        return "—"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "—"
    if isinstance(ci, (list, tuple)) and len(ci) == 2 and ci[0] is not None and ci[1] is not None:
        return f"{f:.{ndigits}f} [{float(ci[0]):.{ndigits}f}, {float(ci[1]):.{ndigits}f}]"
    return f"{f:.{ndigits}f}"


def _summarize_cohort_slice(
    age: np.ndarray,
    sex: np.ndarray,
    clean: np.ndarray,
    role: str,
    superclass_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    n = int(len(age))
    out: Dict[str, Any] = {
        "n": n,
        "age_mean": round(float(np.mean(age)), 2) if n else None,
        "age_std": round(float(np.std(age)), 2) if n else None,
        "age_median": round(float(np.median(age)), 1) if n else None,
        "age_q25": round(float(np.percentile(age, 25)), 1) if n else None,
        "age_q75": round(float(np.percentile(age, 75)), 1) if n else None,
        "male_pct": round(100.0 * float(np.mean(sex)), 1) if n else None,
        "clean_pct": round(100.0 * float(np.mean(clean)), 1) if n else None,
        "role": role,
    }
    if superclass_mask is not None and len(superclass_mask) == n:
        out["superclasses"] = {
            name: int(superclass_mask[:, j].sum())
            for j, name in enumerate(SUPERCLASS_NAMES)
        }
        clean_mask = clean > 0.5
        if clean_mask.any():
            out["superclasses_0_clean"] = {
                name: int(superclass_mask[clean_mask, j].sum())
                for j, name in enumerate(SUPERCLASS_NAMES)
            }
    return out


def _collect_cohort_metadata(cache_dir: Optional[Path]) -> Optional[Dict[str, Any]]:
    if cache_dir is None or h5py is None or not cache_dir.exists():
        return None

    specs = [
        ("ptbxl_train", "PTB-XL Train (Folds 1–8)", "ptbxl_train.h5", "In-Domain Train"),
        ("ptbxl_val", "PTB-XL Val (Fold 9)", "ptbxl_val.h5", "Validation / Early Stop"),
        ("ptbxl_test", "PTB-XL Fold-10 Test", "ptbxl_test.h5", "In-Domain Benchmark"),
        ("georgia_ecg", "Georgia 12-Lead ECG", "ood_georgia_ecg.h5", "Zero-Shot OOD"),
        ("chapman_shaoxing", "Chapman-Shaoxing", "ood_chapman_shaoxing.h5", "Zero-Shot OOD"),
        ("code15", "CODE-15%", "ood_code15.h5", "Zero-Shot OOD"),
    ]
    cohorts: Dict[str, Any] = {}
    ood_ages, ood_sex, ood_clean = [], [], []
    all_ages, all_sex, all_clean = [], [], []

    for key, label, fname, role in specs:
        fpath = cache_dir / fname
        if not fpath.exists():
            continue
        with h5py.File(fpath, "r") as f:
            age = f["age"][:].astype(np.float64)
            sex = f["sex"][:].astype(np.float64)
            clean = f["is_clean"][:].astype(np.float64)
            sc = f["superclass_mask"][:] if "superclass_mask" in f else None
        entry = _summarize_cohort_slice(age, sex, clean, role, superclass_mask=sc)
        entry["label"] = label
        cohorts[key] = entry
        all_ages.append(age)
        all_sex.append(sex)
        all_clean.append(clean)

        if key == "ptbxl_test":
            c_idx = clean > 0.5
            if c_idx.any():
                sub = _summarize_cohort_slice(
                    age[c_idx],
                    sex[c_idx],
                    clean[c_idx],
                    "In-Domain Clean Subset",
                    superclass_mask=sc[c_idx] if sc is not None else None,
                )
                sub["label"] = "PTB-XL Fold-10 (`0_clean`)"
                cohorts["ptbxl_test_0_clean"] = sub
        elif key in {"georgia_ecg", "chapman_shaoxing", "code15"}:
            ood_ages.append(age)
            ood_sex.append(sex)
            ood_clean.append(clean)

    if ood_ages:
        entry_ood = _summarize_cohort_slice(
            np.concatenate(ood_ages),
            np.concatenate(ood_sex),
            np.concatenate(ood_clean),
            "Combined External OOD",
        )
        entry_ood["label"] = "Total Zero-Shot OOD"
        cohorts["ood_total"] = entry_ood

    if all_ages:
        entry_all = _summarize_cohort_slice(
            np.concatenate(all_ages),
            np.concatenate(all_sex),
            np.concatenate(all_clean),
            "Full Benchmark Corpus",
        )
        entry_all["label"] = "Grand Total (PTB-XL + OOD)"
        cohorts["grand_total"] = entry_all

    return cohorts or None


def _pick_best(
    candidates: List[Dict[str, Any]],
    metric_fn,
    higher_is_better: bool,
) -> Optional[Tuple[Dict[str, Any], float]]:
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for r in candidates:
        v = metric_fn(r)
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(fv):
            scored.append((fv, r))
    if not scored:
        return None
    best_val, best_run = (max if higher_is_better else min)(scored, key=lambda x: x[0])
    return best_run, best_val


def _append_best_leaderboard(lines: List[str], records: List[Dict[str, Any]]) -> None:
    lines.extend([
        "",
        "## 2. Best Models Leaderboard by Task & Regime",
        "",
        "| Category | Task | Criterion | Winner (`run_name`) | SR | Concept Set | Model | Observed Score | Companion Metric |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    queries = [
        ("Best Overall (In-Domain)", "both", "Min Age MAE (Fold 10)",
         [r for r in records if r.get("task") == "both"],
         lambda r: r["ptbxl_test"].get("age", {}).get("mae"), False,
         lambda r, v: f"Age MAE `{v:.4f}` yr", lambda r: f"Sex AUC `{_fmt(r['ptbxl_test'].get('sex', {}).get('auroc'))}` · `r_c={_fmt(r['ptbxl_test'].get('concepts', {}).get('continuous_r'), 3)}`"),
        ("Best Overall (In-Domain)", "both", "Max Sex AUROC (Fold 10)",
         [r for r in records if r.get("task") == "both"],
         lambda r: r["ptbxl_test"].get("sex", {}).get("auroc"), True,
         lambda r, v: f"Sex AUROC `{v:.4f}`", lambda r: f"Age MAE `{_fmt(r['ptbxl_test'].get('age', {}).get('mae'))}` yr · ECE `{_fmt(r['ptbxl_test'].get('sex', {}).get('ece'))}`"),
        ("Best Interpretable (`CEM`)", "both", "Max Sex AUROC (Fold 10)",
         [r for r in records if r.get("task") == "both" and r.get("model_type") == "cem"],
         lambda r: r["ptbxl_test"].get("sex", {}).get("auroc"), True,
         lambda r, v: f"Sex AUROC `{v:.4f}`", lambda r: f"Age MAE `{_fmt(r['ptbxl_test'].get('age', {}).get('mae'))}` yr · `r_c={_fmt(r['ptbxl_test'].get('concepts', {}).get('continuous_r'), 3)}`"),
        ("Best Interpretable (`CEM`)", "both", "Min OOD Macro Age MAE",
         [r for r in records if r.get("task") == "both" and r.get("model_type") == "cem"],
         lambda r: (r.get("ood") or {}).get("macro_avg", {}).get("age_mae"), False,
         lambda r, v: f"OOD Age MAE `{v:.4f}` yr", lambda r: f"OOD Sex AUC `{_fmt((r.get('ood') or {}).get('macro_avg', {}).get('sex_auroc'))}`"),
        ("Best Strictly Bottlenecked", "both", "Min Age MAE (`cbm_sequential` / `cbm_independent`)",
         [r for r in records if r.get("task") == "both" and r.get("model_type") in {"cbm_independent", "cbm_sequential"}],
         lambda r: r["ptbxl_test"].get("age", {}).get("mae"), False,
         lambda r, v: f"Age MAE `{v:.4f}` yr", lambda r: f"Sex AUC `{_fmt(r['ptbxl_test'].get('sex', {}).get('auroc'))}` · `r_c={_fmt(r['ptbxl_test'].get('concepts', {}).get('continuous_r'), 3)}`"),
        ("Best OOD Generalizer (Overall)", "both", "Min OOD Macro Age MAE",
         [r for r in records if r.get("task") == "both"],
         lambda r: (r.get("ood") or {}).get("macro_avg", {}).get("age_mae"), False,
         lambda r, v: f"OOD Age MAE `{v:.4f}` yr", lambda r: f"OOD Sex AUC `{_fmt((r.get('ood') or {}).get('macro_avg', {}).get('sex_auroc'))}`"),
        ("Best OOD Generalizer (Overall)", "both", "Max OOD Macro Sex AUROC",
         [r for r in records if r.get("task") == "both"],
         lambda r: (r.get("ood") or {}).get("macro_avg", {}).get("sex_auroc"), True,
         lambda r, v: f"OOD Sex AUROC `{v:.4f}`", lambda r: f"OOD Age MAE `{_fmt((r.get('ood') or {}).get('macro_avg', {}).get('age_mae'))}` yr"),
        ("Best Native `500 Hz` (`both`)", "both", "Max Fold-10 Sex AUROC",
         [r for r in records if r.get("task") == "both" and int(r.get("input_sr", 100)) == 500],
         lambda r: r["ptbxl_test"].get("sex", {}).get("auroc"), True,
         lambda r, v: f"Sex AUROC `{v:.4f}` (OOD `{_fmt((r.get('ood') or {}).get('macro_avg', {}).get('sex_auroc'))}`)",
         lambda r: f"Age MAE `{_fmt(r['ptbxl_test'].get('age', {}).get('mae'))}` · `r_c={_fmt(r['ptbxl_test'].get('concepts', {}).get('continuous_r'), 3)}`"),
        ("Best Single-Task (`Age`)", "age", "Min Fold-10 Age MAE",
         [r for r in records if r.get("task") == "age"],
         lambda r: r["ptbxl_test"].get("age", {}).get("mae"), False,
         lambda r, v: f"Age MAE `{v:.4f}` yr", lambda r: f"OOD Age MAE `{_fmt((r.get('ood') or {}).get('macro_avg', {}).get('age_mae'))}` yr"),
        ("Best Single-Task (`Sex`)", "sex", "Max Fold-10 Sex AUROC",
         [r for r in records if r.get("task") == "sex"],
         lambda r: r["ptbxl_test"].get("sex", {}).get("auroc"), True,
         lambda r, v: f"Sex AUROC `{v:.4f}`", lambda r: f"OOD Sex AUC `{_fmt((r.get('ood') or {}).get('macro_avg', {}).get('sex_auroc'))}`"),
    ]
    for cat, task, crit, cands, mfn, hib, sfmt, cfmt in queries:
        res = _pick_best(cands, mfn, hib)
        if res is None:
            continue
        r, v = res
        lines.append(
            f"| {cat} | `{task}` | {crit} | `{r['run_name']}` | `{r.get('input_sr', 100)} Hz` | "
            f"`{r['concept_set']}` | `{r['model_type']}` | {sfmt(r, v)} | {cfmt(r)} |"
        )


def collect_results(
    runs_dir: Path,
    out_dir: Path,
    cache_dir: Optional[Path] = Path("data/cache/full"),
) -> Dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, object]] = []

    if runs_dir.exists():
        for rdir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
            ptb_path = rdir / "eval_ptbxl_test.json"
            if not ptb_path.exists():
                continue
            ptb = json.loads(ptb_path.read_text())
            ood_path = rdir / "eval_ood.json"
            ood = json.loads(ood_path.read_text()) if ood_path.exists() else None
            records.append(
                {
                    "run_name": rdir.name,
                    "model_type": ptb.get("model_type"),
                    "input_sr": int(ptb.get("input_sr", 100)),
                    "concept_set": ptb.get("concept_set"),
                    "task": ptb.get("task"),
                    "age_bins": ptb.get("age_bins"),
                    "ptbxl_test": ptb,
                    "ood": ood,
                }
            )

    cohorts_meta = _collect_cohort_metadata(cache_dir)
    summary: Dict[str, object] = {
        "runs_dir": str(runs_dir),
        "n_runs": len(records),
        "runs": records,
    }
    if cohorts_meta is not None:
        summary["cohorts"] = cohorts_meta

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = [
        f"# ECG-AgeSex-CBM Benchmark Summary (`n = {len(records)}` runs from `{runs_dir}`)",
    ]

    # Table 1: Cohort & Dataset Overview
    lines.extend([
        "",
        "## 1. Cohort & Dataset Overview",
        "",
    ])
    if cohorts_meta is not None:
        lines.extend([
            "| Cohort / Split | N | Age Mean ± SD (yr) | Age Median [IQR] | Male (%) | `0_clean` (%) | Role |",
            "|---|---:|---:|---:|---:|---:|---|",
        ])
        order_keys = [
            "ptbxl_train", "ptbxl_val", "ptbxl_test", "ptbxl_test_0_clean",
            "georgia_ecg", "chapman_shaoxing", "code15", "ood_total", "grand_total",
        ]
        for k in order_keys:
            c = cohorts_meta.get(k)
            if not c:
                continue
            age_ms = f"{c['age_mean']:.1f} ± {c['age_std']:.1f}" if c.get("age_mean") is not None else "—"
            age_med = (
                f"{c['age_median']:.1f} [{c['age_q25']:.0f}–{c['age_q75']:.0f}]"
                if c.get("age_median") is not None
                else "—"
            )
            mpct = f"{c['male_pct']:.1f}%" if c.get("male_pct") is not None else "—"
            cpct = f"{c['clean_pct']:.1f}%" if c.get("clean_pct") is not None else "—"
            lines.append(
                f"| {c['label']} | {c['n']:,} | {age_ms} | {age_med} | {mpct} | {cpct} | {c['role']} |"
            )
    else:
        lines.append("_Cohort cache directory not found; skipped dataset demographic table._")

    # Derive dynamic benchmark counts for section/column headers
    n_ptb_test = next((r["ptbxl_test"].get("n_records") for r in records if r.get("ptbxl_test")), None)
    n_ptb_clean = next(
        (
            r["ptbxl_test"].get("age_0_clean", {}).get("n") or r["ptbxl_test"].get("sex_0_clean", {}).get("n")
            for r in records
            if r.get("ptbxl_test")
        ),
        None,
    )
    n_ood_tot = next((r["ood"].get("total_ood_records") for r in records if r.get("ood")), None)
    ood_counts: Dict[str, Optional[int]] = {}
    for ckey in ("georgia_ecg", "chapman_shaoxing", "code15"):
        ood_counts[ckey] = next(
            (r["ood"].get("cohorts", {}).get(ckey, {}).get("n_records") for r in records if r.get("ood")),
            None,
        )
    sc_counts: Dict[str, Optional[int]] = {}
    for sc in SUPERCLASS_NAMES:
        sc_counts[sc] = next(
            (
                r["ptbxl_test"].get("age", {}).get("delta_age_by_superclass", {}).get(sc, {}).get("n")
                for r in records
                if r.get("ptbxl_test", {}).get("age", {}).get("delta_age_by_superclass")
            ),
            None,
        )

    # Table 2: Best Models Leaderboard
    _append_best_leaderboard(lines, records)

    # Table 3: PTB-XL Fold 10 Performance (all runs)
    ptb_n_str = f"`n = {n_ptb_test:,}`" if n_ptb_test is not None else "`test`"
    lines.extend([
        "",
        f"## 3. PTB-XL Fold 10 ({ptb_n_str}) Performance — All Runs",
        "",
        "| Run | Concept Set | Model | SR | Task | Age MAE [95% CI] ↓ | Age RMSE ↓ | Age R² ↑ | Age-Bin Acc ↑ | Sex AUROC [95% CI] ↑ | Sex Acc ↑ | Sex ECE ↓ | Concept `r` ↑ | Excess Δ (Age / Sex) | OIS Excess ↓ |",
        "|---|---|---|---|---|---|---|---|---|---:|---:|---:|---:|---|---:|",
    ])
    for rec in records:
        p = rec["ptbxl_test"]
        age = p.get("age", {})
        sex = p.get("sex", {})
        con = p.get("concepts", {})
        exc = p.get("excess_leakage", {})
        ois = p.get("concept_ois", {})
        exc_str = "—"
        if exc:
            exc_str = f"{_fmt(exc.get('excess_age_mae_delta'), 3)} / {_fmt(exc.get('excess_sex_auroc_delta'), 4)}"
        bin_acc = age.get("age_bin_head_acc", age.get("age_bin_derived_acc"))
        lines.append(
            f"| `{rec['run_name']}` | `{rec['concept_set']}` | `{rec['model_type']}` | `{rec.get('input_sr', 100)} Hz` | `{rec['task']}` | "
            f"{_fmt_ci(age.get('mae'), age.get('mae_ci95'), 2)} | {_fmt(age.get('rmse'), 2)} | {_fmt(age.get('r2'), 4)} | {_fmt(bin_acc, 4)} | "
            f"{_fmt_ci(sex.get('auroc'), sex.get('auroc_ci95'), 4)} | {_fmt(sex.get('acc'), 4)} | {_fmt(sex.get('ece'), 4)} | "
            f"{_fmt(con.get('continuous_r'), 4)} | {exc_str} | {_fmt(ois.get('ois_excess'), 4)} |"
        )

    # Table 4: PTB-XL Fold 10 0_clean subset
    cln_n_str = f"`0_clean`, `n = {n_ptb_clean:,}`" if n_ptb_clean is not None else "`0_clean`"
    lines.extend([
        "",
        f"## 4. PTB-XL Fold 10 Clean-Quality Subset ({cln_n_str}) Performance",
        "",
        "| Run | SR | Task | `0_clean` Age MAE ↓ | `0_clean` Age R² ↑ | `0_clean` Sex AUROC ↑ | `0_clean` Sex Acc ↑ | `0_clean` Sex ECE ↓ |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for rec in records:
        p = rec["ptbxl_test"]
        a0 = p.get("age_0_clean", {})
        s0 = p.get("sex_0_clean", {})
        lines.append(
            f"| `{rec['run_name']}` | `{rec.get('input_sr', 100)} Hz` | `{rec['task']}` | "
            f"{_fmt(a0.get('mae'), 4)} | {_fmt(a0.get('r2'), 4)} | {_fmt(s0.get('auroc'), 4)} | "
            f"{_fmt(s0.get('acc'), 4)} | {_fmt(s0.get('ece'), 4)} |"
        )

    # Table 5: Zero-Shot External OOD Generalization (all runs)
    ood_tot_str = f"`{n_ood_tot:,}` Clean Adult ECGs" if n_ood_tot is not None else "Clean Adult ECGs"
    g_h = f"Georgia (`{ood_counts['georgia_ecg']:,}`)" if ood_counts["georgia_ecg"] is not None else "Georgia"
    c_h = f"Chapman (`{ood_counts['chapman_shaoxing']:,}`)" if ood_counts["chapman_shaoxing"] is not None else "Chapman"
    k_h = f"CODE-15% (`{ood_counts['code15']:,}`)" if ood_counts["code15"] is not None else "CODE-15%"
    lines.extend([
        "",
        f"## 5. Zero-Shot OOD Generalization ({ood_tot_str} — All Runs)",
        "",
        f"| Run | SR | Task | {g_h} Age MAE / Sex AUC | {c_h} Age MAE / Sex AUC | {k_h} Age MAE / Sex AUC | Macro Avg Age MAE ↓ / Sex AUC ↑ |",
        "|---|---|---|---|---|---|---|",
    ])
    for rec in records:
        ood = rec.get("ood") or {}
        cohorts = ood.get("cohorts", {})
        macro = ood.get("macro_avg", {})

        def _fmt_ood_pair(c_key: str) -> str:
            c = cohorts.get(c_key, {})
            return f"{_fmt(c.get('age', {}).get('mae'), 4)} / {_fmt(c.get('sex', {}).get('auroc'), 4)}"

        lines.append(
            f"| `{rec['run_name']}` | `{rec.get('input_sr', 100)} Hz` | `{rec['task']}` | "
            f"{_fmt_ood_pair('georgia_ecg')} | {_fmt_ood_pair('chapman_shaoxing')} | {_fmt_ood_pair('code15')} | "
            f"{_fmt(macro.get('age_mae'), 4)} / {_fmt(macro.get('sex_auroc'), 4)} |"
        )

    # Table 6: Native 500 Hz vs 100 Hz Paired Delta Comparison
    by_key = {(r.get("concept_set"), r.get("model_type"), r.get("task"), int(r.get("input_sr", 100))): r for r in records}
    pairs = [
        ("rich", "cbm_independent", "both"),
        ("rich", "cbm_sequential", "both"),
        ("rich", "cbm_joint", "both"),
        ("rich", "cem", "both"),
        ("rich", "multitask", "both"),
        ("rich", "blackbox", "both"),
        ("minimal_subset", "cem", "both"),
        ("rich", "cem", "age"),
        ("rich", "cem", "sex"),
    ]
    n_pairs_avail = sum(1 for cs, mt, tk in pairs if (cs, mt, tk, 100) in by_key and (cs, mt, tk, 500) in by_key)
    lines.extend([
        "",
        f"## 6. Native `500 Hz` vs. `100 Hz` Paired Delta Comparison (`{n_pairs_avail}` Pairs)",
        "",
        "| Pair (`concept_set · model · task`) | Fold-10 Age MAE (100 → 500, Δ ↓) | Fold-10 Sex AUC (100 → 500, Δ ↑) | Concept `r` (100 → 500, Δ ↑) | OOD Age MAE (100 → 500, Δ ↓) | OOD Sex AUC (100 → 500, Δ ↑) |",
        "|---|---|---|---|---|---|",
    ])
    for cs, mt, tk in pairs:
        r100 = by_key.get((cs, mt, tk, 100))
        r500 = by_key.get((cs, mt, tk, 500))
        if not r100 or not r500:
            continue

        def _delta_pair(fn, nd: int = 4) -> str:
            v1 = fn(r100)
            v2 = fn(r500)
            if v1 is None or v2 is None:
                return "—"
            return f"{float(v1):.{nd}f} → {float(v2):.{nd}f} ({_fmt_signed(float(v2) - float(v1), nd)})"

        lines.append(
            f"| `{cs} · {mt} · {tk}` | "
            f"{_delta_pair(lambda r: r['ptbxl_test'].get('age', {}).get('mae'), 3)} | "
            f"{_delta_pair(lambda r: r['ptbxl_test'].get('sex', {}).get('auroc'), 4)} | "
            f"{_delta_pair(lambda r: r['ptbxl_test'].get('concepts', {}).get('continuous_r'), 4)} | "
            f"{_delta_pair(lambda r: (r.get('ood') or {}).get('macro_avg', {}).get('age_mae'), 3)} | "
            f"{_delta_pair(lambda r: (r.get('ood') or {}).get('macro_avg', {}).get('sex_auroc'), 4)} |"
        )

    # Table 7: Bottleneck Faithfulness, Leakage Probes & Uncertainty Calibration
    lines.extend([
        "",
        "## 7. Bottleneck Faithfulness, Leakage Probes & Uncertainty Calibration",
        "",
        "| Run | SR | Concept Pres. F1 ↑ | Excess Δ Age / Sex | OIS Excess ↓ | CEM Probe ΔR² Age / ΔAUC Sex | Age `1σ` Cov (68.3%) | Age `2σ` Cov (95.4%) | Err-Det AUC (Age / Sex) | Sex Brier ↓ |",
        "|---|---|---:|---|---|---|---:|---:|---|---:|",
    ])
    for rec in records:
        p = rec["ptbxl_test"]
        age = p.get("age", {})
        sex = p.get("sex", {})
        con = p.get("concepts", {})
        exc = p.get("excess_leakage", {})
        ois = p.get("concept_ois", {})
        prb = p.get("embedding_residual_probe", {})
        exc_str = f"{_fmt(exc.get('excess_age_mae_delta'), 3)} / {_fmt(exc.get('excess_sex_auroc_delta'), 4)}" if exc else "—"
        prb_str = f"{_fmt(prb.get('age_residual_gain'), 3)} / {_fmt(prb.get('sex_residual_gain'), 3)}" if prb else "—"
        err_str = f"{_fmt(age.get('age_err_det_auroc'), 3)} / {_fmt(sex.get('sex_err_det_auroc'), 3)}"
        c1 = f"{100.0 * float(age['cov_1sigma']):.1f}%" if age.get("cov_1sigma") is not None else "—"
        c2 = f"{100.0 * float(age['cov_2sigma']):.1f}%" if age.get("cov_2sigma") is not None else "—"
        lines.append(
            f"| `{rec['run_name']}` | `{rec.get('input_sr', 100)} Hz` | {_fmt(con.get('presence_f1'), 4)} | "
            f"{exc_str} | {_fmt(ois.get('ois_excess'), 4)} | {prb_str} | {c1} | {c2} | {err_str} | {_fmt(sex.get('brier'), 4)} |"
        )

    # Table 8: Zero-Shot OOD Concept Transfer & Superclass ECG-Age Gap (Rich Both Runs)
    rich_both_runs = [
        r for r in records
        if r.get("task") == "both" and r.get("concept_set") == "rich" and r.get("model_type") != "blackbox"
    ]
    lines.extend([
        "",
        "## 8a. Zero-Shot OOD Concept Fidelity & GT-Concept Interventions (`rich · both`)",
        "",
        "| Run | SR | PTB-XL `r_c` | Georgia `r_c` / `F1` | Chapman `r_c` / `F1` | CODE-15% `r_c` / `F1` | Georgia GT-Int Age MAE / Sex AUC |",
        "|---|---|---:|---|---|---|---|",
    ])
    for rec in rich_both_runs:
        p_rc = rec["ptbxl_test"].get("concepts", {}).get("continuous_r")
        cohorts = (rec.get("ood") or {}).get("cohorts", {})

        def _ood_con(ckey: str) -> str:
            c = cohorts.get(ckey, {}).get("concepts", {})
            return f"{_fmt(c.get('continuous_r'), 3)} / {_fmt(c.get('presence_f1'), 3)}"

        g_gt = cohorts.get("georgia_ecg", {}).get("gt_concept_intervention", {})
        gt_str = f"{_fmt(g_gt.get('age_mae_gt_concepts'), 3)} / {_fmt(g_gt.get('sex_auroc_gt_concepts'), 4)}" if g_gt else "—"
        lines.append(
            f"| `{rec['run_name']}` | `{rec.get('input_sr', 100)} Hz` | {_fmt(p_rc, 4)} | "
            f"{_ood_con('georgia_ecg')} | {_ood_con('chapman_shaoxing')} | {_ood_con('code15')} | {gt_str} |"
        )

    sc_headers = [
        f"`{s}` (n={sc_counts[s]:,})" if sc_counts[s] is not None else f"`{s}`"
        for s in SUPERCLASS_NAMES
    ]
    lines.extend([
        "",
        "## 8b. PTB-XL Fold-10 Superclass ECG-Age Gap `Δ_age = ŷ - y` (`rich · both`, years)",
        "",
        f"| Run | SR | {' | '.join(sc_headers)} | Overall `Δ_age` Mean ± SD |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    for rec in records:
        if rec.get("task") != "both" or rec.get("concept_set") != "rich":
            continue
        age = rec["ptbxl_test"].get("age", {})
        sc_map = age.get("delta_age_by_superclass", {})
        scs = [_fmt(sc_map.get(s, {}).get("delta_age_mean"), 2) for s in SUPERCLASS_NAMES]
        lines.append(
            f"| `{rec['run_name']}` | `{rec.get('input_sr', 100)} Hz` | "
            + " | ".join(scs)
            + f" | {_fmt(age.get('delta_age_mean'), 2)} ± {_fmt(age.get('delta_age_std'), 2)} |"
        )

    # Table 9: CBM Training Procedures Comparison (Independent vs. Sequential vs. Joint)
    cbm_compare_rows: List[Tuple[str, int, str]] = [
        ("rich", 100, "both"),
        ("rich", 500, "both"),
        ("minimal_subset", 100, "both"),
        ("minimal", 100, "both"),
        ("rich", 100, "age"),
        ("rich", 100, "sex"),
    ]
    lines.extend([
        "",
        "## 9. CBM Training Procedures Comparison: Independent vs. Sequential vs. Joint (Koh et al., 2020)",
        "",
        "| Setting (`cset · SR · task`) | Procedure | Run | Fold-10 `k=0` Age MAE ↓ / Sex AUC ↑ | Oracle `k=K` GT Age MAE ↓ / Sex AUC ↑ | `Δ` Intervention Gain | Concept `r_c` ↑ | Excess Leakage `Δ` (Age / Sex) | OOD Macro Age MAE ↓ / Sex AUC ↑ |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    proc_labels = {
        "cbm_independent": "Independent (`c_gt → y`)",
        "cbm_sequential": "Sequential (`ĉ.detach() → y`)",
        "cbm_joint": "Joint (`L_t + λL_c`, `RandInt`)",
    }
    for cset_k, sr_k, tk_k in cbm_compare_rows:
        for mt_k in ("cbm_independent", "cbm_sequential", "cbm_joint"):
            r = by_key.get((cset_k, mt_k, tk_k, sr_k))
            if not r:
                continue
            p = r.get("ptbxl_test", {})
            age0 = p.get("age", {}).get("mae")
            sex0 = p.get("sex", {}).get("auroc")
            iv_u = (p.get("interventions") or {}).get("uncertainty") or []
            iv_last = iv_u[-1] if iv_u else {}
            age_gt = iv_last.get("age_mae")
            sex_gt = iv_last.get("sex_auroc")
            gain_parts = []
            if age0 is not None and age_gt is not None:
                gain_parts.append(f"{float(age_gt) - float(age0):+.2f} yr")
            if sex0 is not None and sex_gt is not None:
                gain_parts.append(f"{float(sex_gt) - float(sex0):+.4f}")
            gain_str = " / ".join(gain_parts) if gain_parts else "—"
            rc = p.get("concepts", {}).get("continuous_r")
            exc = p.get("excess_leakage", {})
            exc_str = f"{_fmt(exc.get('excess_age_mae_delta'), 3)} / {_fmt(exc.get('excess_sex_auroc_delta'), 4)}" if exc else "—"
            macro = (r.get("ood") or {}).get("macro_avg", {})
            lines.append(
                f"| `{cset_k} · {sr_k}Hz · {tk_k}` | {proc_labels[mt_k]} | `{r['run_name']}` | "
                f"{_fmt(age0, 3)} / {_fmt(sex0, 4)} | {_fmt(age_gt, 3)} / {_fmt(sex_gt, 4)} | "
                f"{gain_str} | {_fmt(rc, 4)} | {exc_str} | "
                f"{_fmt(macro.get('age_mae'), 3)} / {_fmt(macro.get('sex_auroc'), 4)} |"
            )

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect evaluation JSONs into summary.{json,md}.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/full"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/results"))
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/cache/full"),
        help="Optional HDF5 cache directory for Cohort & Dataset Overview demographics.",
    )
    args = parser.parse_args()
    summary = collect_results(args.runs_dir, args.out_dir, cache_dir=args.cache_dir)
    print(f"Collected {summary['n_runs']} runs -> {args.out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
