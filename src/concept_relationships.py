"""Empirical, multivariate, and model-aligned Concept–Task Relationship Analysis (Age vs. Sex).

Analyzes all 42 canonical / 38 rich heartbeat concepts across PTB-XL and Zero-Shot OOD
cohorts (`Georgia`, `Chapman-Shaoxing`, `CODE-15%`):
  1. Per-concept univariate & partial associations controlling for the other demographic,
     plus Mardia circular-linear R for frontal axes (`QRS_axis_deg`, `T_axis_deg`),
     Sex Cohen's d & AUROC, Age slope per decade, and Task Specificity / Role.
  2. Cross-cohort directional sign & effect stability (`PTB-XL Fold-10` vs. OOD cohorts).
  3. Sex-stratified Age-decade trajectories (`<40` .. `80+`) and `Age × Sex` interaction slopes.
  4. Multivariate physiological concept-group predictive power (`Standalone` & `Leave-One-Group-Out`
     via RidgeCV / LogisticRegression trained strictly on PTB-XL train folds 1–8).
  5. Pairwise `38 × 38` concept Spearman collinearity matrix & top correlated pairs.
  6. Trained CBM / CEM model-learned weights & counterfactuals vs. empirical physiology.

Usage:
    .venv/bin/python -m src.concept_relationships \
        --cache-dir data/cache/full --runs-dir runs/full --out-dir experiments/results
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import h5py
import numpy as np
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

from src.concepts.schema import CANONICAL_42, ConceptNormalizer, ConceptSchema, get_schema
from src.utils import AGE_BIN_LABELS, ages_to_bins

COHORT_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("ptbxl_train", "PTB-XL Train (Folds 1–8)", "ptbxl_train.h5"),
    ("ptbxl_val", "PTB-XL Val (Fold 9)", "ptbxl_val.h5"),
    ("ptbxl_test", "PTB-XL Fold-10 Test", "ptbxl_test.h5"),
    ("ood_georgia_ecg", "Georgia 12-Lead ECG", "ood_georgia_ecg.h5"),
    ("ood_chapman_shaoxing", "Chapman-Shaoxing", "ood_chapman_shaoxing.h5"),
    ("ood_code15", "CODE-15%", "ood_code15.h5"),
)

COHORT_LABELS: Dict[str, str] = {k: lbl for k, lbl, _ in COHORT_SPECS}
COHORT_LABELS["ptbxl_all"] = "PTB-XL All (Folds 1–10)"
COHORT_LABELS["ood_pooled"] = "OOD Pooled (Georgia + Chapman + CODE-15%)"

GROUP_LABELS: Dict[str, str] = {
    "1_wave_presence": "1. Wave Presence",
    "2_wave_durations": "2. Wave Durations",
    "3_intervals": "3. Intervals",
    "4_lead2_u_amps": "4. Lead-II & U Amps",
    "5_precordial_voltages": "5. Precordial Voltages",
    "6_axes_repol": "6. Axes & Repolarization",
    "7_rhythm_hrv": "7. Rhythm & HRV",
    "1_interval_presence": "Interval Presence",
}

RICH_GROUP_ORDER: Tuple[str, ...] = (
    "1_wave_presence",
    "2_wave_durations",
    "3_intervals",
    "4_lead2_u_amps",
    "5_precordial_voltages",
    "6_axes_repol",
    "7_rhythm_hrv",
)

STABILITY_COHORTS: Tuple[str, ...] = (
    "ptbxl_test",
    "ood_georgia_ecg",
    "ood_chapman_shaoxing",
    "ood_code15",
)


def _sf(val: Any, ndigits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def _fmt(val: Any, ndigits: int = 4) -> str:
    f = _sf(val, ndigits)
    return "—" if f is None else f"{f:.{ndigits}f}"


def _fmt_signed(val: Any, ndigits: int = 3) -> str:
    f = _sf(val, ndigits)
    return "—" if f is None else f"{f:+.{ndigits}f}"


def _pearsonr_safe(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if x.size < 3 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return None
    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    denom = float(np.sqrt(np.sum(xc * xc) * np.sum(yc * yc)))
    if denom <= 1e-12:
        return None
    val = float(np.sum(xc * yc) / denom)
    return max(-1.0, min(1.0, val))


def _spearmanr_safe(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if x.size < 3 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return None
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    return _pearsonr_safe(rx, ry)


def _cosine_sim_safe(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return None
    return float(np.dot(a, b) / (na * nb))


def _residualize_on_covariate(v: np.ndarray, covar: np.ndarray) -> Optional[np.ndarray]:
    if v.size < 4 or float(np.std(covar)) <= 1e-12:
        return v
    X = np.column_stack([np.ones(covar.shape[0], dtype=np.float64), covar])
    beta, *_ = np.linalg.lstsq(X, v, rcond=None)
    return v - X @ beta


def _partial_corr_and_slope(
    x: np.ndarray, target: np.ndarray, covar: np.ndarray
) -> Tuple[Optional[float], Optional[float]]:
    """Compute partial Pearson r(x, target | covar) and OLS slope of target in x ~ 1 + target + covar."""
    if x.size < 5 or float(np.std(x)) <= 1e-12 or float(np.std(target)) <= 1e-12:
        return None, None
    rx = _residualize_on_covariate(x, covar)
    rt = _residualize_on_covariate(target, covar)
    if rx is None or rt is None:
        return None, None
    pr = _pearsonr_safe(rx, rt)
    var_t = float(np.var(rt))
    slope = float(np.cov(rt, rx, ddof=0)[0, 1] / var_t) if var_t > 1e-12 else None
    return pr, slope


def _circular_linear_r(deg_vals: np.ndarray, target: np.ndarray) -> Optional[float]:
    """Mardia circular-linear correlation R in [0, 1] between angle (degrees) and scalar target."""
    if deg_vals.size < 5 or float(np.std(target)) <= 1e-12:
        return None
    rad = np.deg2rad(deg_vals)
    c = np.cos(rad)
    s = np.sin(rad)
    rxc = _pearsonr_safe(target, c)
    rxs = _pearsonr_safe(target, s)
    rcs = _pearsonr_safe(c, s)
    if rxc is None or rxs is None or rcs is None:
        return None
    denom = 1.0 - rcs * rcs
    if denom <= 1e-12:
        return None
    r2 = (rxc * rxc + rxs * rxs - 2.0 * rxc * rxs * rcs) / denom
    return float(math.sqrt(max(0.0, min(1.0, r2))))


def _load_cohort_concepts(cache_dir: Path) -> Dict[str, Dict[str, Any]]:
    cohorts: Dict[str, Dict[str, Any]] = {}
    for key, label, fname in COHORT_SPECS:
        fpath = cache_dir / fname
        if not fpath.exists():
            continue
        with h5py.File(fpath, "r") as f:
            cohorts[key] = {
                "label": label,
                "n": int(f["age"].shape[0]),
                "age": f["age"][:].astype(np.float64),
                "sex": f["sex"][:].astype(np.float64),
                "is_clean": f["is_clean"][:].astype(np.float64),
                "raw": f["concepts_raw"][:].astype(np.float64),
                "mask": f["concept_mask"][:].astype(np.float64),
            }

    pt_keys = [k for k in ("ptbxl_train", "ptbxl_val", "ptbxl_test") if k in cohorts]
    if pt_keys:
        cohorts["ptbxl_all"] = {
            "label": COHORT_LABELS["ptbxl_all"],
            "n": sum(cohorts[k]["n"] for k in pt_keys),
            "age": np.concatenate([cohorts[k]["age"] for k in pt_keys]),
            "sex": np.concatenate([cohorts[k]["sex"] for k in pt_keys]),
            "is_clean": np.concatenate([cohorts[k]["is_clean"] for k in pt_keys]),
            "raw": np.concatenate([cohorts[k]["raw"] for k in pt_keys], axis=0),
            "mask": np.concatenate([cohorts[k]["mask"] for k in pt_keys], axis=0),
        }

    ood_keys = [k for k in ("ood_georgia_ecg", "ood_chapman_shaoxing", "ood_code15") if k in cohorts]
    if ood_keys:
        cohorts["ood_pooled"] = {
            "label": COHORT_LABELS["ood_pooled"],
            "n": sum(cohorts[k]["n"] for k in ood_keys),
            "age": np.concatenate([cohorts[k]["age"] for k in ood_keys]),
            "sex": np.concatenate([cohorts[k]["sex"] for k in ood_keys]),
            "is_clean": np.concatenate([cohorts[k]["is_clean"] for k in ood_keys]),
            "raw": np.concatenate([cohorts[k]["raw"] for k in ood_keys], axis=0),
            "mask": np.concatenate([cohorts[k]["mask"] for k in ood_keys], axis=0),
        }
    return cohorts


def _classify_role(age_strength: float, sex_strength: float) -> Tuple[float, str]:
    spec_idx = (age_strength - sex_strength) / (age_strength + sex_strength + 1e-6)
    if age_strength >= 0.12 and age_strength >= 1.5 * max(sex_strength, 1e-6):
        role = "Age-Dominant"
    elif sex_strength >= 0.10 and sex_strength >= 1.5 * max(age_strength, 1e-6):
        role = "Sex-Dominant"
    elif age_strength >= 0.10 and sex_strength >= 0.10:
        role = "Shared (Age & Sex)"
    else:
        role = "Weak / Modest"
    return spec_idx, role


def _compute_cohort_associations(cohort: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    raw = cohort["raw"]
    msk = cohort["mask"] > 0.5
    age = cohort["age"]
    sex = cohort["sex"]
    n_total = int(cohort["n"])
    age_dec = age / 10.0

    out: Dict[str, Dict[str, Any]] = {}
    for k, spec in enumerate(CANONICAL_42):
        valid = msk[:, k] & np.isfinite(raw[:, k]) & np.isfinite(age) & np.isfinite(sex)
        n_obs = int(valid.sum())
        entry: Dict[str, Any] = {
            "name": spec.name,
            "group": spec.group,
            "group_label": GROUP_LABELS.get(spec.group, spec.group),
            "kind": spec.kind,
            "unit": spec.unit,
            "n_obs": n_obs,
            "coverage": _sf(n_obs / max(n_total, 1), 4),
        }
        if n_obs < 5:
            for fld in (
                "mean", "std", "median", "q25", "q75",
                "male_mean", "male_std", "female_mean", "female_std",
                "age_pearson_r", "age_spearman_rho", "age_partial_r_given_sex",
                "age_slope_per_decade", "age_circular_r",
                "sex_pearson_r", "sex_cohens_d", "sex_auroc", "sex_auroc_abs",
                "sex_partial_r_given_age", "sex_circular_r",
                "age_strength", "sex_strength", "specificity_index",
            ):
                entry[fld] = None
            entry["role"] = "Insufficient Data"
            out[spec.name] = entry
            continue

        x = raw[valid, k]
        a = age[valid]
        ad = age_dec[valid]
        s = sex[valid]
        m_mask = s > 0.5
        f_mask = ~m_mask

        m_mean = float(np.mean(x[m_mask])) if m_mask.any() else None
        m_std = float(np.std(x[m_mask], ddof=1)) if int(m_mask.sum()) > 1 else None
        f_mean = float(np.mean(x[f_mask])) if f_mask.any() else None
        f_std = float(np.std(x[f_mask], ddof=1)) if int(f_mask.sum()) > 1 else None

        cohens_d: Optional[float] = None
        sex_auroc: Optional[float] = None
        if m_mask.sum() > 1 and f_mask.sum() > 1:
            n_m, n_f = float(m_mask.sum()), float(f_mask.sum())
            v_m, v_f = float(np.var(x[m_mask], ddof=1)), float(np.var(x[f_mask], ddof=1))
            pooled_sd = math.sqrt(max(((n_m - 1.0) * v_m + (n_f - 1.0) * v_f) / max(n_m + n_f - 2.0, 1.0), 0.0))
            if pooled_sd > 1e-12:
                cohens_d = (m_mean - f_mean) / pooled_sd  # type: ignore[operator]
            if float(np.std(x)) > 1e-12:
                try:
                    sex_auroc = float(roc_auc_score(s.astype(np.int32), x))
                except ValueError:
                    sex_auroc = None

        age_pr, age_slope = _partial_corr_and_slope(x, ad, s)
        sex_pr, _ = _partial_corr_and_slope(x, s, a)
        age_circ = _circular_linear_r(x, a) if spec.kind == "angle_deg" else None
        sex_circ = _circular_linear_r(x, s) if spec.kind == "angle_deg" else None

        age_str = max(abs(age_pr) if age_pr is not None else 0.0, age_circ or 0.0)
        sex_str = max(abs(sex_pr) if sex_pr is not None else 0.0, sex_circ or 0.0)
        spec_idx, role = _classify_role(age_str, sex_str)

        entry.update({
            "mean": _sf(np.mean(x), 4),
            "std": _sf(np.std(x, ddof=1), 4),
            "median": _sf(np.median(x), 4),
            "q25": _sf(np.percentile(x, 25), 4),
            "q75": _sf(np.percentile(x, 75), 4),
            "male_mean": _sf(m_mean, 4),
            "male_std": _sf(m_std, 4),
            "female_mean": _sf(f_mean, 4),
            "female_std": _sf(f_std, 4),
            "age_pearson_r": _sf(_pearsonr_safe(x, a), 4),
            "age_spearman_rho": _sf(_spearmanr_safe(x, a), 4),
            "age_partial_r_given_sex": _sf(age_pr, 4),
            "age_slope_per_decade": _sf(age_slope, 4),
            "age_circular_r": _sf(age_circ, 4),
            "sex_pearson_r": _sf(_pearsonr_safe(x, s), 4),
            "sex_cohens_d": _sf(cohens_d, 4),
            "sex_auroc": _sf(sex_auroc, 4),
            "sex_auroc_abs": _sf(max(sex_auroc, 1.0 - sex_auroc), 4) if sex_auroc is not None else None,
            "sex_partial_r_given_age": _sf(sex_pr, 4),
            "sex_circular_r": _sf(sex_circ, 4),
            "age_strength": _sf(age_str, 4),
            "sex_strength": _sf(sex_str, 4),
            "specificity_index": _sf(spec_idx, 4),
            "role": role,
        })
        out[spec.name] = entry
    return out


def _compute_cross_cohort_stability(
    associations_by_cohort: Dict[str, Dict[str, Dict[str, Any]]],
    rich_schema: ConceptSchema,
) -> Dict[str, Any]:
    avail = [c for c in STABILITY_COHORTS if c in associations_by_cohort]
    per_concept: Dict[str, Dict[str, Any]] = {}
    for spec in rich_schema.specs:
        name = spec.name
        age_r_by: Dict[str, Optional[float]] = {}
        sex_d_by: Dict[str, Optional[float]] = {}
        age_vals: List[float] = []
        sex_vals: List[float] = []
        for ck in avail:
            c_entry = associations_by_cohort[ck].get(name, {})
            ar = c_entry.get("age_partial_r_given_sex")
            sd = c_entry.get("sex_cohens_d")
            age_r_by[ck] = _sf(ar, 4)
            sex_d_by[ck] = _sf(sd, 4)
            if ar is not None:
                age_vals.append(float(ar))
            if sd is not None:
                sex_vals.append(float(sd))

        def _sign_agree(vals: List[float]) -> Tuple[Optional[str], Optional[float]]:
            if not vals:
                return None, None
            ref = vals[0]
            if abs(ref) < 1e-6:
                pos = sum(1 for v in vals if v >= 0.0)
                cnt = max(pos, len(vals) - pos)
            else:
                cnt = sum(1 for v in vals if (v >= 0.0) == (ref >= 0.0))
            return f"{cnt}/{len(vals)}", _sf(cnt / len(vals), 4)

        a_lbl, a_frac = _sign_agree(age_vals)
        s_lbl, s_frac = _sign_agree(sex_vals)
        per_concept[name] = {
            "age_r_by_cohort": age_r_by,
            "sex_d_by_cohort": sex_d_by,
            "age_sign_agreement": a_lbl,
            "age_sign_fraction": a_frac,
            "sex_sign_agreement": s_lbl,
            "sex_sign_fraction": s_frac,
            "age_r_std": _sf(np.std(age_vals), 4) if len(age_vals) > 1 else None,
            "sex_d_std": _sf(np.std(sex_vals), 4) if len(sex_vals) > 1 else None,
        }

    # Global 38-concept profile correlation between PTB-XL Fold 10 and each OOD cohort
    profile_alignment: Dict[str, Dict[str, Optional[float]]] = {}
    if "ptbxl_test" in associations_by_cohort:
        ref_map = associations_by_cohort["ptbxl_test"]
        for ck in avail:
            if ck == "ptbxl_test":
                continue
            cand_map = associations_by_cohort[ck]
            pairs_a = [
                (ref_map[s.name]["age_partial_r_given_sex"], cand_map[s.name]["age_partial_r_given_sex"])
                for s in rich_schema.specs
                if ref_map[s.name]["age_partial_r_given_sex"] is not None
                and cand_map[s.name]["age_partial_r_given_sex"] is not None
            ]
            pairs_s = [
                (ref_map[s.name]["sex_partial_r_given_age"], cand_map[s.name]["sex_partial_r_given_age"])
                for s in rich_schema.specs
                if ref_map[s.name]["sex_partial_r_given_age"] is not None
                and cand_map[s.name]["sex_partial_r_given_age"] is not None
            ]
            ax = np.array([p[0] for p in pairs_a], dtype=np.float64)
            ay = np.array([p[1] for p in pairs_a], dtype=np.float64)
            sx = np.array([p[0] for p in pairs_s], dtype=np.float64)
            sy = np.array([p[1] for p in pairs_s], dtype=np.float64)
            profile_alignment[ck] = {
                "age_profile_spearman_rho": _sf(_spearmanr_safe(ax, ay), 4),
                "age_profile_pearson_r": _sf(_pearsonr_safe(ax, ay), 4),
                "sex_profile_spearman_rho": _sf(_spearmanr_safe(sx, sy), 4),
                "sex_profile_pearson_r": _sf(_pearsonr_safe(sx, sy), 4),
            }

    return {
        "cohorts": avail,
        "per_concept": per_concept,
        "profile_alignment_vs_ptbxl_test": profile_alignment,
    }


def _compute_decade_trajectories(
    cohort: Dict[str, Any], rich_schema: ConceptSchema
) -> Dict[str, Any]:
    raw = cohort["raw"]
    msk = cohort["mask"] > 0.5
    age = cohort["age"]
    sex = cohort["sex"]
    bins = ages_to_bins(age)
    age_dec_centered = (age - 50.0) / 10.0

    concepts_out: Dict[str, Any] = {}
    for k, spec in enumerate(rich_schema.specs):
        valid = msk[:, k] & np.isfinite(raw[:, k]) & np.isfinite(age) & np.isfinite(sex)
        bin_stats: Dict[str, List[Dict[str, Any]]] = {"female": [], "male": []}
        for sex_val, sex_key in ((0, "female"), (1, "male")):
            for bi, b_lbl in enumerate(AGE_BIN_LABELS):
                sel = valid & (sex == sex_val) & (bins == bi)
                cnt = int(sel.sum())
                if cnt == 0:
                    bin_stats[sex_key].append({
                        "bin": b_lbl, "n": 0, "mean": None, "std": None,
                        "median": None, "q25": None, "q75": None,
                    })
                else:
                    vals = raw[sel, k]
                    bin_stats[sex_key].append({
                        "bin": b_lbl,
                        "n": cnt,
                        "mean": _sf(np.mean(vals), 4),
                        "std": _sf(np.std(vals, ddof=1), 4) if cnt > 1 else 0.0,
                        "median": _sf(np.median(vals), 4),
                        "q25": _sf(np.percentile(vals, 25), 4),
                        "q75": _sf(np.percentile(vals, 75), 4),
                    })

        # OLS with Age x Sex interaction: y = b0 + b1 * age_dec + b2 * sex + b3 * (age_dec * sex)
        slope_f: Optional[float] = None
        slope_m: Optional[float] = None
        inter_diff: Optional[float] = None
        inter_t: Optional[float] = None
        inter_p: Optional[float] = None
        if int(valid.sum()) >= 20:
            xv = raw[valid, k]
            ad = age_dec_centered[valid]
            sv = sex[valid]
            if float(np.std(xv)) > 1e-12 and float(np.std(ad)) > 1e-12 and float(np.std(sv)) > 1e-12:
                X = np.column_stack([np.ones(ad.shape[0]), ad, sv, ad * sv])
                if np.linalg.matrix_rank(X) == 4:
                    beta, *_ = np.linalg.lstsq(X, xv, rcond=None)
                    resid = xv - X @ beta
                    dof = max(int(ad.shape[0]) - 4, 1)
                    s2 = float(np.sum(resid * resid)) / float(dof)
                    xtx_inv = np.linalg.pinv(X.T @ X)
                    se_b3 = math.sqrt(max(s2 * float(xtx_inv[3, 3]), 0.0))
                    slope_f = float(beta[1])
                    slope_m = float(beta[1] + beta[3])
                    inter_diff = float(beta[3])
                    if se_b3 > 1e-12:
                        inter_t = float(beta[3] / se_b3)
                        inter_p = float(2.0 * stats.t.sf(abs(inter_t), dof))

        concepts_out[spec.name] = {
            "unit": spec.unit,
            "female": bin_stats["female"],
            "male": bin_stats["male"],
            "slope_female_per_decade": _sf(slope_f, 4),
            "slope_male_per_decade": _sf(slope_m, 4),
            "interaction_slope_diff_per_decade": _sf(inter_diff, 4),
            "interaction_t_stat": _sf(inter_t, 3),
            "interaction_p_val": float(f"{inter_p:.3e}") if inter_p is not None and math.isfinite(inter_p) else None,
        }

    return {
        "bin_labels": list(AGE_BIN_LABELS),
        "n_total": int(cohort["n"]),
        "concepts": concepts_out,
    }


def _expand_linear_features(
    raw42: np.ndarray,
    msk42: np.ndarray,
    norm_42: ConceptNormalizer,
    schema: ConceptSchema,
    keep_concept_indices: Sequence[int],
) -> Tuple[np.ndarray, List[Tuple[int, str]]]:
    """Normalize with train-fitted ConceptNormalizer, slice selected indices, and expand angles."""
    sliced_norm = norm_42.slice_to_schema(schema)
    raw_s = schema.slice_canonical(raw42)
    msk_s = schema.slice_canonical(msk42)
    z = sliced_norm.transform(raw_s, msk_s)
    m_bin = msk_s > 0.5

    cols: List[np.ndarray] = []
    meta: List[Tuple[int, str]] = []
    for k in keep_concept_indices:
        spec = schema.specs[k]
        if spec.kind == "angle_deg":
            rad = z[:, k]
            obs = np.where(m_bin[:, k], 1.0, 0.0)
            cols.append(np.sin(rad) * obs)
            cols.append(np.cos(rad) * obs)
            meta.append((k, "sin"))
            meta.append((k, "cos"))
        else:
            cols.append(z[:, k])
            meta.append((k, spec.kind))
    return np.column_stack(cols).astype(np.float64), meta


def _fit_and_eval_linear_subset(
    train_c: Dict[str, Any],
    eval_cohorts: Dict[str, Dict[str, Any]],
    norm_42: ConceptNormalizer,
    schema: ConceptSchema,
    keep_indices: Sequence[int],
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, List[Tuple[int, str]]]:
    """Fit RidgeCV (Age) + LogisticRegression (Sex) strictly on train_c and evaluate everywhere."""
    X_tr, feat_meta = _expand_linear_features(
        train_c["raw"], train_c["mask"], norm_42, schema, keep_indices
    )
    y_age_tr = train_c["age"]
    y_sex_tr = train_c["sex"].astype(np.int32)

    ridge = RidgeCV(alphas=np.logspace(-2, 4, 13))
    ridge.fit(X_tr, y_age_tr)

    logreg: Optional[LogisticRegression] = None
    if len(np.unique(y_sex_tr)) == 2 and len(y_sex_tr) >= 10:
        logreg = LogisticRegression(C=1.0, max_iter=1000)
        logreg.fit(X_tr, y_sex_tr)

    metrics: Dict[str, Any] = {}
    for ck, cdata in eval_cohorts.items():
        X_ev, _ = _expand_linear_features(
            cdata["raw"], cdata["mask"], norm_42, schema, keep_indices
        )
        age_pred = ridge.predict(X_ev)
        age_true = cdata["age"]
        sex_true = cdata["sex"].astype(np.int32)

        age_mae = float(mean_absolute_error(age_true, age_pred))
        age_r2 = float(r2_score(age_true, age_pred)) if age_true.size > 1 and float(np.std(age_true)) > 1e-12 else None
        sex_auroc: Optional[float] = None
        if logreg is not None and len(np.unique(sex_true)) == 2:
            sex_prob = logreg.predict_proba(X_ev)[:, 1]
            sex_auroc = float(roc_auc_score(sex_true, sex_prob))
        metrics[ck] = {
            "age_mae": _sf(age_mae, 4),
            "age_r2": _sf(age_r2, 4),
            "sex_auroc": _sf(sex_auroc, 4),
        }

    ood_keys = [k for k in ("ood_georgia_ecg", "ood_chapman_shaoxing", "ood_code15") if k in metrics]
    if ood_keys:
        maes = [metrics[k]["age_mae"] for k in ood_keys if metrics[k]["age_mae"] is not None]
        aucs = [metrics[k]["sex_auroc"] for k in ood_keys if metrics[k]["sex_auroc"] is not None]
        metrics["ood_macro"] = {
            "age_mae": _sf(float(np.mean(maes)), 4) if maes else None,
            "age_r2": None,
            "sex_auroc": _sf(float(np.mean(aucs)), 4) if aucs else None,
        }

    w_age = np.asarray(ridge.coef_, dtype=np.float64).ravel()
    w_sex = np.asarray(logreg.coef_, dtype=np.float64).ravel() if logreg is not None else np.zeros_like(w_age)
    return metrics, w_age, w_sex, feat_meta


def _reduce_expanded_weights(
    w_age: np.ndarray,
    w_sex: np.ndarray,
    feat_meta: List[Tuple[int, str]],
    schema: ConceptSchema,
    assoc_ptbxl: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Optional[float]]]:
    """Collapse [sin, cos] expanded angle weights to signed L2 magnitudes aligned with partial r."""
    out: Dict[str, Dict[str, Optional[float]]] = {}
    by_idx: Dict[int, List[Tuple[str, float, float]]] = {}
    for col_i, (k, tag) in enumerate(feat_meta):
        by_idx.setdefault(k, []).append((tag, float(w_age[col_i]), float(w_sex[col_i])))

    for k, spec in enumerate(schema.specs):
        entries = by_idx.get(k, [])
        if spec.kind == "angle_deg" and len(entries) == 2:
            a_mag = math.hypot(entries[0][1], entries[1][1])
            s_mag = math.hypot(entries[0][2], entries[1][2])
            ar = assoc_ptbxl.get(spec.name, {}).get("age_partial_r_given_sex") or 0.0
            sr = assoc_ptbxl.get(spec.name, {}).get("sex_partial_r_given_age") or 0.0
            wa = math.copysign(a_mag, ar) if abs(ar) > 1e-9 else a_mag
            ws = math.copysign(s_mag, sr) if abs(sr) > 1e-9 else s_mag
            out[spec.name] = {
                "gt_ridge_beta_age": _sf(wa, 4),
                "gt_logreg_beta_sex": _sf(ws, 4),
                "gt_ridge_beta_sin_cos": [_sf(entries[0][1], 4), _sf(entries[1][1], 4)],
                "gt_logreg_beta_sin_cos": [_sf(entries[0][2], 4), _sf(entries[1][2], 4)],
            }
        elif entries:
            out[spec.name] = {
                "gt_ridge_beta_age": _sf(entries[0][1], 4),
                "gt_logreg_beta_sex": _sf(entries[0][2], 4),
            }
    return out


def _compute_group_predictive_power(
    cohorts: Dict[str, Dict[str, Any]],
    cache_dir: Path,
    rich_schema: ConceptSchema,
    assoc_ptbxl: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Optional[float]]]]:
    if "ptbxl_train" not in cohorts:
        return {}, {}

    train_c = cohorts["ptbxl_train"]
    eval_cohorts = {
        k: cohorts[k]
        for k in ("ptbxl_test", "ood_georgia_ecg", "ood_chapman_shaoxing", "ood_code15")
        if k in cohorts
    }
    if not eval_cohorts:
        eval_cohorts = {"ptbxl_train": train_c}

    norm_path = cache_dir / "normalizer_42.json"
    if norm_path.exists():
        norm_42 = ConceptNormalizer.load(norm_path)
    else:
        canon = get_schema("canonical")
        norm_42 = ConceptNormalizer(canon).fit(train_c["raw"], train_c["mask"])

    schemas_out: Dict[str, Any] = {}
    rich_weights: Dict[str, Dict[str, Optional[float]]] = {}
    for sname in ("rich", "minimal_subset", "minimal"):
        sc = get_schema(sname)
        metrics, wa, ws, fmeta = _fit_and_eval_linear_subset(
            train_c, eval_cohorts, norm_42, sc, list(range(sc.num_concepts))
        )
        schemas_out[sname] = {
            "n_concepts": sc.num_concepts,
            "n_linear_features": len(fmeta),
            "metrics": metrics,
        }
        if sname == "rich":
            rich_weights = _reduce_expanded_weights(wa, ws, fmeta, rich_schema, assoc_ptbxl)

    full_pt = schemas_out["rich"]["metrics"].get("ptbxl_test") or next(iter(schemas_out["rich"]["metrics"].values()))
    full_ood = schemas_out["rich"]["metrics"].get("ood_macro", {})

    all_idx = list(range(rich_schema.num_concepts))
    groups_out: Dict[str, Any] = {}
    for g in RICH_GROUP_ORDER:
        g_idx = [i for i, spec in enumerate(rich_schema.specs) if spec.group == g]
        logo_idx = [i for i in all_idx if i not in g_idx]

        st_metrics, *_ = _fit_and_eval_linear_subset(train_c, eval_cohorts, norm_42, rich_schema, g_idx)
        lo_metrics, *_ = _fit_and_eval_linear_subset(train_c, eval_cohorts, norm_42, rich_schema, logo_idx)

        st_pt = st_metrics.get("ptbxl_test") or next(iter(st_metrics.values()))
        lo_pt = lo_metrics.get("ptbxl_test") or next(iter(lo_metrics.values()))
        st_ood = st_metrics.get("ood_macro", {})
        lo_ood = lo_metrics.get("ood_macro", {})

        def _delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
            if a is None or b is None:
                return None
            return _sf(a - b, 4)

        groups_out[g] = {
            "label": GROUP_LABELS.get(g, g),
            "n_concepts": len(g_idx),
            "concepts": [rich_schema.specs[i].name for i in g_idx],
            "standalone": st_metrics,
            "logo": lo_metrics,
            "unique_delta": {
                "age_mae_increase": _delta(lo_pt.get("age_mae"), full_pt.get("age_mae")),
                "age_r2_drop": _delta(full_pt.get("age_r2"), lo_pt.get("age_r2")),
                "sex_auroc_drop": _delta(full_pt.get("sex_auroc"), lo_pt.get("sex_auroc")),
                "ood_age_mae_increase": _delta(lo_ood.get("age_mae"), full_ood.get("age_mae")),
                "ood_sex_auroc_drop": _delta(full_ood.get("sex_auroc"), lo_ood.get("sex_auroc")),
            },
            "standalone_ptbxl": st_pt,
            "logo_ptbxl": lo_pt,
            "standalone_ood_macro": st_ood,
        }

    return {"schemas": schemas_out, "groups": groups_out}, rich_weights


def _compute_collinearity(cohort: Dict[str, Any], rich_schema: ConceptSchema) -> Dict[str, Any]:
    """Compute pairwise observed Spearman rho across all 38 rich concepts + top pairs."""
    K = rich_schema.num_concepts
    raw = cohort["raw"][:, :K]
    msk = (cohort["mask"][:, :K] > 0.5) & np.isfinite(raw)

    # Precompute per-column observation validity; compute exact pairwise Spearman on shared valid rows
    corr = np.eye(K, dtype=np.float64)
    pairs: List[Dict[str, Any]] = []
    for i in range(K):
        for j in range(i + 1, K):
            both = msk[:, i] & msk[:, j]
            n_both = int(both.sum())
            rho = _spearmanr_safe(raw[both, i], raw[both, j]) if n_both >= 10 else None
            val = 0.0 if rho is None else rho
            corr[i, j] = val
            corr[j, i] = val
            if rho is not None:
                pairs.append({
                    "concept_a": rich_schema.specs[i].name,
                    "concept_b": rich_schema.specs[j].name,
                    "group_a": rich_schema.specs[i].group,
                    "group_b": rich_schema.specs[j].group,
                    "spearman_rho": _sf(rho, 4),
                    "abs_rho": _sf(abs(rho), 4),
                    "n_obs": n_both,
                })

    pairs.sort(key=lambda d: float(d["abs_rho"] or 0.0), reverse=True)
    return {
        "concept_names": list(rich_schema.names),
        "matrix": [[_sf(corr[i, j], 4) or 0.0 for j in range(K)] for i in range(K)],
        "top_pairs": pairs[:25],
    }


def _extract_model_head_weights(
    run_dir: Path, rich_schema: ConceptSchema, assoc_ptbxl: Dict[str, Dict[str, Any]]
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Extract linear CBM head weights (in years / log-odds per concept) from best_model.pt."""
    ckpt_path = run_dir / "best_model.pt"
    if not ckpt_path.exists():
        return None, None
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("concept_set") != "rich":
        return None, None
    mtype = ckpt.get("config", {}).get("model", {}).get("type", ckpt.get("model_type"))
    if mtype not in {"cbm_independent", "cbm_sequential", "cbm_joint"}:
        return None, None

    state = ckpt["model_state"]
    age_std = float(ckpt.get("age_stats", {}).get("std", 15.0))

    def _collapse(w_vec: Optional[np.ndarray], ref_key: str) -> Optional[np.ndarray]:
        if w_vec is None:
            return None
        out = np.zeros(rich_schema.num_concepts, dtype=np.float64)
        col = 0
        for k, spec in enumerate(rich_schema.specs):
            if spec.kind == "angle_deg":
                mag = math.hypot(float(w_vec[col]), float(w_vec[col + 1]))
                ref_val = assoc_ptbxl.get(spec.name, {}).get(ref_key) or 0.0
                out[k] = math.copysign(mag, ref_val) if abs(ref_val) > 1e-9 else mag
                col += 2
            else:
                out[k] = float(w_vec[col])
                col += 1
        return out

    w_age_raw = state["task_head.age_head.weight"][0].numpy() * age_std if "task_head.age_head.weight" in state else None
    w_sex_raw = state["task_head.sex_head.weight"][0].numpy() if "task_head.sex_head.weight" in state else None
    return (
        _collapse(w_age_raw, "age_partial_r_given_sex"),
        _collapse(w_sex_raw, "sex_partial_r_given_age"),
    )


def _compute_model_alignment(
    runs_dir: Optional[Path],
    rich_schema: ConceptSchema,
    assoc_ptbxl_test: Dict[str, Dict[str, Any]],
    gt_weights: Dict[str, Dict[str, Optional[float]]],
) -> Dict[str, Any]:
    if runs_dir is None or not runs_dir.exists():
        return {"runs": {}, "pairwise": {}}

    emp_age_r = np.array([assoc_ptbxl_test[s.name]["age_partial_r_given_sex"] or 0.0 for s in rich_schema.specs], dtype=np.float64)
    emp_sex_r = np.array([assoc_ptbxl_test[s.name]["sex_partial_r_given_age"] or 0.0 for s in rich_schema.specs], dtype=np.float64)
    gt_w_age = np.array([gt_weights.get(s.name, {}).get("gt_ridge_beta_age") or 0.0 for s in rich_schema.specs], dtype=np.float64)
    gt_w_sex = np.array([gt_weights.get(s.name, {}).get("gt_logreg_beta_sex") or 0.0 for s in rich_schema.specs], dtype=np.float64)

    runs_out: Dict[str, Any] = {}
    head_vectors: Dict[str, Dict[str, np.ndarray]] = {}
    for rdir in sorted(runs_dir.iterdir()):
        eval_path = rdir / "eval_ptbxl_test.json"
        if not rdir.is_dir() or not eval_path.exists():
            continue
        ev = json.loads(eval_path.read_text(encoding="utf-8"))
        if ev.get("concept_set") != "rich":
            continue
        cf = ev.get("counterfactual_sensitivity")
        if not cf:
            continue

        cf_age = np.array([cf[s.name].get("delta_age_yr", 0.0) for s in rich_schema.specs], dtype=np.float64) if "age" in ev else None
        cf_sex = np.array([cf[s.name].get("delta_sex_prob", 0.0) for s in rich_schema.specs], dtype=np.float64) if "sex" in ev else None
        w_age, w_sex = _extract_model_head_weights(rdir, rich_schema, assoc_ptbxl_test)

        def _align(vec: Optional[np.ndarray], emp: np.ndarray, gtw: np.ndarray) -> Optional[Dict[str, Any]]:
            if vec is None:
                return None
            return {
                "spearman_vs_empirical_partial": _sf(_spearmanr_safe(vec, emp), 4),
                "cosine_vs_empirical_partial": _sf(_cosine_sim_safe(vec, emp), 4),
                "spearman_vs_gt_linear": _sf(_spearmanr_safe(vec, gtw), 4),
                "cosine_vs_gt_linear": _sf(_cosine_sim_safe(vec, gtw), 4),
            }

        entry: Dict[str, Any] = {
            "model_type": ev.get("model_type"),
            "task": ev.get("task"),
            "input_sr": int(ev.get("input_sr", 100)),
            "age_cf_alignment": _align(cf_age, emp_age_r, gt_w_age),
            "sex_cf_alignment": _align(cf_sex, emp_sex_r, gt_w_sex),
            "age_weight_alignment": _align(w_age, emp_age_r, gt_w_age),
            "sex_weight_alignment": _align(w_sex, emp_sex_r, gt_w_sex),
            "per_concept": {
                s.name: {
                    "cf_delta_age_yr": _sf(cf_age[k], 4) if cf_age is not None else None,
                    "cf_delta_sex_prob": _sf(cf_sex[k], 4) if cf_sex is not None else None,
                    "head_w_age_yr": _sf(w_age[k], 4) if w_age is not None else None,
                    "head_w_sex_logit": _sf(w_sex[k], 4) if w_sex is not None else None,
                }
                for k, s in enumerate(rich_schema.specs)
            },
        }
        runs_out[rdir.name] = entry
        head_vectors[rdir.name] = {}
        if cf_age is not None:
            head_vectors[rdir.name]["cf_age"] = cf_age
        if cf_sex is not None:
            head_vectors[rdir.name]["cf_sex"] = cf_sex
        if w_age is not None:
            head_vectors[rdir.name]["w_age"] = w_age
        if w_sex is not None:
            head_vectors[rdir.name]["w_sex"] = w_sex

    pairwise: Dict[str, Any] = {}
    pair_specs = (
        ("single_vs_multi_age_cbm_sequential", "rich_age_cbm_sequential", "rich_both_cbm_sequential", "w_age"),
        ("single_vs_multi_sex_cbm_sequential", "rich_sex_cbm_sequential", "rich_both_cbm_sequential", "w_sex"),
        ("single_vs_multi_age_cem", "rich_age_cem", "rich_both_cem", "cf_age"),
        ("single_vs_multi_sex_cem", "rich_sex_cem", "rich_both_cem", "cf_sex"),
        ("sr_100_vs_500_age_cbm_sequential", "rich_both_cbm_sequential", "rich_both_cbm_sequential_500hz", "w_age"),
        ("sr_100_vs_500_sex_cbm_sequential", "rich_both_cbm_sequential", "rich_both_cbm_sequential_500hz", "w_sex"),
        ("sr_100_vs_500_age_cem", "rich_both_cem", "rich_both_cem_500hz", "cf_age"),
        ("sr_100_vs_500_sex_cem", "rich_both_cem", "rich_both_cem_500hz", "cf_sex"),
        ("indep_vs_seq_age_rich_100hz", "rich_both_cbm_independent", "rich_both_cbm_sequential", "w_age"),
        ("indep_vs_seq_sex_rich_100hz", "rich_both_cbm_independent", "rich_both_cbm_sequential", "w_sex"),
        ("indep_vs_seq_age_rich_500hz", "rich_both_cbm_independent_500hz", "rich_both_cbm_sequential_500hz", "w_age"),
        ("indep_vs_seq_sex_rich_500hz", "rich_both_cbm_independent_500hz", "rich_both_cbm_sequential_500hz", "w_sex"),
    )
    for label, a_name, b_name, vkey in pair_specs:
        va = head_vectors.get(a_name, {}).get(vkey)
        vb = head_vectors.get(b_name, {}).get(vkey)
        if va is not None and vb is not None:
            pairwise[label] = {
                "run_a": a_name,
                "run_b": b_name,
                "vector": vkey,
                "spearman_rho": _sf(_spearmanr_safe(va, vb), 4),
                "cosine_sim": _sf(_cosine_sim_safe(va, vb), 4),
            }

    return {"runs": runs_out, "pairwise": pairwise}


def _render_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = ["# ECG Concept–Task Relationship Analysis (Age vs. Sex)", ""]
    primary_key = report["primary_cohort"]
    primary_assoc = report["cohorts"][primary_key]["concepts"]
    rich_schema = get_schema("rich")
    gt_weights = report.get("gt_linear_weights", {})
    ref_run_name = report.get("reference_cbm_run")
    ref_pc = report.get("model_alignment", {}).get("runs", {}).get(ref_run_name or "", {}).get("per_concept", {})

    # Table R1: Top Age-Associated Concepts
    ranked_age = sorted(
        [primary_assoc[s.name] for s in rich_schema.specs],
        key=lambda d: float(d.get("age_strength") or 0.0),
        reverse=True,
    )
    lines.extend([
        f"## Table R1. Top Age-Associated Heartbeat Concepts (`{primary_key}`, `n = {report['cohorts'][primary_key]['n']:,}`)",
        "",
        "| Rank | Concept | Group | Unit | Coverage | Pearson `r` | Spearman `ρ` | Partial `r(Age | Sex)` | Slope / 10 yr | Circ `R` | GT Ridge `β` (yr/σ) | Role |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for idx, d in enumerate(ranked_age[:15], start=1):
        gt_b = gt_weights.get(d["name"], {}).get("gt_ridge_beta_age")
        lines.append(
            f"| {idx} | `{d['name']}` | {d['group_label']} | `{d['unit']}` | {100*(d['coverage'] or 0):.1f}% | "
            f"{_fmt_signed(d['age_pearson_r'])} | {_fmt_signed(d['age_spearman_rho'])} | "
            f"{_fmt_signed(d['age_partial_r_given_sex'])} | {_fmt_signed(d['age_slope_per_decade'], 3)} | "
            f"{_fmt(d['age_circular_r'], 3)} | {_fmt_signed(gt_b, 2)} | {d['role']} |"
        )

    # Table R2: Top Sex-Associated Concepts
    ranked_sex = sorted(
        [primary_assoc[s.name] for s in rich_schema.specs],
        key=lambda d: float(d.get("sex_strength") or 0.0),
        reverse=True,
    )
    lines.extend([
        "",
        f"## Table R2. Top Sex-Associated Heartbeat Concepts (`{primary_key}` — `1 = Male`, `0 = Female`)",
        "",
        "| Rank | Concept | Group | Unit | Male Mean ± SD | Female Mean ± SD | Cohen's `d` | Partial `r(Male | Age)` | Sex AUROC | GT LogReg `β` | Role |",
        "|---:|---|---|---|---|---|---:|---:|---:|---:|---|",
    ])
    for idx, d in enumerate(ranked_sex[:15], start=1):
        gt_b = gt_weights.get(d["name"], {}).get("gt_logreg_beta_sex")
        m_str = f"{_fmt(d['male_mean'], 3)} ± {_fmt(d['male_std'], 3)}"
        f_str = f"{_fmt(d['female_mean'], 3)} ± {_fmt(d['female_std'], 3)}"
        lines.append(
            f"| {idx} | `{d['name']}` | {d['group_label']} | `{d['unit']}` | {m_str} | {f_str} | "
            f"{_fmt_signed(d['sex_cohens_d'], 3)} | {_fmt_signed(d['sex_partial_r_given_age'])} | "
            f"{_fmt(d['sex_auroc'], 4)} | {_fmt_signed(gt_b, 3)} | {d['role']} |"
        )

    # Table R3: Age vs Sex Dissociation (All 38 Rich Concepts)
    lines.extend([
        "",
        f"## Table R3. Age vs. Sex Specificity Dissociation (All 38 `rich` Concepts, `{primary_key}`)",
        "",
        f"| Concept | Group | `r(Age | Sex)` | `r(Male | Age)` | Specificity `(Age−Sex)/(Age+Sex)` | Role | `{ref_run_name or 'CBM'}` ΔAge (yr) | `{ref_run_name or 'CBM'}` ΔSex |",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ])
    for s in rich_schema.specs:
        d = primary_assoc[s.name]
        rp = ref_pc.get(s.name, {})
        lines.append(
            f"| `{d['name']}` | {d['group_label']} | {_fmt_signed(d['age_partial_r_given_sex'])} | "
            f"{_fmt_signed(d['sex_partial_r_given_age'])} | {_fmt_signed(d['specificity_index'], 3)} | {d['role']} | "
            f"{_fmt_signed(rp.get('cf_delta_age_yr'), 2)} | {_fmt_signed(rp.get('cf_delta_sex_prob'), 4)} |"
        )

    # Table R4: Multivariate Physiological Group Predictive Power & LOGO
    gp = report.get("group_predictive_power", {})
    if gp.get("groups"):
        lines.extend([
            "",
            "## Table R4. Multivariate Physiological Concept-Group Predictive Power (Fit strictly on PTB-XL Train Folds 1–8)",
            "",
            "| Schema / Physiological Group | #C | Standalone PTB-XL Age MAE ↓ / R² ↑ | Standalone Sex AUC ↑ | LOGO (All−Group) Age MAE / R² | Unique ΔAge MAE ↑ | Unique ΔSex AUC ↑ | Standalone OOD Age MAE / Sex AUC |",
            "|---|---:|---|---|---|---:|---:|---|",
        ])
        for sname in ("rich", "minimal_subset", "minimal"):
            se = gp["schemas"].get(sname, {})
            sm = se.get("metrics", {}).get("ptbxl_test") or {}
            sood = se.get("metrics", {}).get("ood_macro", {})
            lines.append(
                f"| **Schema: `{sname}`** | {se.get('n_concepts', '—')} | {_fmt(sm.get('age_mae'), 3)} / {_fmt(sm.get('age_r2'), 3)} | "
                f"{_fmt(sm.get('sex_auroc'), 4)} | — | — | — | {_fmt(sood.get('age_mae'), 3)} / {_fmt(sood.get('sex_auroc'), 4)} |"
            )
        for g in RICH_GROUP_ORDER:
            ge = gp["groups"][g]
            sp = ge["standalone_ptbxl"]
            lp = ge["logo_ptbxl"]
            ud = ge["unique_delta"]
            so = ge.get("standalone_ood_macro", {})
            lines.append(
                f"| {ge['label']} | {ge['n_concepts']} | {_fmt(sp.get('age_mae'), 3)} / {_fmt(sp.get('age_r2'), 3)} | "
                f"{_fmt(sp.get('sex_auroc'), 4)} | {_fmt(lp.get('age_mae'), 3)} / {_fmt(lp.get('age_r2'), 3)} | "
                f"{_fmt_signed(ud.get('age_mae_increase'), 3)} | {_fmt_signed(ud.get('sex_auroc_drop'), 4)} | "
                f"{_fmt(so.get('age_mae'), 3)} / {_fmt(so.get('sex_auroc'), 4)} |"
            )

    # Table R5: Cross-Cohort Generalization Stability
    stab = report.get("cross_cohort_stability", {})
    pc_stab = stab.get("per_concept", {})
    if pc_stab:
        ranked_both = sorted(
            [primary_assoc[s.name] for s in rich_schema.specs],
            key=lambda d: max(float(d.get("age_strength") or 0.0), float(d.get("sex_strength") or 0.0)),
            reverse=True,
        )[:15]
        lines.extend([
            "",
            "## Table R5. Cross-Cohort Effect Stability (Top 15 Salient Concepts across PTB-XL Fold-10 & OOD Cohorts)",
            "",
            "| Concept | Age `r` PTB-XL / Georgia / Chapman / CODE-15% | Age Sign | Sex `d` PTB-XL / Georgia / Chapman / CODE-15% | Sex Sign |",
            "|---|---|---|---|---|",
        ])
        for d in ranked_both:
            st = pc_stab[d["name"]]
            ar = st["age_r_by_cohort"]
            sd = st["sex_d_by_cohort"]
            a_str = " / ".join(_fmt_signed(ar.get(ck), 3) for ck in STABILITY_COHORTS)
            s_str = " / ".join(_fmt_signed(sd.get(ck), 3) for ck in STABILITY_COHORTS)
            lines.append(
                f"| `{d['name']}` | {a_str} | {st.get('age_sign_agreement') or '—'} | {s_str} | {st.get('sex_sign_agreement') or '—'} |"
            )

    # Table R6: Top Age x Sex Decade Interactions
    traj = report.get("trajectories", {}).get(primary_key, {}).get("concepts", {})
    if traj:
        ranked_int = sorted(
            traj.items(),
            key=lambda kv: abs(float(kv[1].get("interaction_t_stat") or 0.0)),
            reverse=True,
        )[:12]
        lines.extend([
            "",
            f"## Table R6. Strongest `Age × Sex` Decade Trajectory Interactions (`{primary_key}`)",
            "",
            "| Concept | Unit | Female Slope / 10 yr | Male Slope / 10 yr | `Age×Sex` ΔSlope (M − F) | `t`-stat | `p`-value |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for cname, td in ranked_int:
            pval = td.get("interaction_p_val")
            pstr = f"{pval:.2e}" if pval is not None else "—"
            lines.append(
                f"| `{cname}` | `{td['unit']}` | {_fmt_signed(td['slope_female_per_decade'], 3)} | "
                f"{_fmt_signed(td['slope_male_per_decade'], 3)} | {_fmt_signed(td['interaction_slope_diff_per_decade'], 3)} | "
                f"{_fmt_signed(td['interaction_t_stat'], 2)} | {pstr} |"
            )

    # Table R7: Model-Learned vs Empirical Alignment
    ma_runs = report.get("model_alignment", {}).get("runs", {})
    if ma_runs:
        lines.extend([
            "",
            "## Table R7. Model-Learned Concept Effects vs. Empirical Physiology Alignment (`rich` PTB-XL Fold 10)",
            "",
            "| Run | Model | SR | Task | Age CF vs Emp `r` (Spearman ρ / Cos) | Age CF vs GT Ridge (ρ / Cos) | Sex CF vs Emp `r` (ρ / Cos) | Sex CF vs GT LogReg (ρ / Cos) |",
            "|---|---|---:|---|---|---|---|---|",
        ])
        for rname, md in ma_runs.items():
            ac = md.get("age_cf_alignment") or {}
            sc = md.get("sex_cf_alignment") or {}
            a_emp = f"{_fmt(ac.get('spearman_vs_empirical_partial'), 3)} / {_fmt(ac.get('cosine_vs_empirical_partial'), 3)}" if ac else "—"
            a_gt = f"{_fmt(ac.get('spearman_vs_gt_linear'), 3)} / {_fmt(ac.get('cosine_vs_gt_linear'), 3)}" if ac else "—"
            s_emp = f"{_fmt(sc.get('spearman_vs_empirical_partial'), 3)} / {_fmt(sc.get('cosine_vs_empirical_partial'), 3)}" if sc else "—"
            s_gt = f"{_fmt(sc.get('spearman_vs_gt_linear'), 3)} / {_fmt(sc.get('cosine_vs_gt_linear'), 3)}" if sc else "—"
            lines.append(
                f"| `{rname}` | `{md['model_type']}` | {md['input_sr']} Hz | `{md['task']}` | {a_emp} | {a_gt} | {s_emp} | {s_gt} |"
            )

    lines.append("")
    return "\n".join(lines)


def run_concept_task_analysis(
    cache_dir: Path,
    runs_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full empirical, multivariate, trajectory, and model-aligned relationship analysis."""
    rich_schema = get_schema("rich")
    cohorts = _load_cohort_concepts(cache_dir)
    if not cohorts:
        raise FileNotFoundError(f"No cached HDF5 cohorts found in {cache_dir}")

    primary_key = "ptbxl_all" if "ptbxl_all" in cohorts else next(iter(cohorts))
    assoc_by_cohort: Dict[str, Dict[str, Dict[str, Any]]] = {}
    cohort_payloads: Dict[str, Any] = {}
    for ck, cdata in cohorts.items():
        assoc = _compute_cohort_associations(cdata)
        assoc_by_cohort[ck] = assoc
        cohort_payloads[ck] = {
            "label": cdata["label"],
            "n": cdata["n"],
            "concepts": assoc,
        }

    primary_assoc = assoc_by_cohort[primary_key]
    stability = _compute_cross_cohort_stability(assoc_by_cohort, rich_schema)

    trajectories: Dict[str, Any] = {
        primary_key: _compute_decade_trajectories(cohorts[primary_key], rich_schema),
    }
    if "ood_pooled" in cohorts:
        trajectories["ood_pooled"] = _compute_decade_trajectories(cohorts["ood_pooled"], rich_schema)

    group_power, gt_weights = _compute_group_predictive_power(cohorts, cache_dir, rich_schema, primary_assoc)
    collinearity = _compute_collinearity(cohorts[primary_key], rich_schema)

    eval_ref_key = "ptbxl_test" if "ptbxl_test" in assoc_by_cohort else primary_key
    model_alignment = _compute_model_alignment(runs_dir, rich_schema, assoc_by_cohort[eval_ref_key], gt_weights)

    ref_cbm_run = next(
        (
            cand
            for cand in ("rich_both_cbm_sequential_500hz", "rich_both_cbm_sequential", "smoke_both")
            if cand in model_alignment.get("runs", {})
        ),
        next(iter(model_alignment.get("runs", {})), None),
    )

    role_counts: Dict[str, int] = {}
    for s in rich_schema.specs:
        role = primary_assoc[s.name]["role"]
        role_counts[role] = role_counts.get(role, 0) + 1

    report: Dict[str, Any] = {
        "schema_rich": [
            {"name": s.name, "kind": s.kind, "group": s.group, "group_label": GROUP_LABELS.get(s.group, s.group), "unit": s.unit}
            for s in rich_schema.specs
        ],
        "group_order": list(RICH_GROUP_ORDER),
        "group_labels": GROUP_LABELS,
        "primary_cohort": primary_key,
        "reference_cbm_run": ref_cbm_run,
        "role_counts_rich": role_counts,
        "cohorts": cohort_payloads,
        "cross_cohort_stability": stability,
        "trajectories": trajectories,
        "group_predictive_power": group_power,
        "gt_linear_weights": gt_weights,
        "collinearity": collinearity,
        "model_alignment": model_alignment,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "concept_task_relationships.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (out_dir / "concept_task_relationships.md").write_text(
            _render_markdown(report), encoding="utf-8"
        )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Concept–Task Relationships (Age vs. Sex)")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/full"))
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/full"))
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/results"))
    args = parser.parse_args()

    report = run_concept_task_analysis(args.cache_dir, runs_dir=args.runs_dir, out_dir=args.out_dir)
    print(
        f"Concept–Task Relationship Analysis complete ({report['primary_cohort']}, "
        f"n={report['cohorts'][report['primary_cohort']]['n']}, roles={report['role_counts_rich']}) "
        f"-> {args.out_dir / 'concept_task_relationships.md'}"
    )


if __name__ == "__main__":
    main()
