"""Publication-grade 300 DPI visualization generator for ECG-AgeSex-CBM.

Generates 12 benchmark, clinical, leakage, uncertainty, and OOD figures in `assets/`.

Usage:
    .venv/bin/python -m src.visualize --runs-dir runs/full --summary experiments/results/summary.json --out-dir assets --cache-dir data/cache/full
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

try:
    import h5py
except ImportError:  # pragma: no cover
    h5py = None  # type: ignore[assignment]

from src.concepts.schema import CANONICAL_42
from src.utils import SUPERCLASS_NAMES

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

MODEL_COLORS = {
    "cbm_independent": "#17becf",
    "cbm_sequential": "#1f77b4",
    "cbm_joint": "#2ca02c",
    "cem": "#d62728",
    "multitask": "#9467bd",
    "blackbox": "#4d4d4d",
}

MODEL_LABELS = {
    "cbm_independent": "CBM (Independent)",
    "cbm_sequential": "CBM (Sequential)",
    "cbm_joint": "CBM (Joint)",
    "cem": "CEM (Continuous)",
    "multitask": "Multi-Task",
    "blackbox": "Black-Box",
}

SHORT_MODEL = {
    "cbm_independent": "Indep CBM",
    "cbm_sequential": "Seq CBM",
    "cbm_joint": "Joint CBM",
    "cem": "CEM",
    "multitask": "Multi-Task",
    "blackbox": "Black-Box",
}


def plot_ptbxl_benchmark(runs: List[dict], out_dir: Path) -> None:
    both_runs = [r for r in runs if r.get("task") == "both" and r.get("input_sr", 100) == 100]
    if not both_runs:
        return

    csets = ["rich", "minimal_subset", "minimal"]
    models = ["cbm_independent", "cbm_sequential", "cbm_joint", "cem", "multitask", "blackbox"]
    lookup = {(r["concept_set"], r["model_type"]): r["ptbxl_test"] for r in both_runs}

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    x = np.arange(len(csets))
    w = 0.13

    for mi, mtype in enumerate(models):
        maes, aucs = [], []
        for cset in csets:
            p = lookup.get((cset, mtype)) or (lookup.get(("rich", "blackbox")) if mtype == "blackbox" else None)
            maes.append(p["age"]["mae"] if p and "age" in p else np.nan)
            aucs.append(p["sex"]["auroc"] if p and "sex" in p else np.nan)
        offs = (mi - (len(models) - 1) / 2.0) * w
        axes[0].bar(x + offs, maes, width=w, label=MODEL_LABELS[mtype], color=MODEL_COLORS[mtype], alpha=0.9)
        axes[1].bar(x + offs, aucs, width=w, label=MODEL_LABELS[mtype], color=MODEL_COLORS[mtype], alpha=0.9)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Rich (38)", "Minimal Subset (12)", "Minimal (12)"])
    axes[0].set_ylabel("Age MAE (years) ↓")
    axes[0].set_title("PTB-XL Fold 10: ECG-Age Regression")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Rich (38)", "Minimal Subset (12)", "Minimal (12)"])
    axes[1].set_ylabel("Sex AUROC ↑")
    axes[1].set_ylim(0.5, 1.0)
    axes[1].set_title("PTB-XL Fold 10: Sex Classification")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(out_dir / "benchmark_ptbxl.png", bbox_inches="tight")
    plt.close(fig)


def plot_intervention_curves(runs: List[dict], out_dir: Path) -> None:
    rich_bot = [
        r for r in runs
        if r.get("task") == "both"
        and r.get("input_sr", 100) == 100
        and r.get("concept_set") == "rich"
        and r.get("model_type") in {"cbm_independent", "cbm_sequential", "cbm_joint", "cem"}
        and "interventions" in r.get("ptbxl_test", {})
    ]
    if not rich_bot:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for r in rich_bot:
        mtype = r["model_type"]
        col = MODEL_COLORS[mtype]
        lbl = MODEL_LABELS[mtype]
        pts_u = r["ptbxl_test"]["interventions"]["uncertainty"]
        pts_r = r["ptbxl_test"]["interventions"]["random"]
        xs = [pt["fraction"] * 100 for pt in pts_u]
        axes[0].plot(xs, [pt["age_mae"] for pt in pts_u], "-o", color=col, label=f"{lbl} (Unc)")
        axes[0].plot(xs, [pt["age_mae"] for pt in pts_r], "--s", color=col, alpha=0.45, label=f"{lbl} (Rand)")
        axes[1].plot(xs, [pt["sex_auroc"] for pt in pts_u], "-o", color=col, label=f"{lbl} (Unc)")
        axes[1].plot(xs, [pt["sex_auroc"] for pt in pts_r], "--s", color=col, alpha=0.45, label=f"{lbl} (Rand)")

    axes[0].set_xlabel("Concepts Intervened (%)")
    axes[0].set_ylabel("Age MAE (years) ↓")
    axes[0].set_title("Test-Time Concept Interventions: Age (Rich 38)")
    axes[0].grid(alpha=0.25)

    axes[1].set_xlabel("Concepts Intervened (%)")
    axes[1].set_ylabel("Sex AUROC ↑")
    axes[1].set_title("Test-Time Concept Interventions: Sex (Rich 38)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=7.5, ncol=2)

    fig.tight_layout()
    fig.savefig(out_dir / "intervention_curves.png", bbox_inches="tight")
    plt.close(fig)


def plot_concept_attributions(runs: List[dict], out_dir: Path) -> None:
    target = next(
        (
            r for r in runs
            if r.get("task") == "both"
            and r.get("input_sr", 100) == 100
            and r.get("concept_set") == "rich"
            and r.get("model_type") == "cbm_sequential"
        ),
        None,
    )
    if not target or "counterfactual_sensitivity" not in target["ptbxl_test"]:
        return

    cf = target["ptbxl_test"]["counterfactual_sensitivity"]
    names = list(cf.keys())
    age_eff = np.array([cf[n].get("delta_age_yr", 0.0) for n in names])
    sex_eff = np.array([cf[n].get("delta_sex_prob", 0.0) for n in names])

    top_age = np.argsort(-np.abs(age_eff))[:12][::-1]
    top_sex = np.argsort(-np.abs(sex_eff))[:12][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0))
    cols_a = ["#d62728" if age_eff[i] > 0 else "#1f77b4" for i in top_age]
    axes[0].barh(np.arange(len(top_age)), age_eff[top_age], color=cols_a, alpha=0.9)
    axes[0].set_yticks(np.arange(len(top_age)))
    axes[0].set_yticklabels([names[i] for i in top_age], fontsize=8.5)
    axes[0].axvline(0.0, color="black", lw=0.8)
    axes[0].set_xlabel("Counterfactual ΔAge (years per +1σ / 0→1 / +28.6°)")
    axes[0].set_title("Top Heartbeat Concept Drivers: ECG-Age")

    cols_s = ["#2ca02c" if sex_eff[i] > 0 else "#9467bd" for i in top_sex]
    axes[1].barh(np.arange(len(top_sex)), sex_eff[top_sex], color=cols_s, alpha=0.9)
    axes[1].set_yticks(np.arange(len(top_sex)))
    axes[1].set_yticklabels([names[i] for i in top_sex], fontsize=8.5)
    axes[1].axvline(0.0, color="black", lw=0.8)
    axes[1].set_xlabel("Counterfactual ΔP(Male) (per +1σ / 0→1 / +28.6°)")
    axes[1].set_title("Top Heartbeat Concept Drivers: Sex")

    fig.tight_layout()
    fig.savefig(out_dir / "concept_attributions_age_vs_sex.png", bbox_inches="tight")
    plt.close(fig)


def plot_ood_generalization(runs: List[dict], out_dir: Path) -> None:
    rich_both = sorted(
        [
            r for r in runs
            if r.get("task") == "both" and r.get("input_sr", 100) == 100 and r.get("concept_set") == "rich" and r.get("ood")
        ],
        key=lambda r: {"cbm_independent": 0, "cbm_sequential": 1, "cbm_joint": 2, "cem": 3, "multitask": 4, "blackbox": 5}.get(r["model_type"], 9),
    )
    if not rich_both:
        return

    cohorts = [("ptbxl_test", "PTB-XL\n(Fold 10)"), ("georgia_ecg", "Georgia\n(8.8k OOD)"), ("chapman_shaoxing", "Chapman\n(29.3k OOD)"), ("code15", "CODE-15%\n(79.8k OOD)")]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    x = np.arange(len(cohorts))
    w = 0.13

    for mi, r in enumerate(rich_both):
        mtype = r["model_type"]
        maes, aucs = [], []
        for ckey, _ in cohorts:
            src = r["ptbxl_test"] if ckey == "ptbxl_test" else r["ood"]["cohorts"].get(ckey, {})
            maes.append(src.get("age", {}).get("mae", np.nan))
            aucs.append(src.get("sex", {}).get("auroc", np.nan))
        offs = (mi - (len(rich_both) - 1) / 2.0) * w
        axes[0].bar(x + offs, maes, width=w, color=MODEL_COLORS.get(mtype, "#555"), label=MODEL_LABELS.get(mtype, mtype))
        axes[1].bar(x + offs, aucs, width=w, color=MODEL_COLORS.get(mtype, "#555"), label=MODEL_LABELS.get(mtype, mtype))

    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c[1] for c in cohorts])
    axes[0].set_ylabel("Age MAE (years) ↓")
    axes[0].set_title("Zero-Shot OOD Generalization: ECG-Age (Rich)")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([c[1] for c in cohorts])
    axes[1].set_ylabel("Sex AUROC ↑")
    axes[1].set_ylim(0.5, 1.0)
    axes[1].set_title("Zero-Shot OOD Generalization: Sex (Rich)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(out_dir / "ood_generalization.png", bbox_inches="tight")
    plt.close(fig)


def plot_ecg_age_gap_superclasses(runs: List[dict], out_dir: Path) -> None:
    chosen = [
        r for r in runs
        if r.get("task") == "both"
        and r.get("input_sr", 100) == 100
        and r.get("concept_set") == "rich"
        and r.get("model_type") in {"cbm_sequential", "cem", "blackbox"}
        and "delta_age_by_superclass" in r.get("ptbxl_test", {}).get("age", {})
    ]
    if not chosen:
        return

    scs = ["NORM", "MI", "STTC", "CD", "HYP"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(scs))
    w = 0.24
    for i, r in enumerate(chosen):
        mtype = r["model_type"]
        sc_map = r["ptbxl_test"]["age"]["delta_age_by_superclass"]
        vals = [sc_map.get(s, {}).get("delta_age_mean", np.nan) for s in scs]
        ax.bar(x + (i - 1) * w, vals, width=w, color=MODEL_COLORS[mtype], label=MODEL_LABELS[mtype], alpha=0.9)

    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(scs)
    ax.set_ylabel("Mean ECG-Age Gap Δ_age = ŷ - y (years)")
    ax.set_title("PTB-XL Fold 10 ECG-Age Gap Across Diagnostic Superclasses")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "ecg_age_gap_superclasses.png", bbox_inches="tight")
    plt.close(fig)


def plot_sr_comparison(runs: List[dict], out_dir: Path) -> None:
    """Compare matched 100 Hz vs 500 Hz models on PTB-XL Fold 10 and Zero-Shot OOD Macro Avg."""
    by_key = {(r.get("concept_set"), r.get("model_type"), r.get("task"), int(r.get("input_sr", 100))): r for r in runs}
    specs = [
        ("rich", "cbm_independent", "both", "Indep CBM\n(Rich · Both)"),
        ("rich", "cbm_sequential", "both", "Seq CBM\n(Rich · Both)"),
        ("rich", "cbm_joint", "both", "Joint CBM\n(Rich · Both)"),
        ("rich", "cem", "both", "CEM\n(Rich · Both)"),
        ("rich", "multitask", "both", "Multi-Task\n(Rich · Both)"),
        ("rich", "blackbox", "both", "Black-Box\n(Rich · Both)"),
        ("minimal_subset", "cem", "both", "CEM\n(MinSub · Both)"),
        ("rich", "cem", "age", "CEM\n(Rich · Age)"),
        ("rich", "cem", "sex", "CEM\n(Rich · Sex)"),
    ]
    matched = [
        (lbl, by_key[(cs, mt, tk, 100)], by_key[(cs, mt, tk, 500)])
        for cs, mt, tk, lbl in specs
        if (cs, mt, tk, 100) in by_key and (cs, mt, tk, 500) in by_key
    ]
    if not matched:
        return

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.6))
    x = np.arange(len(matched))
    w = 0.36
    labels = [m[0] for m in matched]

    def _vals(pair_idx: int, path_fn) -> List[float]:
        out = []
        for _, r100, r500 in matched:
            r = r100 if pair_idx == 0 else r500
            v = path_fn(r)
            out.append(float(v) if v is not None else np.nan)
        return out

    panels = [
        (axes[0, 0], "PTB-XL Fold 10: Age MAE (years) ↓", "Age MAE (yr)", (5.5, 13.0),
         lambda r: r.get("ptbxl_test", {}).get("age", {}).get("mae")),
        (axes[0, 1], "PTB-XL Fold 10: Sex AUROC ↑", "Sex AUROC", (0.70, 0.96),
         lambda r: r.get("ptbxl_test", {}).get("sex", {}).get("auroc")),
        (axes[1, 0], "Zero-Shot OOD Macro Avg: Age MAE (years) ↓", "OOD Age MAE (yr)", (8.0, 14.0),
         lambda r: (r.get("ood") or {}).get("macro_avg", {}).get("age_mae")),
        (axes[1, 1], "Zero-Shot OOD Macro Avg: Sex AUROC ↑", "OOD Sex AUROC", (0.72, 0.90),
         lambda r: (r.get("ood") or {}).get("macro_avg", {}).get("sex_auroc")),
    ]

    for ax, title, ylabel, ylim, fn in panels:
        v100 = _vals(0, fn)
        v500 = _vals(1, fn)
        b1 = ax.bar(x - w / 2, v100, width=w, color="#2b5b84", alpha=0.88, label="100 Hz (1,000 samples)")
        b2 = ax.bar(x + w / 2, v500, width=w, color="#b83b2a", alpha=0.88, label="500 Hz (5,000 samples)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        for bars in (b1, b2):
            for rect in bars:
                h = rect.get_height()
                if np.isfinite(h):
                    fmt = f"{h:.2f}" if "MAE" in ylabel else f"{h:.3f}"
                    ax.text(rect.get_x() + rect.get_width() / 2, h + 0.004 * (ylim[1] - ylim[0]), fmt,
                            ha="center", va="bottom", fontsize=6.8)

    axes[0, 1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "comparison_100hz_vs_500hz.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# New Overview Figures (T17)
# ---------------------------------------------------------------------------


def plot_cohort_demographics(cache_dir: Optional[Path], out_dir: Path) -> None:
    """3-panel overview of age distributions, sex/sample-size balance, and Fold-10 superclasses."""
    if cache_dir is None or h5py is None or not cache_dir.exists():
        return

    cohort_specs = [
        ("PTB-XL Train", "ptbxl_train.h5", "#1f77b4", "-"),
        ("PTB-XL Val", "ptbxl_val.h5", "#4c9ed9", ":"),
        ("PTB-XL Fold-10", "ptbxl_test.h5", "#0b3c5d", "-"),
        ("Georgia (OOD)", "ood_georgia_ecg.h5", "#2ca02c", "--"),
        ("Chapman (OOD)", "ood_chapman_shaoxing.h5", "#ff7f0e", "--"),
        ("CODE-15% (OOD)", "ood_code15.h5", "#d62728", "-."),
    ]
    loaded = []
    for label, fname, col, ls in cohort_specs:
        fp = cache_dir / fname
        if not fp.exists():
            continue
        with h5py.File(fp, "r") as f:
            age = f["age"][:].astype(np.float64)
            sex = f["sex"][:].astype(np.float64)
            clean = f["is_clean"][:].astype(np.float64)
            sc = f["superclass_mask"][:] if "superclass_mask" in f else None
        loaded.append((label, col, ls, age, sex, clean, sc))
    if not loaded:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw={"width_ratios": [1.35, 1.15, 1.0]})

    # (A) Age density distribution across 5 main cohorts (skip val for cleaner lines)
    bins = np.linspace(18, 90, 25)
    centers = 0.5 * (bins[:-1] + bins[1:])
    for label, col, ls, age, _, _, _ in loaded:
        if label == "PTB-XL Val":
            continue
        hist, _ = np.histogram(age, bins=bins, density=True)
        med = float(np.median(age))
        axes[0].plot(centers, hist * 100.0, ls=ls, color=col, lw=2.0, label=f"{label} (med {med:.0f} yr)")
        axes[0].axvline(med, color=col, ls=":", lw=0.9, alpha=0.55)
    axes[0].set_xlabel("Chronological Age (years)")
    axes[0].set_ylabel("Density (% per year)")
    axes[0].set_title("A. Age Distributions Across Benchmarks")
    axes[0].set_xlim(18, 90)
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")

    # (B) Sex balance (% Male vs Female) and cohort sample size N
    labels_b = [e[0] for e in loaded][::-1]
    male_pcts = [100.0 * float(np.mean(e[4])) for e in loaded][::-1]
    fem_pcts = [100.0 - m for m in male_pcts]
    ns_b = [len(e[3]) for e in loaded][::-1]
    y_b = np.arange(len(loaded))
    axes[1].barh(y_b, male_pcts, color="#2b5b84", alpha=0.9, label="Male (sex_is_male = 1)")
    axes[1].barh(y_b, fem_pcts, left=male_pcts, color="#d97c6c", alpha=0.85, label="Female (sex_is_male = 0)")
    axes[1].axvline(50.0, color="white", ls="--", lw=1.0, alpha=0.9)
    for yi, (mp, nval) in enumerate(zip(male_pcts, ns_b)):
        axes[1].text(mp / 2, yi, f"{mp:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        axes[1].text(102.0, yi, f"n={nval:,}", ha="left", va="center", color="#222", fontsize=8.2)
    total_n_b = sum(ns_b)
    axes[1].set_yticks(y_b)
    axes[1].set_yticklabels(labels_b, fontsize=8.5)
    axes[1].set_xlim(0, 126)
    axes[1].set_xlabel("Sex Split (%)")
    axes[1].set_title(f"B. Cohort Size & Sex Balance ({total_n_b:,} ECGs)")
    axes[1].legend(frameon=False, fontsize=7.8, loc="upper center", bbox_to_anchor=(0.45, -0.15), ncol=2)

    # (C) PTB-XL Fold-10 diagnostic superclasses (All vs 0_clean)
    test_entry = next((e for e in loaded if e[0] == "PTB-XL Fold-10"), None)
    if test_entry is not None and test_entry[6] is not None:
        sc = test_entry[6]
        clean = test_entry[5] > 0.5
        n_f10 = int(len(test_entry[3]))
        n_f10_clean = int(clean.sum())
        all_counts = [int(sc[:, j].sum()) for j in range(len(SUPERCLASS_NAMES))]
        clean_counts = [int(sc[clean, j].sum()) for j in range(len(SUPERCLASS_NAMES))]
        xs_c = np.arange(len(SUPERCLASS_NAMES))
        w_c = 0.36
        b_all = axes[2].bar(xs_c - w_c / 2, all_counts, width=w_c, color="#3b5998", alpha=0.9, label=f"All Fold-10 (n={n_f10:,})")
        b_cln = axes[2].bar(xs_c + w_c / 2, clean_counts, width=w_c, color="#2ca02c", alpha=0.85, label=f"0_clean (n={n_f10_clean:,})")
        for bars in (b_all, b_cln):
            for rect in bars:
                h = rect.get_height()
                axes[2].text(rect.get_x() + rect.get_width() / 2, h + 14, f"{int(h)}", ha="center", va="bottom", fontsize=7.2)
        axes[2].set_xticks(xs_c)
        axes[2].set_xticklabels(list(SUPERCLASS_NAMES))
        axes[2].set_ylim(0, max(all_counts) * 1.16)
        axes[2].set_ylabel("Number of Recordings")
        axes[2].set_title("C. PTB-XL Fold-10 Diagnostic Superclasses")
        axes[2].grid(axis="y", alpha=0.25)
        axes[2].legend(frameon=False, fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "cohort_demographics_overview.png", bbox_inches="tight")
    plt.close(fig)


def plot_pareto_interpretability_accuracy(runs: List[dict], out_dir: Path) -> None:
    """Scatter Pareto frontier: Concept Pearson r ↑ vs Age MAE ↓ & Sex AUROC ↑ across bottleneck/multitask runs."""
    both_con = [
        r for r in runs
        if r.get("task") == "both"
        and r.get("concepts", {}).get("continuous_r", r.get("ptbxl_test", {}).get("concepts", {}).get("continuous_r")) is not None
    ]
    if not both_con:
        return

    bb_100 = next((r for r in runs if r["run_name"] == "rich_both_blackbox"), None)
    bb_500 = next((r for r in runs if r["run_name"] == "rich_both_blackbox_500hz"), None)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    cset_short = {"rich": "R", "minimal_subset": "MS", "minimal": "Min"}
    fam_short = {"cbm_independent": "Ind", "cbm_sequential": "Seq", "cbm_joint": "Jnt", "cem": "CEM", "multitask": "MT"}

    # Custom curated offsets per run_name to guarantee zero overlapping annotations
    offsets_age: Dict[str, Tuple[float, float]] = {
        "minimal_both_cbm_independent": (8, -24),
        "minimal_subset_both_cbm_independent": (8, -16),
        "rich_both_cbm_independent": (10, 12),
        "rich_both_cbm_independent_500hz": (12, -16),
        "minimal_both_cbm_sequential": (-54, -12),
        "minimal_subset_both_cbm_sequential": (-64, 8),
        "rich_both_cbm_sequential": (-14, 12),
        "rich_both_cbm_sequential_500hz": (-56, -14),
        "minimal_both_cbm_joint": (10, -4),
        "minimal_subset_both_cbm_joint": (8, 12),
        "rich_both_cbm_joint": (-56, 12),
        "rich_both_cbm_joint_500hz": (-60, -14),
        "minimal_both_cem": (10, 12),
        "minimal_subset_both_cem": (-24, -18),
        "minimal_subset_both_cem_500hz": (18, -8),
        "rich_both_cem": (-42, 16),
        "rich_both_cem_500hz": (14, 20),
        "minimal_both_multitask": (8, -28),
        "minimal_subset_both_multitask": (-50, 24),
        "rich_both_multitask": (-6, 32),
        "rich_both_multitask_500hz": (20, 6),
    }
    offsets_sex: Dict[str, Tuple[float, float]] = {
        "minimal_both_cbm_independent": (8, -16),
        "minimal_subset_both_cbm_independent": (-56, 12),
        "rich_both_cbm_independent": (10, -18),
        "rich_both_cbm_independent_500hz": (10, 12),
        "minimal_both_cbm_sequential": (-52, -8),
        "minimal_subset_both_cbm_sequential": (-64, -12),
        "rich_both_cbm_sequential": (-46, 10),
        "rich_both_cbm_sequential_500hz": (-54, -14),
        "minimal_both_cbm_joint": (10, -6),
        "minimal_subset_both_cbm_joint": (-28, -22),
        "rich_both_cbm_joint": (-54, 18),
        "rich_both_cbm_joint_500hz": (-28, -22),
        "minimal_both_cem": (18, -32),
        "minimal_subset_both_cem": (-6, 22),
        "minimal_subset_both_cem_500hz": (24, -18),
        "rich_both_cem": (-48, -20),
        "rich_both_cem_500hz": (20, -40),
        "minimal_both_multitask": (-24, -46),
        "minimal_subset_both_multitask": (-80, 12),
        "rich_both_multitask": (-58, 28),
        "rich_both_multitask_500hz": (16, 18),
    }

    for panel_idx, (ax, metric_fn, ylabel, title, off_map, bb_fn, ylim) in enumerate([
        (
            axes[0],
            lambda r: r["ptbxl_test"]["age"]["mae"],
            "Age MAE (years) ↓ (Lower is better)",
            "A. Concept Fidelity vs. ECG-Age Accuracy",
            offsets_age,
            lambda r: r["ptbxl_test"]["age"]["mae"],
            (6.65, 13.4),
        ),
        (
            axes[1],
            lambda r: r["ptbxl_test"]["sex"]["auroc"],
            "Sex AUROC ↑ (Higher is better)",
            "B. Concept Fidelity vs. Sex Discrimination",
            offsets_sex,
            lambda r: r["ptbxl_test"]["sex"]["auroc"],
            (0.57, 0.965),
        ),
    ]):
        for r in both_con:
            mtype = r["model_type"]
            cset = r["concept_set"]
            sr = int(r.get("input_sr", 100))
            rc = r["ptbxl_test"]["concepts"]["continuous_r"]
            val = metric_fn(r)
            marker = "^" if sr == 500 else "o"
            edge = "#111111" if cset == "rich" else "#888888"
            lw = 1.4 if cset == "rich" else 0.9
            ax.scatter(
                rc, val,
                s=95 if sr == 500 else 72,
                marker=marker,
                c=MODEL_COLORS[mtype],
                edgecolors=edge,
                linewidths=lw,
                alpha=0.92,
                zorder=4,
            )
            lbl = f"{cset_short[cset]}·{fam_short[mtype]}{'·500' if sr == 500 else ''}"
            dx, dy = off_map.get(r["run_name"], (6, 4))
            ax.annotate(
                lbl,
                (rc, val),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.0,
                color="#222222",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6, alpha=0.65),
                zorder=5,
            )

        if bb_100 is not None:
            vbb = bb_fn(bb_100)
            ax.axhline(vbb, color="#4d4d4d", ls="--", lw=1.2, alpha=0.8, label=f"Black-Box 100 Hz ({vbb:.3f})")
        if bb_500 is not None:
            vbb5 = bb_fn(bb_500)
            ax.axhline(vbb5, color="#4d4d4d", ls=":", lw=1.3, alpha=0.85, label=f"Black-Box 500 Hz ({vbb5:.3f})")

        ax.set_xlabel("Concept Pearson r ↑ (Higher fidelity = more interpretable)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(0.40, 0.95)
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8, loc="upper left" if panel_idx == 0 else "lower left")

    # Shared compact legend for colors/markers below plots
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=MODEL_COLORS[m], markersize=8, label=MODEL_LABELS[m])
        for m in ("cbm_independent", "cbm_sequential", "cbm_joint", "cem", "multitask")
    ] + [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#666", markeredgecolor="#111", markeredgewidth=1.4, markersize=8, label="100 Hz (o) · Rich (dark edge)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#666", markeredgecolor="#111", markeredgewidth=1.4, markersize=8, label="500 Hz (^) · Rich (dark edge)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=4, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out_dir / "pareto_interpretability_vs_accuracy.png", bbox_inches="tight")
    plt.close(fig)


def plot_ood_cohort_heatmap(runs: List[dict], out_dir: Path) -> None:
    """Annotated side-by-side matrix of Age MAE and Sex AUROC across all 18 `both`-task runs & 6 cohorts."""
    cset_rank = {"rich": 0, "minimal_subset": 1, "minimal": 2}
    fam_rank = {"cbm_independent": 0, "cbm_sequential": 1, "cbm_joint": 2, "cem": 3, "multitask": 4, "blackbox": 5}
    both_runs = sorted(
        [r for r in runs if r.get("task") == "both"],
        key=lambda r: (cset_rank.get(r["concept_set"], 9), fam_rank.get(r["model_type"], 9), int(r.get("input_sr", 100))),
    )
    if not both_runs:
        return

    col_labels = ["PTB-XL\nFold 10", "PTB-XL\n0_clean", "Georgia\n(8.8k)", "Chapman\n(29.3k)", "CODE-15%\n(79.8k)", "OOD\nMacro"]
    n_rows = len(both_runs)
    n_cols = len(col_labels)
    age_mat = np.full((n_rows, n_cols), np.nan)
    sex_mat = np.full((n_rows, n_cols), np.nan)
    row_labels = []

    cset_disp = {"rich": "Rich", "minimal_subset": "MinSub", "minimal": "Min"}
    for ri, r in enumerate(both_runs):
        sr_tag = f" ({r.get('input_sr', 100)}Hz)"
        row_labels.append(f"{cset_disp[r['concept_set']]} · {SHORT_MODEL[r['model_type']]}{sr_tag}")
        ptb = r.get("ptbxl_test", {})
        ood = r.get("ood") or {}
        cohorts = ood.get("cohorts", {})
        macro = ood.get("macro_avg", {})

        age_mat[ri, 0] = ptb.get("age", {}).get("mae", np.nan)
        age_mat[ri, 1] = ptb.get("age_0_clean", {}).get("mae", np.nan)
        age_mat[ri, 2] = cohorts.get("georgia_ecg", {}).get("age", {}).get("mae", np.nan)
        age_mat[ri, 3] = cohorts.get("chapman_shaoxing", {}).get("age", {}).get("mae", np.nan)
        age_mat[ri, 4] = cohorts.get("code15", {}).get("age", {}).get("mae", np.nan)
        age_mat[ri, 5] = macro.get("age_mae", np.nan) if macro.get("age_mae") is not None else np.nan

        sex_mat[ri, 0] = ptb.get("sex", {}).get("auroc", np.nan)
        sex_mat[ri, 1] = ptb.get("sex_0_clean", {}).get("auroc", np.nan)
        sex_mat[ri, 2] = cohorts.get("georgia_ecg", {}).get("sex", {}).get("auroc", np.nan)
        sex_mat[ri, 3] = cohorts.get("chapman_shaoxing", {}).get("sex", {}).get("auroc", np.nan)
        sex_mat[ri, 4] = cohorts.get("code15", {}).get("sex", {}).get("auroc", np.nan)
        sex_mat[ri, 5] = macro.get("sex_auroc", np.nan) if macro.get("sex_auroc") is not None else np.nan

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.2), sharey=True)

    # Left: Age MAE (clip colorbar at 13.5 so 7.1-11.5 differentiation is crisp)
    im0 = axes[0].imshow(age_mat, cmap="YlOrRd", vmin=7.0, vmax=13.5, aspect="auto")
    for ci in range(n_cols):
        col = age_mat[:, ci]
        if not np.any(np.isfinite(col)):
            continue
        best_r = int(np.nanargmin(col))
        for ri in range(n_rows):
            val = col[ri]
            if np.isfinite(val):
                tcol = "white" if val > 11.1 else "#111111"
                is_best = ri == best_r
                axes[0].text(ci, ri, f"{val:.2f}", ha="center", va="center",
                             color=tcol, fontsize=7.6, fontweight="bold" if is_best else "normal")
                if is_best:
                    axes[0].add_patch(Rectangle((ci - 0.48, ri - 0.46), 0.96, 0.92, fill=False, ec="#111", lw=1.6))

    axes[0].set_xticks(np.arange(n_cols))
    axes[0].set_xticklabels(col_labels, fontsize=8.5)
    axes[0].set_yticks(np.arange(n_rows))
    axes[0].set_yticklabels(row_labels, fontsize=8.3)
    axes[0].set_title("A. ECG-Age MAE (years ↓) Across Benchmark Cohorts")
    cbar0 = fig.colorbar(im0, ax=axes[0], fraction=0.04, pad=0.02)
    cbar0.set_label("Age MAE (yr) ↓", fontsize=8.5)

    # Right: Sex AUROC
    im1 = axes[1].imshow(sex_mat, cmap="YlGnBu", vmin=0.60, vmax=0.93, aspect="auto")
    for ci in range(n_cols):
        col = sex_mat[:, ci]
        if not np.any(np.isfinite(col)):
            continue
        best_r = int(np.nanargmax(col))
        for ri in range(n_rows):
            val = col[ri]
            if np.isfinite(val):
                tcol = "white" if val > 0.81 else "#111111"
                is_best = ri == best_r
                axes[1].text(ci, ri, f"{val:.3f}", ha="center", va="center",
                             color=tcol, fontsize=7.6, fontweight="bold" if is_best else "normal")
                if is_best:
                    axes[1].add_patch(Rectangle((ci - 0.48, ri - 0.46), 0.96, 0.92, fill=False, ec="#111", lw=1.6))

    axes[1].set_xticks(np.arange(n_cols))
    axes[1].set_xticklabels(col_labels, fontsize=8.5)
    axes[1].set_title("B. Sex AUROC (↑) Across Benchmark Cohorts")
    cbar1 = fig.colorbar(im1, ax=axes[1], fraction=0.04, pad=0.02)
    cbar1.set_label("Sex AUROC ↑", fontsize=8.5)

    # Group separator lines (between rich/minimal_subset/minimal & before OOD Macro col)
    sep_rows = []
    for ri in range(1, n_rows):
        if both_runs[ri]["concept_set"] != both_runs[ri - 1]["concept_set"]:
            sep_rows.append(ri - 0.5)
    for ax in axes:
        for sr_line in sep_rows:
            ax.axhline(sr_line, color="white", lw=2.2)
        ax.axvline(4.5, color="white", lw=2.0)

    fig.tight_layout()
    fig.savefig(out_dir / "ood_cohort_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_concept_fidelity_heatmap(runs: List[dict], out_dir: Path) -> None:
    """38-concept x 8-model per-concept fidelity heatmap + mean 500 Hz - 100 Hz gain column."""
    by_key = {
        (r["model_type"], int(r.get("input_sr", 100))): r
        for r in runs
        if r.get("task") == "both" and r.get("concept_set") == "rich" and r.get("model_type") != "blackbox"
    }
    col_specs = [
        ("cbm_sequential", 100, "Sequential\n100 Hz"),
        ("cbm_sequential", 500, "Sequential\n500 Hz"),
        ("cbm_joint", 100, "Joint\n100 Hz"),
        ("cbm_joint", 500, "Joint\n500 Hz"),
        ("cem", 100, "CEM\n100 Hz"),
        ("cem", 500, "CEM\n500 Hz"),
        ("multitask", 100, "MultiTask\n100 Hz"),
        ("multitask", 500, "MultiTask\n500 Hz"),
    ]
    if any((mt, sr) not in by_key for mt, sr, _ in col_specs):
        return

    specs_38 = CANONICAL_42[:38]
    n_rows = len(specs_38)
    n_cols = len(col_specs)
    score_mat = np.full((n_rows, n_cols), np.nan)
    text_mat: List[List[str]] = [["" for _ in range(n_cols)] for _ in range(n_rows)]

    for ci, (mt, sr, _) in enumerate(col_specs):
        pc = by_key[(mt, sr)]["ptbxl_test"]["concepts"]["per_concept"]
        for ri, sp in enumerate(specs_38):
            entry = pc.get(sp.name, {})
            if sp.kind == "presence":
                val = entry.get("f1", np.nan)
                score_mat[ri, ci] = float(val)
                text_mat[ri][ci] = f"{val:.2f}" if np.isfinite(val) else "—"
            elif sp.kind == "angle_deg":
                deg = entry.get("mae_deg", np.nan)
                score_mat[ri, ci] = float(np.clip(1.0 - float(deg) / 90.0, 0.0, 1.0)) if np.isfinite(deg) else np.nan
                text_mat[ri][ci] = f"{deg:.0f}°" if np.isfinite(deg) else "—"
            else:
                val = entry.get("pearson_r", np.nan)
                score_mat[ri, ci] = float(val) if np.isfinite(val) else np.nan
                text_mat[ri][ci] = f"{val:.2f}" if np.isfinite(val) else "—"

    # Mean 500 Hz - 100 Hz delta across the 4 model families (positive = better)
    delta_mat = np.full((n_rows, 1), np.nan)
    delta_text: List[str] = []
    for ri, sp in enumerate(specs_38):
        diffs = []
        raw_diffs = []
        for pair_i in range(4):
            s100 = score_mat[ri, 2 * pair_i]
            s500 = score_mat[ri, 2 * pair_i + 1]
            if np.isfinite(s100) and np.isfinite(s500):
                diffs.append(s500 - s100)
                if sp.kind == "angle_deg":
                    # recover raw deg diff cleanly (500 - 100 deg; negative deg is better)
                    d100 = by_key[(col_specs[2 * pair_i][0], 100)]["ptbxl_test"]["concepts"]["per_concept"][sp.name]["mae_deg"]
                    d500 = by_key[(col_specs[2 * pair_i][0], 500)]["ptbxl_test"]["concepts"]["per_concept"][sp.name]["mae_deg"]
                    raw_diffs.append(d500 - d100)
        mean_d = float(np.mean(diffs)) if diffs else np.nan
        delta_mat[ri, 0] = mean_d
        if sp.kind == "angle_deg" and raw_diffs:
            delta_text.append(f"{np.mean(raw_diffs):+.1f}°")
        elif np.isfinite(mean_d):
            delta_text.append(f"{mean_d:+.2f}")
        else:
            delta_text.append("—")

    fig, (ax_m, ax_d) = plt.subplots(
        1, 2,
        figsize=(13.0, 12.2),
        gridspec_kw={"width_ratios": [8.0, 1.15], "wspace": 0.08},
        sharey=True,
    )

    im_m = ax_m.imshow(score_mat, cmap="YlGnBu", vmin=0.25, vmax=1.0, aspect="auto")
    for ri in range(n_rows):
        for ci in range(n_cols):
            val = score_mat[ri, ci]
            tcol = "white" if (np.isfinite(val) and val > 0.72) else "#111111"
            ax_m.text(ci, ri, text_mat[ri][ci], ha="center", va="center", color=tcol, fontsize=7.2)

    ax_m.set_xticks(np.arange(n_cols))
    ax_m.set_xticklabels([c[2] for c in col_specs], fontsize=8.5)
    ax_m.xaxis.tick_top()
    ax_m.xaxis.set_label_position("top")
    ax_m.set_yticks(np.arange(n_rows))
    ax_m.set_yticklabels([f"{sp.name}  [{sp.unit}]" for sp in specs_38], fontsize=8.0)

    # Group boundary lines & concise right-edge group labels
    group_bounds = [(0, 6, "Presence\n(F1)"), (6, 12, "Durations\n(r)"), (12, 18, "Intervals\n(r)"),
                    (18, 24, "Lead-II+U\nAmps (r)"), (24, 30, "Precordial\nVolts (r)"),
                    (30, 35, "Axes/Repol\n(°, r)"), (35, 38, "HRV\n(r)")]
    for g0, g1, glbl in group_bounds:
        if g0 > 0:
            ax_m.axhline(g0 - 0.5, color="white", lw=2.0)
            ax_d.axhline(g0 - 0.5, color="white", lw=2.0)
        mid = 0.5 * (g0 + g1 - 1)
        ax_d.text(0.62, mid, glbl, ha="left", va="center", fontsize=7.5, color="#333333", fontweight="bold")
    for pair_sep in (1.5, 3.5, 5.5):
        ax_m.axvline(pair_sep, color="white", lw=1.8)

    im_d = ax_d.imshow(delta_mat, cmap="RdBu", vmin=-0.10, vmax=0.10, aspect="auto")
    for ri in range(n_rows):
        dval = delta_mat[ri, 0]
        tcol = "white" if (np.isfinite(dval) and abs(dval) > 0.065) else "#111111"
        ax_d.text(0, ri, delta_text[ri], ha="center", va="center", color=tcol, fontsize=7.4, fontweight="bold")
    ax_d.set_xticks([0])
    ax_d.set_xticklabels(["Mean Δ\n(500−100)"], fontsize=8.3)
    ax_d.xaxis.tick_top()
    ax_d.set_xlim(-0.5, 1.35)
    ax_d.spines["right"].set_visible(False)

    cbar_m = fig.colorbar(im_m, ax=ax_m, orientation="horizontal", fraction=0.025, pad=0.03)
    cbar_m.set_label("Per-Concept Fidelity Score (Presence F1, Continuous Pearson r, Axis 1 − MAE/90°)", fontsize=8.5)
    cbar_d = fig.colorbar(im_d, ax=ax_d, orientation="horizontal", fraction=0.025, pad=0.03)
    cbar_d.set_label("Δ(500−100 Hz)", fontsize=8.0)

    fig.suptitle(
        "Per-Concept Prediction Fidelity Across All 38 Rich Heartbeat Concepts (PTB-XL Fold 10)",
        y=0.985, fontsize=11.5, fontweight="bold",
    )
    fig.savefig(out_dir / "concept_fidelity_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_leakage_and_uncertainty(runs: List[dict], out_dir: Path) -> None:
    """2x2 summary of Excess Leakage, CEM Embedding Probe, Uncertainty Coverage, and Error Detection / ECE."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.6))

    # (A) Excess Leakage Δ on bottleneck `both` runs
    exc_runs = [
        r for r in runs
        if r.get("task") == "both" and "excess_leakage" in r.get("ptbxl_test", {})
    ]
    cset_rank = {"rich": 0, "minimal_subset": 1, "minimal": 2}
    fam_rank = {"cbm_independent": 0, "cbm_sequential": 1, "cbm_joint": 2}
    exc_runs.sort(key=lambda r: (cset_rank.get(r["concept_set"], 9), fam_rank.get(r["model_type"], 9), int(r.get("input_sr", 100))))
    cshort = {"rich": "R", "minimal_subset": "MS", "minimal": "Min"}
    fshort = {"cbm_independent": "Ind", "cbm_sequential": "Seq", "cbm_joint": "Jnt", "cem": "CEM"}

    ax_a = axes[0, 0]
    ax_a2 = ax_a.twinx()
    xa = np.arange(len(exc_runs))
    wa = 0.36
    d_age = [r["ptbxl_test"]["excess_leakage"]["excess_age_mae_delta"] for r in exc_runs]
    d_sex = [r["ptbxl_test"]["excess_leakage"]["excess_sex_auroc_delta"] for r in exc_runs]
    ax_a.bar(xa - wa / 2, d_age, width=wa, color="#b83b2a", alpha=0.88, label="Excess Age MAE Δ (yr, left)")
    ax_a2.bar(xa + wa / 2, d_sex, width=wa, color="#2b5b84", alpha=0.88, label="Excess Sex AUROC Δ (right)")
    ax_a.axhline(0.0, color="#333333", lw=0.8)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(
        [f"{cshort[r['concept_set']]}·{fshort[r['model_type']]}{'(500)' if r.get('input_sr', 100) == 500 else ''}" for r in exc_runs],
        rotation=35, ha="right", fontsize=7.5,
    )
    ax_a.set_ylabel("Excess Age MAE Δ (yr)", color="#b83b2a")
    ax_a2.set_ylabel("Excess Sex AUROC Δ", color="#2b5b84")
    ax_a.set_ylim(-0.35, 7.6)
    ax_a2.set_ylim(-0.018, 0.38)
    ax_a.set_title("A. Excess Leakage Δ (ĉ vs c_gt Task-Head Gap)")
    ax_a.grid(axis="y", alpha=0.25)
    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.5, loc="upper left")

    # (B) CEM Embedding Residual Probe
    prb_runs = [
        r for r in runs
        if r.get("model_type") == "cem" and "embedding_residual_probe" in r.get("ptbxl_test", {})
    ]
    prb_runs.sort(key=lambda r: ({"both": 0, "age": 1, "sex": 2}.get(r["task"], 9), cset_rank.get(r["concept_set"], 9), int(r.get("input_sr", 100))))
    xb = np.arange(len(prb_runs))
    wb = 0.36
    g_age = [r["ptbxl_test"]["embedding_residual_probe"].get("age_residual_gain") for r in prb_runs]
    g_sex = [r["ptbxl_test"]["embedding_residual_probe"].get("sex_residual_gain") for r in prb_runs]
    g_age_arr = [float(v) if v is not None else np.nan for v in g_age]
    g_sex_arr = [float(v) if v is not None else np.nan for v in g_sex]
    axes[0, 1].bar(xb - wb / 2, g_age_arr, width=wb, color="#d62728", alpha=0.85, label="Age Residual Gain (ΔR² over c_gt)")
    axes[0, 1].bar(xb + wb / 2, g_sex_arr, width=wb, color="#1f77b4", alpha=0.85, label="Sex Residual Gain (ΔAUROC over c_gt)")
    axes[0, 1].set_xticks(xb)
    axes[0, 1].set_xticklabels(
        [f"{cshort[r['concept_set']]}·{r['task']}{'(500)' if r.get('input_sr', 100) == 500 else ''}" for r in prb_runs],
        rotation=30, ha="right", fontsize=7.8,
    )
    axes[0, 1].set_ylabel("Residual Gain Over Ground-Truth Concepts")
    axes[0, 1].set_title("B. CEM Embedding Residual Probe (Non-Concept Information)")
    axes[0, 1].grid(axis="y", alpha=0.25)
    axes[0, 1].legend(frameon=False, fontsize=7.8, loc="upper right")

    # Rich `both` runs (100 & 500 Hz) for Panels C & D
    rich_both = sorted(
        [r for r in runs if r.get("task") == "both" and r.get("concept_set") == "rich"],
        key=lambda r: ({"cbm_independent": 0, "cbm_sequential": 1, "cbm_joint": 2, "cem": 3, "multitask": 4, "blackbox": 5}.get(r["model_type"], 9), int(r.get("input_sr", 100))),
    )
    xc = np.arange(len(rich_both))
    wc = 0.36
    x_lbls = [f"{SHORT_MODEL[r['model_type']].replace(' ', '\n')}\n{r.get('input_sr', 100)}Hz" for r in rich_both]

    # (C) Empirical Uncertainty Coverage (1σ vs 2σ)
    cov1 = [100.0 * r["ptbxl_test"].get("age", {}).get("cov_1sigma", np.nan) for r in rich_both]
    cov2 = [100.0 * r["ptbxl_test"].get("age", {}).get("cov_2sigma", np.nan) for r in rich_both]
    axes[1, 0].bar(xc - wc / 2, cov1, width=wc, color="#3b5998", alpha=0.88, label="Empirical 1σ Coverage (%)")
    axes[1, 0].bar(xc + wc / 2, cov2, width=wc, color="#2ca02c", alpha=0.85, label="Empirical 2σ Coverage (%)")
    axes[1, 0].axhline(68.3, color="#3b5998", ls="--", lw=1.2, label="Nominal Gaussian 1σ (68.3%)")
    axes[1, 0].axhline(95.4, color="#2ca02c", ls="--", lw=1.2, label="Nominal Gaussian 2σ (95.4%)")
    axes[1, 0].set_xticks(xc)
    axes[1, 0].set_xticklabels(x_lbls, fontsize=7.2)
    axes[1, 0].set_ylim(45, 114)
    axes[1, 0].set_ylabel("Empirical Coverage (%)")
    axes[1, 0].set_title("C. Heteroscedastic + MC-Dropout Coverage (Rich · Both)")
    axes[1, 0].grid(axis="y", alpha=0.25)
    axes[1, 0].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center")

    # (D) Error-Detection AUROC & Sex ECE
    ax_d = axes[1, 1]
    ax_d2 = ax_d.twinx()
    wd = 0.27
    err_a = [r["ptbxl_test"].get("age", {}).get("age_err_det_auroc", np.nan) for r in rich_both]
    err_s = [r["ptbxl_test"].get("sex", {}).get("sex_err_det_auroc", np.nan) for r in rich_both]
    ece_s = [r["ptbxl_test"].get("sex", {}).get("ece", np.nan) for r in rich_both]
    ax_d.bar(xc - wd, err_a, width=wd, color="#9467bd", alpha=0.88, label="Age Error-Det AUROC ↑ (left)")
    ax_d.bar(xc, err_s, width=wd, color="#2b5b84", alpha=0.88, label="Sex Error-Det AUROC ↑ (left)")
    ax_d2.bar(xc + wd, ece_s, width=wd, color="#ff7f0e", alpha=0.88, label="Sex ECE ↓ (right)")
    ax_d.set_xticks(xc)
    ax_d.set_xticklabels(x_lbls, fontsize=7.2)
    ax_d.set_ylim(0.45, 0.92)
    ax_d2.set_ylim(0.0, 0.12)
    ax_d.set_ylabel("Uncertainty Error-Detection AUROC ↑")
    ax_d2.set_ylabel("Sex ECE ↓", color="#d95f02")
    ax_d.set_title("D. Uncertainty Error Detection & Sex Calibration (Rich · Both)")
    ax_d.grid(axis="y", alpha=0.25)
    hd1, ld1 = ax_d.get_legend_handles_labels()
    hd2, ld2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(hd1 + hd2, ld1 + ld2, frameon=False, fontsize=7.2, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "leakage_and_uncertainty_overview.png", bbox_inches="tight")
    plt.close(fig)


def plot_single_vs_multitask_and_ood_concepts(runs: List[dict], out_dir: Path) -> None:
    """3-panel comparison: Single-Task vs Both (Age & Sex) + Zero-Shot OOD Concept r Transfer."""
    by_name = {r["run_name"]: r for r in runs}
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})

    # (A) Single-Task Age vs Joint Both
    age_pairs = [
        ("Indep.\n(100 Hz)", "rich_age_cbm_independent", "rich_both_cbm_independent"),
        ("Seq.\n(100 Hz)", "rich_age_cbm_sequential", "rich_both_cbm_sequential"),
        ("CEM\n(100 Hz)", "rich_age_cem", "rich_both_cem"),
        ("CEM\n(500 Hz)", "rich_age_cem_500hz", "rich_both_cem_500hz"),
        ("Black-Box\n(100 Hz)", "rich_age_blackbox", "rich_both_blackbox"),
    ]
    age_pairs = [(lbl, by_name[s], by_name[b]) for lbl, s, b in age_pairs if s in by_name and b in by_name]
    if age_pairs:
        xa = np.arange(len(age_pairs))
        wa = 0.20
        v_s_ptb = [s["ptbxl_test"]["age"]["mae"] for _, s, _ in age_pairs]
        v_b_ptb = [b["ptbxl_test"]["age"]["mae"] for _, _, b in age_pairs]
        v_s_ood = [(s.get("ood") or {}).get("macro_avg", {}).get("age_mae", np.nan) for _, s, _ in age_pairs]
        v_b_ood = [(b.get("ood") or {}).get("macro_avg", {}).get("age_mae", np.nan) for _, _, b in age_pairs]
        axes[0].bar(xa - 1.5 * wa, v_s_ptb, width=wa, color="#1f77b4", alpha=0.9, label="Single Age (Fold 10)")
        axes[0].bar(xa - 0.5 * wa, v_b_ptb, width=wa, color="#d62728", alpha=0.9, label="Joint Both (Fold 10)")
        axes[0].bar(xa + 0.5 * wa, v_s_ood, width=wa, color="#1f77b4", alpha=0.45, hatch="//", ec="#1f77b4", label="Single Age (OOD)")
        axes[0].bar(xa + 1.5 * wa, v_b_ood, width=wa, color="#d62728", alpha=0.45, hatch="//", ec="#d62728", label="Joint Both (OOD)")
        axes[0].set_xticks(xa)
        axes[0].set_xticklabels([p[0] for p in age_pairs], fontsize=8.2)
        axes[0].set_ylim(5.5, 13.8)
        axes[0].set_ylabel("Age MAE (years) ↓")
        axes[0].set_title("A. Single-Task vs. Multi-Task: Age")
        axes[0].grid(axis="y", alpha=0.25)
        axes[0].legend(frameon=False, fontsize=7.3, ncol=2, loc="upper right")

    # (B) Single-Task Sex vs Joint Both
    sex_pairs = [
        ("Indep.\n(100 Hz)", "rich_sex_cbm_independent", "rich_both_cbm_independent"),
        ("Seq.\n(100 Hz)", "rich_sex_cbm_sequential", "rich_both_cbm_sequential"),
        ("CEM\n(100 Hz)", "rich_sex_cem", "rich_both_cem"),
        ("CEM\n(500 Hz)", "rich_sex_cem_500hz", "rich_both_cem_500hz"),
        ("Black-Box\n(100 Hz)", "rich_sex_blackbox", "rich_both_blackbox"),
    ]
    sex_pairs = [(lbl, by_name[s], by_name[b]) for lbl, s, b in sex_pairs if s in by_name and b in by_name]
    if sex_pairs:
        xb = np.arange(len(sex_pairs))
        wb = 0.20
        v_s_ptb = [s["ptbxl_test"]["sex"]["auroc"] for _, s, _ in sex_pairs]
        v_b_ptb = [b["ptbxl_test"]["sex"]["auroc"] for _, _, b in sex_pairs]
        v_s_ood = [(s.get("ood") or {}).get("macro_avg", {}).get("sex_auroc", np.nan) for _, s, _ in sex_pairs]
        v_b_ood = [(b.get("ood") or {}).get("macro_avg", {}).get("sex_auroc", np.nan) for _, _, b in sex_pairs]
        axes[1].bar(xb - 1.5 * wb, v_s_ptb, width=wb, color="#2ca02c", alpha=0.9, label="Single Sex (Fold 10)")
        axes[1].bar(xb - 0.5 * wb, v_b_ptb, width=wb, color="#9467bd", alpha=0.9, label="Joint Both (Fold 10)")
        axes[1].bar(xb + 0.5 * wb, v_s_ood, width=wb, color="#2ca02c", alpha=0.45, hatch="//", ec="#2ca02c", label="Single Sex (OOD)")
        axes[1].bar(xb + 1.5 * wb, v_b_ood, width=wb, color="#9467bd", alpha=0.45, hatch="//", ec="#9467bd", label="Joint Both (OOD)")
        axes[1].set_xticks(xb)
        axes[1].set_xticklabels([p[0] for p in sex_pairs], fontsize=8.2)
        axes[1].set_ylim(0.70, 0.985)
        axes[1].set_ylabel("Sex AUROC ↑")
        axes[1].set_title("B. Single-Task vs. Multi-Task: Sex")
        axes[1].grid(axis="y", alpha=0.25)
        axes[1].legend(frameon=False, fontsize=7.3, ncol=2, loc="upper left")

    # (C) Zero-Shot OOD Concept Fidelity (continuous_r across cohorts, 100 Hz vs 500 Hz)
    line_specs = [
        ("Sequential CBM 100 Hz", "rich_both_cbm_sequential", MODEL_COLORS["cbm_sequential"], "--"),
        ("Sequential CBM 500 Hz", "rich_both_cbm_sequential_500hz", MODEL_COLORS["cbm_sequential"], "-"),
        ("Multi-Task 100 Hz", "rich_both_multitask", MODEL_COLORS["multitask"], "--"),
        ("Multi-Task 500 Hz", "rich_both_multitask_500hz", MODEL_COLORS["multitask"], "-"),
        ("CEM 100 Hz", "rich_both_cem", MODEL_COLORS["cem"], "--"),
        ("CEM 500 Hz", "rich_both_cem_500hz", MODEL_COLORS["cem"], "-"),
    ]
    cohorts_c = [("ptbxl_test", "PTB-XL\nFold 10"), ("georgia_ecg", "Georgia\n(8.8k)"), ("chapman_shaoxing", "Chapman\n(29.3k)"), ("code15", "CODE-15%\n(79.8k)")]
    xc = np.arange(len(cohorts_c))
    for lbl, rname, col, ls in line_specs:
        r = by_name.get(rname)
        if not r or not r.get("ood"):
            continue
        vals = []
        for ck, _ in cohorts_c:
            src = r["ptbxl_test"] if ck == "ptbxl_test" else r["ood"]["cohorts"].get(ck, {})
            vals.append(src.get("concepts", {}).get("continuous_r", np.nan))
        marker = "o" if ls == "-" else "s"
        axes[2].plot(xc, vals, ls=ls, marker=marker, ms=5.0, lw=1.8 if ls == "-" else 1.3, color=col, alpha=0.95 if ls == "-" else 0.72, label=lbl)

    axes[2].set_xticks(xc)
    axes[2].set_xticklabels([c[1] for c in cohorts_c], fontsize=8.2)
    axes[2].set_ylim(0.55, 0.93)
    axes[2].set_ylabel("Mean Concept Pearson r ↑")
    axes[2].set_title("C. Zero-Shot OOD Concept Transfer (100 vs 500 Hz)")
    axes[2].grid(alpha=0.25)
    axes[2].legend(frameon=False, fontsize=7.3, ncol=2, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_dir / "single_vs_multitask_and_ood_concepts.png", bbox_inches="tight")
    plt.close(fig)


def plot_concept_task_specificity_map(rel: Optional[dict], out_dir: Path) -> None:
    """Visualize Age vs Sex partial-correlation specificity map and 7-group Standalone/LOGO power."""
    if not rel:
        return
    primary_key = rel.get("primary_cohort")
    assoc = (rel.get("cohorts", {}).get(primary_key, {}) or {}).get("concepts", {})
    schema_rich = rel.get("schema_rich", [])
    gp = rel.get("group_predictive_power", {})
    groups = gp.get("groups", {})
    schemas = gp.get("schemas", {})
    group_order = rel.get("group_order", list(groups.keys()))
    if not assoc or not schema_rich:
        return

    group_colors = {
        "1_wave_presence": "#8c564b",
        "2_wave_durations": "#2ca02c",
        "3_intervals": "#17becf",
        "4_lead2_u_amps": "#1f77b4",
        "5_precordial_voltages": "#d62728",
        "6_axes_repol": "#ff7f0e",
        "7_rhythm_hrv": "#9467bd",
    }
    group_labels = rel.get("group_labels", {})

    fig = plt.figure(figsize=(16.0, 6.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.48, 0.86, 0.86], wspace=0.28)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    # Panel A: 2D Quadrant Scatter r(Age|Sex) vs r(Male|Age)
    ax0.axhline(0.0, color="#666666", lw=0.9, ls="--", zorder=1)
    ax0.axvline(0.0, color="#666666", lw=0.9, ls="--", zorder=1)
    ax0.grid(alpha=0.22, zorder=0)

    points = []
    for s in schema_rich:
        name = s["name"]
        d = assoc.get(name, {})
        x = d.get("age_partial_r_given_sex")
        y = d.get("sex_partial_r_given_age")
        if x is None or y is None:
            continue
        strength = max(abs(x), abs(y), d.get("age_circular_r") or 0.0, d.get("sex_circular_r") or 0.0)
        points.append((name, s["group"], float(x), float(y), float(strength), d.get("age_circular_r")))

    plotted_groups = set()
    for name, grp, x, y, strength, _ in points:
        lbl = group_labels.get(grp, grp) if grp not in plotted_groups else None
        plotted_groups.add(grp)
        ax0.scatter(
            x, y,
            s=38.0 + 260.0 * strength,
            color=group_colors.get(grp, "#4d4d4d"),
            alpha=0.86,
            edgecolors="white",
            linewidths=0.7,
            label=lbl,
            zorder=3,
        )

    label_offsets = {
        "R_amp_II": (12, 8),
        "T_amp_II": (10, 14),
        "QRS_axis_deg": (10, -24),
        "QRS_T_angle_deg": (-76, 14),
        "T_amp_V5": (-18, 16),
        "Cornell_voltage": (-56, 14),
        "T_axis_deg": (12, -16),
        "U_dur": (-46, -16),
        "T_dur": (-42, 10),
        "P_dur": (-38, 12),
        "S_amp_II": (-56, -14),
        "U_amp_V2V3": (10, 10),
        "ST_dev_ant": (-58, 12),
        "HR_bpm": (12, -14),
        "RMSSD_ms": (12, 10),
        "T_amp_V2": (12, -4),
        "R_amp_V5": (10, 14),
        "S_dur": (12, -8),
        "Sokolow_Lyon": (-72, 14),
        "U_present": (10, -14),
        "Q_present": (14, -8),
        "R_present": (14, 12),
    }
    for name, _, x, y, strength, circ_r in points:
        if name not in label_offsets and strength < 0.14:
            continue
        dx, dy = label_offsets.get(name, (8, 6))
        txt = f"{name}\n(circ R={circ_r:.2f})" if name == "T_axis_deg" and circ_r is not None else name
        ax0.annotate(
            txt,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            color="#222222",
            arrowprops={"arrowstyle": "-", "color": "#aaaaaa", "lw": 0.6},
            zorder=4,
        )

    ax0.set_xlim(-0.43, 0.38)
    ax0.set_ylim(-0.22, 0.33)
    ax0.set_xlabel("Partial Correlation with Age Controlling for Sex  r(Concept, Age | Sex)")
    ax0.set_ylabel("Partial Correlation with Sex (Male) Controlling for Age  r(Concept, Male | Age)")
    ax0.set_title(f"A. Concept Task Specificity Map (38 Rich Concepts, {primary_key})")
    ax0.text(0.98, 0.97, "↑ Higher in Males\n→ Increases w/ Age", transform=ax0.transAxes,
             ha="right", va="top", fontsize=7.6, color="#555555")
    ax0.text(0.02, 0.02, "↓ Higher in Females  |  ← Decreases w/ Age", transform=ax0.transAxes,
             ha="left", va="bottom", fontsize=7.4, color="#555555")
    ax0.legend(frameon=False, fontsize=7.2, loc="upper left", ncol=1)

    # Panel B & C: 7-group Standalone vs Unique LOGO contribution
    if groups:
        g_keys = [g for g in group_order if g in groups][::-1]
        y_pos = np.arange(len(g_keys))
        short_lbls = [groups[g]["label"] for g in g_keys]

        full_r2 = (schemas.get("rich", {}).get("metrics", {}).get("ptbxl_test") or {}).get("age_r2")
        full_auc = (schemas.get("rich", {}).get("metrics", {}).get("ptbxl_test") or {}).get("sex_auroc")

        r2_stand = [groups[g].get("standalone_ptbxl", {}).get("age_r2") or 0.0 for g in g_keys]
        r2_drop = [max(0.0, groups[g].get("unique_delta", {}).get("age_r2_drop") or 0.0) for g in g_keys]
        auc_stand = [groups[g].get("standalone_ptbxl", {}).get("sex_auroc") or 0.5 for g in g_keys]
        auc_drop = [max(0.0, groups[g].get("unique_delta", {}).get("sex_auroc_drop") or 0.0) for g in g_keys]

        cols = [group_colors.get(g, "#1f77b4") for g in g_keys]
        h_bar = 0.38
        ax1.barh(y_pos + h_bar / 2, r2_stand, height=h_bar, color=cols, alpha=0.88, label="Standalone R² ↑")
        ax1.barh(y_pos - h_bar / 2, r2_drop, height=h_bar, color="#333333", alpha=0.55, label="Unique LOGO ΔR² ↑")
        if full_r2 is not None:
            ax1.axvline(full_r2, color="#b83b2a", ls="--", lw=1.2, label=f"Full 38 ({full_r2:.3f})")
        for idx_y, (v1, v2) in enumerate(zip(r2_stand, r2_drop)):
            ax1.text(v1 + 0.005, idx_y + h_bar / 2, f"{v1:.3f}", va="center", fontsize=7.0, color="#222222")
            ax1.text(v2 + 0.005, idx_y - h_bar / 2, f"+{v2:.3f}", va="center", fontsize=6.8, color="#444444")
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(short_lbls, fontsize=8.0)
        ax1.set_xlim(0.0, max(max(r2_stand), full_r2 or 0.35) * 1.18)
        ax1.set_xlabel("Age R² (Linear Ridge, PTB-XL Fold 10)")
        ax1.set_title("B. Age Predictive Power by Group")
        ax1.grid(axis="x", alpha=0.22)
        ax1.legend(frameon=False, fontsize=7.0, loc="lower right")

        ax2.barh(y_pos + h_bar / 2, auc_stand, height=h_bar, color=cols, alpha=0.88, label="Standalone AUROC ↑")
        ax2.barh(y_pos - h_bar / 2, [0.5 + d for d in auc_drop], height=h_bar, color="#333333", alpha=0.0)
        # Overlay unique AUROC drop as clean annotated bar from 0.50 base for visual clarity or inset twin?
        # Even clearer: plot Standalone AUROC on bottom axis and annotate Unique LOGO -ΔAUC directly!
        ax2.clear()
        ax2.barh(y_pos, auc_stand, height=0.56, color=cols, alpha=0.88, label="Standalone Sex AUROC")
        if full_auc is not None:
            ax2.axvline(full_auc, color="#b83b2a", ls="--", lw=1.2, label=f"Full 38 ({full_auc:.3f})")
        for idx_y, (au, dr) in enumerate(zip(auc_stand, auc_drop)):
            ax2.text(au + 0.004, idx_y, f"{au:.3f} (LOGO Δ-{dr:.3f})", va="center", fontsize=7.0, color="#222222")
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([""] * len(g_keys))
        ax2.set_xlim(0.50, min(1.0, (full_auc or 0.78) + 0.14))
        ax2.set_xlabel("Sex AUROC (LogReg, Fold 10) & LOGO Drop")
        ax2.set_title("C. Sex Predictive Power by Group")
        ax2.grid(axis="x", alpha=0.22)
        ax2.legend(frameon=False, fontsize=7.0, loc="lower right")

    fig.savefig(out_dir / "concept_task_specificity_map.png", bbox_inches="tight")
    plt.close(fig)


def plot_cross_cohort_and_trajectories(rel: Optional[dict], out_dir: Path) -> None:
    """Plot cross-cohort Age/Sex effect stability (16 concepts × 4 cohorts) and Sex×Age decade curves."""
    if not rel:
        return
    primary_key = rel.get("primary_cohort")
    assoc = (rel.get("cohorts", {}).get(primary_key, {}) or {}).get("concepts", {})
    stab = rel.get("cross_cohort_stability", {})
    pc_stab = stab.get("per_concept", {})
    traj = rel.get("trajectories", {}).get(primary_key, {})
    if not assoc or not pc_stab or not traj:
        return

    ranked = sorted(
        [d for d in assoc.values() if d.get("name") in pc_stab],
        key=lambda d: max(float(d.get("age_strength") or 0.0), float(d.get("sex_strength") or 0.0)),
        reverse=True,
    )[:16]
    c_names = [d["name"] for d in ranked]
    cohort_cols = [
        ("ptbxl_test", "PTB-XL\nF10"),
        ("ood_georgia_ecg", "Georgia\n(8.8k)"),
        ("ood_chapman_shaoxing", "Chapman\n(29.3k)"),
        ("ood_code15", "CODE-15%\n(79.8k)"),
    ]
    avail_cols = [(k, lbl) for k, lbl in cohort_cols if k in stab.get("cohorts", [])]

    fig = plt.figure(figsize=(16.5, 8.2))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.30], wspace=0.26)
    left_gs = outer[0, 0].subgridspec(1, 2, wspace=0.08)
    right_gs = outer[0, 1].subgridspec(2, 3, hspace=0.40, wspace=0.26)

    mat_age = np.zeros((len(c_names), len(avail_cols)), dtype=float)
    mat_sex = np.zeros((len(c_names), len(avail_cols)), dtype=float)
    for i, nm in enumerate(c_names):
        st = pc_stab[nm]
        for j, (ck, _) in enumerate(avail_cols):
            va = st["age_r_by_cohort"].get(ck)
            vs = st["sex_d_by_cohort"].get(ck)
            mat_age[i, j] = np.nan if va is None else float(va)
            mat_sex[i, j] = np.nan if vs is None else float(vs)

    ax_a = fig.add_subplot(left_gs[0, 0])
    ax_s = fig.add_subplot(left_gs[0, 1])

    im_a = ax_a.imshow(mat_age, cmap="RdBu_r", vmin=-0.45, vmax=0.45, aspect="auto")
    ax_a.set_xticks(np.arange(len(avail_cols)))
    ax_a.set_xticklabels([l for _, l in avail_cols], fontsize=7.6)
    ax_a.set_yticks(np.arange(len(c_names)))
    ax_a.set_yticklabels([f"{nm} ({pc_stab[nm].get('age_sign_agreement') or ''})" for nm in c_names], fontsize=7.8)
    ax_a.set_title("A1. Age Partial r(Age | Sex)", fontsize=10)
    for i in range(len(c_names)):
        for j in range(len(avail_cols)):
            val = mat_age[i, j]
            if np.isfinite(val):
                col = "white" if abs(val) > 0.25 else "#111111"
                ax_a.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.0, color=col)

    im_s = ax_s.imshow(mat_sex, cmap="PuOr_r", vmin=-0.85, vmax=0.85, aspect="auto")
    ax_s.set_xticks(np.arange(len(avail_cols)))
    ax_s.set_xticklabels([l for _, l in avail_cols], fontsize=7.6)
    ax_s.set_yticks(np.arange(len(c_names)))
    ax_s.set_yticklabels([pc_stab[nm].get("sex_sign_agreement") or "" for nm in c_names], fontsize=7.4)
    ax_s.yaxis.tick_right()
    ax_s.set_title("A2. Sex Cohen's d (M − F)", fontsize=10)
    for i in range(len(c_names)):
        for j in range(len(avail_cols)):
            val = mat_sex[i, j]
            if np.isfinite(val):
                col = "white" if abs(val) > 0.45 else "#111111"
                ax_s.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.0, color=col)

    cbar_a = fig.colorbar(im_a, ax=ax_a, orientation="horizontal", pad=0.09, fraction=0.035)
    cbar_a.ax.tick_params(labelsize=7.2)
    cbar_s = fig.colorbar(im_s, ax=ax_s, orientation="horizontal", pad=0.09, fraction=0.035)
    cbar_s.ax.tick_params(labelsize=7.2)

    # Right 2x3: Sex-stratified decade trajectories
    bin_labels = traj.get("bin_labels", ["<40", "40-49", "50-59", "60-69", "70-79", "80+"])
    traj_concepts = ["R_amp_II", "T_amp_II", "QRS_axis_deg", "Cornell_voltage", "T_amp_V2", "ST_dev_ant"]
    tmap = traj.get("concepts", {})
    xb = np.arange(len(bin_labels))
    for idx_c, cname in enumerate(traj_concepts):
        ax_t = fig.add_subplot(right_gs[idx_c // 3, idx_c % 3])
        cd = tmap.get(cname)
        if not cd:
            ax_t.set_visible(False)
            continue
        for sex_key, col, lbl in (("male", "#1f77b4", "Male"), ("female", "#d62728", "Female")):
            rows = cd.get(sex_key, [])
            means = np.array([np.nan if r.get("mean") is None else float(r["mean"]) for r in rows])
            q25s = np.array([np.nan if r.get("q25") is None else float(r["q25"]) for r in rows])
            q75s = np.array([np.nan if r.get("q75") is None else float(r["q75"]) for r in rows])
            ax_t.plot(xb, means, "-o", color=col, ms=3.8, lw=1.8, label=lbl)
            valid_band = np.isfinite(q25s) & np.isfinite(q75s)
            if valid_band.any():
                ax_t.fill_between(xb[valid_band], q25s[valid_band], q75s[valid_band], color=col, alpha=0.14)
        ax_t.set_xticks(xb)
        ax_t.set_xticklabels(bin_labels, fontsize=7.0, rotation=22)
        ax_t.set_ylabel(cd.get("unit", ""), fontsize=7.8)
        t_st = cd.get("interaction_t_stat")
        t_lbl = f" · t={t_st:+.1f}" if t_st is not None else ""
        ax_t.set_title(f"{cname}{t_lbl}", fontsize=8.8)
        ax_t.grid(alpha=0.22)
        if idx_c == 0:
            ax_t.legend(frameon=False, fontsize=7.6, loc="upper right")

    fig.suptitle(f"B (Right). Sex-Stratified Aging Trajectories (Mean & IQR Band, {primary_key})",
                 x=0.72, y=0.96, fontsize=10.5)
    fig.savefig(out_dir / "concept_cross_cohort_and_trajectories.png", bbox_inches="tight")
    plt.close(fig)


def plot_model_vs_physiology_alignment(rel: Optional[dict], out_dir: Path) -> None:
    """Plot trained model vs empirical/GT alignment and 38×38 concept collinearity matrix."""
    if not rel:
        return
    ma_runs = rel.get("model_alignment", {}).get("runs", {})
    collin = rel.get("collinearity", {})
    mat_list = collin.get("matrix")
    c_names = collin.get("concept_names", [])
    if not mat_list or not c_names:
        return

    fig = plt.figure(figsize=(16.0, 6.8))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.95, 1.25], wspace=0.28)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])

    # Panel A: Spearman alignment bar chart
    target_order = [
        ("rich_both_cbm_independent", "Indep 100Hz"),
        ("rich_both_cbm_independent_500hz", "Indep 500Hz"),
        ("rich_both_cbm_sequential", "Seq 100Hz"),
        ("rich_both_cbm_sequential_500hz", "Seq 500Hz"),
        ("rich_both_cbm_joint", "Joint 100Hz"),
        ("rich_both_cbm_joint_500hz", "Joint 500Hz"),
        ("rich_both_cem", "CEM 100Hz"),
        ("rich_both_cem_500hz", "CEM 500Hz"),
    ]
    avail_runs = [(rk, lbl) for rk, lbl in target_order if rk in ma_runs]
    if not avail_runs and ma_runs:
        avail_runs = [(rk, rk) for rk in list(ma_runs.keys())[:6]]

    if avail_runs:
        x = np.arange(len(avail_runs))
        w = 0.20
        v_age_emp = [((ma_runs[rk].get("age_cf_alignment") or {}).get("spearman_vs_empirical_partial")) or 0.0 for rk, _ in avail_runs]
        v_age_gt = [((ma_runs[rk].get("age_cf_alignment") or {}).get("spearman_vs_gt_linear")) or 0.0 for rk, _ in avail_runs]
        v_sex_emp = [((ma_runs[rk].get("sex_cf_alignment") or {}).get("spearman_vs_empirical_partial")) or 0.0 for rk, _ in avail_runs]
        v_sex_gt = [((ma_runs[rk].get("sex_cf_alignment") or {}).get("spearman_vs_gt_linear")) or 0.0 for rk, _ in avail_runs]

        b1 = ax0.bar(x - 1.5 * w, v_age_emp, width=w, color="#1f77b4", alpha=0.90, label="Age vs Empirical r")
        b2 = ax0.bar(x - 0.5 * w, v_age_gt, width=w, color="#6baed6", alpha=0.90, label="Age vs GT Ridge")
        b3 = ax0.bar(x + 0.5 * w, v_sex_emp, width=w, color="#d62728", alpha=0.90, label="Sex vs Empirical r")
        b4 = ax0.bar(x + 1.5 * w, v_sex_gt, width=w, color="#fc9272", alpha=0.90, label="Sex vs GT LogReg")
        ax0.axhline(0.0, color="#444444", lw=0.8)
        for bars in (b1, b2, b3, b4):
            for rect in bars:
                h = rect.get_height()
                if abs(h) > 0.01:
                    ax0.text(rect.get_x() + rect.get_width() / 2, h + (0.018 if h >= 0 else -0.04),
                             f"{h:.2f}", ha="center", va="bottom", fontsize=6.4, rotation=90)
        ax0.set_xticks(x)
        ax0.set_xticklabels([l for _, l in avail_runs], fontsize=8.0, rotation=20, ha="right")
        ax0.set_ylim(-0.15, 1.12)
        ax0.set_ylabel("Spearman Rank Alignment ρ ↑")
        ax0.set_title("A. Model-Learned Effects vs. Empirical & GT Physiology")
        ax0.grid(axis="y", alpha=0.22)
        ax0.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper right")
    else:
        ax0.text(0.5, 0.5, "No rich model alignment runs found", ha="center", va="center", transform=ax0.transAxes)
        ax0.axis("off")

    # Panel B: 38x38 Concept Spearman Collinearity Heatmap
    mat = np.asarray(mat_list, dtype=float)
    im = ax1.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    K = len(c_names)
    ax1.set_xticks(np.arange(K))
    ax1.set_xticklabels(c_names, fontsize=5.8, rotation=90)
    ax1.set_yticks(np.arange(K))
    ax1.set_yticklabels(c_names, fontsize=5.8)

    # White group boundaries across the 7 physiological groups (sizes 6, 6, 6, 6, 6, 5, 3)
    boundaries = [5.5, 11.5, 17.5, 23.5, 29.5, 34.5]
    for b in boundaries:
        ax1.axhline(b, color="white", lw=1.1)
        ax1.axvline(b, color="white", lw=1.1)

    ax1.set_title(f"B. {K}×{K} Concept–Concept Spearman Collinearity ({rel.get('primary_cohort')})")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cbar.set_label("Spearman ρ", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.5)

    fig.savefig(out_dir / "concept_model_vs_physiology_alignment.png", bbox_inches="tight")
    plt.close(fig)


def render_all_plots(
    summary_path: Path,
    out_dir: Path,
    cache_dir: Optional[Path] = Path("data/cache/full"),
    relationships_path: Optional[Path] = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(summary_path.read_text())
    runs = summary.get("runs", [])
    plot_ptbxl_benchmark(runs, out_dir)
    plot_intervention_curves(runs, out_dir)
    plot_concept_attributions(runs, out_dir)
    plot_ood_generalization(runs, out_dir)
    plot_ecg_age_gap_superclasses(runs, out_dir)
    plot_sr_comparison(runs, out_dir)
    plot_cohort_demographics(cache_dir, out_dir)
    plot_pareto_interpretability_accuracy(runs, out_dir)
    plot_ood_cohort_heatmap(runs, out_dir)
    plot_concept_fidelity_heatmap(runs, out_dir)
    plot_leakage_and_uncertainty(runs, out_dir)
    plot_single_vs_multitask_and_ood_concepts(runs, out_dir)

    rel_p = relationships_path or (summary_path.parent / "concept_task_relationships.json")
    if rel_p.exists():
        rel_data = json.loads(rel_p.read_text(encoding="utf-8"))
        plot_concept_task_specificity_map(rel_data, out_dir)
        plot_cross_cohort_and_trajectories(rel_data, out_dir)
        plot_model_vs_physiology_alignment(rel_data, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render publication-grade benchmark figures.")
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs/full"),
        help="Retained for CLI compatibility with experiments/run_all.sh (plots read from --summary).",
    )
    parser.add_argument("--summary", type=Path, default=Path("experiments/results/summary.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("assets"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/full"))
    parser.add_argument("--relationships", type=Path, default=None)
    args = parser.parse_args()
    render_all_plots(args.summary, args.out_dir, cache_dir=args.cache_dir, relationships_path=args.relationships)
    print(f"Rendered plots into {args.out_dir}")


if __name__ == "__main__":
    main()
