"""Zero-shot OOD external evaluation across Georgia, Chapman-Shaoxing, and CODE-15%.

Usage:
    .venv/bin/python -m src.eval_ood --run-dir runs/smoke_both --cache-dir data/cache/dev
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score

from src.data.datasets import ECGAgeSexDataset, create_dataloader
from src.evaluate import (
    _collect_predictions,
    _compute_age_metrics,
    _compute_concept_metrics,
    _compute_sex_metrics,
    load_checkpoint_model,
)


@torch.no_grad()
def evaluate_ood(
    run_dir: Path,
    cache_dir: Path,
    cohorts: Sequence[str] = ("georgia_ecg", "chapman_shaoxing", "code15"),
    batch_size: int = 256,
    n_boot: int = 100,
    device: Optional[torch.device] = None,
    out_path: Optional[Path] = None,
) -> Dict[str, object]:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, norm, age_stats = load_checkpoint_model(run_dir, dev)

    cohort_results: Dict[str, Dict[str, object]] = {}
    age_maes, sex_aurocs, c_rs = [], [], []
    total_n = 0

    for cohort in cohorts:
        h5_path = cache_dir / f"ood_{cohort}.h5"
        if not h5_path.exists():
            continue
        ds = ECGAgeSexDataset(h5_path, model.schema.name, norm, age_stats, augment=False)
        if ds.sampling_rate != model.input_sr:
            raise ValueError(
                f"Sampling rate mismatch in evaluate_ood: checkpoint '{run_dir.name}' expects "
                f"{model.input_sr} Hz, but OOD dataset {ds.h5_path} is {ds.sampling_rate} Hz."
            )
        loader = create_dataloader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        preds = _collect_predictions(model, loader, age_stats, dev, n_mc=1)

        entry: Dict[str, object] = {"n_records": int(len(ds))}
        total_n += len(ds)

        if "age_pred" in preds:
            entry["age"] = _compute_age_metrics(
                preds["age_gt"], preds["age_pred"], age_std=preds["age_total_std"],
                age_bin_probs=preds.get("age_bin_probs"), n_boot=n_boot
            )
            age_maes.append(float(entry["age"]["mae"]))

        if "sex_prob" in preds:
            entry["sex"] = _compute_sex_metrics(preds["sex_gt"], preds["sex_prob"], n_boot=n_boot)
            sex_aurocs.append(float(entry["sex"]["auroc"]))

        if "c_act" in preds:
            c_res = _compute_concept_metrics(
                model.schema, norm, preds["c_act"], preds["c_gt_norm"], preds["c_gt_raw"], preds["c_mask"]
            )
            # Omit full per_concept dict in OOD summary if keeping JSON compact, or keep summary scalars
            entry["concepts"] = {k: v for k, v in c_res.items() if k != "per_concept"}
            if c_res.get("continuous_r") is not None:
                c_rs.append(float(c_res["continuous_r"]))

        # GT-concept intervention comparison for bottleneck models
        if model.model_type in {"cbm_independent", "cbm_sequential", "cbm_joint", "cem"}:
            age_gt_preds, sex_gt_probs = [], []
            for b in loader:
                sig = b["signal"].to(dev, non_blocking=True)
                c_gt = b["concepts_norm"].to(dev, non_blocking=True)
                m_gt = b["concept_mask"].to(dev, non_blocking=True)
                m_full = torch.ones_like(m_gt)
                o = model(sig, gt_concepts_norm=c_gt, gt_concept_mask=m_full, use_gt_concepts=True)
                if "age_mu_norm" in o:
                    age_gt_preds.append(age_stats.inverse_transform(o["age_mu_norm"].cpu().numpy()))
                if "sex_logit" in o:
                    sex_gt_probs.append(torch.sigmoid(o["sex_logit"]).cpu().numpy())
            gt_int: Dict[str, float] = {}
            if age_gt_preds:
                yp_gt = np.concatenate(age_gt_preds)
                gt_int["age_mae_gt_concepts"] = round(float(np.mean(np.abs(yp_gt - preds["age_gt"]))), 4)
            if sex_gt_probs:
                sp_gt = np.concatenate(sex_gt_probs)
                gt_int["sex_auroc_gt_concepts"] = round(
                    float(roc_auc_score(preds["sex_gt"], sp_gt)) if len(np.unique(preds["sex_gt"])) > 1 else 0.5, 4
                )
            entry["gt_concept_intervention"] = gt_int

        cohort_results[cohort] = entry

    summary: Dict[str, object] = {
        "run_dir": str(run_dir),
        "model_type": model.model_type,
        "input_sr": int(model.input_sr),
        "concept_set": model.schema.name,
        "task": model.task,
        "total_ood_records": total_n,
        "cohorts": cohort_results,
        "macro_avg": {
            "age_mae": round(float(np.mean(age_maes)), 4) if age_maes else None,
            "sex_auroc": round(float(np.mean(sex_aurocs)), 4) if sex_aurocs else None,
            "concept_continuous_r": round(float(np.mean(c_rs)), 4) if c_rs else None,
        },
    }

    target_out = out_path or (run_dir / "eval_ood.json")
    target_out.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot OOD evaluation on Georgia, Chapman-Shaoxing, and CODE-15%.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--cohorts", nargs="+", default=["georgia_ecg", "chapman_shaoxing", "code15"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-boot", type=int, default=100)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.cache_dir is not None:
        cache_dir = args.cache_dir
    else:
        cfg = yaml.safe_load((args.run_dir / "config.yaml").read_text())
        cache_dir = Path(cfg["data"]["cache_dir"])
    res = evaluate_ood(
        run_dir=args.run_dir,
        cache_dir=cache_dir,
        cohorts=args.cohorts,
        batch_size=args.batch_size,
        n_boot=args.n_boot,
        out_path=args.out,
    )
    print(f"OOD evaluated {res['total_ood_records']} records -> macro_avg={res['macro_avg']}")


if __name__ == "__main__":
    main()
