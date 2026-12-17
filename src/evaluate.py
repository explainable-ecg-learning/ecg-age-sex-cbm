"""Evaluation suite: PTB-XL Fold-10 metrics, uncertainty, interventions, counterfactuals, and leakage probes.

Usage:
    .venv/bin/python -m src.evaluate --run-dir runs/smoke_both --cache-dir data/cache/dev
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

from src.concepts.schema import ConceptNormalizer, ConceptSchema, get_schema
from src.data.datasets import ECGAgeSexDataset, create_dataloader
from src.models.cbm import ECGModel, build_model
from src.utils import SUPERCLASS_NAMES, AgeNormalizer, ages_to_bins, bootstrap_ci, compute_ece, set_seed


def load_checkpoint_model(
    run_dir: Path, device: torch.device
) -> Tuple[ECGModel, dict, ConceptNormalizer, AgeNormalizer]:
    ckpt = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    if "input_sr" in ckpt:
        cfg.setdefault("model", {})["input_sr"] = int(ckpt["input_sr"])
    schema = get_schema(ckpt["concept_set"])
    model = build_model(cfg, schema).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    norm = ConceptNormalizer.from_dict(ckpt["normalizer"])
    age_stats = AgeNormalizer.from_dict(ckpt["age_stats"])
    return model, cfg, norm, age_stats


def _compute_age_metrics(
    age_gt: np.ndarray,
    age_pred: np.ndarray,
    age_std: Optional[np.ndarray] = None,
    age_bin_probs: Optional[np.ndarray] = None,
    superclass_mask: Optional[np.ndarray] = None,
    n_boot: int = 200,
) -> Dict[str, object]:
    err = np.abs(age_pred - age_gt)
    mae_pt, mae_lo, mae_hi = bootstrap_ci(
        age_gt, age_pred, lambda yt, yp: float(np.mean(np.abs(yp - yt))), n_boot=n_boot
    )
    rmse = float(np.sqrt(np.mean((age_pred - age_gt) ** 2)))
    r2 = float(r2_score(age_gt, age_pred)) if len(age_gt) >= 2 and np.std(age_gt) > 1e-6 else 0.0
    r_val = (
        float(pearsonr(age_gt, age_pred)[0])
        if len(age_gt) >= 2 and np.std(age_gt) > 1e-6 and np.std(age_pred) > 1e-6
        else 0.0
    )
    gap = age_pred - age_gt

    bins_gt = ages_to_bins(age_gt)
    bins_derived = ages_to_bins(age_pred)
    out: Dict[str, object] = {
        "n": int(len(age_gt)),
        "mae": round(mae_pt, 4),
        "mae_ci95": [round(mae_lo, 4), round(mae_hi, 4)],
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "pearson_r": round(r_val, 4),
        "delta_age_mean": round(float(np.mean(gap)), 4),
        "delta_age_std": round(float(np.std(gap)), 4),
        "age_bin_derived_acc": round(float(accuracy_score(bins_gt, bins_derived)), 4),
        "age_bin_derived_f1": round(float(f1_score(bins_gt, bins_derived, average="macro", zero_division=0)), 4),
    }
    if age_bin_probs is not None:
        pred_b = np.argmax(age_bin_probs, axis=-1)
        out["age_bin_head_acc"] = round(float(accuracy_score(bins_gt, pred_b)), 4)
        out["age_bin_head_f1"] = round(float(f1_score(bins_gt, pred_b, average="macro", zero_division=0)), 4)

    if age_std is not None:
        z_err = err / np.maximum(age_std, 1e-4)
        out["cov_1sigma"] = round(float(np.mean(z_err <= 1.0)), 4)
        out["cov_2sigma"] = round(float(np.mean(z_err <= 2.0)), 4)
        q75 = np.quantile(err, 0.75)
        high_err = (err >= q75).astype(int)
        if len(np.unique(high_err)) > 1:
            out["age_err_det_auroc"] = round(float(roc_auc_score(high_err, age_std)), 4)

    if superclass_mask is not None:
        sc_out: Dict[str, Dict[str, float]] = {}
        for j, name in enumerate(SUPERCLASS_NAMES):
            m = superclass_mask[:, j] > 0
            if int(m.sum()) >= 3:
                sc_out[name] = {
                    "n": int(m.sum()),
                    "delta_age_mean": round(float(np.mean(gap[m])), 4),
                    "delta_age_std": round(float(np.std(gap[m])), 4),
                    "mae": round(float(np.mean(err[m])), 4),
                }
        out["delta_age_by_superclass"] = sc_out

    return out


def _compute_sex_metrics(
    sex_gt: np.ndarray,
    sex_prob: np.ndarray,
    sex_epistemic: Optional[np.ndarray] = None,
    n_boot: int = 200,
) -> Dict[str, object]:
    yt = sex_gt.astype(int)
    pred = (sex_prob >= 0.5).astype(int)
    if len(np.unique(yt)) > 1:
        auc_pt, auc_lo, auc_hi = bootstrap_ci(
            yt, sex_prob, lambda a, b: float(roc_auc_score(a, b)), n_boot=n_boot
        )
    else:
        auc_pt, auc_lo, auc_hi = 0.5, 0.5, 0.5

    out: Dict[str, object] = {
        "n": int(len(yt)),
        "auroc": round(auc_pt, 4),
        "auroc_ci95": [round(auc_lo, 4), round(auc_hi, 4)],
        "acc": round(float(accuracy_score(yt, pred)), 4),
        "f1": round(float(f1_score(yt, pred, zero_division=0)), 4),
        "ece": round(compute_ece(sex_prob, yt), 4),
        "brier": round(float(brier_score_loss(yt, sex_prob)), 4),
    }
    if sex_epistemic is not None:
        wrong = (pred != yt).astype(int)
        # Predictive uncertainty = Bernoulli entropy + epistemic variance proxy
        p_clip = np.clip(sex_prob, 1e-5, 1.0 - 1e-5)
        ent = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))
        if len(np.unique(wrong)) > 1:
            out["sex_err_det_auroc"] = round(float(roc_auc_score(wrong, ent)), 4)
        out["sex_epistemic_std_mean"] = round(float(np.mean(sex_epistemic)), 5)
    return out


def _compute_concept_metrics(
    schema,
    normalizer: ConceptNormalizer,
    c_act: np.ndarray,
    c_gt_norm: np.ndarray,
    c_gt_raw: np.ndarray,
    c_mask: np.ndarray,
) -> Dict[str, object]:
    c_pred_raw = normalizer.inverse_transform(c_act)
    pres_maes, pres_f1s = [], []
    cont_maes, cont_r2s, cont_rs = [], [], []
    ang_maes = []
    per_c: Dict[str, Dict[str, float]] = {}

    for k, spec in enumerate(schema.specs):
        m = c_mask[:, k] > 0.5
        if int(m.sum()) < 5:
            continue
        if spec.kind == "presence":
            mae = float(np.mean(np.abs(c_act[m, k] - c_gt_norm[m, k])))
            f1 = float(f1_score((c_gt_norm[m, k] >= 0.5).astype(int), (c_act[m, k] >= 0.5).astype(int), zero_division=0))
            pres_maes.append(mae)
            pres_f1s.append(f1)
            per_c[spec.name] = {"mae": round(mae, 4), "f1": round(f1, 4)}
        elif spec.kind == "angle_deg":
            diff = np.abs(((c_pred_raw[m, k] - c_gt_raw[m, k] + 180.0) % 360.0) - 180.0)
            mae_deg = float(np.mean(diff))
            ang_maes.append(mae_deg)
            per_c[spec.name] = {"mae_deg": round(mae_deg, 2)}
        else:
            z_mae = float(np.mean(np.abs(c_act[m, k] - c_gt_norm[m, k])))
            raw_mae = float(np.mean(np.abs(c_pred_raw[m, k] - c_gt_raw[m, k])))
            r2 = float(r2_score(c_gt_norm[m, k], c_act[m, k])) if np.std(c_gt_norm[m, k]) > 1e-5 else 0.0
            r_val = float(pearsonr(c_gt_norm[m, k], c_act[m, k])[0]) if np.std(c_act[m, k]) > 1e-5 and np.std(c_gt_norm[m, k]) > 1e-5 else 0.0
            cont_maes.append(z_mae)
            cont_r2s.append(r2)
            cont_rs.append(r_val)
            per_c[spec.name] = {
                "z_mae": round(z_mae, 4),
                "raw_mae": round(raw_mae, 4),
                "r2": round(r2, 4),
                "pearson_r": round(r_val, 4),
            }

    return {
        "presence_mae": round(float(np.mean(pres_maes)), 4) if pres_maes else None,
        "presence_f1": round(float(np.mean(pres_f1s)), 4) if pres_f1s else None,
        "continuous_z_mae": round(float(np.mean(cont_maes)), 4) if cont_maes else None,
        "continuous_r2": round(float(np.mean(cont_r2s)), 4) if cont_r2s else None,
        "continuous_r": round(float(np.mean(cont_rs)), 4) if cont_rs else None,
        "angle_mae_deg": round(float(np.mean(ang_maes)), 2) if ang_maes else None,
        "per_concept": per_c,
    }


@torch.no_grad()
def _collect_predictions(
    model: ECGModel,
    loader,
    age_stats: AgeNormalizer,
    device: torch.device,
    n_mc: int = 10,
) -> Dict[str, np.ndarray]:
    model.eval()
    buf: Dict[str, List[np.ndarray]] = {}
    for b in loader:
        sig = b["signal"].to(device, non_blocking=True)
        out_det = model(sig)
        if n_mc <= 1:
            mc: Dict[str, torch.Tensor] = {}
            if "age_mu_norm" in out_det:
                mu_yr = out_det["age_mu_norm"] * age_stats.std_ + age_stats.mean_
                ale_yr = torch.sqrt(torch.exp(out_det["age_logvar_norm"])) * age_stats.std_
                mc["age_pred"] = mu_yr
                mc["age_aleatoric_std"] = ale_yr
                mc["age_epistemic_std"] = torch.zeros_like(ale_yr)
                mc["age_total_std"] = ale_yr
            if "sex_logit" in out_det:
                sp = torch.sigmoid(out_det["sex_logit"])
                mc["sex_prob"] = sp
                mc["sex_epistemic_std"] = torch.zeros_like(sp)
            if "age_bin_logits" in out_det:
                mc["age_bin_probs"] = torch.softmax(out_det["age_bin_logits"], dim=-1)
            if "c_act" in out_det:
                c_var = torch.exp(out_det["c_logvar"]).clone()
                if model.concept_head is not None and model.concept_head.is_presence.any():
                    pres = model.concept_head.is_presence
                    p_val = torch.clamp(out_det["c_act"][:, pres], 0.0, 1.0)
                    c_var[:, pres] = p_val * (1.0 - p_val)
                mc["c_total_std"] = torch.sqrt(torch.clamp(c_var, min=0.0))
        else:
            mc = model.predict_with_mc_uncertainty(sig, age_stats=age_stats, n_mc=n_mc)

        items = {
            "age_gt": b["age"].numpy(),
            "sex_gt": b["sex"].numpy(),
            "is_clean": b["is_clean"].numpy(),
            "superclass_mask": b["superclass_mask"].numpy(),
            "c_gt_norm": b["concepts_norm"].numpy(),
            "c_gt_raw": b["concepts_raw"].numpy(),
            "c_mask": b["concept_mask"].numpy(),
        }
        if "patient_id" in b:
            items["patient_id"] = np.asarray(b["patient_id"])
        if "age_pred" in mc:
            items["age_pred"] = mc["age_pred"].cpu().numpy()
            items["age_aleatoric_std"] = mc["age_aleatoric_std"].cpu().numpy()
            items["age_epistemic_std"] = mc["age_epistemic_std"].cpu().numpy()
            items["age_total_std"] = mc["age_total_std"].cpu().numpy()
        if "sex_prob" in mc:
            items["sex_prob"] = mc["sex_prob"].cpu().numpy()
            items["sex_epistemic_std"] = mc["sex_epistemic_std"].cpu().numpy()
        if "age_bin_probs" in mc:
            items["age_bin_probs"] = mc["age_bin_probs"].cpu().numpy()
        if "c_act" in out_det:
            items["c_act"] = out_det["c_act"].cpu().numpy()
            items["c_total_std"] = mc["c_total_std"].cpu().numpy()
        if "cem_embeddings" in out_det:
            items["cem_embeddings"] = out_det["cem_embeddings"].cpu().numpy()

        for k, v in items.items():
            buf.setdefault(k, []).append(v)

    return {k: np.concatenate(v, axis=0) for k, v in buf.items()}


@torch.no_grad()
def _run_interventions_and_counterfactuals(
    model: ECGModel,
    loader,
    age_stats: AgeNormalizer,
    device: torch.device,
    preds: Dict[str, np.ndarray],
) -> Tuple[Dict[str, object], Dict[str, object], Dict[str, Dict[str, float]]]:
    """Run progressive GT intervention curves, counterfactual sensitivity, and Excess Leakage Δ."""
    schema = model.schema
    K = schema.num_concepts
    fractions = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    curves: Dict[str, List[dict]] = {"uncertainty": [], "random": []}

    rng = np.random.default_rng(42)
    N = len(preds["age_gt"])
    c_std = preds["c_total_std"]  # (N, K)
    c_msk = preds["c_mask"]       # (N, K)

    # Normalize c_std by concept unit scale before uncertainty-guided ordering
    unit_scales = np.array(
        [0.5 if s.kind == "presence" else (math.pi / 2.0 if s.kind == "angle_deg" else 1.0) for s in schema.specs],
        dtype=np.float32,
    )[None, :]
    c_std_scaled = c_std / unit_scales

    # Precompute ordering per sample for uncertainty vs random
    unc_order = np.argsort(-np.where(c_msk > 0.5, c_std_scaled, -1e9), axis=1)
    rand_scores = np.where(c_msk > 0.5, rng.random((N, K)), -1e9)
    rand_order = np.argsort(-rand_scores, axis=1)

    for mode, order in (("uncertainty", unc_order), ("random", rand_order)):
        for frac in fractions:
            k_int = int(round(frac * K))
            if k_int >= K:
                # Full bottleneck audit replaces every slot (unobserved GT entries = neutral 0.0)
                int_mask_all = np.ones((N, K), dtype=np.float32)
            else:
                int_mask_all = np.zeros((N, K), dtype=np.float32)
                if k_int > 0:
                    rows = np.arange(N)[:, None]
                    cols = order[:, :k_int]
                    int_mask_all[rows, cols] = c_msk[rows, cols]

            age_preds, sex_probs = [], []
            offset = 0
            for b in loader:
                bs = b["signal"].shape[0]
                sig = b["signal"].to(device, non_blocking=True)
                c_gt = b["concepts_norm"].to(device, non_blocking=True)
                m_t = torch.from_numpy(int_mask_all[offset : offset + bs]).to(device)
                offset += bs
                out = model(sig, interventions=c_gt, intervention_mask=m_t)
                if "age_mu_norm" in out:
                    age_preds.append(age_stats.inverse_transform(out["age_mu_norm"].cpu().numpy()))
                if "sex_logit" in out:
                    sex_probs.append(torch.sigmoid(out["sex_logit"]).cpu().numpy())

            pt: Dict[str, object] = {"fraction": frac, "k_intervened": k_int}
            if age_preds:
                yp = np.concatenate(age_preds)
                pt["age_mae"] = round(float(np.mean(np.abs(yp - preds["age_gt"]))), 4)
            if sex_probs:
                sp = np.concatenate(sex_probs)
                pt["sex_auroc"] = round(
                    float(roc_auc_score(preds["sex_gt"], sp)) if len(np.unique(preds["sex_gt"])) > 1 else 0.5, 4
                )
            curves[mode].append(pt)

    # Excess Leakage Δ comparing frac=0.0 (c_hat) vs frac=1.0 (c_gt across all K slots)
    c_hat_pt = curves["uncertainty"][0]
    c_gt_pt = curves["uncertainty"][-1]
    excess_leakage: Dict[str, object] = {}
    if "age_mae" in c_hat_pt and "age_mae" in c_gt_pt:
        excess_leakage["age_mae_c_hat"] = c_hat_pt["age_mae"]
        excess_leakage["age_mae_c_gt"] = c_gt_pt["age_mae"]
        excess_leakage["excess_age_mae_delta"] = round(float(c_gt_pt["age_mae"]) - float(c_hat_pt["age_mae"]), 4)
    if "sex_auroc" in c_hat_pt and "sex_auroc" in c_gt_pt:
        excess_leakage["sex_auroc_c_hat"] = c_hat_pt["sex_auroc"]
        excess_leakage["sex_auroc_c_gt"] = c_gt_pt["sex_auroc"]
        excess_leakage["excess_sex_auroc_delta"] = round(float(c_hat_pt["sex_auroc"]) - float(c_gt_pt["sex_auroc"]), 4)

    # Counterfactual sensitivity (+1 unit / 0->1 flip / +0.5 rad per concept on up to 256 samples)
    cf_sens: Dict[str, Dict[str, float]] = {}
    sub_sigs: List[torch.Tensor] = []
    for b in loader:
        sub_sigs.append(b["signal"])
        if sum(s.shape[0] for s in sub_sigs) >= 256:
            break
    sig_cf = torch.cat(sub_sigs, dim=0)[:256].to(device)
    base_out = model(sig_cf)
    base_c = base_out["c_act"]
    base_age = age_stats.inverse_transform(base_out["age_mu_norm"].cpu().numpy()) if "age_mu_norm" in base_out else None
    base_sex = torch.sigmoid(base_out["sex_logit"]).cpu().numpy() if "sex_logit" in base_out else None

    for k, spec in enumerate(schema.specs):
        c_mod = base_c.clone()
        m_one = torch.zeros_like(base_c)
        m_one[:, k] = 1.0
        if spec.kind == "presence":
            c_low = c_mod.clone()
            c_low[:, k] = 0.0
            c_high = c_mod.clone()
            c_high[:, k] = 1.0
            o_lo = model(sig_cf, interventions=c_low, intervention_mask=m_one)
            o_hi = model(sig_cf, interventions=c_high, intervention_mask=m_one)
            d_age = (
                age_stats.inverse_transform(o_hi["age_mu_norm"].cpu().numpy())
                - age_stats.inverse_transform(o_lo["age_mu_norm"].cpu().numpy())
                if base_age is not None
                else None
            )
            d_sex = (
                torch.sigmoid(o_hi["sex_logit"]).cpu().numpy()
                - torch.sigmoid(o_lo["sex_logit"]).cpu().numpy()
                if base_sex is not None
                else None
            )
        else:
            step = 0.5 if spec.kind == "angle_deg" else 1.0
            c_mod[:, k] = c_mod[:, k] + step
            if spec.kind == "angle_deg":
                c_mod[:, k] = torch.atan2(torch.sin(c_mod[:, k]), torch.cos(c_mod[:, k]))
            o_hi = model(sig_cf, interventions=c_mod, intervention_mask=m_one)
            d_age = (
                age_stats.inverse_transform(o_hi["age_mu_norm"].cpu().numpy()) - base_age
                if base_age is not None
                else None
            )
            d_sex = (
                torch.sigmoid(o_hi["sex_logit"]).cpu().numpy() - base_sex
                if base_sex is not None
                else None
            )
        entry: Dict[str, float] = {}
        if d_age is not None:
            entry["delta_age_yr"] = round(float(np.mean(d_age)), 4)
            entry["abs_delta_age_yr"] = round(float(np.mean(np.abs(d_age))), 4)
        if d_sex is not None:
            entry["delta_sex_prob"] = round(float(np.mean(d_sex)), 4)
            entry["abs_delta_sex_prob"] = round(float(np.mean(np.abs(d_sex))), 4)
        cf_sens[spec.name] = entry

    return curves, excess_leakage, cf_sens


def _expand_concepts_circular(
    c_arr: np.ndarray,
    schema: ConceptSchema,
    mask_arr: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[int]]:
    """Expand angle concepts into `(sin θ, cos θ)` (zeroed if unobserved) and return start col index per concept."""
    cols: List[np.ndarray] = []
    col_slices: List[Tuple[int, int]] = []
    cur = 0
    for k, spec in enumerate(schema.specs):
        if spec.kind == "angle_deg":
            s_col = np.sin(c_arr[:, k : k + 1])
            c_col = np.cos(c_arr[:, k : k + 1])
            if mask_arr is not None:
                m = (mask_arr[:, k : k + 1] > 0.5).astype(c_arr.dtype)
                s_col = s_col * m
                c_col = c_col * m
            cols.extend([s_col, c_col])
            col_slices.append((cur, cur + 2))
            cur += 2
        else:
            cols.append(c_arr[:, k : k + 1])
            col_slices.append((cur, cur + 1))
            cur += 1
    return np.concatenate(cols, axis=1), col_slices  # type: ignore[return-value]


def _make_cv_splits(groups: Optional[np.ndarray], n_samples: int, y_strat: Optional[np.ndarray] = None) -> List[Tuple[np.ndarray, np.ndarray]]:
    if groups is not None and len(groups) == n_samples:
        uniq = np.unique(groups)
        n_splits = min(5, len(uniq))
        if n_splits >= 2:
            if y_strat is not None and len(np.unique(y_strat)) > 1:
                try:
                    splitter = StratifiedGroupKFold(n_splits=n_splits)
                    splits = list(splitter.split(np.zeros(n_samples), y_strat, groups))
                    if len(splits) >= 2:
                        return splits
                except Exception:
                    pass
            return list(GroupKFold(n_splits=n_splits).split(np.zeros(n_samples), groups=groups))
    return list(KFold(n_splits=min(5, n_samples), shuffle=True, random_state=42).split(np.zeros(n_samples)))


def _compute_leakage_probes(
    model_type: str, preds: Dict[str, np.ndarray], schema: ConceptSchema
) -> Dict[str, object]:
    """Compute circular-aware Concept OIS and CEM Embedding Residual Probe via patient-grouped 5-fold CV."""
    out: Dict[str, object] = {}
    if "c_act" not in preds:
        return out

    c_hat = preds["c_act"]
    c_gt = preds["c_gt_norm"]
    c_msk = preds["c_mask"]
    groups = preds.get("patient_id")
    N, K = c_gt.shape
    if N < 20 or K < 2:
        return out

    # Expand angles into smooth (sin θ, cos θ) columns for OIS and probe regressions
    X_hat_full, hat_slices = _expand_concepts_circular(c_hat, schema, mask_arr=None)
    X_gt_full, gt_slices = _expand_concepts_circular(c_gt, schema, mask_arr=c_msk)

    # Concept OIS: patient-grouped CV Ridge predicting concept j from the K-1 other concepts (c_hat vs c_gt)
    r2_hat_list, r2_gt_list = [], []
    alphas = (1.0, 10.0, 100.0)
    for j in range(K):
        obs = c_msk[:, j] > 0.5
        if int(obs.sum()) < 20 or float(np.std(c_gt[obs, j])) < 1e-5:
            continue
        s_a, s_b = gt_slices[j]
        other_cols = [ci for c_i, (a, b) in enumerate(gt_slices) if c_i != j for ci in range(a, b)]
        y_j = X_gt_full[obs, s_a:s_b]
        if y_j.shape[1] == 1:
            y_j = y_j.ravel()
        X_hat = X_hat_full[obs][:, other_cols]
        X_gt = X_gt_full[obs][:, other_cols]
        grp_obs = groups[obs] if groups is not None else None
        splits = _make_cv_splits(grp_obs, int(obs.sum()))
        p_hat = np.zeros_like(y_j, dtype=np.float64)
        p_gt = np.zeros_like(y_j, dtype=np.float64)
        for tr, te in splits:
            sc1 = StandardScaler()
            X1_tr = sc1.fit_transform(X_hat[tr])
            X1_te = sc1.transform(X_hat[te])
            p_hat[te] = RidgeCV(alphas=alphas).fit(X1_tr, y_j[tr]).predict(X1_te)

            sc2 = StandardScaler()
            X2_tr = sc2.fit_transform(X_gt[tr])
            X2_te = sc2.transform(X_gt[te])
            p_gt[te] = RidgeCV(alphas=alphas).fit(X2_tr, y_j[tr]).predict(X2_te)
        kw = {"multioutput": "variance_weighted"} if y_j.ndim == 2 else {}
        r2_hat_list.append(float(np.clip(r2_score(y_j, p_hat, **kw), -1.0, 1.0)))
        r2_gt_list.append(float(np.clip(r2_score(y_j, p_gt, **kw), -1.0, 1.0)))

    if r2_hat_list:
        ois_hat = float(np.mean(r2_hat_list))
        ois_gt = float(np.mean(r2_gt_list))
        out["concept_ois"] = {
            "ois_r2_c_hat": round(ois_hat, 4),
            "ois_r2_c_gt": round(ois_gt, 4),
            "ois_excess": round(ois_hat - ois_gt, 4),
        }

    # Embedding Residual Probe for CEM using matched regularization, scaling, and patient-grouped CV
    if model_type == "cem" and "cem_embeddings" in preds:
        emb = preds["cem_embeddings"]
        X_base = X_gt_full
        X_full = np.concatenate([X_gt_full, emb], axis=1)
        res_probe: Dict[str, float] = {}
        if "age_pred" in preds:
            y_age = preds["age_gt"]
            p_b, p_f = np.zeros_like(y_age, dtype=np.float64), np.zeros_like(y_age, dtype=np.float64)
            for tr, te in _make_cv_splits(groups, N):
                sb = StandardScaler()
                p_b[te] = RidgeCV(alphas=alphas).fit(sb.fit_transform(X_base[tr]), y_age[tr]).predict(sb.transform(X_base[te]))
                sf = StandardScaler()
                p_f[te] = RidgeCV(alphas=alphas).fit(sf.fit_transform(X_full[tr]), y_age[tr]).predict(sf.transform(X_full[te]))
            r2_b = float(r2_score(y_age, p_b))
            r2_f = float(r2_score(y_age, p_f))
            res_probe["age_r2_c_gt"] = round(r2_b, 4)
            res_probe["age_r2_with_emb"] = round(r2_f, 4)
            res_probe["age_residual_gain"] = round(r2_f - r2_b, 4)
        if "sex_prob" in preds and len(np.unique(preds["sex_gt"])) > 1:
            y_sex = preds["sex_gt"].astype(int)
            p_b, p_f = np.zeros(N, dtype=np.float64), np.zeros(N, dtype=np.float64)
            valid_m = np.zeros(N, dtype=bool)
            for tr, te in _make_cv_splits(groups, N, y_strat=y_sex):
                if len(np.unique(y_sex[tr])) < 2:
                    continue
                sb = StandardScaler()
                p_b[te] = LogisticRegression(C=0.5, max_iter=500).fit(sb.fit_transform(X_base[tr]), y_sex[tr]).predict_proba(sb.transform(X_base[te]))[:, 1]
                sf = StandardScaler()
                p_f[te] = LogisticRegression(C=0.5, max_iter=500).fit(sf.fit_transform(X_full[tr]), y_sex[tr]).predict_proba(sf.transform(X_full[te]))[:, 1]
                valid_m[te] = True
            if int(valid_m.sum()) >= 5 and len(np.unique(y_sex[valid_m])) > 1:
                auc_b = float(roc_auc_score(y_sex[valid_m], p_b[valid_m]))
                auc_f = float(roc_auc_score(y_sex[valid_m], p_f[valid_m]))
                res_probe["sex_auroc_c_gt"] = round(auc_b, 4)
                res_probe["sex_auroc_with_emb"] = round(auc_f, 4)
                res_probe["sex_residual_gain"] = round(auc_f - auc_b, 4)
        out["embedding_residual_probe"] = res_probe

    return out


def evaluate_run(
    run_dir: Path,
    cache_dir: Path,
    split: str = "test",
    n_mc: int = 10,
    n_boot: int = 200,
    batch_size: int = 256,
    device: Optional[torch.device] = None,
    out_path: Optional[Path] = None,
) -> Dict[str, object]:
    set_seed(42)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, norm, age_stats = load_checkpoint_model(run_dir, dev)

    # Use the checkpoint's persisted ConceptNormalizer so GT concepts match training statistics
    ds = ECGAgeSexDataset(cache_dir / f"ptbxl_{split}.h5", model.schema.name, norm, age_stats, augment=False)
    if ds.sampling_rate != model.input_sr:
        raise ValueError(
            f"Sampling rate mismatch in evaluate_run: checkpoint '{run_dir.name}' expects "
            f"{model.input_sr} Hz, but dataset {ds.h5_path} is {ds.sampling_rate} Hz."
        )
    loader = create_dataloader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    preds = _collect_predictions(model, loader, age_stats, dev, n_mc=n_mc)

    result: Dict[str, object] = {
        "run_dir": str(run_dir),
        "split": split,
        "n_records": int(len(ds)),
        "model_type": model.model_type,
        "input_sr": int(model.input_sr),
        "concept_set": model.schema.name,
        "task": model.task,
        "age_bins": model.age_bins,
    }

    clean_m = preds["is_clean"] > 0

    if "age_pred" in preds:
        result["age"] = _compute_age_metrics(
            preds["age_gt"],
            preds["age_pred"],
            age_std=preds["age_total_std"],
            age_bin_probs=preds.get("age_bin_probs"),
            superclass_mask=preds["superclass_mask"],
            n_boot=n_boot,
        )
        result["uncertainty_age"] = {
            "aleatoric_std_mean": round(float(np.mean(preds["age_aleatoric_std"])), 4),
            "epistemic_std_mean": round(float(np.mean(preds["age_epistemic_std"])), 4),
            "total_std_mean": round(float(np.mean(preds["age_total_std"])), 4),
        }
        if int(clean_m.sum()) >= 10:
            result["age_0_clean"] = _compute_age_metrics(
                preds["age_gt"][clean_m],
                preds["age_pred"][clean_m],
                age_std=preds["age_total_std"][clean_m],
                age_bin_probs=preds["age_bin_probs"][clean_m] if "age_bin_probs" in preds else None,
                superclass_mask=preds["superclass_mask"][clean_m],
                n_boot=n_boot,
            )

    if "sex_prob" in preds:
        result["sex"] = _compute_sex_metrics(
            preds["sex_gt"],
            preds["sex_prob"],
            sex_epistemic=preds.get("sex_epistemic_std"),
            n_boot=n_boot,
        )
        if int(clean_m.sum()) >= 10:
            result["sex_0_clean"] = _compute_sex_metrics(
                preds["sex_gt"][clean_m],
                preds["sex_prob"][clean_m],
                sex_epistemic=preds["sex_epistemic_std"][clean_m] if "sex_epistemic_std" in preds else None,
                n_boot=n_boot,
            )

    if "c_act" in preds:
        result["concepts"] = _compute_concept_metrics(
            model.schema, norm, preds["c_act"], preds["c_gt_norm"], preds["c_gt_raw"], preds["c_mask"]
        )

    if model.model_type in {"cbm_independent", "cbm_sequential", "cbm_joint", "cem"}:
        curves, excess_leakage, cf_sens = _run_interventions_and_counterfactuals(
            model, loader, age_stats, dev, preds
        )
        result["interventions"] = curves
        result["excess_leakage"] = excess_leakage
        result["counterfactual_sensitivity"] = cf_sens

    leakage_probes = _compute_leakage_probes(model.model_type, preds, model.schema)
    result.update(leakage_probes)

    target_out = out_path or (run_dir / f"eval_ptbxl_{split}.json")
    target_out.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PTB-XL Fold-10 model performance, interventions, and leakage.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--n-mc", type=int, default=10)
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.cache_dir is not None:
        cache_dir = args.cache_dir
    else:
        import yaml
        cfg = yaml.safe_load((args.run_dir / "config.yaml").read_text())
        cache_dir = Path(cfg["data"]["cache_dir"])

    res = evaluate_run(
        run_dir=args.run_dir,
        cache_dir=cache_dir,
        split=args.split,
        n_mc=args.n_mc,
        n_boot=args.n_boot,
        batch_size=args.batch_size,
        out_path=args.out,
    )
    print(f"Evaluated {args.run_dir} ({args.split}):")
    if "age" in res:
        print("  Age:", {k: res["age"][k] for k in ("mae", "r2", "pearson_r", "delta_age_mean")})
    if "sex" in res:
        print("  Sex:", {k: res["sex"][k] for k in ("auroc", "acc", "f1", "ece")})


if __name__ == "__main__":
    main()
