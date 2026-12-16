"""Sparse, physiologically bounded counterfactual steering for ECG Age & Sex bottlenecks.

Solves for a minimal set of concept edits ``overrides_raw`` within physiological train-observed
bounds (respecting ``preserve_coupling`` and ``R_present >= 0.55``) that steers predicted
Sex across the 0.5 decision boundary, shifts predicted ECG-Age / decade class, or steers both.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    import torch

from .interventions import _WAVE_DEPENDENTS, apply_intervention
from .schema import ConceptNormalizer, ConceptSchema
from src.utils import AgeNormalizer

COUNTERFACTUAL_PRESETS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "flip_sex",
        "label": "Flip Sex (Male ↔ Female)",
        "targets_age": False,
        "targets_sex": True,
        "description": "Steer minimal ECG concepts to flip P(Male) across 0.50 with margin.",
    },
    {
        "id": "age_younger_15",
        "label": "Younger (−15 yr)",
        "targets_age": True,
        "targets_sex": False,
        "description": "Steer age-associated ECG concepts toward 15 years younger.",
    },
    {
        "id": "age_older_15",
        "label": "Older (+15 yr)",
        "targets_age": True,
        "targets_sex": False,
        "description": "Steer age-associated ECG concepts toward 15 years older.",
    },
    {
        "id": "age_young_adult",
        "label": "Decade → <40",
        "targets_age": True,
        "targets_sex": False,
        "description": "Steer ECG concepts into the <40 decade class.",
    },
    {
        "id": "age_senior",
        "label": "Decade → 75+",
        "targets_age": True,
        "targets_sex": False,
        "description": "Steer ECG concepts into the senior (>=75 yr) range.",
    },
    {
        "id": "flip_both",
        "label": "Flip Sex + Shift Age",
        "targets_age": True,
        "targets_sex": True,
        "description": "Simultaneously flip predicted Sex and shift ECG-Age by ±15 yr.",
    },
)

PRESET_BY_ID: Dict[str, Dict[str, Any]] = {p["id"]: p for p in COUNTERFACTUAL_PRESETS}


def _round_clinical(value: float, unit: str, kind: str, lo: float, hi: float) -> float:
    if kind == "angle_deg":
        v = ((float(value) + 180.0) % 360.0) - 180.0
        return round(v, 1)
    step_digits = 2 if (kind == "presence" or unit in {"frac", "mV", "ratio"}) else 1
    v = max(lo, min(hi, float(value)))
    return round(v, step_digits)


def _compute_bounds(
    schema: ConceptSchema,
    norm: ConceptNormalizer,
    base_raw: np.ndarray,
    max_z: float,
    preserve_coupling: bool,
) -> List[Tuple[float, float]]:
    bounds: List[Tuple[float, float]] = []
    for k, spec in enumerate(schema.specs):
        br = float(base_raw[k])
        if spec.kind == "presence":
            lo = 0.55 if (preserve_coupling and spec.name == "R_present") else 0.0
            bounds.append((min(lo, br), 1.0))
        elif spec.kind == "angle_deg":
            bounds.append((br - 120.0, br + 120.0))
        else:
            q_lo = float(min(norm.lo_[k], br))
            q_hi = float(max(norm.hi_[k], br))
            z_lo = float(norm.mean_[k] - max_z * norm.std_[k])
            z_hi = float(norm.mean_[k] + max_z * norm.std_[k])
            lo = max(float(spec.clamp_lo), min(q_lo, z_lo))
            hi = min(float(spec.clamp_hi), max(q_hi, z_hi))
            lo = min(lo, br)
            hi = max(hi, br)
            if hi <= lo + 1e-6:
                lo = max(float(spec.clamp_lo), br - 1e-3)
                hi = min(float(spec.clamp_hi), br + 1e-3)
            bounds.append((lo, hi))
    return bounds


def _build_c_used(
    schema: ConceptSchema,
    norm: ConceptNormalizer,
    base_raw: np.ndarray,
    base_mask: np.ndarray,
    base_c_act: np.ndarray,
    overrides_raw: Dict[str, float],
    preserve_coupling: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not overrides_raw:
        return base_c_act.copy(), base_raw.copy(), base_mask.copy()

    app_raw, app_mask = apply_intervention(
        base_raw, base_mask, overrides_raw, schema, preserve_coupling=preserve_coupling
    )
    int_norm = norm.transform(app_raw, app_mask)

    K = schema.num_concepts
    coupled_ablated = np.zeros(K, dtype=bool)
    if preserve_coupling:
        for pres_name, deps in _WAVE_DEPENDENTS.items():
            if pres_name in overrides_raw and pres_name in schema.names:
                p_idx = schema.index(pres_name)
                if app_raw[p_idx] < 0.5:
                    for dep in deps:
                        if dep in schema.names and dep not in overrides_raw:
                            coupled_ablated[schema.index(dep)] = True

    overridden = np.array([s.name in overrides_raw for s in schema.specs], dtype=bool)
    changed_val = np.abs(app_raw - base_raw) > 1e-6
    changed_msk = np.abs(app_mask - base_mask) > 0.5
    fwd = overridden | coupled_ablated | changed_val | changed_msk
    c_used = np.where(fwd, int_norm, base_c_act).astype(np.float32)
    return c_used, app_raw, app_mask


def make_torch_head_evaluator(
    model: torch.nn.Module,
    det_out: Dict[str, torch.Tensor],
    age_stats: AgeNormalizer,
    device: torch.device,
) -> Callable[[np.ndarray], Dict[str, Any]]:
    """Create a fast head-only evaluator matching ``ECGModel`` forward math without re-running the CNN."""
    th = model.task_head  # type: ignore[attr-defined]
    specs = model.schema.specs  # type: ignore[attr-defined]
    is_cem = getattr(model, "model_type", "") == "cem"

    age_w_np = th.age_head.weight.detach().float().cpu().numpy() if th.age_head is not None else None
    age_b_np = th.age_head.bias.detach().float().cpu().numpy() if th.age_head is not None else None
    sex_w_np = th.sex_head.weight.detach().float().cpu().numpy()[0] if th.sex_head is not None else None
    sex_b_f = float(th.sex_head.bias.detach().float().cpu().numpy()[0]) if th.sex_head is not None else None
    bin_w_np = th.age_bin_head.weight.detach().float().cpu().numpy() if th.age_bin_head is not None else None
    bin_b_np = th.age_bin_head.bias.detach().float().cpu().numpy() if th.age_bin_head is not None else None

    if is_cem:
        assert "c_pos" in det_out and "c_neg" in det_out and model.cem_layer is not None  # type: ignore[attr-defined]
        c_pos = det_out["c_pos"][0].detach().float().cpu().numpy()
        c_neg = det_out["c_neg"][0].detach().float().cpu().numpy()
        w_cont = model.cem_layer.w_cont.detach().float().cpu().numpy()  # type: ignore[union-attr]
        E = int(model.emb_size)  # type: ignore[arg-type]

    def _eval(c_vec_norm: np.ndarray) -> Dict[str, Any]:
        if is_cem:
            parts: List[np.ndarray] = []
            for k, spec in enumerate(specs):
                ck = float(c_vec_norm[k])
                if spec.kind == "presence":
                    ek = ck * c_pos[k] + (1.0 - ck) * c_neg[k]
                elif spec.kind == "angle_deg":
                    gate = 0.5 * (1.0 + math.cos(ck))
                    ek = gate * c_pos[k] + (1.0 - gate) * c_neg[k] + math.sin(ck) * w_cont[k]
                else:
                    gate = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, ck))))
                    ek = gate * c_pos[k] + (1.0 - gate) * c_neg[k] + ck * w_cont[k]
                parts.append(ek)
            feat = np.concatenate(parts).astype(np.float64)
        else:
            feat_list: List[float] = []
            for k, spec in enumerate(specs):
                v = float(c_vec_norm[k])
                if spec.kind == "angle_deg":
                    feat_list.append(math.sin(v))
                    feat_list.append(math.cos(v))
                else:
                    feat_list.append(v)
            feat = np.asarray(feat_list, dtype=np.float64)

        out: Dict[str, Any] = {
            "age_pred": None,
            "sex_logit": None,
            "sex_prob": None,
            "age_bin_probs": None,
        }
        if age_w_np is not None and age_b_np is not None:
            mu_norm = float(np.dot(age_w_np[0], feat) + age_b_np[0])
            out["age_pred"] = mu_norm * age_stats.std_ + age_stats.mean_
        if sex_w_np is not None and sex_b_f is not None:
            logit = float(np.dot(sex_w_np, feat) + sex_b_f)
            out["sex_logit"] = logit
            out["sex_prob"] = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit))))
        if bin_w_np is not None and bin_b_np is not None:
            logits = bin_w_np @ feat + bin_b_np
            logits = logits - np.max(logits)
            exps = np.exp(logits)
            out["age_bin_probs"] = (exps / np.sum(exps)).tolist()
        return out

    return _eval


def eval_numpy_head(
    model_meta: Dict[str, Any],
    pred_entry: Dict[str, Any],
    c_vec_norm: np.ndarray,
) -> Dict[str, Any]:
    """Pure-NumPy linear/CEM head evaluator matching ``ECGModel`` and ``main.js`` without PyTorch."""
    return make_numpy_head_evaluator(model_meta, pred_entry)(c_vec_norm)


def make_numpy_head_evaluator(
    model_meta: Dict[str, Any],
    pred_entry: Dict[str, Any],
) -> Callable[[np.ndarray], Dict[str, Any]]:
    """Return a vectorized pure-NumPy evaluator callable compatible with ``solve_counterfactual``."""
    head = model_meta.get("head") or {}
    specs = model_meta.get("schema_specs") or []
    K = len(specs)
    kind_head = head.get("kind")

    age_stats = model_meta.get("age_stats") or {"mean": 60.0, "std": 15.0}
    age_mean = float(age_stats["mean"])
    age_std = float(age_stats["std"])

    age_w = np.asarray(head["age_w"], dtype=np.float64) if head.get("age_w") is not None else None
    age_b = float(head["age_b"]) if head.get("age_b") is not None else None
    age_lv_w = np.asarray(head["age_logvar_w"], dtype=np.float64) if head.get("age_logvar_w") is not None else None
    age_lv_b = float(head["age_logvar_b"]) if head.get("age_logvar_b") is not None else None
    sex_w = np.asarray(head["sex_w"], dtype=np.float64) if head.get("sex_w") is not None else None
    sex_b = float(head["sex_b"]) if head.get("sex_b") is not None else None
    bin_w = np.asarray(head["age_bin_w"], dtype=np.float64) if head.get("age_bin_w") is not None else None
    bin_b = np.asarray(head["age_bin_b"], dtype=np.float64) if head.get("age_bin_b") is not None else None

    if kind_head == "cem_linear":
        c_pos = np.asarray(pred_entry["c_pos"], dtype=np.float64)
        c_neg = np.asarray(pred_entry["c_neg"], dtype=np.float64)
        c_diff = c_pos - c_neg
        w_cont = np.asarray(head["w_cont"], dtype=np.float64)
        is_pres = np.array([s["kind"] == "presence" for s in specs], dtype=bool)
        is_ang = np.array([s["kind"] == "angle_deg" for s in specs], dtype=bool)
    elif kind_head == "linear":
        non_ang_src_l: List[int] = []
        non_ang_dst_l: List[int] = []
        ang_src_l: List[int] = []
        ang_sin_dst_l: List[int] = []
        ang_cos_dst_l: List[int] = []
        pos = 0
        for k, s in enumerate(specs):
            if s["kind"] == "angle_deg":
                ang_src_l.append(k)
                ang_sin_dst_l.append(pos)
                ang_cos_dst_l.append(pos + 1)
                pos += 2
            else:
                non_ang_src_l.append(k)
                non_ang_dst_l.append(pos)
                pos += 1
        feat_dim = pos
        non_ang_src = np.asarray(non_ang_src_l, dtype=np.int64)
        non_ang_dst = np.asarray(non_ang_dst_l, dtype=np.int64)
        ang_src = np.asarray(ang_src_l, dtype=np.int64)
        ang_sin_dst = np.asarray(ang_sin_dst_l, dtype=np.int64)
        ang_cos_dst = np.asarray(ang_cos_dst_l, dtype=np.int64)
    else:
        raise ValueError(f"Model head kind '{kind_head}' does not support concept-level evaluation.")

    def _eval(c_vec_norm: np.ndarray) -> Dict[str, Any]:
        cv = np.asarray(c_vec_norm, dtype=np.float64)
        if kind_head == "cem_linear":
            sig = 1.0 / (1.0 + np.exp(-np.clip(cv, -30.0, 30.0)))
            gate = np.where(is_pres, cv, np.where(is_ang, 0.5 * (1.0 + np.cos(cv)), sig))
            cont = np.where(is_pres, 0.0, np.where(is_ang, np.sin(cv), cv))
            feat = (c_neg + gate[:, None] * c_diff + cont[:, None] * w_cont).ravel()
        else:
            feat = np.empty(feat_dim, dtype=np.float64)
            if len(non_ang_src) > 0:
                feat[non_ang_dst] = cv[non_ang_src]
            if len(ang_src) > 0:
                ang_vals = cv[ang_src]
                feat[ang_sin_dst] = np.sin(ang_vals)
                feat[ang_cos_dst] = np.cos(ang_vals)

        out: Dict[str, Any] = {
            "age_pred": None,
            "age_aleatoric_std": None,
            "sex_logit": None,
            "sex_prob": None,
            "age_bin_probs": None,
        }
        if age_w is not None and age_b is not None:
            mu_norm = float(np.dot(age_w, feat) + age_b)
            out["age_pred"] = mu_norm * age_std + age_mean
            if age_lv_w is not None and age_lv_b is not None:
                lv = max(-6.0, min(4.0, float(np.dot(age_lv_w, feat) + age_lv_b)))
                out["age_aleatoric_std"] = math.sqrt(math.exp(lv)) * age_std
        if sex_w is not None and sex_b is not None:
            logit = float(np.dot(sex_w, feat) + sex_b)
            out["sex_logit"] = logit
            out["sex_prob"] = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit))))
        if bin_w is not None and bin_b is not None:
            logits = bin_w @ feat + bin_b
            logits = logits - np.max(logits)
            exps = np.exp(logits)
            out["age_bin_probs"] = (exps / np.sum(exps)).tolist()
        return out

    return _eval


def compute_numpy_concept_weights(
    model_meta: Dict[str, Any],
    pred_entry: Dict[str, Any],
    c_vec_norm: np.ndarray,
) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    """Compute signed per-concept task attributions (``dAge/dc`` in yr/SD, ``dSex_logit/dc``) in pure NumPy."""
    head = model_meta.get("head") or {}
    specs = model_meta.get("schema_specs") or []
    K = len(specs)
    age_std = float((model_meta.get("age_stats") or {}).get("std", 15.0))
    age_weights: List[Optional[float]] = [None] * K
    sex_weights: List[Optional[float]] = [None] * K

    kind_head = head.get("kind")
    age_w = head.get("age_w")
    sex_w = head.get("sex_w")

    if kind_head == "linear":
        pos = 0
        for k, spec in enumerate(specs):
            if spec["kind"] == "angle_deg":
                theta = float(c_vec_norm[k])
                if age_w is not None:
                    age_weights[k] = (float(age_w[pos]) * math.cos(theta) - float(age_w[pos + 1]) * math.sin(theta)) * age_std
                if sex_w is not None:
                    sex_weights[k] = float(sex_w[pos]) * math.cos(theta) - float(sex_w[pos + 1]) * math.sin(theta)
                pos += 2
            else:
                if age_w is not None:
                    age_weights[k] = float(age_w[pos]) * age_std
                if sex_w is not None:
                    sex_weights[k] = float(sex_w[pos])
                pos += 1
    elif kind_head == "cem_linear" and "c_pos" in pred_entry and "c_neg" in pred_entry:
        E = int(head.get("emb_size") or 16)
        c_pos = pred_entry["c_pos"]
        c_neg = pred_entry["c_neg"]
        w_cont = head.get("w_cont")
        for k, spec in enumerate(specs):
            ck = float(c_vec_norm[k])
            pos_k = c_pos[k]
            neg_k = c_neg[k]
            wc_k = w_cont[k] if w_cont is not None else None
            base = k * E
            d_age = 0.0
            d_sex = 0.0
            if spec["kind"] == "presence":
                for e in range(E):
                    de = float(pos_k[e]) - float(neg_k[e])
                    if age_w is not None:
                        d_age += float(age_w[base + e]) * de
                    if sex_w is not None:
                        d_sex += float(sex_w[base + e]) * de
            elif spec["kind"] == "angle_deg":
                sin_k = math.sin(ck)
                cos_k = math.cos(ck)
                for e in range(E):
                    de = -0.5 * sin_k * (float(pos_k[e]) - float(neg_k[e])) + (
                        cos_k * float(wc_k[e]) if wc_k is not None else 0.0
                    )
                    if age_w is not None:
                        d_age += float(age_w[base + e]) * de
                    if sex_w is not None:
                        d_sex += float(sex_w[base + e]) * de
            else:
                g = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, ck))))
                dgate = g * (1.0 - g)
                for e in range(E):
                    de = dgate * (float(pos_k[e]) - float(neg_k[e])) + (
                        float(wc_k[e]) if wc_k is not None else 0.0
                    )
                    if age_w is not None:
                        d_age += float(age_w[base + e]) * de
                    if sex_w is not None:
                        d_sex += float(sex_w[base + e]) * de
            if age_w is not None:
                age_weights[k] = d_age * age_std
            if sex_w is not None:
                sex_weights[k] = d_sex

    return age_weights, sex_weights


def solve_counterfactual(
    preset: str,
    schema: ConceptSchema,
    norm: ConceptNormalizer,
    base_c_act: np.ndarray,
    eval_fn: Callable[[np.ndarray], Dict[str, Any]],
    age_std: float = 16.0,
    max_concepts: int = 5,
    max_z: float = 2.5,
    preserve_coupling: bool = True,
    keep_other_task: bool = True,
) -> Dict[str, Any]:
    """Find sparse bounded concept overrides realizing the requested counterfactual preset."""
    if preset not in PRESET_BY_ID:
        raise ValueError(f"Unknown counterfactual preset '{preset}'. Expected one of {list(PRESET_BY_ID.keys())}")

    pmeta = PRESET_BY_ID[preset]
    K = schema.num_concepts
    base_c = np.asarray(base_c_act, dtype=np.float32).reshape(K)
    base_raw = norm.inverse_transform(base_c)
    base_mask = np.ones(K, dtype=np.float32)
    base_eval = eval_fn(base_c)

    has_age = base_eval.get("age_pred") is not None
    has_sex = base_eval.get("sex_prob") is not None and base_eval.get("sex_logit") is not None
    if pmeta["targets_age"] and not has_age:
        raise ValueError(f"Preset '{preset}' requires an Age head, which this model does not have.")
    if pmeta["targets_sex"] and not has_sex:
        raise ValueError(f"Preset '{preset}' requires a Sex head, which this model does not have.")

    base_age = float(base_eval["age_pred"]) if has_age else 60.0
    base_prob = float(base_eval["sex_prob"]) if has_sex else 0.5
    base_logit = float(base_eval["sex_logit"]) if has_sex else 0.0

    # Define target sex & age values
    sex_goal_male: Optional[bool] = None
    target_sex_logit: Optional[float] = None
    if preset in {"flip_sex", "flip_both"}:
        sex_goal_male = base_prob < 0.5
        target_sex_logit = 0.85 if sex_goal_male else -0.85

    target_age: Optional[float] = None
    age_mode: str = "none"  # "exact" | "upper" | "lower"
    if preset == "age_younger_15":
        target_age = max(22.0, base_age - 15.0)
        age_mode = "exact"
    elif preset == "age_older_15":
        target_age = min(85.0, base_age + 15.0)
        age_mode = "exact"
    elif preset == "age_young_adult":
        target_age = 33.0
        age_mode = "upper"
    elif preset == "age_senior":
        target_age = 78.0
        age_mode = "lower"
    elif preset == "flip_both":
        target_age = max(22.0, base_age - 15.0) if base_age >= 55.0 else min(85.0, base_age + 15.0)
        age_mode = "exact"

    if preset == "flip_sex" and has_sex:
        target_desc = "Male (P ≥ 0.50)" if sex_goal_male else "Female (P < 0.50)"
    elif preset == "age_younger_15":
        target_desc = f"ECG-Age ≈ {target_age:.1f} yr (−15 yr)"
    elif preset == "age_older_15":
        target_desc = f"ECG-Age ≈ {target_age:.1f} yr (+15 yr)"
    elif preset == "age_young_adult":
        target_desc = "ECG-Age < 40 yr (Decade Bin 0)"
    elif preset == "age_senior":
        target_desc = "ECG-Age ≥ 75 yr (Senior)"
    else:
        sex_word = "Male" if sex_goal_male else "Female"
        target_desc = f"{sex_word} & Age ≈ {target_age:.1f} yr"

    age_scale = max(float(age_std), 1.0)
    bounds = _compute_bounds(schema, norm, base_raw, max_z=max_z, preserve_coupling=preserve_coupling)

    def _is_achieved(ev: Dict[str, Any]) -> bool:
        sex_ok = True
        if sex_goal_male is not None:
            p = float(ev["sex_prob"])
            sex_ok = (p >= 0.5) if sex_goal_male else (p < 0.5)

        age_ok = True
        if target_age is not None:
            ap = float(ev["age_pred"])
            if preset == "age_younger_15":
                age_ok = ap <= target_age + 1.5
            elif preset == "age_older_15":
                age_ok = ap >= target_age - 1.5
            elif preset == "age_young_adult":
                age_ok = ap < 40.0
            elif preset == "age_senior":
                age_ok = ap >= 75.0
            else:  # flip_both
                age_ok = abs(ap - target_age) <= 2.5
        return sex_ok and age_ok

    def _objective(ov: Dict[str, float]) -> Tuple[float, Dict[str, Any], np.ndarray]:
        c_used, _, _ = _build_c_used(schema, norm, base_raw, base_mask, base_c, ov, preserve_coupling)
        ev = eval_fn(c_used)
        loss = 0.0
        if target_sex_logit is not None and ev["sex_logit"] is not None:
            sl = float(ev["sex_logit"])
            hinge = max(0.0, target_sex_logit - sl) if sex_goal_male else max(0.0, sl - target_sex_logit)
            loss += hinge * hinge
        if target_age is not None and ev["age_pred"] is not None:
            ap = float(ev["age_pred"])
            if age_mode == "upper":
                diff = max(0.0, ap - 35.0)
            elif age_mode == "lower":
                diff = max(0.0, 76.0 - ap)
            else:
                diff = ap - target_age
            z_err = diff / age_scale
            loss += z_err * z_err
            if preset == "age_young_adult" and ev.get("age_bin_probs"):
                p0 = float(ev["age_bin_probs"][0])
                loss += 0.25 * max(0.0, 0.55 - p0) ** 2
            elif preset == "age_senior" and ev.get("age_bin_probs"):
                p_sr = float(sum(ev["age_bin_probs"][4:]))
                loss += 0.25 * max(0.0, 0.55 - p_sr) ** 2

        if keep_other_task and has_age and has_sex:
            if not pmeta["targets_age"]:
                da = (float(ev["age_pred"]) - base_age) / age_scale
                loss += 0.15 * da * da
            if not pmeta["targets_sex"]:
                ds = float(ev["sex_logit"]) - base_logit
                loss += 0.15 * ds * ds

        diff_c = c_used - base_c
        loss += 0.002 * float(np.mean(diff_c * diff_c))
        return loss, ev, c_used

    def _candidate_grid(k: int, n_pts: int = 9) -> List[float]:
        lo, hi = bounds[k]
        spec = schema.specs[k]
        if spec.kind == "presence":
            if preserve_coupling and spec.name == "R_present":
                return sorted({float(base_raw[k]), 0.6, 0.8, 1.0})
            return [0.0, 0.25, 0.5, 0.75, 1.0]
        return [float(v) for v in np.linspace(lo, hi, n_pts)]

    active: List[str] = []
    overrides: Dict[str, float] = {}
    cur_loss, cur_eval, _ = _objective(overrides)

    limit = max(1, min(int(max_concepts), K))

    # Phase 1: Sparse Greedy Forward Selection
    for _ in range(limit):
        if _is_achieved(cur_eval):
            break
        best_step: Optional[Tuple[float, str, float, Dict[str, Any]]] = None
        for k, spec in enumerate(schema.specs):
            if spec.name in overrides:
                continue
            for val in _candidate_grid(k, n_pts=9):
                cand_ov = dict(overrides)
                cand_ov[spec.name] = val
                cand_loss, cand_ev, _ = _objective(cand_ov)
                if cand_loss + 1e-7 < (best_step[0] if best_step is not None else cur_loss):
                    best_step = (cand_loss, spec.name, val, cand_ev)
        if best_step is None:
            break
        cur_loss, cname, cval, cur_eval = best_step
        overrides[cname] = cval
        active.append(cname)

    # Phase 2: Coordinate-Descent Refinement across active concepts
    for _sweep in range(4):
        improved = False
        for cname in active:
            k = schema.index(cname)
            lo, hi = bounds[k]
            cur_v = overrides[cname]
            grid = _candidate_grid(k, n_pts=11)
            span = max(hi - lo, 1e-4)
            for frac in (0.15, 0.05):
                step = span * frac
                for cand in (cur_v - step, cur_v + step):
                    if lo - 1e-6 <= cand <= hi + 1e-6:
                        grid.append(float(max(lo, min(hi, cand))))
            for val in grid:
                cand_ov = dict(overrides)
                cand_ov[cname] = val
                cand_loss, cand_ev, _ = _objective(cand_ov)
                if cand_loss + 1e-7 < cur_loss:
                    cur_loss = cand_loss
                    overrides[cname] = val
                    cur_eval = cand_ev
                    improved = True
        if not improved:
            break

    # Prune negligible or redundant edits while preserving achievement
    was_achieved = _is_achieved(cur_eval)
    for cname in list(active):
        k = schema.index(cname)
        spec = schema.specs[k]
        cand_ov = {c: v for c, v in overrides.items() if c != cname}
        cand_loss, cand_ev, _ = _objective(cand_ov)
        if spec.kind == "continuous":
            z_delta = abs(overrides[cname] - float(base_raw[k])) / max(float(norm.std_[k]), 1e-6)
        elif spec.kind == "angle_deg":
            d_deg = abs(((overrides[cname] - float(base_raw[k]) + 180.0) % 360.0) - 180.0)
            z_delta = d_deg / 180.0 * math.pi
        else:
            z_delta = abs(overrides[cname] - float(base_raw[k]))

        if z_delta < 0.04 or (was_achieved and _is_achieved(cand_ev) and cand_loss <= cur_loss + 0.01):
            overrides = cand_ov
            cur_loss = cand_loss
            cur_eval = cand_ev

    # Round cleanly to clinical precision & re-evaluate
    rounded_ov: Dict[str, float] = {}
    for cname, raw_val in overrides.items():
        k = schema.index(cname)
        spec = schema.specs[k]
        lo, hi = bounds[k]
        r_val = _round_clinical(raw_val, spec.unit, spec.kind, float(spec.clamp_lo), float(spec.clamp_hi))
        # Skip if rounded value matches baseline closely
        if abs(r_val - float(base_raw[k])) <= 1e-5:
            continue
        rounded_ov[cname] = r_val

    _, final_eval, _ = _objective(rounded_ov)
    achieved = _is_achieved(final_eval)

    changes: List[Dict[str, Any]] = []
    for k, spec in enumerate(schema.specs):
        if spec.name not in rounded_ov:
            continue
        fr = float(base_raw[k])
        to = float(rounded_ov[spec.name])
        delta = ((to - fr + 180.0) % 360.0) - 180.0 if spec.kind == "angle_deg" else (to - fr)
        changes.append({
            "name": spec.name,
            "group": spec.group,
            "kind": spec.kind,
            "unit": spec.unit,
            "from_raw": round(fr, 3 if spec.kind == "presence" or spec.unit in {"frac", "mV", "ratio"} else 1),
            "to_raw": to,
            "delta_raw": round(delta, 3 if spec.kind == "presence" or spec.unit in {"frac", "mV", "ratio"} else 1),
        })

    if achieved:
        note = f"Steered {len(changes)} concept(s) within physiological bounds to reach target."
    else:
        note = (
            f"Best bounded {len(changes)}-concept steering moved partway toward target, "
            "but concept-only edits could not cross threshold (e.g., high baseline confidence or CEM waveform residual)."
        )

    return {
        "preset": preset,
        "label": pmeta["label"],
        "target_description": target_desc,
        "achieved": bool(achieved),
        "n_changed": len(changes),
        "overrides_raw": rounded_ov,
        "changes": changes,
        "note": note,
    }
