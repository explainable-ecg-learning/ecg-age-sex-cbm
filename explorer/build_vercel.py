"""
explorer/build_vercel.py — Build a zero-cold-start sharded static Vercel bundle (< 50 MB)
and optional gzipped precalculated store (`explorer/precalc/`) for zero-PyTorch FastAPI deployment.

Selects ~48 curated ECG records (24 PTB-XL Fold 10 stratified across NORM/MI/STTC/CD/HYP,
sex, and age decades + 8 Georgia + 8 Chapman-Shaoxing + 8 CODE-15%; or up to available
count in `dev` cache), runs batched GPU inference across all models, exports exact CBM linear
weights and CEM `(c_pos, c_neg, w_cont)` head parameters + precalculated default counterfactuals,
self-verifies CBM & CEM linear head math against PyTorch `< 1e-3`, and writes sharded assets:
  - `static/manifest.json` (datasets, model weights/schemas, best_models, records_index)
  - `static/benchmarks.json` (summary, concept_relationships, zenodo_audit)
  - `static/records/<dataset>/<idx>.json` (per-record signal + precalculated model predictions & counterfactuals)

Usage:
    .venv/bin/python explorer/build_vercel.py --out-dir explorer/vercel --precalc-dir explorer/precalc
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPLORER_DIR = REPO_ROOT / "explorer"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.concepts.counterfactuals import (  # noqa: E402
    COUNTERFACTUAL_PRESETS,
    make_numpy_head_evaluator,
    solve_counterfactual,
)
from src.concepts.schema import CANONICAL_42, ConceptNormalizer, get_schema  # noqa: E402
from src.evaluate import load_checkpoint_model  # noqa: E402
from src.utils import CANONICAL_LEADS, SUPERCLASS_NAMES, AgeNormalizer  # noqa: E402
from explorer.app import (  # noqa: E402
    CONCEPT_SET_RANK,
    MODEL_TYPE_RANK,
    TASK_RANK,
    _list_available_figures,
    _read_model_metadata,
    compute_best_models,
)

DATASET_DEFS: Tuple[Tuple[str, str, bool], ...] = (
    ("ptbxl_test", "PTB-XL Fold 10 (Test)", False),
    ("ood_georgia_ecg", "Georgia 12-Lead (OOD)", True),
    ("ood_chapman_shaoxing", "Chapman-Shaoxing (OOD)", True),
    ("ood_code15", "CODE-15% (OOD)", True),
)


def _auto_detect_cache_dir() -> Path:
    full_dir = REPO_ROOT / "data" / "cache" / "full"
    if (full_dir / "ptbxl_test.h5").exists():
        return full_dir
    return REPO_ROOT / "data" / "cache" / "dev"


def _auto_detect_cache_dir_500hz(cache_dir: Path) -> Optional[Path]:
    cand = cache_dir.parent / f"{cache_dir.name}_500hz"
    if (cand / "ptbxl_test.h5").exists():
        return cand
    return None


def _auto_detect_runs_dir() -> Path:
    full_dir = REPO_ROOT / "runs" / "full"
    if full_dir.is_dir():
        for sub in full_dir.iterdir():
            if sub.is_dir() and (sub / "best_model.pt").exists():
                return full_dir
    return REPO_ROOT / "runs"


def _discover_run_dirs(runs_dir: Path) -> List[Path]:
    if not runs_dir.is_dir():
        return []
    return sorted(
        p for p in runs_dir.iterdir() if p.is_dir() and (p / "best_model.pt").exists()
    )


def _sort_models_meta(models_meta: List[Dict[str, Any]]) -> None:
    models_meta.sort(
        key=lambda m: (
            TASK_RANK.get(m.get("task", ""), 9),
            CONCEPT_SET_RANK.get(m.get("concept_set", ""), 9),
            MODEL_TYPE_RANK.get(m.get("model_type", ""), 9),
            int(m.get("input_sr", 100)),
            str(m.get("run_name", "")),
        )
    )


def _round_list(arr: np.ndarray | torch.Tensor, decimals: int) -> Any:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    return np.round(np.asarray(arr, dtype=np.float64), decimals).tolist()


def _select_ptbxl_indices(h5_path: Path, target_n: int) -> List[int]:
    """Select `target_n` PTB-XL Fold 10 records stratified across superclass, sex, and age decade."""
    with h5py.File(h5_path, "r") as f:
        n_total = int(f["age"].shape[0])
        if n_total <= target_n:
            return list(range(n_total))
        sex = f["sex"][:].astype(int)
        age_bin = f["age_bin"][:].astype(int)
        is_clean = f["is_clean"][:].astype(int)
        sc_mask = f["superclass_mask"][:].astype(int)

    selected: List[int] = []
    used = set()
    sex_counts: Counter[int] = Counter()
    bin_counts: Counter[int] = Counter()
    pair_counts: Counter[Tuple[int, int]] = Counter()

    def _score(idx: int) -> Tuple[int, int, int, int, int]:
        # Prefer unseen (sex, age_bin), lower age_bin & sex counts, and clean records
        return (
            pair_counts[(int(sex[idx]), int(age_bin[idx]))],
            bin_counts[int(age_bin[idx])],
            sex_counts[int(sex[idx])],
            0 if is_clean[idx] == 1 else 1,
            idx,
        )

    def _add(idx: int) -> None:
        selected.append(idx)
        used.add(idx)
        s = int(sex[idx])
        b = int(age_bin[idx])
        sex_counts[s] += 1
        bin_counts[b] += 1
        pair_counts[(s, b)] += 1

    # Round-robin across the 5 superclasses (NORM, MI, STTC, CD, HYP)
    sc_pools = [
        [i for i in range(n_total) if sc_mask[i, j] > 0]
        for j in range(len(SUPERCLASS_NAMES))
    ]
    while len(selected) < target_n:
        progressed = False
        for pool in sc_pools:
            if len(selected) >= target_n:
                break
            cands = [i for i in pool if i not in used]
            if not cands:
                continue
            best = min(cands, key=_score)
            _add(best)
            progressed = True
        if not progressed:
            break

    # Fill any remainder if superclasses had fewer than target_n unique records
    while len(selected) < target_n:
        cands = [i for i in range(n_total) if i not in used]
        if not cands:
            break
        _add(min(cands, key=_score))

    return selected


def _select_ood_indices(h5_path: Path, target_n: int) -> List[int]:
    """Select `target_n` OOD records stratified across sex and age decade."""
    with h5py.File(h5_path, "r") as f:
        n_total = int(f["age"].shape[0])
        if n_total <= target_n:
            return list(range(n_total))
        sex = f["sex"][:].astype(int)
        age_bin = f["age_bin"][:].astype(int)

    selected: List[int] = []
    used = set()
    sex_counts: Counter[int] = Counter()
    bin_counts: Counter[int] = Counter()
    pair_counts: Counter[Tuple[int, int]] = Counter()

    def _score(idx: int) -> Tuple[int, int, int, int]:
        return (
            pair_counts[(int(sex[idx]), int(age_bin[idx]))],
            bin_counts[int(age_bin[idx])],
            sex_counts[int(sex[idx])],
            idx,
        )

    while len(selected) < target_n:
        cands = [i for i in range(n_total) if i not in used]
        if not cands:
            break
        best = min(cands, key=_score)
        selected.append(best)
        used.add(best)
        s = int(sex[best])
        b = int(age_bin[best])
        sex_counts[s] += 1
        bin_counts[b] += 1
        pair_counts[(s, b)] += 1

    return selected


def _export_head(model: torch.nn.Module) -> Dict[str, Any]:
    """Export linear CBM or CEM head weights for exact in-browser interventions."""
    mtype = model.model_type
    if mtype in {"multitask", "blackbox"}:
        return {
            "kind": "non_bottleneck",
            "age_w": None,
            "age_b": None,
            "age_logvar_w": None,
            "age_logvar_b": None,
            "sex_w": None,
            "sex_b": None,
            "age_bin_w": None,
            "age_bin_b": None,
            "emb_size": None,
            "w_cont": None,
        }

    th = model.task_head
    age_w = age_b = age_lv_w = age_lv_b = None
    if th.age_head is not None:
        w = th.age_head.weight.detach().cpu().numpy()
        b = th.age_head.bias.detach().cpu().numpy()
        age_w = _round_list(w[0], 6)
        age_b = round(float(b[0]), 6)
        age_lv_w = _round_list(w[1], 6)
        age_lv_b = round(float(b[1]), 6)

    sex_w = sex_b = None
    if th.sex_head is not None:
        w = th.sex_head.weight.detach().cpu().numpy()
        b = th.sex_head.bias.detach().cpu().numpy()
        sex_w = _round_list(w[0], 6)
        sex_b = round(float(b[0]), 6)

    age_bin_w = age_bin_b = None
    if th.age_bin_head is not None:
        age_bin_w = _round_list(th.age_bin_head.weight, 6)
        age_bin_b = _round_list(th.age_bin_head.bias, 6)

    if mtype == "cem":
        assert model.cem_layer is not None
        return {
            "kind": "cem_linear",
            "age_w": age_w,
            "age_b": age_b,
            "age_logvar_w": age_lv_w,
            "age_logvar_b": age_lv_b,
            "sex_w": sex_w,
            "sex_b": sex_b,
            "age_bin_w": age_bin_w,
            "age_bin_b": age_bin_b,
            "emb_size": int(model.emb_size),
            "w_cont": _round_list(model.cem_layer.w_cont, 6),
        }

    return {
        "kind": "linear",
        "age_w": age_w,
        "age_b": age_b,
        "age_logvar_w": age_lv_w,
        "age_logvar_b": age_lv_b,
        "sex_w": sex_w,
        "sex_b": sex_b,
        "age_bin_w": age_bin_w,
        "age_bin_b": age_bin_b,
        "emb_size": None,
        "w_cont": None,
    }


def _js_eval_head(
    model_meta: Dict[str, Any],
    rec_pred: Dict[str, Any],
    c_vec: np.ndarray,
) -> Dict[str, Any]:
    """Python replica of the exact browser JS linear CBM / CEM head math."""
    head = model_meta["head"]
    specs = model_meta["schema_specs"]
    K = len(specs)

    if head["kind"] == "cem_linear":
        emb_size = int(head["emb_size"])
        c_pos = np.asarray(rec_pred["c_pos"], dtype=np.float64)
        c_neg = np.asarray(rec_pred["c_neg"], dtype=np.float64)
        w_cont = np.asarray(head["w_cont"], dtype=np.float64)
        e_parts = []
        for k in range(K):
            val = float(c_vec[k])
            kind = specs[k]["kind"]
            if kind == "presence":
                gate = val
                cont = 0.0
            elif kind == "angle_deg":
                gate = 0.5 * (1.0 + math.cos(val))
                cont = math.sin(val)
            else:
                gate = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, val))))
                cont = val
            e_k = gate * c_pos[k] + (1.0 - gate) * c_neg[k] + cont * w_cont[k]
            e_parts.append(e_k)
        feat = np.concatenate(e_parts, axis=0)
    else:
        feat_parts = []
        for k in range(K):
            val = float(c_vec[k])
            if specs[k]["kind"] == "angle_deg":
                feat_parts.append(math.sin(val))
                feat_parts.append(math.cos(val))
            else:
                feat_parts.append(val)
        feat = np.asarray(feat_parts, dtype=np.float64)

    out: Dict[str, Any] = {}
    if head["age_w"] is not None:
        age_mu_norm = float(np.dot(np.asarray(head["age_w"], dtype=np.float64), feat) + float(head["age_b"]))
        age_lv_norm = float(np.dot(np.asarray(head["age_logvar_w"], dtype=np.float64), feat) + float(head["age_logvar_b"]))
        age_lv_norm = max(-6.0, min(4.0, age_lv_norm))
        age_std_scale = float(model_meta["age_stats"]["std"])
        age_mean_shift = float(model_meta["age_stats"]["mean"])
        out["age_pred"] = age_mu_norm * age_std_scale + age_mean_shift
        out["age_aleatoric_std"] = math.sqrt(math.exp(age_lv_norm)) * age_std_scale
    if head["sex_w"] is not None:
        sex_logit = float(np.dot(np.asarray(head["sex_w"], dtype=np.float64), feat) + float(head["sex_b"]))
        out["sex_prob"] = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, sex_logit))))
    if head["age_bin_w"] is not None:
        logits = np.asarray(head["age_bin_w"], dtype=np.float64) @ feat + np.asarray(head["age_bin_b"], dtype=np.float64)
        logits = logits - np.max(logits)
        exps = np.exp(logits)
        out["age_bin_probs"] = exps / np.sum(exps)
    return out


@torch.no_grad()
def _verify_linear_parity(
    model: torch.nn.Module,
    model_meta: Dict[str, Any],
    age_stats: AgeNormalizer,
    rec_signal: np.ndarray,
    rec_pred: Dict[str, Any],
    device: torch.device,
) -> None:
    """Assert exported CBM/CEM linear head math matches PyTorch `model(...)` within `< 1e-3` on record 0."""
    head = model_meta["head"]
    if head["kind"] == "non_bottleneck":
        return

    x = torch.from_numpy(rec_signal[None, ...]).to(device)
    specs = model_meta["schema_specs"]
    K = len(specs)

    # 1. Baseline parity (deterministic forward)
    pt_base = model(x)
    c_base = np.asarray(rec_pred["c_act"], dtype=np.float64)
    js_base = _js_eval_head(model_meta, rec_pred, c_base)
    if "age_mu_norm" in pt_base:
        pt_age = float(pt_base["age_mu_norm"][0].item()) * age_stats.std_ + age_stats.mean_
        diff_age = abs(pt_age - js_base["age_pred"])
        assert diff_age < 1e-3, f"Baseline age parity failed for {model_meta['run_name']}: {diff_age:.6f}"
    if "sex_logit" in pt_base:
        pt_sex = float(torch.sigmoid(pt_base["sex_logit"][0]).item())
        diff_sex = abs(pt_sex - js_base["sex_prob"])
        assert diff_sex < 1e-3, f"Baseline sex parity failed for {model_meta['run_name']}: {diff_sex:.6f}"

    # 2. Intervention parity (flip presence + shift continuous + wraparound angle if present)
    c_int = c_base.copy()
    mask = np.zeros(K, dtype=np.float32)
    c_int[0] = 0.0 if c_base[0] >= 0.5 else 1.0
    mask[0] = 1.0
    for k, s in enumerate(specs):
        if s["kind"] == "continuous":
            c_int[k] = 1.25 if c_base[k] <= 0.0 else -1.25
            mask[k] = 1.0
            break
    for k, s in enumerate(specs):
        if s["kind"] == "angle_deg":
            c_int[k] = math.radians(-179.0)
            mask[k] = 1.0
            break

    int_t = torch.from_numpy(c_int.astype(np.float32)[None, :]).to(device)
    msk_t = torch.from_numpy(mask[None, :]).to(device)
    pt_int = model(x, interventions=int_t, intervention_mask=msk_t)
    js_int = _js_eval_head(model_meta, rec_pred, c_int)

    parts = []
    if "age_mu_norm" in pt_int:
        pt_age_i = float(pt_int["age_mu_norm"][0].item()) * age_stats.std_ + age_stats.mean_
        diff_age_i = abs(pt_age_i - js_int["age_pred"])
        assert diff_age_i < 1e-3, f"Intervened age parity failed for {model_meta['run_name']}: {diff_age_i:.6f}"
        parts.append(f"age|Δ|={diff_age_i:.2e}")
    if "sex_logit" in pt_int:
        pt_sex_i = float(torch.sigmoid(pt_int["sex_logit"][0]).item())
        diff_sex_i = abs(pt_sex_i - js_int["sex_prob"])
        assert diff_sex_i < 1e-3, f"Intervened sex parity failed for {model_meta['run_name']}: {diff_sex_i:.6f}"
        parts.append(f"sex|Δ|={diff_sex_i:.2e}")
    if "age_bin_logits" in pt_int:
        pt_bins = torch.softmax(pt_int["age_bin_logits"][0], dim=-1).cpu().numpy()
        diff_bins = float(np.max(np.abs(pt_bins - js_int["age_bin_probs"])))
        assert diff_bins < 1e-3, f"Intervened age_bin parity failed for {model_meta['run_name']}: {diff_bins:.6f}"
        parts.append(f"bins|Δ|={diff_bins:.2e}")

    print(f"  [Parity OK] {model_meta['run_name']:26s} ({head['kind']:10s}): {', '.join(parts)}", flush=True)


@torch.no_grad()
def _infer_batch_for_model(
    model: torch.nn.Module,
    age_stats: AgeNormalizer,
    signals_np: Sequence[np.ndarray],
    true_ages: Sequence[float],
    true_sexes: Sequence[int],
    device: torch.device,
    n_mc: int = 10,
    batch_size: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Run batched deterministic + MC-Dropout inference across all curated records for one model."""
    N = len(signals_np)
    if N == 0:
        return []
    bs = int(batch_size or (16 if int(getattr(model, "input_sr", 100)) == 500 else 48))
    results: List[Dict[str, Any]] = []

    for start in range(0, N, bs):
        end = min(N, start + bs)
        batch_arr = np.stack([np.asarray(signals_np[i], dtype=np.float32) for i in range(start, end)], axis=0)
        x = torch.from_numpy(batch_arr).to(device)
        out_det = model(x)
        mc = model.predict_with_mc_uncertainty(x, age_stats=age_stats, n_mc=n_mc)

        has_age = "age_mu_norm" in out_det
        has_bins = "age_bin_logits" in out_det
        has_sex = "sex_logit" in out_det
        has_concepts = "c_act" in out_det
        is_cem = getattr(model, "model_type", "") == "cem" and "c_pos" in out_det and "c_neg" in out_det

        age_mu_np = out_det["age_mu_norm"].detach().float().cpu().numpy() if has_age else None
        age_lv_np = out_det["age_logvar_norm"].detach().float().cpu().numpy() if has_age else None
        age_epi_np = mc["age_epistemic_std"].detach().float().cpu().numpy() if has_age else None
        bin_probs_np = (
            torch.softmax(out_det["age_bin_logits"].float(), dim=-1).detach().cpu().numpy()
            if (has_age and has_bins)
            else None
        )

        sex_prob_np = torch.sigmoid(out_det["sex_logit"]).detach().float().cpu().numpy() if has_sex else None
        sex_epi_np = mc["sex_epistemic_std"].detach().float().cpu().numpy() if has_sex else None

        c_act_np = out_det["c_act"].detach().float().cpu().numpy() if has_concepts else None
        c_std_np = mc["c_total_std"].detach().float().cpu().numpy() if ("c_total_std" in mc) else None
        c_pos_np = out_det["c_pos"].detach().float().cpu().numpy() if is_cem else None
        c_neg_np = out_det["c_neg"].detach().float().cpu().numpy() if is_cem else None

        for j in range(end - start):
            gidx = start + j
            true_age = float(true_ages[gidx])
            true_sex = int(true_sexes[gidx])

            age_payload = None
            if age_mu_np is not None and age_lv_np is not None and age_epi_np is not None:
                pred_yr = float(age_mu_np[j]) * age_stats.std_ + age_stats.mean_
                ale_yr = math.sqrt(math.exp(float(age_lv_np[j]))) * age_stats.std_
                epi_yr = float(age_epi_np[j])
                tot_yr = math.sqrt(ale_yr ** 2 + epi_yr ** 2)
                age_payload = {
                    "pred": round(pred_yr, 3),
                    "aleatoric_std": round(ale_yr, 3),
                    "epistemic_std": round(epi_yr, 3),
                    "total_std": round(tot_yr, 3),
                    "true": round(true_age, 2),
                    "delta_age": round(pred_yr - true_age, 3),
                    "bin_probs": _round_list(bin_probs_np[j], 4) if bin_probs_np is not None else None,
                }

            sex_payload = None
            if sex_prob_np is not None and sex_epi_np is not None:
                sex_payload = {
                    "prob_male": round(float(sex_prob_np[j]), 4),
                    "epistemic_std": round(float(sex_epi_np[j]), 4),
                    "true_is_male": true_sex,
                }

            pred_entry: Dict[str, Any] = {
                "age": age_payload,
                "sex": sex_payload,
                "c_act": _round_list(c_act_np[j], 5) if c_act_np is not None else None,
                "c_total_std": _round_list(c_std_np[j], 4) if c_std_np is not None else None,
            }
            if c_pos_np is not None and c_neg_np is not None:
                pred_entry["c_pos"] = _round_list(c_pos_np[j], 5)
                pred_entry["c_neg"] = _round_list(c_neg_np[j], 5)

            results.append(pred_entry)

    return results


@torch.no_grad()
def _infer_record_for_model(
    model: torch.nn.Module,
    age_stats: AgeNormalizer,
    sig: np.ndarray,
    true_age: float,
    true_sex: int,
    device: torch.device,
    n_mc: int = 10,
) -> Dict[str, Any]:
    return _infer_batch_for_model(
        model=model,
        age_stats=age_stats,
        signals_np=[sig],
        true_ages=[true_age],
        true_sexes=[true_sex],
        device=device,
        n_mc=n_mc,
        batch_size=1,
    )[0]


def _precalculate_counterfactuals_for_entry(
    model_meta: Dict[str, Any],
    schema: Any,
    norm: ConceptNormalizer,
    pred_entry: Dict[str, Any],
    max_concepts: int = 5,
    max_z: float = 2.5,
) -> Optional[Dict[str, Dict[str, Any]]]:
    """Precalculate default bounded counterfactual presets for a record/model pair."""
    head_kind = (model_meta.get("head") or {}).get("kind")
    if head_kind not in {"linear", "cem_linear"} or not pred_entry.get("c_act"):
        return None
    has_age = pred_entry.get("age") is not None and (model_meta.get("head") or {}).get("age_w") is not None
    has_sex = pred_entry.get("sex") is not None and (model_meta.get("head") or {}).get("sex_w") is not None
    base_c = np.asarray(pred_entry["c_act"], dtype=np.float32)
    eval_fn = make_numpy_head_evaluator(model_meta, pred_entry)
    age_std = float((model_meta.get("age_stats") or {}).get("std", 16.0))

    cf_map: Dict[str, Dict[str, Any]] = {}
    for pmeta in COUNTERFACTUAL_PRESETS:
        if pmeta["targets_age"] and not has_age:
            continue
        if pmeta["targets_sex"] and not has_sex:
            continue
        cf_map[pmeta["id"]] = solve_counterfactual(
            preset=pmeta["id"],
            schema=schema,
            norm=norm,
            base_c_act=base_c,
            eval_fn=eval_fn,
            age_std=age_std,
            max_concepts=max_concepts,
            max_z=max_z,
            preserve_coupling=True,
            keep_other_task=True,
        )
    return cf_map


def _write_json_shards(
    base_dir: Path,
    manifest: Dict[str, Any],
    benchmarks: Dict[str, Any],
    records_out: Sequence[Dict[str, Any]],
    compress: bool = False,
) -> int:
    """Write sharded manifest, benchmarks, and per-record JSON (or gzipped JSON) files."""
    ext = ".json.gz" if compress else ".json"

    def _dump(path: Path, obj: Any) -> int:
        raw = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8")
        data = gzip.compress(raw, compresslevel=6) if compress else raw
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return len(data)

    total_written = 0
    total_written += _dump(base_dir / f"manifest{ext}", manifest)
    total_written += _dump(base_dir / f"benchmarks{ext}", benchmarks)
    for rec in records_out:
        rec_path = base_dir / "records" / str(rec["dataset"]) / f"{int(rec['idx'])}{ext}"
        total_written += _dump(rec_path, rec)
    return total_written


def _rewrite_static_html(src_html: Path, dst_html: Path) -> None:
    html = src_html.read_text(encoding="utf-8")
    # Ensure relative static/ paths work cleanly on Vercel & local http.server
    html = html.replace('href="/static/', 'href="static/')
    html = html.replace('src="/static/', 'src="static/')
    static_tag = '<script>window.ECG_STATIC_MODE = true;</script>\n  <script src="static/main.js"></script>'
    if "window.ECG_STATIC_MODE" not in html:
        if '<script src="static/main.js"></script>' in html:
            html = html.replace('<script src="static/main.js"></script>', static_tag, 1)
        elif "</body>" in html:
            html = html.replace("</body>", f"  {static_tag}\n</body>", 1)
    dst_html.write_text(html, encoding="utf-8")


def _load_json_if_exists(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_json_or_gz(path: Path) -> Optional[dict]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    gz_path = path.with_suffix(path.suffix + ".gz")
    if gz_path.exists():
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return None


def _load_reused_precalc(
    reuse_dir: Optional[Path],
    records_out: List[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[Tuple[str, int], Dict[str, Any]]]:
    """Load previously precalculated per-model metadata and per-record predictions when aligned."""
    if reuse_dir is None:
        return {}, {}
    static_root = reuse_dir / "static"
    if not (static_root / "manifest.json").exists() and not (static_root / "manifest.json.gz").exists():
        if (reuse_dir / "manifest.json").exists() or (reuse_dir / "manifest.json.gz").exists():
            static_root = reuse_dir
        else:
            return {}, {}

    prev_manifest = _load_json_or_gz(static_root / "manifest.json")
    if not isinstance(prev_manifest, dict):
        return {}, {}

    prev_idx = {
        (str(r.get("dataset")), int(r.get("idx"))): str(r.get("record_id", ""))
        for r in (prev_manifest.get("records_index") or prev_manifest.get("records") or [])
    }
    for rec in records_out:
        key = (str(rec["dataset"]), int(rec["idx"]))
        if prev_idx.get(key) != str(rec["record_id"]):
            return {}, {}

    prev_models = {
        str(m["run_name"]): m
        for m in prev_manifest.get("models", [])
        if isinstance(m, dict) and "run_name" in m
    }
    prev_preds: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for rec in records_out:
        key = (str(rec["dataset"]), int(rec["idx"]))
        rec_obj = _load_json_or_gz(static_root / "records" / key[0] / f"{key[1]}.json")
        if not isinstance(rec_obj, dict):
            return {}, {}
        prev_preds[key] = dict(rec_obj.get("predictions") or {})
    return prev_models, prev_preds


def build_vercel_bundle(
    cache_dir: Optional[Path] = None,
    cache_dir_500hz: Optional[Path] = None,
    runs_dir: Optional[Path] = None,
    out_dir: Path = REPO_ROOT / "explorer" / "vercel",
    n_ptbxl: int = 24,
    n_ood: int = 8,
    precalc_dir: Optional[Path] = None,
    reuse_precalc: Optional[Path] = None,
) -> Path:
    t0 = time.perf_counter()
    cache_dir = cache_dir or _auto_detect_cache_dir()
    cache_dir_500hz = cache_dir_500hz or _auto_detect_cache_dir_500hz(cache_dir)
    runs_dir = runs_dir or _auto_detect_runs_dir()
    run_dirs = _discover_run_dirs(runs_dir)
    if not run_dirs:
        raise FileNotFoundError(f"No trained checkpoints (best_model.pt) found under {runs_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if device.type == "cuda" else False
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32) if device.type == "cuda" else False
    if device.type == "cuda":
        # Avoid batched-vs-1 TF32 Conv1d floating-point drift during parity verification
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        return _build_vercel_bundle_impl(
            t0=t0,
            cache_dir=cache_dir,
            cache_dir_500hz=cache_dir_500hz,
            runs_dir=runs_dir,
            run_dirs=run_dirs,
            out_dir=out_dir,
            n_ptbxl=n_ptbxl,
            n_ood=n_ood,
            precalc_dir=precalc_dir,
            reuse_precalc=reuse_precalc,
            device=device,
        )
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def _build_vercel_bundle_impl(
    *,
    t0: float,
    cache_dir: Path,
    cache_dir_500hz: Optional[Path],
    runs_dir: Path,
    run_dirs: List[Path],
    out_dir: Path,
    n_ptbxl: int,
    n_ood: int,
    precalc_dir: Optional[Path],
    reuse_precalc: Optional[Path],
    device: torch.device,
) -> Path:
    print(f"=== Building Sharded Explorer Bundle ===")
    print(f"  cache_dir       : {cache_dir}")
    print(f"  cache_dir_500hz : {cache_dir_500hz}")
    print(f"  runs_dir        : {runs_dir} ({len(run_dirs)} runs)")
    print(f"  out_dir         : {out_dir}")
    if precalc_dir is not None:
        print(f"  precalc_dir     : {precalc_dir}")
    print(f"  device          : {device}")

    quick_metas = [_read_model_metadata(rdir) for rdir in run_dirs]
    has_500hz = any(int(m.get("input_sr", 100)) == 500 for m in quick_metas)
    if has_500hz and cache_dir_500hz is None:
        raise FileNotFoundError("500 Hz models found in runs_dir, but no cache_dir_500hz was found.")

    # 1. Select curated records once (always store 100 Hz display waveforms in bundle to stay < 50 MB)
    datasets_meta: List[Dict[str, Any]] = []
    records_out: List[Dict[str, Any]] = []
    sigs_100: List[np.ndarray] = []
    sigs_500: List[np.ndarray] = []
    true_ages: List[float] = []
    true_sexes: List[int] = []

    for ds_id, ds_label, is_ood in DATASET_DEFS:
        h5_path = cache_dir / f"{ds_id}.h5"
        if not h5_path.exists():
            continue
        indices = (
            _select_ood_indices(h5_path, n_ood)
            if is_ood
            else _select_ptbxl_indices(h5_path, n_ptbxl)
        )
        datasets_meta.append(
            {
                "id": ds_id,
                "label": ds_label,
                "n_records": len(indices),
                "is_ood": is_ood,
            }
        )

        f500 = None
        if has_500hz and cache_dir_500hz is not None:
            h5_500 = cache_dir_500hz / f"{ds_id}.h5"
            if not h5_500.exists():
                raise FileNotFoundError(f"Missing aligned 500 Hz dataset cache: {h5_500}")
            f500 = h5py.File(h5_500, "r")

        try:
            with h5py.File(h5_path, "r") as f:
                for idx in indices:
                    sig = f["signals"][idx].astype(np.float32)
                    raw42 = f["concepts_raw"][idx].astype(np.float32)
                    msk42 = f["concept_mask"][idx].astype(np.float32)
                    age_val = float(f["age"][idx])
                    age_bin_val = int(f["age_bin"][idx])
                    sex_val = int(round(float(f["sex"][idx])))
                    is_clean_val = int(f["is_clean"][idx])
                    sc_mask = f["superclass_mask"][idx].astype(int)
                    rec_id_raw = f["record_id"][idx]
                    rec_id = (
                        rec_id_raw.decode("utf-8")
                        if isinstance(rec_id_raw, bytes)
                        else str(rec_id_raw)
                    )
                    sig_500 = sig
                    if f500 is not None:
                        rid_500_raw = f500["record_id"][idx]
                        rid_500 = rid_500_raw.decode("utf-8") if isinstance(rid_500_raw, bytes) else str(rid_500_raw)
                        assert rid_500 == rec_id, f"Record ID mismatch in {ds_id}[{idx}]: {rec_id} vs {rid_500}"
                        sig_500 = f500["signals"][idx].astype(np.float32)
                    superclasses = [
                        SUPERCLASS_NAMES[j] for j in range(len(SUPERCLASS_NAMES)) if sc_mask[j] > 0
                    ]

                    sigs_100.append(sig)
                    sigs_500.append(sig_500)
                    true_ages.append(age_val)
                    true_sexes.append(sex_val)
                    records_out.append(
                        {
                            "dataset": ds_id,
                            "idx": int(idx),
                            "record_id": rec_id,
                            "fs": 100,
                            "leads": list(CANONICAL_LEADS),
                            "signal": _round_list(sig, 4),
                            "age": round(age_val, 2),
                            "sex_is_male": sex_val,
                            "age_bin": age_bin_val,
                            "is_clean": is_clean_val,
                            "superclasses": superclasses,
                            "concepts_raw_42": _round_list(raw42, 4),
                            "concept_mask_42": _round_list(msk42, 1),
                            "predictions": {},
                        }
                    )
        finally:
            if f500 is not None:
                f500.close()

    if not records_out:
        raise RuntimeError(f"No HDF5 datasets found under {cache_dir}")

    # 2. Load each model once (or reuse matching precalculated entries) -> batched GPU inference -> head parity check
    reused_models, reused_preds = _load_reused_precalc(reuse_precalc, records_out)
    qmeta_by_name = {m["run_name"]: m for m in quick_metas}
    models_meta: List[Dict[str, Any]] = []
    for rdir in run_dirs:
        rname = rdir.name
        qm = qmeta_by_name.get(rname, {})
        prev_m = reused_models.get(rname)
        can_reuse = (
            prev_m is not None
            and str(prev_m.get("model_type")) == str(qm.get("model_type"))
            and str(prev_m.get("concept_set")) == str(qm.get("concept_set"))
            and str(prev_m.get("task")) == str(qm.get("task"))
            and int(prev_m.get("input_sr", 100)) == int(qm.get("input_sr", 100))
            and all(rname in reused_preds.get((rec["dataset"], rec["idx"]), {}) for rec in records_out)
        )
        if can_reuse:
            assert prev_m is not None
            models_meta.append(prev_m)
            for rec in records_out:
                rec["predictions"][rname] = reused_preds[(rec["dataset"], rec["idx"])][rname]
            print(f"  [Reused precalc] {rname}")
            continue

        model, cfg, norm, age_stats = load_checkpoint_model(rdir, device)
        schema = model.schema
        head_dict = _export_head(model)
        meta = {
            "run_name": rdir.name,
            "model_type": model.model_type,
            "input_sr": int(model.input_sr),
            "concept_set": schema.name,
            "task": model.task,
            "age_bins": bool(model.age_bins),
            "age_stats": age_stats.to_dict(),
            "normalizer": norm.to_dict(),
            "schema_specs": [
                {
                    "name": s.name,
                    "kind": s.kind,
                    "group": s.group,
                    "unit": s.unit,
                    "clamp_lo": float(s.clamp_lo),
                    "clamp_hi": float(s.clamp_hi),
                }
                for s in schema.specs
            ],
            "head": head_dict,
        }
        models_meta.append(meta)

        sigs_for_model = sigs_500 if int(model.input_sr) == 500 else sigs_100
        batch_preds = _infer_batch_for_model(
            model=model,
            age_stats=age_stats,
            signals_np=sigs_for_model,
            true_ages=true_ages,
            true_sexes=true_sexes,
            device=device,
            n_mc=10,
        )

        _verify_linear_parity(
            model=model,
            model_meta=meta,
            age_stats=age_stats,
            rec_signal=sigs_for_model[0],
            rec_pred=batch_preds[0],
            device=device,
        )

        for rec, pred_entry in zip(records_out, batch_preds):
            cf_map = _precalculate_counterfactuals_for_entry(
                model_meta=meta,
                schema=schema,
                norm=norm,
                pred_entry=pred_entry,
                max_concepts=5,
                max_z=2.5,
            )
            if cf_map is not None:
                pred_entry["counterfactuals"] = cf_map
            rec["predictions"][rdir.name] = pred_entry

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _sort_models_meta(models_meta)

    summary_json = _load_json_if_exists(REPO_ROOT / "experiments" / "results" / "summary.json")
    benchmarks = {
        "summary": summary_json,
        "concept_relationships": _load_json_if_exists(
            REPO_ROOT / "experiments" / "results" / "concept_task_relationships.json"
        ),
        "zenodo_audit": _load_json_if_exists(
            REPO_ROOT / "runs" / "validation" / "zenodo_extractor_audit" / "summary.json"
        ),
        "figures": _list_available_figures(REPO_ROOT / "assets"),
    }

    records_index = [
        {
            "dataset": rec["dataset"],
            "idx": rec["idx"],
            "record_id": rec["record_id"],
            "age": rec["age"],
            "sex_is_male": rec["sex_is_male"],
            "age_bin": rec["age_bin"],
            "is_clean": rec["is_clean"],
            "superclasses": rec["superclasses"],
        }
        for rec in records_out
    ]
    manifest = {
        "format": "sharded_v1",
        "datasets": datasets_meta,
        "models": models_meta,
        "best_models": compute_best_models(models_meta, summary_json),
        "records_index": records_index,
    }

    # 3. Write sharded explorer/vercel/ outputs cleanly
    static_out = out_dir / "static"
    if static_out.exists():
        shutil.rmtree(static_out)
    static_out.mkdir(parents=True, exist_ok=True)

    for fname in ("d3.v7.min.js", "styles.css", "main.js"):
        src_f = EXPLORER_DIR / "static" / fname
        if not src_f.exists():
            raise FileNotFoundError(f"Required static frontend asset not found: {src_f}")
        shutil.copy2(src_f, static_out / fname)

    _write_json_shards(static_out, manifest, benchmarks, records_out, compress=False)

    assets_src = REPO_ROOT / "assets"
    assets_out = out_dir / "assets"
    if assets_out.exists():
        shutil.rmtree(assets_out)
    if assets_src.is_dir():
        assets_out.mkdir(parents=True, exist_ok=True)
        for png_path in sorted(assets_src.glob("*.png")):
            shutil.copy2(png_path, assets_out / png_path.name)

    if (EXPLORER_DIR / "index.html").exists():
        _rewrite_static_html(EXPLORER_DIR / "index.html", out_dir / "index.html")

    vercel_cfg = {
        "$schema": "https://openapi.vercel.sh/vercel.json",
        "cleanUrls": True,
        "headers": [
            {
                "source": "/static/records/(.*)",
                "headers": [{"key": "Cache-Control", "value": "public, max-age=3600, stale-while-revalidate=86400"}],
            },
            {
                "source": "/assets/(.*)",
                "headers": [{"key": "Cache-Control", "value": "public, max-age=86400, stale-while-revalidate=604800"}],
            },
            {
                "source": "/static/(.*)",
                "headers": [{"key": "Cache-Control", "value": "public, max-age=3600, stale-while-revalidate=86400"}],
            },
            {
                "source": "/static/d3.v7.min.js",
                "headers": [{"key": "Cache-Control", "value": "public, max-age=31536000, immutable"}],
            },
        ],
    }
    (out_dir / "vercel.json").write_text(json.dumps(vercel_cfg, indent=2) + "\n", encoding="utf-8")

    manifest_kb = (static_out / "manifest.json").stat().st_size / 1024.0
    first_rec_kb = (
        static_out / "records" / str(records_out[0]["dataset"]) / f"{int(records_out[0]['idx'])}.json"
    ).stat().st_size / 1024.0
    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    total_mb = total_bytes / (1024.0 * 1024.0)
    print(
        f"\nBuilt sharded {out_dir} in {time.perf_counter() - t0:.1f}s | "
        f"{len(records_out)} records across {len(datasets_meta)} datasets, "
        f"{len(models_meta)} models | manifest={manifest_kb:.1f} KB, 1st record={first_rec_kb:.1f} KB | "
        f"Total size: {total_mb:.2f} MB"
    )
    assert total_mb < 50.0, f"Vercel bundle exceeded 50 MB limit: {total_mb:.2f} MB"

    # 4. Optional gzipped precalculated snapshot for zero-PyTorch FastAPI / Docker deployments
    if precalc_dir is not None:
        if precalc_dir.exists():
            shutil.rmtree(precalc_dir)
        precalc_dir.mkdir(parents=True, exist_ok=True)
        precalc_bytes = _write_json_shards(precalc_dir, manifest, benchmarks, records_out, compress=True)
        precalc_mb = precalc_bytes / (1024.0 * 1024.0)
        print(f"Built gzipped precalc store at {precalc_dir} | Total size: {precalc_mb:.2f} MB")
        assert precalc_mb < 15.0, f"Precalc store exceeded 15 MB sanity cap: {precalc_mb:.2f} MB"

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build sharded static Vercel Explorer bundle (< 50 MB) and optional precalc store.")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--cache-dir-500hz", type=Path, default=None)
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "explorer" / "vercel")
    parser.add_argument("--precalc-dir", type=Path, default=None)
    parser.add_argument("--reuse-precalc", type=Path, default=None, help="Reuse unchanged models & predictions from an existing precalc/vercel dir.")
    parser.add_argument("--n-ptbxl", type=int, default=24)
    parser.add_argument("--n-ood", type=int, default=8)
    args = parser.parse_args()

    build_vercel_bundle(
        cache_dir=args.cache_dir,
        cache_dir_500hz=args.cache_dir_500hz,
        runs_dir=args.runs_dir,
        out_dir=args.out_dir,
        n_ptbxl=args.n_ptbxl,
        n_ood=args.n_ood,
        precalc_dir=args.precalc_dir,
        reuse_precalc=args.reuse_precalc,
    )


if __name__ == "__main__":
    main()
