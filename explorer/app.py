"""FastAPI backend for the 12-Lead ECG Age & Sex CBM/CEM Explorer."""
from __future__ import annotations

import gzip
import json
import logging
import math
import os
import sys
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.concepts.counterfactuals import (  # noqa: E402
    PRESET_BY_ID,
    compute_numpy_concept_weights,
    eval_numpy_head,
    make_numpy_head_evaluator,
    make_torch_head_evaluator,
    solve_counterfactual,
)
from src.concepts.interventions import _WAVE_DEPENDENTS, apply_intervention  # noqa: E402
from src.concepts.schema import CANONICAL_42, ConceptNormalizer, ConceptSchema, get_schema  # noqa: E402
from src.utils import CANONICAL_LEADS, SUPERCLASS_NAMES, AgeNormalizer  # noqa: E402

try:
    import yaml  # type: ignore[import-untyped]
except ImportError:
    yaml = None  # type: ignore[assignment]

try:
    import h5py  # type: ignore[import-untyped]
    import torch
    from src.evaluate import load_checkpoint_model  # noqa: E402
    from src.models.cbm import ECGModel  # noqa: E402

    _HAS_LIVE_DEPS = True
except ImportError:
    h5py = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    load_checkpoint_model = None  # type: ignore[assignment]
    ECGModel = Any  # type: ignore[misc,assignment]
    _HAS_LIVE_DEPS = False

if TYPE_CHECKING:
    import h5py as _h5py_t
    import torch as _torch_t
    from src.models.cbm import ECGModel as _ECGModel_t

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

EXPLORER_DIR = Path(__file__).resolve().parent
STATIC_DIR = EXPLORER_DIR / "static"
INDEX_PATH = EXPLORER_DIR / "index.html"
ASSETS_DIR = REPO_ROOT / "assets"

PUBLICATION_FIGURES: List[Dict[str, str]] = [
    {
        "filename": "cohort_demographics_overview.png",
        "title": "Cohort Demographics Overview (138,338 ECGs)",
        "category": "Cohorts & Splits",
        "caption": "Age distributions, sex balance, and 0_clean quality stratification across PTB-XL (Folds 1–10) and zero-shot OOD cohorts (Georgia, Chapman-Shaoxing, CODE-15%).",
    },
    {
        "filename": "benchmark_ptbxl.png",
        "title": "PTB-XL Fold-10 Benchmark (Age MAE & Sex AUROC)",
        "category": "Benchmarks",
        "caption": "Fold-10 ECG-Age MAE and Sex AUROC across minimal (12), minimal_subset (12), and rich (38) concept bottlenecks and all 6 model families.",
    },
    {
        "filename": "pareto_interpretability_vs_accuracy.png",
        "title": "Interpretability vs. Accuracy Pareto Frontier",
        "category": "Benchmarks",
        "caption": "Trade-off between Age/Sex accuracy, concept fidelity (r_c), and Excess Leakage Δ across Independent, Sequential, Joint CBM, CEM, Multi-Task, and Black-Box.",
    },
    {
        "filename": "ood_generalization.png",
        "title": "Zero-Shot OOD Generalization (117,857 ECGs)",
        "category": "OOD Validation",
        "caption": "Zero-shot Age MAE and Sex AUROC across Georgia (8,770), Chapman-Shaoxing (29,336), and CODE-15% (79,751) without OOD fine-tuning.",
    },
    {
        "filename": "ood_cohort_heatmap.png",
        "title": "All-Run OOD Cohort Performance Heatmap",
        "category": "OOD Validation",
        "caption": "Per-cohort Age MAE and Sex AUROC matrix across all 33 models on PTB-XL Fold 10 and the three external cohorts.",
    },
    {
        "filename": "comparison_100hz_vs_500hz.png",
        "title": "Paired 100 Hz vs. Native 500 Hz Comparison",
        "category": "Resolution (500 Hz)",
        "caption": "Paired Fold-10, OOD, and concept fidelity gains from native 500 Hz (T = 5000) waveforms across 9 matched model pairs.",
    },
    {
        "filename": "concept_fidelity_heatmap.png",
        "title": "38-Concept Per-Concept Fidelity Heatmap",
        "category": "Concept Fidelity",
        "caption": "Per-concept Pearson r / F1 / circular accuracy across all 38 rich heartbeat biomarkers and training regimes.",
    },
    {
        "filename": "intervention_curves.png",
        "title": "Test-Time Concept Intervention Curves",
        "category": "Interventions",
        "caption": "Oracle GT concept intervention trajectories (k = 0 → K) for Age MAE and Sex AUROC across Independent, Sequential, Joint CBM, and CEM.",
    },
    {
        "filename": "concept_attributions_age_vs_sex.png",
        "title": "Age vs. Sex Concept Attributions",
        "category": "Interpretability",
        "caption": "Learned linear TaskHead weights and counterfactual sensitivities comparing ECG-Age drivers vs. biological Sex drivers.",
    },
    {
        "filename": "ecg_age_gap_superclasses.png",
        "title": "ECG-Age Gap (Δ_age) Across Diagnostic Superclasses",
        "category": "Clinical Gap",
        "caption": "Mean ECG-Age gap (ŷ − y) stratified by PTB-XL diagnostic superclass (NORM, MI, STTC, CD, HYP) across model families.",
    },
    {
        "filename": "leakage_and_uncertainty_overview.png",
        "title": "Leakage Probes & Uncertainty Calibration",
        "category": "Leakage & Calibration",
        "caption": "Excess Leakage Δ, CEM embedding residual gain, heteroscedastic + MC-Dropout 1σ/2σ coverage, and error-detection AUROC.",
    },
    {
        "filename": "single_vs_multitask_and_ood_concepts.png",
        "title": "Single- vs. Multi-Task & OOD Concept Transfer",
        "category": "OOD Validation",
        "caption": "Weight alignment between single-task and multi-task bottlenecks alongside zero-shot OOD concept Pearson r across cohorts.",
    },
    {
        "filename": "concept_task_specificity_map.png",
        "title": "Concept–Task Specificity Map & LOGO Ablation",
        "category": "Concept Relationships",
        "caption": "Age-dominant vs. Sex-dominant partial correlation quadrant, 7-group standalone power, and Leave-One-Group-Out (LOGO) drops.",
    },
    {
        "filename": "concept_cross_cohort_and_trajectories.png",
        "title": "Cross-Cohort Stability & Decade Trajectories",
        "category": "Concept Relationships",
        "caption": "Sex-stratified aging trajectories (mean & IQR) and cross-cohort effect-vector consistency across PTB-XL, Georgia, Chapman, and CODE-15%.",
    },
    {
        "filename": "concept_model_vs_physiology_alignment.png",
        "title": "Model vs. Physiology Alignment & 38×38 Collinearity",
        "category": "Concept Relationships",
        "caption": "Rank/cosine alignment of CBM weights against ground-truth linear physiology alongside the 38×38 concept collinearity structure.",
    },
]


def _list_available_figures(assets_dir: Path) -> List[Dict[str, str]]:
    if not assets_dir.exists():
        return []
    items: List[Dict[str, str]] = []
    for spec in PUBLICATION_FIGURES:
        if (assets_dir / spec["filename"]).exists():
            items.append({**spec, "url": f"assets/{spec['filename']}"})
    return items
DEVICE: Any = (
    torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if (_HAS_LIVE_DEPS and torch is not None)
    else "cpu-precalc"
)

CANONICAL_NAMES: Tuple[str, ...] = tuple(s.name for s in CANONICAL_42)
CANONICAL_INDEX: Dict[str, int] = {name: i for i, name in enumerate(CANONICAL_NAMES)}
CANONICAL_NAME_SET = set(CANONICAL_NAMES)

DATASET_META: Dict[str, Tuple[str, bool]] = {
    "ptbxl_test": ("PTB-XL Fold 10 (Test)", False),
    "ood_georgia_ecg": ("Georgia 12-Lead ECG (OOD)", True),
    "ood_chapman_shaoxing": ("Chapman-Shaoxing (OOD)", True),
    "ood_code15": ("CODE-15% (OOD)", True),
}
DATASET_ORDER: Tuple[str, ...] = tuple(DATASET_META.keys())

CONCEPT_SET_RANK = {"rich": 0, "minimal_subset": 1, "minimal": 2}
MODEL_TYPE_RANK = {"cbm_independent": 0, "cbm_sequential": 1, "cem": 2, "cbm_joint": 3, "multitask": 4, "blackbox": 5}
_LEGACY_MODEL_ALIASES = {"cbm_detached": "cbm_sequential"}


def _canon_model_type(mtype: Optional[str]) -> Optional[str]:
    if mtype is None:
        return None
    return _LEGACY_MODEL_ALIASES.get(str(mtype), str(mtype))
TASK_RANK = {"both": 0, "age": 1, "sex": 2}

MAX_MODEL_CACHE = max(1, int(os.environ.get("ECG_MODEL_CACHE_SIZE", "8")))
MAX_RECORD_CACHE = max(8, int(os.environ.get("ECG_RECORD_CACHE_SIZE", "64")))
MAX_RESPONSE_CACHE = max(16, int(os.environ.get("ECG_RESPONSE_CACHE_SIZE", "128")))


def _resolve_env_path(*env_keys: str) -> Optional[Path]:
    for env_key in env_keys:
        raw = os.environ.get(env_key, "").strip()
        if raw:
            p = Path(raw)
            return p if p.is_absolute() else (REPO_ROOT / p)
    return None


def _detect_cache_dir() -> Path:
    override = _resolve_env_path("ECG_CACHE_DIR", "CACHE_DIR")
    if override is not None:
        return override
    full_dir = REPO_ROOT / "data" / "cache" / "full"
    if (full_dir / "ptbxl_test.h5").exists():
        return full_dir
    return REPO_ROOT / "data" / "cache" / "dev"


def _detect_cache_dir_500hz(base_cache_dir: Path) -> Optional[Path]:
    override = _resolve_env_path("ECG_CACHE_DIR_500HZ", "CACHE_DIR_500HZ")
    if override is not None:
        return override
    sibling = base_cache_dir.parent / f"{base_cache_dir.name}_500hz"
    if (sibling / "ptbxl_test.h5").exists():
        return sibling
    return None


def _detect_runs_dir() -> Path:
    override = _resolve_env_path("ECG_RUNS_DIR", "RUNS_DIR")
    if override is not None:
        return override
    full_dir = REPO_ROOT / "runs" / "full"
    if full_dir.exists() and any(full_dir.glob("*/best_model.pt")):
        return full_dir
    return REPO_ROOT / "runs"


def _has_valid_precalc(path: Optional[Path]) -> bool:
    if path is None or not path.exists():
        return False
    return (path / "manifest.json.gz").exists() or (path / "manifest.json").exists()


def _detect_precalc_dir() -> Optional[Path]:
    override = _resolve_env_path("ECG_PRECALC_DIR", "PRECALC_DIR", "EXPLORER_PRECALC_DIR")
    if override is not None:
        return override
    for cand in (EXPLORER_DIR / "precalc", EXPLORER_DIR / "vercel" / "static"):
        if _has_valid_precalc(cand):
            return cand
    return EXPLORER_DIR / "precalc"


CACHE_DIR: Path = _detect_cache_dir()
CACHE_DIR_500HZ: Optional[Path] = _detect_cache_dir_500hz(CACHE_DIR)
RUNS_DIR: Path = _detect_runs_dir()
PRECALC_DIR: Optional[Path] = _detect_precalc_dir()
EXPLORER_MODE: str = (os.environ.get("ECG_EXPLORER_MODE") or os.environ.get("EXPLORER_MODE") or "auto").strip().lower()


def _resolve_is_precalc_mode() -> bool:
    if EXPLORER_MODE == "precalc":
        return True
    if EXPLORER_MODE == "live":
        return False
    has_live_files = (
        _HAS_LIVE_DEPS
        and (CACHE_DIR / "ptbxl_test.h5").exists()
        and RUNS_DIR.exists()
        and any(RUNS_DIR.glob("*/best_model.pt"))
    )
    if has_live_files:
        return False
    if _has_valid_precalc(PRECALC_DIR):
        return True
    return not _HAS_LIVE_DEPS


IS_PRECALC_MODE: bool = _resolve_is_precalc_mode()

_INFER_CACHE: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()
_CF_CACHE: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()
_RESPONSE_CACHE_LOCK = threading.Lock()


def _maybe_no_grad():
    if _HAS_LIVE_DEPS and torch is not None:
        return torch.no_grad()
    return lambda fn: fn


def _safe_float(val: Any, default: float = 0.0) -> float:
    f = float(val)
    return f if math.isfinite(f) else default


def _decode_str(val: Any) -> str:
    return val.decode("utf-8") if isinstance(val, (bytes, np.bytes_)) else str(val)


@dataclass
class _DatasetHandle:
    dataset_id: str
    path: Path
    label: str
    is_ood: bool
    n_records: int
    age: np.ndarray
    age_bin: np.ndarray
    sex_is_male: np.ndarray
    is_clean: np.ndarray
    superclass_mask: np.ndarray
    record_id: List[str]
    superclasses: List[List[str]]
    lock: threading.Lock = field(default_factory=threading.Lock)
    h5_file: Optional[h5py.File] = None

    def read_record_arrays(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if idx < 0 or idx >= self.n_records:
            raise HTTPException(
                status_code=404,
                detail=f"Record index {idx} out of range for dataset '{self.dataset_id}' (n={self.n_records})",
            )
        with self.lock:
            if self.h5_file is None:
                self.h5_file = h5py.File(self.path, "r")
            # Preserve calibrated physical mV amplitudes (no per-record z-normalization)
            sig = self.h5_file["signals"][idx].astype(np.float32)
            c_raw = self.h5_file["concepts_raw"][idx].astype(np.float32)
            c_mask = self.h5_file["concept_mask"][idx].astype(np.float32)
        return sig, c_raw, c_mask


_DATASET_CACHE: Dict[Tuple[str, str], _DatasetHandle] = {}
_DATASET_LOCK = threading.Lock()
_H5_500_CACHE: Dict[Tuple[str, str], Tuple[threading.Lock, h5py.File]] = {}
_H5_500_LOCK = threading.Lock()
_RECORD_CACHE: "OrderedDict[Tuple[str, str, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]" = OrderedDict()
_RECORD_LOCK = threading.Lock()

_MODEL_CACHE: "OrderedDict[Tuple[str, str], Tuple[ECGModel, dict, ConceptNormalizer, AgeNormalizer]]" = OrderedDict()
_MODEL_LOCK = threading.Lock()


def _available_dataset_ids() -> List[str]:
    if not CACHE_DIR.exists():
        return []
    found: List[str] = []
    for ds_id in DATASET_ORDER:
        if (CACHE_DIR / f"{ds_id}.h5").exists():
            found.append(ds_id)
    for p in sorted(CACHE_DIR.glob("ood_*.h5")):
        ds_id = p.stem
        if ds_id not in found:
            found.append(ds_id)
    return found


def _get_dataset(dataset_id: str) -> _DatasetHandle:
    ds_id = dataset_id.strip()
    allowed = _available_dataset_ids()
    if (
        not ds_id
        or "/" in ds_id
        or "\\" in ds_id
        or ".." in ds_id
        or ds_id not in allowed
    ):
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{ds_id}' not found. Available: {allowed}",
        )
    h5_path = CACHE_DIR / f"{ds_id}.h5"
    if not h5_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{ds_id}' not found. Available: {allowed}",
        )
    key = (str(CACHE_DIR), ds_id)
    with _DATASET_LOCK:
        handle = _DATASET_CACHE.get(key)
        if handle is not None:
            return handle

        label, is_ood = DATASET_META.get(ds_id, (ds_id, ds_id.startswith("ood_")))
        with h5py.File(h5_path, "r") as f:
            age = f["age"][:].astype(np.float32)
            age_bin = f["age_bin"][:].astype(np.int64)
            sex_is_male = np.round(f["sex"][:].astype(np.float32)).astype(np.int64)
            is_clean = f["is_clean"][:].astype(np.int64)
            superclass_mask = f["superclass_mask"][:].astype(np.uint8)
            record_id = [_decode_str(x) for x in f["record_id"][:]]

        sc_lists: List[List[str]] = [
            [SUPERCLASS_NAMES[j] for j in range(len(SUPERCLASS_NAMES)) if superclass_mask[i, j] > 0]
            for i in range(len(age))
        ]
        handle = _DatasetHandle(
            dataset_id=ds_id,
            path=h5_path,
            label=label,
            is_ood=is_ood,
            n_records=int(len(age)),
            age=age,
            age_bin=age_bin,
            sex_is_male=sex_is_male,
            is_clean=is_clean,
            superclass_mask=superclass_mask,
            record_id=record_id,
            superclasses=sc_lists,
        )
        _DATASET_CACHE[key] = handle
        return handle


def _load_record_arrays(dataset_id: str, idx: int) -> Tuple[_DatasetHandle, np.ndarray, np.ndarray, np.ndarray]:
    ds = _get_dataset(dataset_id)
    rkey = (str(CACHE_DIR), ds.dataset_id, idx)
    with _RECORD_LOCK:
        cached = _RECORD_CACHE.get(rkey)
        if cached is not None:
            _RECORD_CACHE.move_to_end(rkey)
            return ds, cached[0], cached[1], cached[2]

    arrays = ds.read_record_arrays(idx)
    with _RECORD_LOCK:
        _RECORD_CACHE[rkey] = arrays
        _RECORD_CACHE.move_to_end(rkey)
        while len(_RECORD_CACHE) > MAX_RECORD_CACHE:
            _RECORD_CACHE.popitem(last=False)
    return ds, arrays[0], arrays[1], arrays[2]


def _load_signal_for_model(
    ds: _DatasetHandle,
    idx: int,
    base_sig_100: np.ndarray,
    input_sr: int,
) -> np.ndarray:
    """Return `(12, 1000)` or `(12, 5000)` calibrated-mV waveform matching `model.input_sr`."""
    if int(input_sr) != 500:
        return base_sig_100
    cache_500 = CACHE_DIR_500HZ or _detect_cache_dir_500hz(CACHE_DIR)
    if cache_500 is None:
        raise HTTPException(
            status_code=503,
            detail="500 Hz model selected but no 500 Hz cache directory (ECG_CACHE_DIR_500HZ) is available.",
        )
    h5_500 = cache_500 / f"{ds.dataset_id}.h5"
    if not h5_500.exists():
        raise HTTPException(
            status_code=503,
            detail=f"500 Hz signal cache file not found for dataset '{ds.dataset_id}'.",
        )
    key = (str(cache_500), ds.dataset_id)
    with _H5_500_LOCK:
        entry = _H5_500_CACHE.get(key)
        if entry is None:
            entry = (threading.Lock(), h5py.File(h5_500, "r"))
            _H5_500_CACHE[key] = entry
    flk, fh5 = entry
    with flk:
        n_500 = int(fh5["record_id"].shape[0])
        if idx < 0 or idx >= n_500:
            raise HTTPException(
                status_code=404,
                detail=f"Record index {idx} out of range for 500 Hz cache '{ds.dataset_id}' (n={n_500}).",
            )
        rec_id_500 = _decode_str(fh5["record_id"][idx])
        if rec_id_500 != ds.record_id[idx]:
            raise HTTPException(
                status_code=500,
                detail=f"Record ID mismatch between 100 Hz and 500 Hz caches at idx={idx}.",
            )
        return fh5["signals"][idx].astype(np.float32)


def _read_model_metadata(rdir: Path) -> Dict[str, Any]:
    cfg_path = rdir / "config.yaml"
    if yaml is not None and cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text()) or {}
        concept_set = str(cfg.get("concepts", {}).get("concept_set", "rich"))
        model_type = str(_canon_model_type(cfg.get("model", {}).get("type", "cbm_sequential")))
        task = str(cfg.get("training", {}).get("task", "both"))
        age_bins = bool(cfg.get("training", {}).get("age_bins", True) and task in {"age", "both"})
        input_sr = int(cfg.get("model", {}).get("input_sr", cfg.get("data", {}).get("sampling_rate", 100)))
        return {
            "run_name": rdir.name,
            "concept_set": concept_set,
            "model_type": model_type,
            "input_sr": input_sr,
            "task": task,
            "age_bins": age_bins,
        }

    hist_path = rdir / "train_history.json"
    if hist_path.exists():
        hist = json.loads(hist_path.read_text())
        task = str(hist.get("task", "both"))
        return {
            "run_name": rdir.name,
            "concept_set": str(hist.get("concept_set", "rich")),
            "model_type": str(_canon_model_type(hist.get("model_type", "cbm_sequential"))),
            "input_sr": int(hist.get("input_sr", 100)),
            "task": task,
            "age_bins": bool(hist.get("age_bins", True) and task in {"age", "both"}),
        }

    ckpt = torch.load(rdir / "best_model.pt", map_location="cpu", weights_only=False)
    task = str(ckpt.get("task", "both"))
    return {
        "run_name": rdir.name,
        "concept_set": str(ckpt.get("concept_set", "rich")),
        "model_type": str(_canon_model_type(ckpt.get("model_type", "cbm_sequential"))),
        "input_sr": int(ckpt.get("input_sr", 100)),
        "task": task,
        "age_bins": bool(ckpt.get("age_bins", True) and task in {"age", "both"}),
    }


def _discover_models() -> List[Dict[str, Any]]:
    if not RUNS_DIR.exists():
        return []
    entries: List[Dict[str, Any]] = []
    for p in RUNS_DIR.iterdir():
        if p.is_dir() and (p / "best_model.pt").exists():
            try:
                entries.append(_read_model_metadata(p))
            except Exception as exc:
                logger.warning("Skipping invalid run directory %s: %s", p, exc)
    entries.sort(
        key=lambda m: (
            TASK_RANK.get(m["task"], 9),
            CONCEPT_SET_RANK.get(m["concept_set"], 9),
            MODEL_TYPE_RANK.get(m["model_type"], 9),
            int(m.get("input_sr", 100)),
            m["run_name"],
        )
    )
    return entries


def compute_best_models(
    models: List[Dict[str, Any]],
    summary: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Resolve top-performing models grouped by task (`both`, `age`, `sex`) from benchmark summary."""
    present = {m["run_name"]: m for m in models}
    if not present:
        return []

    runs_by_name: Dict[str, Dict[str, Any]] = {}
    if summary and isinstance(summary.get("runs"), list):
        for r in summary["runs"]:
            rname = r.get("run_name")
            if rname in present:
                runs_by_name[rname] = r

    # Fallback when summary.json does not cover loaded runs (e.g., dev smoke runs)
    if not runs_by_name:
        fallback: List[Dict[str, Any]] = []
        for tgroup in ("both", "age", "sex"):
            cands = [m for m in models if m["task"] == tgroup]
            if not cands:
                continue
            pick = cands[0]
            fallback.append(
                {
                    "id": f"{tgroup}_default",
                    "task_group": tgroup,
                    "title": f"Best {tgroup.upper()} ({pick['model_type']})",
                    "badge": pick["model_type"],
                    "run_name": pick["run_name"],
                    "model_type": pick["model_type"],
                    "input_sr": int(pick.get("input_sr", 100)),
                    "concept_set": pick["concept_set"],
                    "task": pick["task"],
                    "metric_summary": f"{pick['concept_set']} · {pick['model_type']} ({pick.get('input_sr', 100)}Hz)",
                    "detail": "Selected from available checkpoints (no summary.json entry).",
                    "is_interpretable": pick["model_type"] in {"cbm_independent", "cbm_sequential", "cbm_joint", "cem"},
                }
            )
        return fallback

    def _age_mae(r: Dict[str, Any]) -> Optional[float]:
        v = ((r.get("ptbxl_test") or {}).get("age") or {}).get("mae")
        return float(v) if v is not None else None

    def _age_r2(r: Dict[str, Any]) -> Optional[float]:
        v = ((r.get("ptbxl_test") or {}).get("age") or {}).get("r2")
        return float(v) if v is not None else None

    def _sex_auc(r: Dict[str, Any]) -> Optional[float]:
        v = ((r.get("ptbxl_test") or {}).get("sex") or {}).get("auroc")
        return float(v) if v is not None else None

    def _sex_ece(r: Dict[str, Any]) -> Optional[float]:
        v = ((r.get("ptbxl_test") or {}).get("sex") or {}).get("ece")
        return float(v) if v is not None else None

    def _con_r(r: Dict[str, Any]) -> Optional[float]:
        v = ((r.get("ptbxl_test") or {}).get("concepts") or {}).get("continuous_r")
        return float(v) if v is not None else None

    def _ood_age(r: Dict[str, Any]) -> Optional[float]:
        v = ((r.get("ood") or {}).get("macro_avg") or {}).get("age_mae")
        return float(v) if v is not None else None

    def _ood_auc(r: Dict[str, Any]) -> Optional[float]:
        v = ((r.get("ood") or {}).get("macro_avg") or {}).get("sex_auroc")
        return float(v) if v is not None else None

    def _chapman_auc(r: Dict[str, Any]) -> Optional[float]:
        v = (((((r.get("ood") or {}).get("cohorts") or {}).get("chapman_shaoxing") or {}).get("sex") or {}).get("auroc"))
        return float(v) if v is not None else None

    def _fmt(val: Optional[float], spec: str, default: str = "—") -> str:
        if val is None or not math.isfinite(val):
            return default
        return format(val, spec)

    def _excess_str(r: Dict[str, Any]) -> str:
        exc = (r.get("ptbxl_test") or {}).get("excess_leakage") or {}
        da = exc.get("excess_age_mae_delta")
        ds = exc.get("excess_sex_auroc_delta")
        if da is not None and ds is not None:
            return f"Excess Δ {da:+.2f} yr / {ds:+.3f}"
        if da is not None:
            return f"Excess Δ {da:+.2f} yr"
        if ds is not None:
            return f"Excess Δ {ds:+.3f}"
        mtype = r.get("model_type")
        if mtype in {"blackbox", "multitask"}:
            return "Non-bottleneck model"
        return "Excess Δ unmeasured"

    def _make_entry(
        entry_id: str,
        tgroup: str,
        title: str,
        badge: str,
        run: Dict[str, Any],
        metric_summary: str,
        detail: str,
    ) -> Dict[str, Any]:
        m = present[run["run_name"]]
        return {
            "id": entry_id,
            "task_group": tgroup,
            "title": title,
            "badge": badge,
            "run_name": m["run_name"],
            "model_type": m["model_type"],
            "input_sr": int(m.get("input_sr", 100)),
            "concept_set": m["concept_set"],
            "task": m["task"],
            "metric_summary": metric_summary,
            "detail": detail,
            "is_interpretable": m["model_type"] in {"cbm_independent", "cbm_sequential", "cbm_joint", "cem"},
        }

    all_runs = list(runs_by_name.values())
    out: List[Dict[str, Any]] = []

    # ── 1. Task: BOTH (Age + Sex) ───────────────────────────────────────────
    both_runs = [r for r in all_runs if r.get("task") == "both" and _age_mae(r) is not None and _sex_auc(r) is not None]
    if both_runs:
        min_mae = min(_age_mae(r) for r in both_runs)  # type: ignore[type-var]
        max_auc = max(_sex_auc(r) for r in both_runs)  # type: ignore[type-var]

        def _both_score(r: Dict[str, Any]) -> float:
            mae = _age_mae(r)
            auc = _sex_auc(r)
            mae_v = mae if mae is not None else 99.0
            auc_v = auc if auc is not None else 0.0
            return (mae_v / max(min_mae, 1e-6) - 1.0) + (max_auc - auc_v) * 5.0

        cem_both = [r for r in both_runs if r.get("model_type") == "cem"]
        if cem_both:
            best_cem = min(cem_both, key=_both_score)
            out.append(
                _make_entry(
                    "both_cem",
                    "both",
                    "Best CEM (Both)",
                    "Top Balanced",
                    best_cem,
                    f"MAE {_fmt(_age_mae(best_cem), '.2f')} yr · AUC {_fmt(_sex_auc(best_cem), '.4f')}",
                    f"{present[best_cem['run_name']].get('input_sr', 100)} Hz · Concept r={_fmt(_con_r(best_cem), '.3f')} · OOD {_fmt(_ood_age(best_cem), '.2f')} yr / {_fmt(_ood_auc(best_cem), '.4f')}",
                )
            )
            cem_500 = [r for r in cem_both if int(present[r["run_name"]].get("input_sr", 100)) == 500]
            if cem_500:
                best_c500 = min(cem_500, key=_both_score)
                if best_c500["run_name"] != best_cem["run_name"]:
                    out.append(
                        _make_entry(
                            "both_500hz_cem",
                            "both",
                            "Best 500 Hz CEM (Both)",
                            "500 Hz Native",
                            best_c500,
                            f"MAE {_fmt(_age_mae(best_c500), '.2f')} yr · AUC {_fmt(_sex_auc(best_c500), '.4f')}",
                            f"500 Hz · Concept r={_fmt(_con_r(best_c500), '.3f')} · OOD {_fmt(_ood_age(best_c500), '.2f')} yr / {_fmt(_ood_auc(best_c500), '.4f')}",
                        )
                    )
            used_names = {e["run_name"] for e in out}
            rich_cem = sorted(
                [r for r in cem_both if r.get("concept_set") == "rich" and r["run_name"] not in used_names],
                key=_both_score,
            )
            if rich_cem:
                rc = rich_cem[0]
                all_eces = [_sex_ece(r) for r in both_runs if _sex_ece(r) is not None]
                rc_ece = _sex_ece(rc)
                is_best_ece = bool(all_eces and rc_ece is not None and rc_ece <= min(all_eces) + 1e-6)
                out.append(
                    _make_entry(
                        "both_rich_cem",
                        "both",
                        "Best Rich (38) CEM",
                        "Best ECE" if is_best_ece else "38 Concepts",
                        rc,
                        f"MAE {_fmt(_age_mae(rc), '.2f')} yr · AUC {_fmt(_sex_auc(rc), '.4f')}",
                        f"ECE {_fmt(_sex_ece(rc), '.4f')} · Concept r={_fmt(_con_r(rc), '.3f')} · 38 concepts",
                    )
                )

        cbm_ind_both = [r for r in both_runs if r.get("model_type") == "cbm_independent"]
        if cbm_ind_both:
            best_ind = min(cbm_ind_both, key=_both_score)
            out.append(
                _make_entry(
                    "both_independent_cbm",
                    "both",
                    "Best Independent CBM",
                    "2-Stage GT-Trained",
                    best_ind,
                    f"MAE {_fmt(_age_mae(best_ind), '.2f')} yr · AUC {_fmt(_sex_auc(best_ind), '.4f')}",
                    f"Concept r={_fmt(_con_r(best_ind), '.3f')} · Stage 2 trained on GT concepts",
                )
            )

        cbm_seq_both = [r for r in both_runs if r.get("model_type") == "cbm_sequential"]
        if cbm_seq_both:
            best_seq = min(cbm_seq_both, key=_both_score)
            out.append(
                _make_entry(
                    "both_faithful_cbm",
                    "both",
                    "Best Sequential CBM",
                    "2-Stage Frozen",
                    best_seq,
                    f"MAE {_fmt(_age_mae(best_seq), '.2f')} yr · AUC {_fmt(_sex_auc(best_seq), '.4f')}",
                    f"Concept r={_fmt(_con_r(best_seq), '.3f')} · 2-stage linear bottleneck",
                )
            )

        bb_both = [r for r in both_runs if r.get("model_type") == "blackbox"]
        if bb_both:
            best_bb = min(bb_both, key=_both_score)
            out.append(
                _make_entry(
                    "both_blackbox",
                    "both",
                    "Black-Box Ceiling",
                    "Baseline",
                    best_bb,
                    f"MAE {_fmt(_age_mae(best_bb), '.2f')} yr · AUC {_fmt(_sex_auc(best_bb), '.4f')}",
                    f"R² {_fmt(_age_r2(best_bb), '.3f')} · OOD {_fmt(_ood_age(best_bb), '.2f')} yr / {_fmt(_ood_auc(best_bb), '.4f')}",
                )
            )

    # ── 2. Task: AGE ────────────────────────────────────────────────────────
    age_any = [r for r in all_runs if _age_mae(r) is not None]
    if age_any:
        best_age_all = min(age_any, key=lambda r: v if (v := _age_mae(r)) is not None else 999.0)
        out.append(
            _make_entry(
                "age_overall",
                "age",
                "Lowest Age MAE",
                "Overall Best",
                best_age_all,
                f"MAE {_fmt(_age_mae(best_age_all), '.2f')} yr · R² {_fmt(_age_r2(best_age_all), '.3f')}",
                f"{best_age_all['model_type']} ({best_age_all['concept_set']}) · {_excess_str(best_age_all)}",
            )
        )

    age_only = [r for r in all_runs if r.get("task") == "age" and _age_mae(r) is not None]
    for mtype, eid, title, badge in (
        ("blackbox", "age_dedicated_blackbox", "Dedicated Age Black-Box", "Single-Task"),
        ("cem", "age_dedicated_cem", "Dedicated Age CEM", "Single-Task CEM"),
        ("cbm_sequential", "age_dedicated_cbm", "Dedicated Age CBM", "Faithful CBM"),
    ):
        cands = [r for r in age_only if r.get("model_type") == mtype]
        if cands:
            pick = min(cands, key=lambda r: v if (v := _age_mae(r)) is not None else 999.0)
            extra = f" · Concept r={_fmt(_con_r(pick), '.3f')}" if _con_r(pick) is not None else ""
            out.append(
                _make_entry(
                    eid,
                    "age",
                    title,
                    badge,
                    pick,
                    f"MAE {_fmt(_age_mae(pick), '.2f')} yr · R² {_fmt(_age_r2(pick), '.3f')}",
                    f"OOD MAE {_fmt(_ood_age(pick), '.2f')} yr{extra}",
                )
            )

    # ── 3. Task: SEX ────────────────────────────────────────────────────────
    sex_any = [r for r in all_runs if _sex_auc(r) is not None]
    if sex_any:
        best_sex_all = max(sex_any, key=lambda r: v if (v := _sex_auc(r)) is not None else -1.0)
        out.append(
            _make_entry(
                "sex_overall",
                "sex",
                "Highest Sex AUROC",
                "Overall Best",
                best_sex_all,
                f"AUC {_fmt(_sex_auc(best_sex_all), '.4f')} · OOD {_fmt(_ood_auc(best_sex_all), '.4f')}",
                f"{best_sex_all['model_type']} ({best_sex_all['concept_set']}) · ECE {_fmt(_sex_ece(best_sex_all), '.4f')}",
            )
        )

    sex_only = [r for r in all_runs if r.get("task") == "sex" and _sex_auc(r) is not None]
    for mtype, eid, title, badge, key_fn in (
        ("blackbox", "sex_dedicated_blackbox", "Dedicated Sex Black-Box", "Single-Task", lambda r: v if (v := _sex_auc(r)) is not None else -1.0),
        (
            "cem",
            "sex_dedicated_ood_cem",
            "Dedicated Sex CEM (OOD)",
            "Single-Task OOD",
            lambda r: (
                v_ood if (v_ood := _ood_auc(r)) is not None else -1.0,
                v_id if (v_id := _sex_auc(r)) is not None else -1.0,
            ),
        ),
        ("cbm_sequential", "sex_dedicated_cbm", "Dedicated Sex CBM", "Faithful CBM", lambda r: v if (v := _sex_auc(r)) is not None else -1.0),
    ):
        cands = [r for r in sex_only if r.get("model_type") == mtype]
        if cands:
            pick = max(cands, key=key_fn)
            chap = _chapman_auc(pick)
            chap_str = f" · Chapman {_fmt(chap, '.4f')}" if chap is not None else ""
            extra = f" · Concept r={_fmt(_con_r(pick), '.3f')}" if _con_r(pick) is not None else ""
            out.append(
                _make_entry(
                    eid,
                    "sex",
                    title,
                    badge,
                    pick,
                    f"AUC {_fmt(_sex_auc(pick), '.4f')} · OOD {_fmt(_ood_auc(pick), '.4f')}",
                    f"ECE {_fmt(_sex_ece(pick), '.4f')}{chap_str}{extra}",
                )
            )

    return out


def _resolve_model_entry(
    run_name: Optional[str],
    concept_set: Optional[str],
    model_type: Optional[str],
) -> Dict[str, Any]:
    models = _discover_models()
    if not models:
        raise HTTPException(status_code=503, detail=f"No trained checkpoints found in {RUNS_DIR}")

    if run_name:
        for m in models:
            if m["run_name"] == run_name:
                return m
        raise HTTPException(
            status_code=404,
            detail=f"Model run '{run_name}' not found. Available: {[m['run_name'] for m in models]}",
        )

    filtered = models
    if concept_set:
        filtered = [m for m in filtered if m["concept_set"] == concept_set]
    if model_type:
        m_canon = _canon_model_type(model_type)
        filtered = [m for m in filtered if m["model_type"] == m_canon]

    if not filtered:
        raise HTTPException(
            status_code=404,
            detail=f"No model matching concept_set={concept_set!r}, model_type={model_type!r} in {RUNS_DIR}",
        )
    return filtered[0]


def _get_loaded_model(
    run_name: Optional[str] = None,
    concept_set: Optional[str] = None,
    model_type: Optional[str] = None,
) -> Tuple[str, ECGModel, dict, ConceptNormalizer, AgeNormalizer]:
    meta = _resolve_model_entry(run_name, concept_set, model_type)
    rname = meta["run_name"]
    key = (str(RUNS_DIR), rname)
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            _MODEL_CACHE.move_to_end(key)
            model, cfg, norm, age_stats = cached
            return rname, model, cfg, norm, age_stats

        model, cfg, norm, age_stats = load_checkpoint_model(RUNS_DIR / rname, DEVICE)
        _MODEL_CACHE[key] = (model, cfg, norm, age_stats)
        _MODEL_CACHE.move_to_end(key)
        while len(_MODEL_CACHE) > MAX_MODEL_CACHE:
            _MODEL_CACHE.popitem(last=False)
        logger.info("Loaded checkpoint '%s' (%s/%s/%s) on %s", rname, model.model_type, model.schema.name, model.task, DEVICE)
        return rname, model, cfg, norm, age_stats


def _extract_concept_weights(
    model: ECGModel,
    age_stats: AgeNormalizer,
    det_out: Optional[Dict[str, torch.Tensor]] = None,
    c_act_override: Optional[np.ndarray] = None,
) -> Tuple[List[Optional[float]], List[Optional[float]]]:
    K = model.schema.num_concepts
    age_w: List[Optional[float]] = [None] * K
    sex_w: List[Optional[float]] = [None] * K

    if model.model_type in {"cbm_independent", "cbm_sequential", "cbm_joint"}:
        c_vec = (
            c_act_override
            if c_act_override is not None
            else (det_out["c_act"][0].detach().float().cpu().numpy() if det_out is not None and "c_act" in det_out else None)
        )

        def _linear_weights(head_w: np.ndarray, scale: float) -> List[Optional[float]]:
            out_w: List[Optional[float]] = [None] * K
            pos = 0
            for k, spec in enumerate(model.schema.specs):
                if spec.kind == "angle_deg":
                    w_sin = float(head_w[pos])
                    w_cos = float(head_w[pos + 1])
                    theta = float(c_vec[k]) if c_vec is not None else 0.0
                    out_w[k] = float((w_sin * math.cos(theta) - w_cos * math.sin(theta)) * scale)
                    pos += 2
                else:
                    out_w[k] = float(head_w[pos] * scale)
                    pos += 1
            return out_w

        if model.task_head.age_head is not None:
            w = model.task_head.age_head.weight.detach().float().cpu().numpy()[0]
            age_w = _linear_weights(w, age_stats.std_)
        if model.task_head.sex_head is not None:
            w = model.task_head.sex_head.weight.detach().float().cpu().numpy()[0]
            sex_w = _linear_weights(w, 1.0)
    elif model.model_type == "cem":
        E = model.emb_size
        if (
            det_out is not None
            and "c_pos" in det_out
            and "c_neg" in det_out
            and model.cem_layer is not None
        ):
            c_pos = det_out["c_pos"][0].detach().float().cpu().numpy()
            c_neg = det_out["c_neg"][0].detach().float().cpu().numpy()
            w_cont = model.cem_layer.w_cont.detach().float().cpu().numpy()
            c_vec = (
                c_act_override
                if c_act_override is not None
                else det_out["c_act"][0].detach().float().cpu().numpy()
            )
            w_age_all = (
                model.task_head.age_head.weight.detach().float().cpu().numpy()[0]
                if model.task_head.age_head is not None
                else None
            )
            w_sex_all = (
                model.task_head.sex_head.weight.detach().float().cpu().numpy()[0]
                if model.task_head.sex_head is not None
                else None
            )
            for k, spec in enumerate(model.schema.specs):
                ck = float(c_vec[k])
                if spec.kind == "presence":
                    de_dc = c_pos[k] - c_neg[k]
                elif spec.kind == "angle_deg":
                    # Smooth circular CEM derivative w.r.t. theta (rad)
                    de_dc = -0.5 * math.sin(ck) * (c_pos[k] - c_neg[k]) + math.cos(ck) * w_cont[k]
                else:
                    c_clamped = max(-30.0, min(30.0, ck))
                    gate = 1.0 / (1.0 + math.exp(-c_clamped))
                    dgate = gate * (1.0 - gate)
                    de_dc = dgate * (c_pos[k] - c_neg[k]) + w_cont[k]
                s = k * E
                if w_age_all is not None:
                    age_w[k] = float(np.dot(w_age_all[s : s + E], de_dc) * age_stats.std_)
                if w_sex_all is not None:
                    sex_w[k] = float(np.dot(w_sex_all[s : s + E], de_dc))
        else:
            if model.task_head.age_head is not None:
                w = model.task_head.age_head.weight.detach().float().cpu()[0].view(K, E)
                norms = w.norm(p=2, dim=-1).numpy()
                age_w = [float(norms[k] * age_stats.std_) for k in range(K)]
            if model.task_head.sex_head is not None:
                w = model.task_head.sex_head.weight.detach().float().cpu()[0].view(K, E)
                norms = w.norm(p=2, dim=-1).numpy()
                sex_w = [float(norms[k]) for k in range(K)]

    return age_w, sex_w


def _build_infer_payload(
    run_name: str,
    model: ECGModel,
    norm: ConceptNormalizer,
    age_stats: AgeNormalizer,
    age_true: float,
    sex_true: int,
    c_gt_raw: np.ndarray,
    c_gt_mask: np.ndarray,
    c_gt_norm: np.ndarray,
    mc_out: Dict[str, torch.Tensor],
    det_out: Dict[str, torch.Tensor],
    override_c_act: Optional[np.ndarray] = None,
    override_c_raw: Optional[np.ndarray] = None,
    override_c_std: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    age_payload = None
    if "age_mu_norm" in det_out or "age_pred" in mc_out:
        if "age_mu_norm" in det_out:
            pred_yr = float(det_out["age_mu_norm"][0].item()) * age_stats.std_ + age_stats.mean_
            ale_std = math.sqrt(math.exp(float(det_out["age_logvar_norm"][0].item()))) * age_stats.std_
            epi_std = float(mc_out["age_epistemic_std"][0].item()) if "age_epistemic_std" in mc_out else 0.0
            tot_std = math.sqrt(ale_std ** 2 + epi_std ** 2)
            bin_probs = (
                [float(v) for v in torch.softmax(det_out["age_bin_logits"][0].float(), dim=-1).cpu().tolist()]
                if "age_bin_logits" in det_out
                else None
            )
        else:
            pred_yr = float(mc_out["age_pred"][0].item())
            ale_std = float(mc_out["age_aleatoric_std"][0].item())
            epi_std = float(mc_out["age_epistemic_std"][0].item())
            tot_std = float(mc_out["age_total_std"][0].item())
            bin_probs = (
                [float(v) for v in mc_out["age_bin_probs"][0].detach().cpu().tolist()]
                if "age_bin_probs" in mc_out
                else None
            )
        age_payload = {
            "pred": _safe_float(pred_yr),
            "aleatoric_std": _safe_float(ale_std),
            "epistemic_std": _safe_float(epi_std),
            "total_std": _safe_float(tot_std),
            "true": _safe_float(age_true),
            "delta_age": _safe_float(pred_yr - age_true),
            "bin_probs": bin_probs,
        }

    sex_payload = None
    if "sex_logit" in det_out or "sex_prob" in mc_out:
        if "sex_logit" in det_out:
            prob_male = float(torch.sigmoid(det_out["sex_logit"][0]).item())
            epi_s = float(mc_out["sex_epistemic_std"][0].item()) if "sex_epistemic_std" in mc_out else 0.0
        else:
            prob_male = float(mc_out["sex_prob"][0].item())
            epi_s = float(mc_out["sex_epistemic_std"][0].item())
        sex_payload = {
            "prob_male": _safe_float(prob_male, 0.5),
            "epistemic_std": _safe_float(epi_s),
            "true_is_male": int(sex_true),
        }

    schema = model.schema
    has_concepts = "c_act" in det_out
    if override_c_act is not None:
        c_act_np = override_c_act
    elif has_concepts:
        c_act_np = det_out["c_act"][0].detach().float().cpu().numpy()
    else:
        c_act_np = None

    concepts_list: List[Dict[str, Any]] = []
    if has_concepts or override_c_act is not None:
        age_weights, sex_weights = _extract_concept_weights(
            model, age_stats, det_out=det_out, c_act_override=c_act_np
        )

        if override_c_raw is not None:
            c_pred_raw_np = override_c_raw
        elif c_act_np is not None:
            c_pred_raw_np = norm.inverse_transform(c_act_np)
        else:
            c_pred_raw_np = None

        if override_c_std is not None:
            c_std_np = override_c_std
        elif "c_total_std" in mc_out:
            c_std_np = mc_out["c_total_std"][0].detach().float().cpu().numpy()
        else:
            c_std_np = None

        for k, spec in enumerate(schema.specs):
            concepts_list.append(
                {
                    "name": spec.name,
                    "kind": spec.kind,
                    "group": spec.group,
                    "unit": spec.unit,
                    "clamp_lo": float(spec.clamp_lo),
                    "clamp_hi": float(spec.clamp_hi),
                    "pred_raw": _safe_float(c_pred_raw_np[k]) if c_pred_raw_np is not None else None,
                    "pred_norm": _safe_float(c_act_np[k]) if c_act_np is not None else None,
                    "gt_raw": _safe_float(c_gt_raw[k]),
                    "gt_norm": _safe_float(c_gt_norm[k]),
                    "mask": _safe_float(c_gt_mask[k]),
                    "std_norm": _safe_float(c_std_np[k]) if c_std_np is not None else None,
                    "age_weight": age_weights[k],
                    "sex_weight": sex_weights[k],
                }
            )

    return {
        "run_name": run_name,
        "model_type": model.model_type,
        "input_sr": int(model.input_sr),
        "concept_set": schema.name,
        "task": model.task,
        "age": age_payload,
        "sex": sex_payload,
        "concepts": concepts_list,
    }


def _read_json_if_exists(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        logger.warning("Failed reading JSON %s: %s", path, exc)
        return None


def _parse_sex_filter(sex: str) -> Optional[int]:
    s = sex.strip().lower()
    if not s:
        return None
    if s in {"1", "m", "male"}:
        return 1
    if s in {"0", "f", "female"}:
        return 0
    return -1


# ─────────────────────────────────────────────────────────────────────────────
# Precalculated Store (Zero-PyTorch / Zero-HDF5 Runtime Backend)
# ─────────────────────────────────────────────────────────────────────────────


def _read_json_maybe_gz(base_no_ext: Path) -> Optional[Any]:
    gz_path = Path(f"{base_no_ext}.json.gz")
    if gz_path.exists():
        return json.loads(gzip.decompress(gz_path.read_bytes()).decode("utf-8"))
    raw_path = Path(f"{base_no_ext}.json")
    if raw_path.exists():
        return json.loads(raw_path.read_text(encoding="utf-8"))
    return None


class _PrecalcStore:
    """In-memory indexed reader + pure-NumPy head engine over sharded `.json[.gz]` snapshots."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.Lock()
        self._manifest: Optional[Dict[str, Any]] = None
        self._benchmarks: Optional[Dict[str, Any]] = None
        self._record_cache: "OrderedDict[Tuple[str, int], Dict[str, Any]]" = OrderedDict()
        self._schema_norm_cache: Dict[str, Tuple[ConceptSchema, ConceptNormalizer]] = {}

    def _ensure_manifest(self) -> Dict[str, Any]:
        with self._lock:
            if self._manifest is not None:
                return self._manifest
            manifest = _read_json_maybe_gz(self.root / "manifest")
            if manifest is None:
                raise HTTPException(
                    status_code=503,
                    detail=f"Precalculated manifest not found under {self.root}. Run explorer/build_vercel.py --precalc-dir ...",
                )
            self._manifest = manifest
            return manifest

    def available_dataset_ids(self) -> List[str]:
        mf = self._ensure_manifest()
        return [str(d["id"]) for d in (mf.get("datasets") or [])]

    def public_models(self) -> List[Dict[str, Any]]:
        mf = self._ensure_manifest()
        return [
            {
                "run_name": m["run_name"],
                "concept_set": m["concept_set"],
                "model_type": m["model_type"],
                "input_sr": int(m.get("input_sr", 100)),
                "task": m["task"],
                "age_bins": bool(m.get("age_bins", False)),
            }
            for m in (mf.get("models") or [])
        ]

    def datasets_payload(self) -> Dict[str, Any]:
        mf = self._ensure_manifest()
        return {
            "datasets": mf.get("datasets") or [],
            "models": self.public_models(),
            "best_models": mf.get("best_models") or [],
        }

    def benchmarks_payload(self) -> Dict[str, Any]:
        with self._lock:
            if self._benchmarks is not None:
                return self._benchmarks
        bm = _read_json_maybe_gz(self.root / "benchmarks")
        if bm is None:
            bm = {
                "summary": _read_json_if_exists(REPO_ROOT / "experiments" / "results" / "summary.json"),
                "concept_relationships": _read_json_if_exists(
                    REPO_ROOT / "experiments" / "results" / "concept_task_relationships.json"
                ),
                "zenodo_audit": None,
            }
        if not bm.get("figures"):
            bm = {**bm, "figures": _list_available_figures(ASSETS_DIR)}
        with self._lock:
            self._benchmarks = bm
        return bm

    def _validate_dataset_id(self, dataset: str) -> str:
        ds_id = dataset.strip()
        allowed = self.available_dataset_ids()
        if not ds_id or "/" in ds_id or "\\" in ds_id or ".." in ds_id or ds_id not in allowed:
            raise HTTPException(status_code=404, detail=f"Dataset '{ds_id}' not found. Available: {allowed}")
        return ds_id

    def resolve_model_meta(
        self,
        run_name: Optional[str],
        concept_set: Optional[str],
        model_type: Optional[str],
    ) -> Dict[str, Any]:
        mf = self._ensure_manifest()
        models = mf.get("models") or []
        if not models:
            raise HTTPException(status_code=503, detail=f"No models found in precalc manifest under {self.root}")
        if run_name:
            for m in models:
                if m["run_name"] == run_name:
                    return m
            raise HTTPException(
                status_code=404,
                detail=f"Model run '{run_name}' not found. Available: {[m['run_name'] for m in models]}",
            )
        filtered = models
        if concept_set:
            filtered = [m for m in filtered if m["concept_set"] == concept_set]
        if model_type:
            m_canon = _canon_model_type(model_type)
            filtered = [m for m in filtered if m["model_type"] == m_canon]
        if not filtered:
            raise HTTPException(
                status_code=404,
                detail=f"No model matching concept_set={concept_set!r}, model_type={model_type!r} in precalc manifest",
            )
        return filtered[0]

    def _schema_and_norm(self, mmeta: Dict[str, Any]) -> Tuple[ConceptSchema, ConceptNormalizer]:
        rname = str(mmeta["run_name"])
        with self._lock:
            cached = self._schema_norm_cache.get(rname)
            if cached is not None:
                return cached
        schema = get_schema(mmeta["concept_set"])
        norm = ConceptNormalizer.from_dict(mmeta["normalizer"])
        with self._lock:
            self._schema_norm_cache[rname] = (schema, norm)
        return schema, norm

    def list_records(
        self,
        dataset: str,
        superclass: str,
        sex: str,
        age_min: Optional[float],
        age_max: Optional[float],
        clean_only: bool,
        q: str,
        limit: int,
        offset: int,
    ) -> Dict[str, Any]:
        ds_id = self._validate_dataset_id(dataset)
        mf = self._ensure_manifest()
        entries = [r for r in (mf.get("records_index") or []) if r.get("dataset") == ds_id]

        sc_filter = superclass.strip().upper()
        if sc_filter:
            entries = [r for r in entries if sc_filter in (r.get("superclasses") or [])]

        sex_val = _parse_sex_filter(sex)
        if sex_val is not None:
            entries = [r for r in entries if int(r["sex_is_male"]) == sex_val]

        if age_min is not None:
            entries = [r for r in entries if float(r["age"]) >= float(age_min)]
        if age_max is not None:
            entries = [r for r in entries if float(r["age"]) <= float(age_max)]
        if clean_only:
            entries = [r for r in entries if int(r.get("is_clean", 1)) == 1]

        q_clean = q.strip().lower()
        if q_clean:
            entries = [
                r
                for r in entries
                if (
                    q_clean in str(r.get("record_id", "")).lower()
                    or q_clean == str(r.get("idx"))
                    or any(q_clean in sc.lower() for sc in (r.get("superclasses") or []))
                )
            ]

        total = len(entries)
        sliced = entries[offset : offset + limit] if limit > 0 else entries[offset:offset]
        return {
            "total": total,
            "records": [
                {
                    "idx": int(r["idx"]),
                    "record_id": str(r["record_id"]),
                    "age": _safe_float(r["age"]),
                    "sex_is_male": int(r["sex_is_male"]),
                    "age_bin": int(r["age_bin"]),
                    "is_clean": int(r.get("is_clean", 1)),
                    "superclasses": list(r.get("superclasses") or []),
                }
                for r in sliced
            ],
        }

    def load_record(self, dataset: str, idx: int) -> Dict[str, Any]:
        ds_id = self._validate_dataset_id(dataset)
        if idx < 0:
            raise HTTPException(status_code=404, detail=f"Invalid record index {idx}")
        key = (ds_id, int(idx))
        with self._lock:
            cached = self._record_cache.get(key)
            if cached is not None:
                self._record_cache.move_to_end(key)
                return cached
        rec = _read_json_maybe_gz(self.root / "records" / ds_id / str(int(idx)))
        if rec is None:
            raise HTTPException(
                status_code=404,
                detail=f"Record {ds_id}/{idx} not found in precalc store under {self.root}",
            )
        with self._lock:
            self._record_cache[key] = rec
            self._record_cache.move_to_end(key)
            while len(self._record_cache) > MAX_RECORD_CACHE:
                self._record_cache.popitem(last=False)
        return rec

    def get_record_payload(self, dataset: str, idx: int) -> Dict[str, Any]:
        rec = self.load_record(dataset, idx)
        raw42 = rec.get("concepts_raw_42") or [0.0] * len(CANONICAL_NAMES)
        msk42 = rec.get("concept_mask_42") or [0.0] * len(CANONICAL_NAMES)
        return {
            "dataset": rec["dataset"],
            "idx": int(rec["idx"]),
            "record_id": rec["record_id"],
            "fs": int(rec.get("fs", 100)),
            "leads": list(rec.get("leads") or CANONICAL_LEADS),
            "signal": rec["signal"],
            "age": _safe_float(rec["age"]),
            "sex_is_male": int(rec["sex_is_male"]),
            "age_bin": int(rec["age_bin"]),
            "is_clean": int(rec.get("is_clean", 1)),
            "superclasses": list(rec.get("superclasses") or []),
            "concepts_raw": {name: _safe_float(raw42[k]) for k, name in enumerate(CANONICAL_NAMES)},
            "concept_mask": {name: _safe_float(msk42[k]) for k, name in enumerate(CANONICAL_NAMES)},
        }

    def _build_infer_payload(
        self,
        mmeta: Dict[str, Any],
        rec: Dict[str, Any],
        pred_entry: Dict[str, Any],
        schema: ConceptSchema,
        norm: ConceptNormalizer,
        c_used: np.ndarray,
        is_baseline: bool,
        applied_raw: Optional[np.ndarray] = None,
        applied_mask: Optional[np.ndarray] = None,
        fwd_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        head_kind = (mmeta.get("head") or {}).get("kind")
        task = str(mmeta["task"])
        base_age = pred_entry.get("age")
        base_sex = pred_entry.get("sex")

        eval_res: Optional[Dict[str, Any]] = None
        if not is_baseline and head_kind in {"linear", "cem_linear"}:
            eval_res = eval_numpy_head(mmeta, pred_entry, c_used)

        age_payload = None
        if task in {"age", "both"} and base_age is not None:
            if is_baseline or eval_res is None:
                age_payload = dict(base_age)
            else:
                pred_yr = float(eval_res["age_pred"])
                ale_yr = float(eval_res["age_aleatoric_std"]) if eval_res.get("age_aleatoric_std") is not None else float(base_age["aleatoric_std"])
                age_true = float(rec["age"])
                age_payload = {
                    "pred": _safe_float(pred_yr),
                    "aleatoric_std": _safe_float(ale_yr),
                    "epistemic_std": 0.0,
                    "total_std": _safe_float(ale_yr),
                    "true": _safe_float(age_true),
                    "delta_age": _safe_float(pred_yr - age_true),
                    "bin_probs": eval_res.get("age_bin_probs") if eval_res.get("age_bin_probs") is not None else base_age.get("bin_probs"),
                }

        sex_payload = None
        if task in {"sex", "both"} and base_sex is not None:
            if is_baseline or eval_res is None:
                sex_payload = dict(base_sex)
            else:
                sex_payload = {
                    "prob_male": _safe_float(eval_res["sex_prob"], 0.5),
                    "epistemic_std": 0.0,
                    "true_is_male": int(rec["sex_is_male"]),
                }

        raw42 = rec.get("concepts_raw_42") or [0.0] * len(CANONICAL_NAMES)
        msk42 = rec.get("concept_mask_42") or [0.0] * len(CANONICAL_NAMES)
        c_act_base = np.asarray(pred_entry.get("c_act") or [], dtype=np.float32)
        c_std_base = pred_entry.get("c_total_std") or []
        has_concepts = (mmeta["model_type"] != "blackbox") and (len(c_act_base) > 0)

        concepts_list: List[Dict[str, Any]] = []
        if has_concepts:
            age_weights, sex_weights = compute_numpy_concept_weights(mmeta, pred_entry, c_used)
            std_mask = fwd_mask if fwd_mask is not None else applied_mask
            inv_raw = applied_raw if applied_raw is not None else norm.inverse_transform(c_used)
            for k, spec in enumerate(schema.specs):
                ci = CANONICAL_INDEX.get(spec.name)
                gt_raw = float(raw42[ci]) if ci is not None else 0.0
                gt_msk = float(msk42[ci]) if ci is not None else 0.0
                if gt_msk > 0.5:
                    gt_single = np.zeros(schema.num_concepts, dtype=np.float32)
                    gt_single[k] = gt_raw
                    gt_norm = float(norm.transform(gt_single, np.ones(schema.num_concepts, dtype=np.float32))[k])
                else:
                    gt_norm = 0.0

                act_norm = float(c_used[k])
                std_norm = 0.0 if (not is_baseline and std_mask is not None and float(std_mask[k]) > 0.5) else (
                    float(c_std_base[k]) if k < len(c_std_base) else 0.0
                )
                concepts_list.append(
                    {
                        "name": spec.name,
                        "kind": spec.kind,
                        "group": spec.group,
                        "unit": spec.unit,
                        "clamp_lo": float(spec.clamp_lo),
                        "clamp_hi": float(spec.clamp_hi),
                        "pred_raw": _safe_float(inv_raw[k]),
                        "pred_norm": _safe_float(act_norm),
                        "gt_raw": _safe_float(gt_raw),
                        "gt_norm": _safe_float(gt_norm),
                        "mask": _safe_float(gt_msk),
                        "std_norm": _safe_float(std_norm),
                        "age_weight": age_weights[k],
                        "sex_weight": sex_weights[k],
                    }
                )

        return {
            "run_name": mmeta["run_name"],
            "model_type": mmeta["model_type"],
            "input_sr": int(mmeta.get("input_sr", 100)),
            "concept_set": schema.name,
            "task": task,
            "age": age_payload,
            "sex": sex_payload,
            "concepts": concepts_list,
        }

    def infer(self, req: "InferRequest") -> Dict[str, Any]:
        mmeta = self.resolve_model_meta(req.run_name, req.concept_set, req.model_type)
        rec = self.load_record(req.dataset, req.idx)
        pred_entry = (rec.get("predictions") or {}).get(mmeta["run_name"])
        if pred_entry is None:
            raise HTTPException(
                status_code=404,
                detail=f"Precalculated prediction missing for {mmeta['run_name']} on {req.dataset}/{req.idx}",
            )
        schema, norm = self._schema_and_norm(mmeta)
        c_act = np.asarray(pred_entry.get("c_act") or [], dtype=np.float32)
        return self._build_infer_payload(mmeta, rec, pred_entry, schema, norm, c_act, is_baseline=True)

    def intervene(self, req: "InterveneRequest") -> Dict[str, Any]:
        for k in req.overrides_raw:
            if k not in CANONICAL_NAME_SET:
                raise HTTPException(status_code=400, detail=f"Unknown concept name '{k}'")

        mmeta = self.resolve_model_meta(req.run_name, req.concept_set, req.model_type)
        rec = self.load_record(req.dataset, req.idx)
        pred_entry = (rec.get("predictions") or {}).get(mmeta["run_name"])
        if pred_entry is None:
            raise HTTPException(
                status_code=404,
                detail=f"Precalculated prediction missing for {mmeta['run_name']} on {req.dataset}/{req.idx}",
            )
        schema, norm = self._schema_and_norm(mmeta)
        c_act = np.asarray(pred_entry.get("c_act") or [], dtype=np.float32)
        baseline = self._build_infer_payload(mmeta, rec, pred_entry, schema, norm, c_act, is_baseline=True)

        clean_overrides: Dict[str, float] = {}
        for k, v in req.overrides_raw.items():
            if v is None:
                continue
            fv = float(v)
            if not math.isfinite(fv):
                raise HTTPException(status_code=400, detail=f"Non-finite override value for '{k}'")
            if k in schema.names:
                clean_overrides[k] = fv

        if mmeta["model_type"] in {"blackbox", "multitask"}:
            return {
                "baseline": baseline,
                "intervened": baseline,
                "delta": {
                    "age_yr": 0.0 if baseline["age"] is not None else None,
                    "sex_prob_male": 0.0 if baseline["sex"] is not None else None,
                },
                "applied_raw": {},
                "applied_mask": {},
            }

        raw42 = rec.get("concepts_raw_42") or [0.0] * len(CANONICAL_NAMES)
        msk42 = rec.get("concept_mask_42") or [0.0] * len(CANONICAL_NAMES)
        c_gt_raw = np.array([float(raw42[CANONICAL_INDEX[s.name]]) for s in schema.specs], dtype=np.float32)
        c_gt_mask = np.array([float(msk42[CANONICAL_INDEX[s.name]]) for s in schema.specs], dtype=np.float32)

        if req.use_gt_all:
            base_raw = c_gt_raw.copy()
            base_mask = c_gt_mask.copy()
        else:
            base_raw = norm.inverse_transform(c_act)
            base_mask = np.ones(schema.num_concepts, dtype=np.float32)

        app_raw, app_mask = apply_intervention(
            values_raw=base_raw,
            mask=base_mask,
            overrides_raw=clean_overrides,
            schema=schema,
            preserve_coupling=req.preserve_coupling,
        )
        c_norm = norm.transform(app_raw, app_mask)
        fwd_mask = _compute_forward_intervention_mask(
            schema=schema,
            base_raw=base_raw,
            base_mask=base_mask,
            applied_raw=app_raw,
            applied_mask=app_mask,
            clean_overrides=clean_overrides,
            preserve_coupling=req.preserve_coupling,
            use_gt_all=req.use_gt_all,
        )
        c_used = np.where(fwd_mask > 0.5, c_norm, c_act).astype(np.float32)
        display_raw = np.where(fwd_mask > 0.5, app_raw, norm.inverse_transform(c_used)).astype(np.float32)

        intervened = self._build_infer_payload(
            mmeta,
            rec,
            pred_entry,
            schema,
            norm,
            c_used,
            is_baseline=False,
            applied_raw=display_raw,
            applied_mask=app_mask,
            fwd_mask=fwd_mask,
        )
        age_delta = (
            float(intervened["age"]["pred"] - baseline["age"]["pred"])
            if (baseline["age"] is not None and intervened["age"] is not None)
            else None
        )
        sex_delta = (
            float(intervened["sex"]["prob_male"] - baseline["sex"]["prob_male"])
            if (baseline["sex"] is not None and intervened["sex"] is not None)
            else None
        )
        return {
            "baseline": baseline,
            "intervened": intervened,
            "delta": {"age_yr": age_delta, "sex_prob_male": sex_delta},
            "applied_raw": {s.name: _safe_float(app_raw[k]) for k, s in enumerate(schema.specs)},
            "applied_mask": {s.name: _safe_float(app_mask[k]) for k, s in enumerate(schema.specs)},
        }

    def counterfactual(self, req: "CounterfactualRequest") -> Dict[str, Any]:
        if req.preset not in PRESET_BY_ID:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown counterfactual preset '{req.preset}'. Expected one of {sorted(PRESET_BY_ID.keys())}",
            )
        pmeta = PRESET_BY_ID[req.preset]
        mmeta = self.resolve_model_meta(req.run_name, req.concept_set, req.model_type)
        task = str(mmeta["task"])
        if pmeta["targets_age"] and task not in {"age", "both"}:
            raise HTTPException(
                status_code=400, detail=f"Preset '{req.preset}' requires an Age task head (model task={task})."
            )
        if pmeta["targets_sex"] and task not in {"sex", "both"}:
            raise HTTPException(
                status_code=400, detail=f"Preset '{req.preset}' requires a Sex task head (model task={task})."
            )

        rec = self.load_record(req.dataset, req.idx)
        pred_entry = (rec.get("predictions") or {}).get(mmeta["run_name"])
        if pred_entry is None:
            raise HTTPException(
                status_code=404,
                detail=f"Precalculated prediction missing for {mmeta['run_name']} on {req.dataset}/{req.idx}",
            )
        schema, norm = self._schema_and_norm(mmeta)
        c_act = np.asarray(pred_entry.get("c_act") or [], dtype=np.float32)

        if mmeta["model_type"] in {"blackbox", "multitask"}:
            baseline = self._build_infer_payload(mmeta, rec, pred_entry, schema, norm, c_act, is_baseline=True)
            return {
                "baseline": baseline,
                "intervened": baseline,
                "delta": {
                    "age_yr": 0.0 if baseline["age"] is not None else None,
                    "sex_prob_male": 0.0 if baseline["sex"] is not None else None,
                },
                "applied_raw": {},
                "applied_mask": {},
                "overrides_raw": {},
                "counterfactual": {
                    "preset": req.preset,
                    "label": pmeta["label"],
                    "target_description": pmeta["description"],
                    "achieved": False,
                    "n_changed": 0,
                    "overrides_raw": {},
                    "changes": [],
                    "note": f"{mmeta['model_type']} has no causal concept bottleneck to steer.",
                },
            }

        precalc_map = pred_entry.get("counterfactuals") or {}
        if (
            req.max_concepts == 5
            and req.preserve_coupling
            and req.keep_other_task
            and req.preset in precalc_map
        ):
            cf_res = precalc_map[req.preset]
        else:
            age_std = float((mmeta.get("age_stats") or {}).get("std", 16.0))
            cf_res = solve_counterfactual(
                preset=req.preset,
                schema=schema,
                norm=norm,
                base_c_act=c_act,
                eval_fn=make_numpy_head_evaluator(mmeta, pred_entry),
                age_std=age_std,
                max_concepts=req.max_concepts,
                preserve_coupling=req.preserve_coupling,
                keep_other_task=req.keep_other_task,
            )

        int_out = self.intervene(
            InterveneRequest(
                dataset=req.dataset,
                idx=req.idx,
                run_name=mmeta["run_name"],
                overrides_raw=cf_res["overrides_raw"],
                preserve_coupling=req.preserve_coupling,
                use_gt_all=False,
            )
        )
        int_out["overrides_raw"] = cf_res["overrides_raw"]
        int_out["counterfactual"] = cf_res
        return int_out


_PRECALC_STORE: Optional[_PrecalcStore] = (
    _PrecalcStore(PRECALC_DIR) if (IS_PRECALC_MODE and PRECALC_DIR is not None) else None
)


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI App & Routes
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    try:
        yield
    finally:
        with _DATASET_LOCK:
            for handle in _DATASET_CACHE.values():
                if handle.h5_file is not None:
                    try:
                        handle.h5_file.close()
                    except Exception:
                        pass
                    handle.h5_file = None
        with _H5_500_LOCK:
            for flk, fh5 in _H5_500_CACHE.values():
                with flk:
                    try:
                        fh5.close()
                    except Exception:
                        pass
            _H5_500_CACHE.clear()
        with _RESPONSE_CACHE_LOCK:
            _INFER_CACHE.clear()
            _CF_CACHE.clear()


_CORS_RAW = os.environ.get("ECG_CORS_ORIGINS", "http://127.0.0.1:8042,http://localhost:8042")
_CORS_ORIGINS = [o.strip() for o in _CORS_RAW.split(",") if o.strip()]

app = FastAPI(title="ECG Age & Sex CBM Explorer", version="0.8", lifespan=_lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


class InferRequest(BaseModel):
    dataset: str = "ptbxl_test"
    idx: int = 0
    run_name: Optional[str] = None
    concept_set: Optional[str] = None
    model_type: Optional[str] = None
    n_mc: int = Field(default=10, ge=1, le=50)


class InterveneRequest(BaseModel):
    dataset: str = "ptbxl_test"
    idx: int = 0
    run_name: Optional[str] = None
    concept_set: Optional[str] = None
    model_type: Optional[str] = None
    overrides_raw: Dict[str, Optional[float]] = Field(default_factory=dict)
    preserve_coupling: bool = True
    use_gt_all: bool = False


class CounterfactualRequest(BaseModel):
    dataset: str = "ptbxl_test"
    idx: int = 0
    run_name: Optional[str] = None
    concept_set: Optional[str] = None
    model_type: Optional[str] = None
    preset: str = "flip_sex"
    max_concepts: int = Field(default=5, ge=1, le=42)
    preserve_coupling: bool = True
    keep_other_task: bool = True


@app.get("/")
def serve_index():
    if INDEX_PATH.exists():
        return FileResponse(INDEX_PATH)
    return HTMLResponse("<h1>ECG Age &amp; Sex CBM Explorer</h1><p>index.html not found.</p>")


@app.get("/health")
def health():
    if _PRECALC_STORE is not None:
        datasets = _PRECALC_STORE.available_dataset_ids()
        models = _PRECALC_STORE.public_models()
        ok = bool(datasets and models)
        payload = {
            "status": "ok" if ok else "degraded",
            "mode": "precalc",
            "precalc_dir": str(PRECALC_DIR) if PRECALC_DIR is not None else None,
            "precalculated_counterfactuals": True,
            "cache_dir": None,
            "cache_dir_500hz": None,
            "runs_dir": None,
            "available_datasets": datasets,
            "available_models": [m["run_name"] for m in models],
        }
        return JSONResponse(content=payload, status_code=200 if ok else 503)

    datasets = _available_dataset_ids()
    models = _discover_models()
    c500 = CACHE_DIR_500HZ or _detect_cache_dir_500hz(CACHE_DIR)
    ok = bool(datasets and models)
    payload = {
        "status": "ok" if ok else "degraded",
        "mode": "live",
        "precalc_dir": str(PRECALC_DIR) if _has_valid_precalc(PRECALC_DIR) else None,
        "precalculated_counterfactuals": True,
        "cache_dir": str(CACHE_DIR),
        "cache_dir_500hz": str(c500) if c500 is not None else None,
        "runs_dir": str(RUNS_DIR),
        "available_datasets": datasets,
        "available_models": [m["run_name"] for m in models],
    }
    return JSONResponse(content=payload, status_code=200 if ok else 503)


@app.get("/datasets")
def get_datasets():
    if _PRECALC_STORE is not None:
        return _PRECALC_STORE.datasets_payload()
    ds_entries = []
    for ds_id in _available_dataset_ids():
        ds = _get_dataset(ds_id)
        ds_entries.append(
            {
                "id": ds.dataset_id,
                "label": ds.label,
                "n_records": ds.n_records,
                "is_ood": ds.is_ood,
            }
        )
    models = _discover_models()
    summary = _read_json_if_exists(REPO_ROOT / "experiments" / "results" / "summary.json")
    return {
        "datasets": ds_entries,
        "models": models,
        "best_models": compute_best_models(models, summary),
    }


@app.get("/records")
def list_records(
    dataset: str = "ptbxl_test",
    superclass: str = "",
    sex: str = "",
    age_min: Optional[float] = None,
    age_max: Optional[float] = None,
    clean_only: bool = False,
    q: str = "",
    limit: int = Query(50, ge=0, le=500),
    offset: int = Query(0, ge=0),
):
    if _PRECALC_STORE is not None:
        return _PRECALC_STORE.list_records(dataset, superclass, sex, age_min, age_max, clean_only, q, limit, offset)
    ds = _get_dataset(dataset)
    mask = np.ones(ds.n_records, dtype=bool)

    sc_filter = superclass.strip().upper()
    if sc_filter:
        if sc_filter in SUPERCLASS_NAMES:
            sc_idx = SUPERCLASS_NAMES.index(sc_filter)
            mask &= ds.superclass_mask[:, sc_idx] > 0
        else:
            mask[:] = False

    sex_val = _parse_sex_filter(sex)
    if sex_val is not None:
        mask &= ds.sex_is_male == sex_val

    if age_min is not None:
        mask &= ds.age >= float(age_min)
    if age_max is not None:
        mask &= ds.age <= float(age_max)
    if clean_only:
        mask &= ds.is_clean == 1

    indices = np.flatnonzero(mask)
    q_clean = q.strip().lower()
    if q_clean:
        indices = np.array(
            [
                int(i)
                for i in indices
                if (
                    q_clean in ds.record_id[int(i)].lower()
                    or q_clean == str(int(i))
                    or any(q_clean in sc.lower() for sc in ds.superclasses[int(i)])
                )
            ],
            dtype=np.int64,
        )

    total = int(len(indices))
    page = indices[offset : offset + limit] if limit > 0 else indices[offset : offset]
    records = [
        {
            "idx": int(i),
            "record_id": ds.record_id[int(i)],
            "age": _safe_float(ds.age[int(i)]),
            "sex_is_male": int(ds.sex_is_male[int(i)]),
            "age_bin": int(ds.age_bin[int(i)]),
            "is_clean": int(ds.is_clean[int(i)]),
            "superclasses": ds.superclasses[int(i)],
        }
        for i in page
    ]
    return {"total": total, "records": records}


@app.get("/records/{dataset}/{idx}")
def get_record(dataset: str, idx: int):
    if _PRECALC_STORE is not None:
        return _PRECALC_STORE.get_record_payload(dataset, idx)
    ds, sig, c_raw_42, c_mask_42 = _load_record_arrays(dataset, idx)
    return {
        "dataset": ds.dataset_id,
        "idx": int(idx),
        "record_id": ds.record_id[idx],
        "fs": 100,
        "leads": list(CANONICAL_LEADS),
        "signal": np.round(sig.astype(np.float64), 5).tolist(),
        "age": _safe_float(ds.age[idx]),
        "sex_is_male": int(ds.sex_is_male[idx]),
        "age_bin": int(ds.age_bin[idx]),
        "is_clean": int(ds.is_clean[idx]),
        "superclasses": ds.superclasses[idx],
        "concepts_raw": {name: _safe_float(c_raw_42[k]) for k, name in enumerate(CANONICAL_NAMES)},
        "concept_mask": {name: _safe_float(c_mask_42[k]) for k, name in enumerate(CANONICAL_NAMES)},
    }


@app.get("/records/{idx}")
def get_record_default(idx: int):
    return get_record("ptbxl_test", idx)


@app.post("/infer")
@_maybe_no_grad()
def infer(req: InferRequest):
    if _PRECALC_STORE is not None:
        return _PRECALC_STORE.infer(req)
    rname, model, _cfg, norm, age_stats = _get_loaded_model(req.run_name, req.concept_set, req.model_type)
    n_mc = max(1, int(req.n_mc))
    ckey = (str(CACHE_DIR), str(RUNS_DIR), req.dataset, int(req.idx), rname, n_mc)
    with _RESPONSE_CACHE_LOCK:
        cached = _INFER_CACHE.get(ckey)
        if cached is not None:
            _INFER_CACHE.move_to_end(ckey)
            return cached

    ds, sig, c_raw_42, c_mask_42 = _load_record_arrays(req.dataset, req.idx)
    schema = model.schema

    c_gt_raw = schema.slice_canonical(c_raw_42)
    c_gt_mask = schema.slice_canonical(c_mask_42)
    c_gt_norm = norm.transform(np.nan_to_num(c_gt_raw, nan=0.0), c_gt_mask)

    sig_in = _load_signal_for_model(ds, req.idx, sig, model.input_sr)
    x = torch.from_numpy(sig_in).unsqueeze(0).to(DEVICE)
    model.eval()
    det_out = model(x)
    mc_out = model.predict_with_mc_uncertainty(x, age_stats=age_stats, n_mc=n_mc)

    payload = _build_infer_payload(
        run_name=rname,
        model=model,
        norm=norm,
        age_stats=age_stats,
        age_true=float(ds.age[req.idx]),
        sex_true=int(ds.sex_is_male[req.idx]),
        c_gt_raw=c_gt_raw,
        c_gt_mask=c_gt_mask,
        c_gt_norm=c_gt_norm,
        mc_out=mc_out,
        det_out=det_out,
    )
    with _RESPONSE_CACHE_LOCK:
        _INFER_CACHE[ckey] = payload
        _INFER_CACHE.move_to_end(ckey)
        while len(_INFER_CACHE) > MAX_RESPONSE_CACHE:
            _INFER_CACHE.popitem(last=False)
    return payload


def _compute_forward_intervention_mask(
    schema: ConceptSchema,
    base_raw: np.ndarray,
    base_mask: np.ndarray,
    applied_raw: np.ndarray,
    applied_mask: np.ndarray,
    clean_overrides: Dict[str, float],
    preserve_coupling: bool,
    use_gt_all: bool,
) -> np.ndarray:
    K = schema.num_concepts
    coupled_ablated = np.zeros(K, dtype=bool)
    if preserve_coupling:
        for pres_name, deps in _WAVE_DEPENDENTS.items():
            if pres_name in clean_overrides and pres_name in schema.names:
                p_idx = schema.index(pres_name)
                if applied_raw[p_idx] < 0.5:
                    for dep in deps:
                        if dep in schema.names and dep not in clean_overrides:
                            coupled_ablated[schema.index(dep)] = True

    if use_gt_all:
        return np.where((applied_mask > 0.5) | coupled_ablated, 1.0, 0.0).astype(np.float32)

    overridden = np.array([name in clean_overrides for name in schema.names], dtype=bool)
    changed_val = np.abs(applied_raw - base_raw) > 1e-6
    changed_msk = np.abs(applied_mask - base_mask) > 0.5
    return np.where(overridden | coupled_ablated | changed_val | changed_msk, 1.0, 0.0).astype(np.float32)


def _execute_intervention(
    *,
    rname: str,
    model: ECGModel,
    norm: ConceptNormalizer,
    age_stats: AgeNormalizer,
    ds: _DatasetHandle,
    idx: int,
    x: torch.Tensor,
    c_gt_raw: np.ndarray,
    c_gt_mask: np.ndarray,
    c_gt_norm: np.ndarray,
    base_det: Dict[str, torch.Tensor],
    base_mc: Dict[str, torch.Tensor],
    baseline: Dict[str, Any],
    clean_overrides: Dict[str, float],
    preserve_coupling: bool,
    use_gt_all: bool,
) -> Dict[str, Any]:
    schema = model.schema
    c_act_base = base_det["c_act"][0].detach().float().cpu().numpy()
    if use_gt_all:
        base_raw = c_gt_raw.copy()
        base_mask = c_gt_mask.copy()
    else:
        base_raw = norm.inverse_transform(c_act_base)
        base_mask = np.ones(schema.num_concepts, dtype=np.float32)

    applied_raw, applied_mask = apply_intervention(
        base_raw,
        base_mask,
        clean_overrides,
        schema,
        preserve_coupling=preserve_coupling,
    )
    int_norm = norm.transform(applied_raw, applied_mask)
    fwd_mask = _compute_forward_intervention_mask(
        schema=schema,
        base_raw=base_raw,
        base_mask=base_mask,
        applied_raw=applied_raw,
        applied_mask=applied_mask,
        clean_overrides=clean_overrides,
        preserve_coupling=preserve_coupling,
        use_gt_all=use_gt_all,
    )

    int_t = torch.from_numpy(int_norm).unsqueeze(0).to(DEVICE)
    msk_t = torch.from_numpy(fwd_mask).unsqueeze(0).to(DEVICE)
    int_det = model(x, interventions=int_t, intervention_mask=msk_t)
    int_mc = model.predict_with_mc_uncertainty(
        x,
        age_stats=age_stats,
        n_mc=1,
        interventions=int_t,
        intervention_mask=msk_t,
    )

    c_used_np = int_det["c_used"][0].detach().float().cpu().numpy()
    base_std_np = base_mc["c_total_std"][0].detach().float().cpu().numpy()
    int_std_np = np.where(fwd_mask > 0.5, 0.0, base_std_np).astype(np.float32)
    int_raw_display = np.where(fwd_mask > 0.5, applied_raw, norm.inverse_transform(c_used_np)).astype(np.float32)

    intervened = _build_infer_payload(
        run_name=rname,
        model=model,
        norm=norm,
        age_stats=age_stats,
        age_true=float(ds.age[idx]),
        sex_true=int(ds.sex_is_male[idx]),
        c_gt_raw=c_gt_raw,
        c_gt_mask=c_gt_mask,
        c_gt_norm=c_gt_norm,
        mc_out=int_mc,
        det_out=int_det,
        override_c_act=c_used_np,
        override_c_raw=int_raw_display,
        override_c_std=int_std_np,
    )

    delta_age = (
        float(intervened["age"]["pred"] - baseline["age"]["pred"])
        if baseline["age"] is not None and intervened["age"] is not None
        else None
    )
    delta_sex = (
        float(intervened["sex"]["prob_male"] - baseline["sex"]["prob_male"])
        if baseline["sex"] is not None and intervened["sex"] is not None
        else None
    )

    return {
        "baseline": baseline,
        "intervened": intervened,
        "delta": {
            "age_yr": delta_age,
            "sex_prob_male": delta_sex,
        },
        "applied_raw": {spec.name: _safe_float(applied_raw[k]) for k, spec in enumerate(schema.specs)},
        "applied_mask": {spec.name: _safe_float(applied_mask[k]) for k, spec in enumerate(schema.specs)},
    }


@app.post("/intervene")
@_maybe_no_grad()
def intervene(req: InterveneRequest):
    if _PRECALC_STORE is not None:
        return _PRECALC_STORE.intervene(req)
    for k in req.overrides_raw:
        if k not in CANONICAL_NAME_SET:
            raise HTTPException(status_code=400, detail=f"Unknown concept name '{k}'")

    rname, model, _cfg, norm, age_stats = _get_loaded_model(req.run_name, req.concept_set, req.model_type)
    ds, sig, c_raw_42, c_mask_42 = _load_record_arrays(req.dataset, req.idx)
    schema = model.schema

    c_gt_raw = np.nan_to_num(schema.slice_canonical(c_raw_42), nan=0.0)
    c_gt_mask = schema.slice_canonical(c_mask_42)
    c_gt_norm = norm.transform(c_gt_raw, c_gt_mask)

    sig_in = _load_signal_for_model(ds, req.idx, sig, model.input_sr)
    x = torch.from_numpy(sig_in).unsqueeze(0).to(DEVICE)
    model.eval()
    base_det = model(x)
    base_mc = model.predict_with_mc_uncertainty(x, age_stats=age_stats, n_mc=1)
    baseline = _build_infer_payload(
        run_name=rname,
        model=model,
        norm=norm,
        age_stats=age_stats,
        age_true=float(ds.age[req.idx]),
        sex_true=int(ds.sex_is_male[req.idx]),
        c_gt_raw=c_gt_raw,
        c_gt_mask=c_gt_mask,
        c_gt_norm=c_gt_norm,
        mc_out=base_mc,
        det_out=base_det,
    )

    clean_overrides: Dict[str, float] = {}
    for k, v in req.overrides_raw.items():
        if v is None:
            continue
        fv = float(v)
        if not math.isfinite(fv):
            raise HTTPException(status_code=400, detail=f"Non-finite override value for '{k}'")
        if k in schema.names:
            clean_overrides[k] = fv

    # Non-bottleneck models (blackbox, multitask) do not accept concept interventions
    if model.model_type in {"blackbox", "multitask"}:
        return {
            "baseline": baseline,
            "intervened": baseline,
            "delta": {
                "age_yr": 0.0 if baseline["age"] is not None else None,
                "sex_prob_male": 0.0 if baseline["sex"] is not None else None,
            },
            "applied_raw": {},
            "applied_mask": {},
        }

    return _execute_intervention(
        rname=rname,
        model=model,
        norm=norm,
        age_stats=age_stats,
        ds=ds,
        idx=req.idx,
        x=x,
        c_gt_raw=c_gt_raw,
        c_gt_mask=c_gt_mask,
        c_gt_norm=c_gt_norm,
        base_det=base_det,
        base_mc=base_mc,
        baseline=baseline,
        clean_overrides=clean_overrides,
        preserve_coupling=req.preserve_coupling,
        use_gt_all=req.use_gt_all,
    )


@app.post("/counterfactual")
@_maybe_no_grad()
def counterfactual(req: CounterfactualRequest):
    if _PRECALC_STORE is not None:
        return _PRECALC_STORE.counterfactual(req)
    if req.preset not in PRESET_BY_ID:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown counterfactual preset '{req.preset}'. Expected one of {sorted(PRESET_BY_ID.keys())}",
        )
    pmeta = PRESET_BY_ID[req.preset]
    rname, model, _cfg, norm, age_stats = _get_loaded_model(req.run_name, req.concept_set, req.model_type)
    if pmeta["targets_age"] and model.task not in {"age", "both"}:
        raise HTTPException(status_code=400, detail=f"Preset '{req.preset}' requires an Age task head (model task={model.task}).")
    if pmeta["targets_sex"] and model.task not in {"sex", "both"}:
        raise HTTPException(status_code=400, detail=f"Preset '{req.preset}' requires a Sex task head (model task={model.task}).")

    cf_ckey = (
        str(CACHE_DIR),
        str(RUNS_DIR),
        req.dataset,
        int(req.idx),
        rname,
        req.preset,
        int(req.max_concepts),
        bool(req.preserve_coupling),
        bool(req.keep_other_task),
    )
    with _RESPONSE_CACHE_LOCK:
        cached_cf = _CF_CACHE.get(cf_ckey)
        if cached_cf is not None:
            _CF_CACHE.move_to_end(cf_ckey)
            return cached_cf

    ds, sig, c_raw_42, c_mask_42 = _load_record_arrays(req.dataset, req.idx)
    schema = model.schema
    c_gt_raw = np.nan_to_num(schema.slice_canonical(c_raw_42), nan=0.0)
    c_gt_mask = schema.slice_canonical(c_mask_42)
    c_gt_norm = norm.transform(c_gt_raw, c_gt_mask)

    sig_in = _load_signal_for_model(ds, req.idx, sig, model.input_sr)
    x = torch.from_numpy(sig_in).unsqueeze(0).to(DEVICE)
    model.eval()
    base_det = model(x)
    base_mc = model.predict_with_mc_uncertainty(x, age_stats=age_stats, n_mc=1)
    baseline = _build_infer_payload(
        run_name=rname,
        model=model,
        norm=norm,
        age_stats=age_stats,
        age_true=float(ds.age[req.idx]),
        sex_true=int(ds.sex_is_male[req.idx]),
        c_gt_raw=c_gt_raw,
        c_gt_mask=c_gt_mask,
        c_gt_norm=c_gt_norm,
        mc_out=base_mc,
        det_out=base_det,
    )

    if model.model_type in {"blackbox", "multitask"}:
        return {
            "baseline": baseline,
            "intervened": baseline,
            "delta": {
                "age_yr": 0.0 if baseline["age"] is not None else None,
                "sex_prob_male": 0.0 if baseline["sex"] is not None else None,
            },
            "applied_raw": {},
            "applied_mask": {},
            "overrides_raw": {},
            "counterfactual": {
                "preset": req.preset,
                "label": pmeta["label"],
                "target_description": pmeta["description"],
                "achieved": False,
                "n_changed": 0,
                "overrides_raw": {},
                "changes": [],
                "note": f"{model.model_type} has no causal concept bottleneck to steer.",
            },
        }

    eval_fn = make_torch_head_evaluator(model, base_det, age_stats, DEVICE)
    base_c_act = base_det["c_act"][0].detach().float().cpu().numpy()
    cf_res = solve_counterfactual(
        preset=req.preset,
        schema=schema,
        norm=norm,
        base_c_act=base_c_act,
        eval_fn=eval_fn,
        age_std=age_stats.std_,
        max_concepts=req.max_concepts,
        preserve_coupling=req.preserve_coupling,
        keep_other_task=req.keep_other_task,
    )

    out = _execute_intervention(
        rname=rname,
        model=model,
        norm=norm,
        age_stats=age_stats,
        ds=ds,
        idx=req.idx,
        x=x,
        c_gt_raw=c_gt_raw,
        c_gt_mask=c_gt_mask,
        c_gt_norm=c_gt_norm,
        base_det=base_det,
        base_mc=base_mc,
        baseline=baseline,
        clean_overrides=cf_res["overrides_raw"],
        preserve_coupling=req.preserve_coupling,
        use_gt_all=False,
    )
    out["overrides_raw"] = cf_res["overrides_raw"]
    out["counterfactual"] = cf_res
    with _RESPONSE_CACHE_LOCK:
        _CF_CACHE[cf_ckey] = out
        _CF_CACHE.move_to_end(cf_ckey)
        while len(_CF_CACHE) > MAX_RESPONSE_CACHE:
            _CF_CACHE.popitem(last=False)
    return out


@app.get("/benchmarks")
def benchmarks():
    if _PRECALC_STORE is not None:
        return _PRECALC_STORE.benchmarks_payload()
    summary = _read_json_if_exists(REPO_ROOT / "experiments" / "results" / "summary.json")
    relationships = _read_json_if_exists(
        REPO_ROOT / "experiments" / "results" / "concept_task_relationships.json"
    )
    zenodo_candidates = (
        RUNS_DIR / "validation" / "zenodo_extractor_audit" / "summary.json",
        RUNS_DIR.parent / "validation" / "zenodo_extractor_audit" / "summary.json",
        REPO_ROOT / "runs" / "validation" / "zenodo_extractor_audit" / "summary.json",
    )
    zenodo_audit = None
    for zpath in zenodo_candidates:
        zenodo_audit = _read_json_if_exists(zpath)
        if zenodo_audit is not None:
            break
    return {
        "summary": summary,
        "concept_relationships": relationships,
        "zenodo_audit": zenodo_audit,
        "figures": _list_available_figures(ASSETS_DIR),
    }
