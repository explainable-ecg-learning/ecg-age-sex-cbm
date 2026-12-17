"""Unit and integration tests for T23: Predefined Counterfactual Concept Steering."""
from __future__ import annotations

import unittest
from pathlib import Path
from typing import Dict

import h5py
import numpy as np
import torch

from src.concepts.counterfactuals import (
    COUNTERFACTUAL_PRESETS,
    make_torch_head_evaluator,
    solve_counterfactual,
)
from src.concepts.interventions import _WAVE_DEPENDENTS, apply_intervention
from src.concepts.schema import ConceptNormalizer, get_schema
from src.evaluate import load_checkpoint_model
from src.models.cbm import ECGModel
from src.utils import AgeNormalizer

DEV_CACHE = Path("data/cache/dev")
FULL_CACHE_500 = Path("data/cache/full_500hz")
SMOKE_BOTH = Path("runs/smoke_both")
FULL_RUNS = Path("runs/full")


def _check_bounds_and_r_present(
    res: Dict,
    schema,
    norm: ConceptNormalizer,
    base_raw: np.ndarray,
    max_z: float = 2.5,
) -> None:
    """Assert physiological bounds, R_present >= 0.55, and max_concepts cap."""
    overrides = res["overrides_raw"]
    app_raw, app_mask = apply_intervention(
        base_raw, np.ones(schema.num_concepts, dtype=np.float32), overrides, schema, preserve_coupling=True
    )
    for k, spec in enumerate(schema.specs):
        if spec.name not in overrides:
            continue
        val = float(app_raw[k])
        br = float(base_raw[k])
        if spec.kind == "presence":
            lo = min(0.55 if spec.name == "R_present" else 0.0, br)
            assert lo - 1e-6 <= val <= 1.0 + 1e-6, f"{spec.name}={val} outside [{lo}, 1.0]"
        elif spec.kind == "angle_deg":
            assert -180.0 - 1e-6 <= val <= 180.0 + 1e-6, f"{spec.name}={val} out of angle range"
        elif spec.kind == "continuous":
            q_lo = float(min(norm.lo_[k], br))
            q_hi = float(max(norm.hi_[k], br))
            z_lo = float(norm.mean_[k] - max_z * norm.std_[k])
            z_hi = float(norm.mean_[k] + max_z * norm.std_[k])
            lo = min(max(float(spec.clamp_lo), min(q_lo, z_lo)), br) - 0.1
            hi = max(min(float(spec.clamp_hi), max(q_hi, z_hi)), br) + 0.1
            assert float(spec.clamp_lo) - 1e-5 <= val <= float(spec.clamp_hi) + 1e-5, (
                f"{spec.name}={val} outside clamp [{spec.clamp_lo}, {spec.clamp_hi}]"
            )
            assert lo <= val <= hi, f"{spec.name}={val} outside [{lo}, {hi}]"

    # Every changed concept must respect coupling invariants if preserve_coupling=True
    for pres_name, deps in _WAVE_DEPENDENTS.items():
        if pres_name in overrides and float(overrides[pres_name]) < 0.5:
            for dep in deps:
                if dep in schema.names and dep not in overrides:
                    idx = schema.index(dep)
                    assert float(app_mask[idx]) == 0.0


class TestCounterfactualUnit(unittest.TestCase):
    def test_synthetic_cbm_and_cem_all_presets_and_validation(self) -> None:
        torch.manual_seed(7)
        schema = get_schema("rich")
        rng = np.random.default_rng(7)
        train_vals = np.zeros((64, schema.num_concepts), dtype=np.float32)
        for k, spec in enumerate(schema.specs):
            if spec.kind == "presence":
                train_vals[:, k] = rng.binomial(1, 0.7, size=64).astype(np.float32)
            elif spec.kind == "angle_deg":
                train_vals[:, k] = rng.uniform(-np.pi, np.pi, size=64).astype(np.float32)
            else:
                train_vals[:, k] = rng.normal(50.0, 10.0, size=64).astype(np.float32)
        norm = ConceptNormalizer(schema).fit(train_vals, np.ones_like(train_vals))
        age_stats = AgeNormalizer(60.0, 15.0)
        x = torch.randn(1, 12, 1000)

        for mtype in ("cbm_sequential", "cem"):
            model = ECGModel(mtype, schema, task="both", age_bins=True, base_channels=16)
            # Amplify linear task weights so counterfactuals can decisively reach targets on synthetic signal
            with torch.no_grad():
                model.task_head.age_head.weight.mul_(5.0)
                model.task_head.sex_head.weight.mul_(5.0)
            model.eval()
            with torch.no_grad():
                det_out = model(x)
            base_c = det_out["c_act"][0].detach().cpu().numpy()
            base_raw = norm.inverse_transform(base_c)
            eval_fn = make_torch_head_evaluator(model, det_out, age_stats, torch.device("cpu"))

            for p in COUNTERFACTUAL_PRESETS:
                res = solve_counterfactual(
                    preset=p["id"],
                    schema=schema,
                    norm=norm,
                    base_c_act=base_c,
                    eval_fn=eval_fn,
                    age_std=age_stats.std_,
                    max_concepts=5,
                    preserve_coupling=True,
                    keep_other_task=True,
                )
                self.assertEqual(res["preset"], p["id"])
                self.assertIsInstance(res["achieved"], bool)
                self.assertLessEqual(res["n_changed"], 5)
                _check_bounds_and_r_present(res, schema, norm, base_raw)

        # Unknown preset raises ValueError
        with self.assertRaises(ValueError):
            solve_counterfactual("unknown_preset", schema, norm, base_c, eval_fn)

        # Task mismatch raises ValueError (age-only model with flip_sex; sex-only model with age_younger_15)
        age_only = ECGModel("cbm_sequential", schema, task="age", age_bins=True, base_channels=16).eval()
        with torch.no_grad():
            det_a = age_only(x)
        eval_age = make_torch_head_evaluator(age_only, det_a, age_stats, torch.device("cpu"))
        with self.assertRaises(ValueError):
            solve_counterfactual("flip_sex", schema, norm, det_a["c_act"][0].numpy(), eval_age)

        sex_only = ECGModel("cbm_sequential", schema, task="sex", age_bins=False, base_channels=16).eval()
        with torch.no_grad():
            det_s = sex_only(x)
        eval_sex = make_torch_head_evaluator(sex_only, det_s, age_stats, torch.device("cpu"))
        with self.assertRaises(ValueError):
            solve_counterfactual("age_younger_15", schema, norm, det_s["c_act"][0].numpy(), eval_sex)

    @unittest.skipUnless((DEV_CACHE / "ptbxl_test.h5").exists() and (SMOKE_BOTH / "best_model.pt").exists(), "Run T4 dev cache and T6 smoke_both first.")
    def test_smoke_both_all_presets(self) -> None:
        model, _, norm, age_stats = load_checkpoint_model(SMOKE_BOTH, torch.device("cpu"))
        model.eval()
        with h5py.File(DEV_CACHE / "ptbxl_test.h5", "r") as fh:
            sig = fh["signals"][0].astype(np.float32)
        with torch.no_grad():
            det_out = model(torch.from_numpy(sig).unsqueeze(0))
        base_c = det_out["c_act"][0].cpu().numpy()
        base_raw = norm.inverse_transform(base_c)
        eval_fn = make_torch_head_evaluator(model, det_out, age_stats, torch.device("cpu"))

        for p in COUNTERFACTUAL_PRESETS:
            res = solve_counterfactual(
                preset=p["id"],
                schema=model.schema,
                norm=norm,
                base_c_act=base_c,
                eval_fn=eval_fn,
                age_std=age_stats.std_,
                max_concepts=5,
                preserve_coupling=True,
                keep_other_task=True,
            )
            self.assertLessEqual(res["n_changed"], 5)
            self.assertIsInstance(res["note"], str)
            _check_bounds_and_r_present(res, model.schema, norm, base_raw)

    @unittest.skipUnless(
        (FULL_CACHE_500 / "ptbxl_test.h5").exists()
        and (FULL_RUNS / "rich_both_cbm_sequential_500hz" / "best_model.pt").exists()
        and (FULL_RUNS / "rich_both_cem_500hz" / "best_model.pt").exists()
        and (FULL_RUNS / "minimal_subset_both_cem_500hz" / "best_model.pt").exists(),
        "Full 500 Hz runs/cache not available.",
    )
    def test_full_500hz_detached_and_cem_counterfactuals(self) -> None:
        with h5py.File(FULL_CACHE_500 / "ptbxl_test.h5", "r") as fh:
            sig = fh["signals"][0].astype(np.float32)
        xt = torch.from_numpy(sig).unsqueeze(0)

        # 1. rich_both_cbm_sequential_500hz should achieve flip_sex <= 5 edits and all age targets
        m_det, _, norm_det, age_det = load_checkpoint_model(FULL_RUNS / "rich_both_cbm_sequential_500hz", torch.device("cpu"))
        m_det.eval()
        with torch.no_grad():
            det_out = m_det(xt)
        base_c = det_out["c_act"][0].cpu().numpy()
        base_raw = norm_det.inverse_transform(base_c)
        eval_det = make_torch_head_evaluator(m_det, det_out, age_det, torch.device("cpu"))

        res_flip = solve_counterfactual(
            "flip_sex", m_det.schema, norm_det, base_c, eval_det, age_std=age_det.std_, max_concepts=5
        )
        self.assertTrue(res_flip["achieved"], f"Expected flip_sex achieved on detached 500Hz: {res_flip}")
        self.assertLessEqual(res_flip["n_changed"], 5)
        _check_bounds_and_r_present(res_flip, m_det.schema, norm_det, base_raw)

        for pid in ("age_younger_15", "age_older_15", "age_young_adult", "age_senior", "flip_both"):
            res = solve_counterfactual(pid, m_det.schema, norm_det, base_c, eval_det, age_std=age_det.std_, max_concepts=5)
            self.assertTrue(res["achieved"], f"Expected {pid} achieved on detached 500Hz: {res}")
            _check_bounds_and_r_present(res, m_det.schema, norm_det, base_raw)

        # 2. rich_both_cem_500hz and minimal_subset_both_cem_500hz handle bounded shifts cleanly
        for rname in ("rich_both_cem_500hz", "minimal_subset_both_cem_500hz"):
            m_cem, _, norm_cem, age_cem = load_checkpoint_model(FULL_RUNS / rname, torch.device("cpu"))
            m_cem.eval()
            with torch.no_grad():
                cem_out = m_cem(xt)
            bc = cem_out["c_act"][0].cpu().numpy()
            br = norm_cem.inverse_transform(bc)
            ev = make_torch_head_evaluator(m_cem, cem_out, age_cem, torch.device("cpu"))
            for pid in ("flip_sex", "age_younger_15"):
                rc = solve_counterfactual(pid, m_cem.schema, norm_cem, bc, ev, age_std=age_cem.std_, max_concepts=5)
                self.assertIsInstance(rc["achieved"], bool)
                self.assertGreaterEqual(len(rc["note"]), 5)
                _check_bounds_and_r_present(rc, m_cem.schema, norm_cem, br)


if __name__ == "__main__":
    unittest.main()
