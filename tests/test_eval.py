"""Unit tests for T7/T19: PTB-XL evaluation, interventions, leakage probes, and OOD evaluation."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from src.eval_ood import evaluate_ood
from src.evaluate import evaluate_run

SMOKE_BOTH = Path("runs/smoke_both")
SMOKE_AGE = Path("runs/smoke_age")
SMOKE_BOTH_500 = Path("runs/smoke_both_500hz")
DEV_CACHE = Path("data/cache/dev")
DEV_CACHE_500 = Path("data/cache/dev_500hz")


@unittest.skipUnless((SMOKE_BOTH / "best_model.pt").exists() and (DEV_CACHE / "ptbxl_test.h5").exists(), "Run T6/T19 smoke_both first.")
class TestEvaluation(unittest.TestCase):
    def test_ptbxl_eval_and_ood_on_smoke_both(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_ptb = Path(tmp) / "eval_ptbxl_test.json"
            out_ood = Path(tmp) / "eval_ood.json"
            res = evaluate_run(
                SMOKE_BOTH, DEV_CACHE, split="test", n_mc=3, n_boot=20, batch_size=64, out_path=out_ptb
            )
            self.assertIn("age", res)
            self.assertIn("sex", res)
            self.assertIn("delta_age_by_superclass", res["age"])
            self.assertIn("interventions", res)
            self.assertEqual(len(res["interventions"]["uncertainty"]), 6)
            self.assertIn("excess_leakage", res)
            self.assertIn("concept_ois", res)
            self.assertIn("counterfactual_sensitivity", res)
            qrs_ax_cf = res["counterfactual_sensitivity"]["QRS_axis_deg"]
            self.assertTrue(math.isfinite(qrs_ax_cf["delta_age_yr"]))

            ood = evaluate_ood(SMOKE_BOTH, DEV_CACHE, batch_size=64, n_boot=20, out_path=out_ood)
            self.assertEqual(set(ood["cohorts"].keys()), {"georgia_ecg", "chapman_shaoxing", "code15"})
            self.assertEqual(ood["total_ood_records"], 360)

    def test_cem_embedding_probe_on_smoke_age(self) -> None:
        if not (SMOKE_AGE / "best_model.pt").exists():
            self.skipTest("runs/smoke_age not built.")
        with tempfile.TemporaryDirectory() as tmp:
            res = evaluate_run(
                SMOKE_AGE, DEV_CACHE, split="test", n_mc=2, n_boot=10, batch_size=64,
                out_path=Path(tmp) / "eval_age.json",
            )
            self.assertIn("age", res)
            self.assertNotIn("sex", res)
            self.assertIn("embedding_residual_probe", res)

    def test_500hz_eval_and_sr_mismatch_guard(self) -> None:
        if not ((SMOKE_BOTH_500 / "best_model.pt").exists() and (DEV_CACHE_500 / "ptbxl_test.h5").exists()):
            self.skipTest("500 Hz smoke checkpoint or cache not built.")
        with self.assertRaises(ValueError):
            evaluate_run(SMOKE_BOTH_500, DEV_CACHE, split="test", n_mc=1, n_boot=5, batch_size=64)
        with tempfile.TemporaryDirectory() as tmp:
            res = evaluate_run(
                SMOKE_BOTH_500, DEV_CACHE_500, split="test", n_mc=2, n_boot=10, batch_size=64,
                out_path=Path(tmp) / "eval_500.json",
            )
            self.assertEqual(res["input_sr"], 500)
            self.assertIn("embedding_residual_probe", res)


if __name__ == "__main__":
    unittest.main()
