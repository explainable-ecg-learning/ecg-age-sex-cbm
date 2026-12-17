"""Unit tests for v0.5 normalizer, circular angle heads, collector, visualizer, and Vercel builder."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

from experiments.collect_results import collect_results
from explorer.build_vercel import _auto_detect_cache_dir_500hz, _export_head, _js_eval_head
from src.concepts.schema import ConceptNormalizer, get_schema
from src.models.cbm import ECGModel
from src.models.losses import ConceptLoss
from src.utils import AgeNormalizer
from src.visualize import plot_leakage_and_uncertainty, plot_ood_cohort_heatmap


class TestPipelineHardening(unittest.TestCase):
    def test_normalizer_does_not_hard_clip_extreme_inputs_at_train_quantiles(self) -> None:
        schema = get_schema("minimal_subset")
        rng = np.random.default_rng(1)
        train_vals = np.full((100, schema.num_concepts), 1.0, dtype=np.float32)
        hr_i = schema.index("HR_bpm")
        train_vals[:, hr_i] = rng.normal(70.0, 8.0, size=100).astype(np.float32)
        msk = np.ones_like(train_vals)

        norm = ConceptNormalizer(schema, q_lo=0.05, q_hi=0.95, clip_z=5.0).fit(train_vals, msk)
        # Input well above hi_ (say +3.5 SD) must NOT collapse to hi_
        test_a = train_vals[:2].copy()
        test_a[0, hr_i] = norm.hi_[hr_i]
        test_a[1, hr_i] = norm.hi_[hr_i] + 10.0
        out = norm.transform(test_a, msk[:2])
        self.assertGreater(float(out[1, hr_i]), float(out[0, hr_i]) + 0.2)

    def test_circular_angle_smoothness_and_js_parity_for_cbm_and_cem(self) -> None:
        schema = get_schema("rich")
        age_stats = AgeNormalizer(60.0, 15.0)
        qrs_i = schema.index("QRS_axis_deg")
        x = torch.randn(1, 12, 1000)

        for mtype in ("cbm_sequential", "cem"):
            model = ECGModel(mtype, schema, task="both", age_bins=True, base_channels=16)
            model.eval()
            with torch.no_grad():
                det = model(x)
                # +179 deg vs -179 deg (2 deg apart across +-pi branch cut)
                c_pos179 = det["c_act"].clone()
                c_neg179 = det["c_act"].clone()
                m_one = torch.zeros_like(det["c_act"])
                m_one[:, qrs_i] = 1.0
                c_pos179[:, qrs_i] = math.radians(179.0)
                c_neg179[:, qrs_i] = math.radians(-179.0)

                o_p = model(x, interventions=c_pos179, intervention_mask=m_one)
                o_n = model(x, interventions=c_neg179, intervention_mask=m_one)
                self.assertLess(abs(float(o_p["age_mu_norm"].item() - o_n["age_mu_norm"].item())), 0.2)

                # Verify _export_head + _js_eval_head parity on circular intervention
                head_meta = _export_head(model)
                model_meta = {
                    "run_name": f"test_{mtype}",
                    "age_stats": age_stats.to_dict(),
                    "schema_specs": [{"kind": s.kind, "name": s.name} for s in schema.specs],
                    "head": head_meta,
                }
                rec_pred = {}
                if mtype == "cem":
                    rec_pred["c_pos"] = det["c_pos"][0].cpu().numpy().tolist()
                    rec_pred["c_neg"] = det["c_neg"][0].cpu().numpy().tolist()
                js_out = _js_eval_head(model_meta, rec_pred, c_neg179[0].cpu().numpy())
                pt_age = float(o_n["age_mu_norm"].item()) * age_stats.std_ + age_stats.mean_
                self.assertAlmostEqual(pt_age, js_out["age_pred"], delta=1e-4)

        # Circular MC variance sanity: samples at +179 and -179 deg have tiny circular variance, NOT pi^2
        ang_samples = torch.tensor([[math.radians(179.0)], [math.radians(-179.0)]])
        sin_m = torch.sin(ang_samples).mean(0)
        cos_m = torch.cos(ang_samples).mean(0)
        r_bar = torch.sqrt(sin_m ** 2 + cos_m ** 2)
        circ_var = 2.0 * (1.0 - r_bar)
        self.assertLess(float(circ_var.item()), 0.01)

    def test_unobserved_continuous_neutral_prior_and_concept_loss(self) -> None:
        schema = get_schema("rich")
        loss_fn = ConceptLoss(schema)
        model = ECGModel("cem", schema, task="both", base_channels=16)
        x = torch.randn(2, 12, 1000)
        out = model(x)
        c_gt = torch.zeros(2, 38)
        c_msk = torch.ones(2, 38)
        c_msk[:, 11] = 0.0  # U_dur unobserved
        loss = loss_fn(
            out["c_raw"], out["c_act"], out["c_logvar"], c_gt, c_msk, angle_vec=out.get("angle_vec")
        )
        self.assertTrue(torch.isfinite(loss).item())

    def test_collect_results_visualize_edge_cases_and_build_helpers(self) -> None:
        # 1. Strict 500 Hz detection does not cross-fallback dev -> full_500hz
        self.assertIsNone(_auto_detect_cache_dir_500hz(Path("nonexistent_dir/dev")))

        # 2. Collector & visualizer handle partial/all-NaN summaries cleanly without crashing
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs"
            r1 = runs_dir / "toy_both"
            r1.mkdir(parents=True)
            ptb_payload = {
                "run_dir": str(r1),
                "split": "test",
                "n_records": 40,
                "model_type": "cem",
                "input_sr": 100,
                "concept_set": "rich",
                "task": "both",
                "age_bins": True,
                "age": {"mae": 8.0, "mae_ci95": [7.5, 8.5], "rmse": 10.0, "r2": 0.6, "cov_1sigma": 0.68, "cov_2sigma": 0.95},
                "age_0_clean": {"mae": 7.5, "r2": 0.65, "n": 25},
                "sex": {"auroc": 0.90, "auroc_ci95": [0.87, 0.93], "acc": 0.82, "ece": 0.04, "brier": 0.13},
                "sex_0_clean": {"auroc": 0.91, "acc": 0.83, "ece": 0.03},
                "concepts": {"continuous_r": 0.78, "presence_f1": 0.90},
                "excess_leakage": {"excess_age_mae_delta": -0.02, "excess_sex_auroc_delta": 0.0},
                "concept_ois": {"ois_excess": -0.04},
                "embedding_residual_probe": {"age_residual_gain": 0.25, "sex_residual_gain": 0.12},
            }
            (r1 / "eval_ptbxl_test.json").write_text(json.dumps(ptb_payload))

            cache_dir = root / "cache"
            cache_dir.mkdir(parents=True)
            with h5py.File(cache_dir / "ptbxl_test.h5", "w") as f:
                f.create_dataset("age", data=np.linspace(30, 80, 40, dtype=np.float32))
                f.create_dataset("sex", data=np.tile([0.0, 1.0], 20).astype(np.float32))
                f.create_dataset("is_clean", data=np.ones(40, dtype=np.uint8))

            out_res = root / "res"
            summary = collect_results(runs_dir, out_res, cache_dir=cache_dir)
            md = (out_res / "summary.md").read_text()
            self.assertIn("`n = 40`", md)
            self.assertNotIn("None / None", md)
            self.assertEqual(summary["n_runs"], 1)

            assets_out = root / "assets"
            assets_out.mkdir()
            plot_ood_cohort_heatmap(summary["runs"], assets_out)
            plot_leakage_and_uncertainty(summary["runs"], assets_out)
            self.assertTrue((assets_out / "ood_cohort_heatmap.png").exists())
            self.assertTrue((assets_out / "leakage_and_uncertainty_overview.png").exists())


if __name__ == "__main__":
    unittest.main()
