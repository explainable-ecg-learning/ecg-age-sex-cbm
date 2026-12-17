"""Unit tests for core models: all 6 families, 3 concept sets, 3 tasks + age_bins, losses, MC uncertainty & cbm_independent."""
from __future__ import annotations

import copy
import math
import tempfile
import typing
import unittest
from pathlib import Path

import torch
import yaml

from src.concepts.schema import get_schema
from src.models.cbm import MODEL_TYPES, ECGModel, normalize_model_type
from src.models.losses import ConceptLoss, TaskLoss
from src.train import train_from_config
from src.utils import AgeNormalizer


class TestModelsAndLosses(unittest.TestCase):
    def test_all_model_families_and_tasks(self) -> None:
        x = torch.randn(4, 12, 1000)
        age_norm = torch.randn(4)
        sex = torch.randint(0, 2, (4,)).float()
        age_bin = torch.randint(0, 6, (4,))

        for cset in ("minimal", "minimal_subset", "rich"):
            schema = get_schema(cset)
            K = schema.num_concepts
            c_gt = torch.randn(4, K)
            c_msk = torch.ones(4, K)
            for model_type in MODEL_TYPES:
                for task in ("age", "sex", "both"):
                    model = ECGModel(
                        model_type=model_type,
                        schema=schema,
                        task=task,
                        age_bins=(task != "sex"),
                        base_channels=16,
                    )
                    out = model(x, gt_concepts_norm=c_gt, gt_concept_mask=c_msk)
                    t_loss_fn = TaskLoss(task=task, age_bins=(task != "sex"))
                    t_loss, _ = t_loss_fn(out, age_norm, sex, age_bin)
                    self.assertTrue(torch.isfinite(t_loss).item())

                    if model_type != "blackbox":
                        c_loss_fn = ConceptLoss(schema)
                        c_loss = c_loss_fn(out["c_raw"], out["c_act"], out["c_logvar"], c_gt, c_msk)
                        self.assertTrue(torch.isfinite(c_loss).item())

    def test_cbm_detached_stops_task_gradients(self) -> None:
        schema = get_schema("rich")
        x = torch.randn(4, 12, 1000)
        for mtype in ("cbm_sequential", "cbm_independent"):
            model = ECGModel(mtype, schema, task="both", age_bins=True, base_channels=16)
            out = model(x)
            loss = out["age_mu_norm"].sum() + out["sex_logit"].sum()
            loss.backward()
            # Task head has gradients, but encoder & concept head must have None or 0 gradients
            self.assertIsNotNone(model.task_head.sex_head.weight.grad)
            for p in model.encoder.parameters():
                self.assertTrue(p.grad is None or torch.all(p.grad == 0))
            for p in model.concept_head.parameters():
                self.assertTrue(p.grad is None or torch.all(p.grad == 0))

    def test_cbm_independent_training_and_stage1_reuse(self) -> None:
        dev_cache = Path("data/cache/dev")
        if not (dev_cache / "ptbxl_train.h5").exists():
            self.skipTest("data/cache/dev not built")
        base_cfg = yaml.safe_load(Path("configs/dev.yaml").read_text())
        dev = torch.device("cpu")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_det = copy.deepcopy(base_cfg)
            cfg_det["concepts"]["concept_set"] = "minimal"
            cfg_det["model"]["type"] = "cbm_sequential"
            cfg_det["training"]["stage1_epochs"] = 1
            cfg_det["training"]["stage2_epochs"] = 1
            cfg_det["training"]["num_workers"] = 0
            cfg_det["training"]["bf16"] = False
            s_det = train_from_config(cfg_det, root / "det", dev)
            self.assertTrue((root / "det" / "best_model.pt").exists())
            self.assertEqual(s_det["model_type"], "cbm_sequential")

            cfg_ind = copy.deepcopy(cfg_det)
            cfg_ind["model"]["type"] = "cbm_independent"
            s_ind = train_from_config(cfg_ind, root / "ind_reuse", dev, init_stage1_from=root / "det")
            self.assertEqual(s_ind["model_type"], "cbm_independent")
            self.assertIn("val_gt_task_loss", s_ind["best_val"])
            self.assertIsNotNone(s_ind["stage1_reused_from"])

            ck_det = torch.load(root / "det" / "best_model.pt", map_location="cpu", weights_only=False)
            ck_ind = torch.load(root / "ind_reuse" / "best_model.pt", map_location="cpu", weights_only=False)
            for k in ck_det["model_state"]:
                if k.startswith("encoder.") or k.startswith("concept_head."):
                    self.assertTrue(torch.equal(ck_det["model_state"][k], ck_ind["model_state"][k]), msg=k)

            # Also verify Stage-1 from scratch works for cbm_independent and legacy alias maps cleanly
            s_ind_full = train_from_config(cfg_ind, root / "ind_scratch", dev)
            self.assertIsNone(s_ind_full["stage1_reused_from"])
            self.assertTrue((root / "ind_scratch" / "best_model.pt").exists())
            self.assertEqual(normalize_model_type("cbm_detached"), "cbm_sequential")
            self.assertEqual(ECGModel("cbm_detached", get_schema("minimal"), base_channels=8).model_type, "cbm_sequential")

    def test_periodic_angular_loss_and_continuous_cem_interventions(self) -> None:
        rich = get_schema("rich")
        c_loss_fn = ConceptLoss(rich)
        ang_idx = rich.index("QRS_axis_deg")

        c_raw = torch.zeros(1, 38)
        c_act = torch.zeros(1, 38)
        c_lv = torch.zeros(1, 38)
        c_gt = torch.zeros(1, 38)
        c_msk = torch.zeros(1, 38)
        c_msk[0, ang_idx] = 1.0

        # +179 deg vs -179 deg (only 2 deg apart!)
        c_act[0, ang_idx] = math.radians(179.0)
        c_gt[0, ang_idx] = math.radians(-179.0)
        loss_near = c_loss_fn(c_raw, c_act, c_lv, c_gt, c_msk)
        self.assertLess(float(loss_near.item()), 0.01)

        # Continuous CEM intervention sensitivity (even at large z = +3.5 vs -3.5)
        cem = ECGModel("cem", rich, task="both", base_channels=16)
        cem.eval()
        x = torch.randn(2, 12, 1000)
        hr_idx = rich.index("HR_bpm")
        int_a = torch.zeros(2, 38)
        int_b = torch.zeros(2, 38)
        int_m = torch.zeros(2, 38)
        int_m[:, hr_idx] = 1.0
        int_a[:, hr_idx] = -3.5
        int_b[:, hr_idx] = 3.5

        out_a = cem(x, interventions=int_a, intervention_mask=int_m)
        out_b = cem(x, interventions=int_b, intervention_mask=int_m)
        self.assertGreater(float(torch.abs(out_a["age_mu_norm"] - out_b["age_mu_norm"]).max().detach().item()), 1e-4)

        # BatchNorm-safe MC uncertainty keeps BN in eval while producing epistemic std
        mc = cem.predict_with_mc_uncertainty(x, AgeNormalizer(60.0, 15.0), n_mc=4)
        self.assertFalse(cem.training)
        self.assertEqual(tuple(mc["age_pred"].shape), (2,))
        self.assertEqual(tuple(mc["sex_prob"].shape), (2,))

    def test_500hz_all_model_families_and_mc(self) -> None:
        x_500 = torch.randn(2, 12, 5000)
        age_norm = torch.randn(2)
        sex = torch.randint(0, 2, (2,)).float()
        age_bin = torch.randint(0, 6, (2,))
        schema = get_schema("rich")
        c_gt = torch.randn(2, schema.num_concepts)
        c_msk = torch.ones(2, schema.num_concepts)

        for model_type in MODEL_TYPES:
            model = ECGModel(
                model_type=model_type,
                schema=schema,
                task="both",
                age_bins=True,
                base_channels=16,
                input_sr=500,
            )
            out = model(x_500, gt_concepts_norm=c_gt, gt_concept_mask=c_msk)
            t_loss, _ = TaskLoss(task="both", age_bins=True)(out, age_norm, sex, age_bin)
            self.assertTrue(torch.isfinite(t_loss).item())
            if model_type != "blackbox":
                c_loss = ConceptLoss(schema)(out["c_raw"], out["c_act"], out["c_logvar"], c_gt, c_msk)
                self.assertTrue(torch.isfinite(c_loss).item())
            mc = model.predict_with_mc_uncertainty(x_500, AgeNormalizer(60.0, 15.0), n_mc=3)
            self.assertEqual(tuple(mc["age_pred"].shape), (2,))
            self.assertEqual(tuple(mc["sex_prob"].shape), (2,))

    def test_bernoulli_aleatoric_variance_and_typing(self) -> None:
        hints = typing.get_type_hints(TaskLoss.forward)
        self.assertIn("return", hints)

        schema = get_schema("rich")
        model = ECGModel("cbm_sequential", schema, task="both", base_channels=16)
        model.eval()
        x = torch.randn(3, 12, 1000)

        torch.manual_seed(123)
        mc_before = model.predict_with_mc_uncertainty(x, AgeNormalizer(60.0, 15.0), n_mc=6)
        pres = model.concept_head.is_presence
        self.assertTrue(torch.all(mc_before["c_aleatoric_std"][:, pres] <= 0.5 + 1e-5))

        # Sex Law of Total Variance: aleatoric^2 + epistemic^2 == p_mean * (1 - p_mean)
        lhs = mc_before["sex_aleatoric_std"] ** 2 + mc_before["sex_epistemic_std"] ** 2
        rhs = mc_before["sex_total_std"] ** 2
        self.assertTrue(torch.allclose(lhs, rhs, atol=1e-5))

        # Perturbing untrained logvar_head on presence concepts must NOT alter presence aleatoric std
        with torch.no_grad():
            model.concept_head.logvar_head.bias[pres] += 3.0
        torch.manual_seed(123)
        mc_after = model.predict_with_mc_uncertainty(x, AgeNormalizer(60.0, 15.0), n_mc=6)
        self.assertTrue(
            torch.allclose(
                mc_before["c_aleatoric_std"][:, pres],
                mc_after["c_aleatoric_std"][:, pres],
                atol=1e-5,
            )
        )


if __name__ == "__main__":
    unittest.main()
