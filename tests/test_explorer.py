"""Unit and integration tests for T10/T19: FastAPI Explorer backend & security hardening."""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

_PREV_ENV: dict[str, str | None] = {}
explorer_app_mod = None


def setUpModule() -> None:
    global _PREV_ENV, explorer_app_mod
    for key, val in (
        ("ECG_CACHE_DIR", "data/cache/dev"),
        ("ECG_CACHE_DIR_500HZ", "data/cache/dev_500hz"),
        ("ECG_RUNS_DIR", "runs"),
        ("ECG_EXPLORER_MODE", "live"),
    ):
        _PREV_ENV[key] = os.environ.get(key)
        os.environ[key] = val

    from explorer import app as mod

    explorer_app_mod = importlib.reload(mod)


def tearDownModule() -> None:
    for key, orig in _PREV_ENV.items():
        if orig is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = orig
    if explorer_app_mod is not None:
        importlib.reload(explorer_app_mod)


from src.concepts.schema import CANONICAL_42  # noqa: E402

DEV_CACHE = Path("data/cache/dev")
DEV_CACHE_500 = Path("data/cache/dev_500hz")
SMOKE_BOTH = Path("runs/smoke_both")
SMOKE_AGE = Path("runs/smoke_age")
SMOKE_SEX = Path("runs/smoke_sex")
SMOKE_BOTH_500 = Path("runs/smoke_both_500hz")


@unittest.skipUnless((DEV_CACHE / "ptbxl_test.h5").exists() and (SMOKE_BOTH / "best_model.pt").exists(), "Run T4 dev cache and T6 smoke runs first.")
class TestExplorerAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._ctx = TestClient(explorer_app_mod.app)
        cls.client = cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._ctx.__exit__(None, None, None)

    def test_root_and_health(self) -> None:
        r_root = self.client.get("/")
        self.assertEqual(r_root.status_code, 200)
        for marker in (
            "tab-overview",
            "What You Can Do Here",
            "Main Study Findings",
            "best-models-drawer",
            "record-browser-drawer",
            "toggle-groups-btn",
            "zenodo-audit-drawer",
            "tab-architecture",
            "active-arch-banner",
            "cbm_independent",
            "arch-card-cbm_independent",
            "cbm_sequential",
            "arch-card-cbm_sequential",
            "6-Family Architectural Comparison",
            "ConceptEmbeddingLayer",
            "arch-training-section",
            "train-card-independent",
            "train-card-sequential",
        ):
            self.assertIn(marker, r_root.text)

        for asset in ("/static/styles.css", "/static/main.js"):
            r_static = self.client.get(asset)
            self.assertEqual(r_static.status_code, 200)

        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        data = r_health.json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("cache_dir", data)
        self.assertIn("runs_dir", data)
        self.assertIn("ptbxl_test", data["available_datasets"])
        self.assertIn("smoke_both", data["available_models"])

    def test_security_validation_and_limits(self) -> None:
        # Path traversal & private training split must be rejected cleanly with 404
        for bad_ds in ("ptbxl_train", "ptbxl_val", "../dev/ptbxl_train", "../full/ptbxl_test", "/etc/passwd"):
            r_rec = self.client.get("/records", params={"dataset": bad_ds})
            self.assertEqual(r_rec.status_code, 404, f"Expected 404 for dataset={bad_ds}, got {r_rec.status_code}")

        # Bounded n_mc > 50 rejected with 422
        r_dos = self.client.post("/infer", json={"dataset": "ptbxl_test", "idx": 0, "run_name": "smoke_both", "n_mc": 9999})
        self.assertEqual(r_dos.status_code, 422)

        # Non-finite overrides (NaN / Inf) rejected cleanly with 400 (raw JSON)
        r_nan = self.client.post(
            "/intervene",
            content='{"dataset":"ptbxl_test","idx":0,"run_name":"smoke_both","overrides_raw":{"HR_bpm":NaN}}',
            headers={"Content-Type": "application/json"},
        )
        self.assertIn(r_nan.status_code, (400, 422))

    def test_datasets_and_models(self) -> None:
        r = self.client.get("/datasets")
        self.assertEqual(r.status_code, 200)
        payload = r.json()
        ds_ids = {d["id"]: d for d in payload["datasets"]}
        self.assertIn("ptbxl_test", ds_ids)
        self.assertFalse(ds_ids["ptbxl_test"]["is_ood"])
        self.assertEqual(ds_ids["ptbxl_test"]["n_records"], 150)
        for ood_id in ("ood_georgia_ecg", "ood_chapman_shaoxing", "ood_code15"):
            self.assertIn(ood_id, ds_ids)
            self.assertTrue(ds_ids[ood_id]["is_ood"])
            self.assertEqual(ds_ids[ood_id]["n_records"], 120)

        models = {m["run_name"]: m for m in payload["models"]}
        self.assertIn("smoke_both", models)
        self.assertEqual(models["smoke_both"]["model_type"], "cbm_sequential")
        self.assertEqual(models["smoke_both"]["concept_set"], "rich")
        self.assertEqual(models["smoke_both"]["task"], "both")
        self.assertTrue(models["smoke_both"]["age_bins"])

        self.assertIn("best_models", payload)
        self.assertGreater(len(payload["best_models"]), 0)
        for bm in payload["best_models"]:
            self.assertIn(bm["run_name"], models)
            self.assertIn(bm["task_group"], ("both", "age", "sex"))

    def test_records_listing_filters_and_detail(self) -> None:
        r_all = self.client.get("/records", params={"dataset": "ptbxl_test", "limit": 20, "offset": 0})
        self.assertEqual(r_all.status_code, 200)
        d_all = r_all.json()
        self.assertEqual(d_all["total"], 150)
        self.assertEqual(len(d_all["records"]), 20)
        first = d_all["records"][0]
        for key in ("idx", "record_id", "age", "sex_is_male", "age_bin", "is_clean", "superclasses"):
            self.assertIn(key, first)

        r_clean_m = self.client.get(
            "/records",
            params={"dataset": "ptbxl_test", "sex": "1", "clean_only": True, "age_min": 40, "age_max": 80},
        )
        self.assertEqual(r_clean_m.status_code, 200)
        for rec in r_clean_m.json()["records"]:
            self.assertEqual(rec["sex_is_male"], 1)
            self.assertEqual(rec["is_clean"], 1)
            self.assertGreaterEqual(rec["age"], 40.0)
            self.assertLessEqual(rec["age"], 80.0)

        r_det = self.client.get("/records/ptbxl_test/0")
        self.assertEqual(r_det.status_code, 200)
        det = r_det.json()
        self.assertEqual(det["dataset"], "ptbxl_test")
        self.assertEqual(det["idx"], 0)
        self.assertEqual(det["fs"], 100)
        self.assertEqual(len(det["leads"]), 12)
        self.assertEqual(len(det["signal"]), 12)
        self.assertEqual(len(det["signal"][0]), 1000)
        self.assertEqual(len(det["concepts_raw"]), len(CANONICAL_42))
        self.assertEqual(len(det["concept_mask"]), len(CANONICAL_42))

        r_alias = self.client.get("/records/0")
        self.assertEqual(r_alias.status_code, 200)
        self.assertEqual(r_alias.json()["record_id"], det["record_id"])

        r_ood = self.client.get("/records/ood_georgia_ecg/0")
        self.assertEqual(r_ood.status_code, 200)
        self.assertEqual(r_ood.json()["dataset"], "ood_georgia_ecg")

        r_mi = self.client.get("/records", params={"dataset": "ptbxl_test", "superclass": "MI"})
        self.assertEqual(r_mi.status_code, 200)
        self.assertGreater(r_mi.json()["total"], 0)
        for rec in r_mi.json()["records"]:
            self.assertIn("MI", rec["superclasses"])

        r_q = self.client.get("/records", params={"dataset": "ptbxl_test", "q": det["record_id"]})
        self.assertEqual(r_q.status_code, 200)
        self.assertTrue(any(r["record_id"] == det["record_id"] for r in r_q.json()["records"]))

        self.assertEqual(self.client.get("/records/ptbxl_test/99999").status_code, 404)
        self.assertEqual(self.client.get("/records/nonexistent_ds/0").status_code, 404)

    def test_infer_and_intervene_cbm_and_cem(self) -> None:
        # 1. Inference with cbm_sequential (smoke_both)
        r_inf = self.client.post(
            "/infer",
            json={"dataset": "ptbxl_test", "idx": 0, "run_name": "smoke_both", "n_mc": 5},
        )
        self.assertEqual(r_inf.status_code, 200)
        inf = r_inf.json()
        self.assertEqual(inf["run_name"], "smoke_both")
        self.assertEqual(inf["model_type"], "cbm_sequential")
        self.assertEqual(inf["concept_set"], "rich")
        self.assertEqual(len(inf["concepts"]), 38)
        self.assertIsNotNone(inf["age"])
        self.assertIsNotNone(inf["sex"])
        self.assertEqual(len(inf["age"]["bin_probs"]), 6)
        self.assertIsNotNone(inf["concepts"][0]["age_weight"])
        self.assertIsNotNone(inf["concepts"][0]["sex_weight"])

        # 2. Concept resolution by concept_set + model_type (canonical & legacy alias)
        r_res = self.client.post(
            "/infer",
            json={"dataset": "ood_georgia_ecg", "idx": 0, "concept_set": "rich", "model_type": "cbm_sequential", "n_mc": 3},
        )
        self.assertEqual(r_res.status_code, 200)
        self.assertEqual(r_res.json()["run_name"], "smoke_both")
        r_res_legacy = self.client.post(
            "/infer",
            json={"dataset": "ood_georgia_ecg", "idx": 0, "concept_set": "rich", "model_type": "cbm_detached", "n_mc": 3},
        )
        self.assertEqual(r_res_legacy.status_code, 200)
        self.assertEqual(r_res_legacy.json()["run_name"], "smoke_both")

        # 3. Intervention on cbm_sequential with physiological coupling (incl. axis ablation on QRS_axis_deg)
        r_int_cbm = self.client.post(
            "/intervene",
            json={
                "dataset": "ptbxl_test",
                "idx": 0,
                "run_name": "smoke_both",
                "overrides_raw": {
                    "P_present": 0.0,
                    "R_amp_V5": 4.2,
                    "HR_bpm": 145.0,
                    "QT_dur": 520.0,
                    "QRS_axis_deg": -175.0,
                },
                "preserve_coupling": True,
                "use_gt_all": False,
            },
        )
        self.assertEqual(r_int_cbm.status_code, 200)
        int_cbm = r_int_cbm.json()
        self.assertEqual(int_cbm["applied_mask"]["P_dur"], 0.0)
        self.assertEqual(int_cbm["applied_raw"]["P_dur"], 0.0)
        self.assertNotEqual(int_cbm["delta"]["age_yr"], 0.0)
        self.assertNotEqual(int_cbm["delta"]["sex_prob_male"], 0.0)

        # 4. use_gt_all=True keeps unobserved GT concepts at model's predicted c_act rather than zeroing pred_raw
        r_gt = self.client.post(
            "/intervene",
            json={
                "dataset": "ptbxl_test",
                "idx": 0,
                "run_name": "smoke_both",
                "overrides_raw": {"R_amp_II": 2.5},
                "preserve_coupling": True,
                "use_gt_all": True,
            },
        )
        self.assertEqual(r_gt.status_code, 200)
        gt_d = r_gt.json()
        self.assertEqual(gt_d["applied_raw"]["R_amp_II"], 2.5)
        unobs = [c for c in gt_d["intervened"]["concepts"] if c["mask"] <= 0.5 and c["kind"] == "continuous"]
        if unobs:
            # Unobserved GT concept retains non-zero predicted value in intervened payload
            orig_by_name = {c["name"]: c for c in gt_d["baseline"]["concepts"]}
            self.assertAlmostEqual(unobs[0]["pred_raw"], orig_by_name[unobs[0]["name"]]["pred_raw"], places=3)

        r_bad = self.client.post(
            "/intervene",
            json={"dataset": "ptbxl_test", "idx": 0, "run_name": "smoke_both", "overrides_raw": {"NOT_A_CONCEPT": 1.0}},
        )
        self.assertEqual(r_bad.status_code, 400)

    def test_cem_smoke_age_and_blackbox_smoke_sex(self) -> None:
        if not (SMOKE_AGE / "best_model.pt").exists():
            self.skipTest("runs/smoke_age not built.")
        r_cem = self.client.post("/infer", json={"dataset": "ptbxl_test", "idx": 0, "run_name": "smoke_age", "n_mc": 3})
        self.assertEqual(r_cem.status_code, 200)
        weights = [c["age_weight"] for c in r_cem.json()["concepts"] if c["age_weight"] is not None]
        self.assertTrue(any(w < 0.0 for w in weights), "Expected signed (negative and positive) CEM age weights.")

        r_int_cem = self.client.post(
            "/intervene",
            json={
                "dataset": "ptbxl_test",
                "idx": 0,
                "run_name": "smoke_age",
                "overrides_raw": {"HR_bpm": 150.0, "QT_dur": 540.0, "QRS_dur": 190.0},
                "preserve_coupling": True,
                "use_gt_all": False,
            },
        )
        self.assertEqual(r_int_cem.status_code, 200)
        self.assertNotEqual(r_int_cem.json()["delta"]["age_yr"], 0.0)

        if not (SMOKE_SEX / "best_model.pt").exists():
            self.skipTest("runs/smoke_sex not built.")
        r_bb_inf = self.client.post("/infer", json={"dataset": "ptbxl_test", "idx": 0, "run_name": "smoke_sex", "n_mc": 3})
        self.assertEqual(r_bb_inf.status_code, 200)
        self.assertEqual(r_bb_inf.json()["concepts"], [])
        r_bb = self.client.post(
            "/intervene",
            json={"dataset": "ptbxl_test", "idx": 0, "run_name": "smoke_sex", "overrides_raw": {"HR_bpm": 120.0}},
        )
        self.assertEqual(r_bb.status_code, 200)
        self.assertEqual(r_bb.json()["delta"]["sex_prob_male"], 0.0)
        self.assertEqual(r_bb.json()["intervened"]["concepts"], [])

    def test_benchmarks_and_best_models(self) -> None:
        r = self.client.get("/benchmarks")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("summary", data)
        self.assertIn("concept_relationships", data)
        self.assertIn("zenodo_audit", data)
        self.assertIn("figures", data)
        self.assertEqual(len(data["figures"]), 15)
        r_asset = self.client.get("/assets/benchmark_ptbxl.png")
        self.assertEqual(r_asset.status_code, 200)
        r_html = self.client.get("/")
        self.assertEqual(r_html.status_code, 200)
        self.assertIn("figures-gallery", r_html.text)
        self.assertIn("figure-lightbox", r_html.text)
        if (Path("experiments/results/concept_task_relationships.json")).exists():
            self.assertIsInstance(data["concept_relationships"], dict)
            self.assertIn("cohorts", data["concept_relationships"])
            self.assertEqual(len(data["concept_relationships"].get("schema_rich", [])), 38)
        if (Path("runs/validation/zenodo_extractor_audit/summary.json")).exists():
            self.assertIsNotNone(data["zenodo_audit"])
            self.assertIn("n_records", data["zenodo_audit"])

        # Strict check on _detect_cache_dir_500hz: dev must NOT cross-fallback to full_500hz
        self.assertNotEqual(
            str(explorer_app_mod._detect_cache_dir_500hz(Path("data/cache/dev"))),
            str(explorer_app_mod.REPO_ROOT / "data" / "cache" / "full_500hz"),
        )

        # compute_best_models handles None optional metrics and non-bottleneck runs cleanly
        synth_models = [
            {"run_name": "r_cem", "model_type": "cem", "concept_set": "rich", "task": "both"},
            {"run_name": "r_det", "model_type": "cbm_sequential", "concept_set": "rich", "task": "both"},
            {"run_name": "r_bb", "model_type": "blackbox", "concept_set": "rich", "task": "both"},
            {"run_name": "r_sex_cem", "model_type": "cem", "concept_set": "rich", "task": "sex"},
        ]
        synth_summary = {
            "runs": [
                {
                    "run_name": "r_cem",
                    "model_type": "cem",
                    "concept_set": "rich",
                    "task": "both",
                    "ptbxl_test": {"age": {"mae": 7.8, "r2": None}, "sex": {"auroc": 0.91, "ece": None}, "concepts": {}},
                    "ood": None,
                },
                {
                    "run_name": "r_det",
                    "model_type": "cbm_sequential",
                    "concept_set": "rich",
                    "task": "both",
                    "ptbxl_test": {"age": {"mae": 10.5, "r2": 0.4}, "sex": {"auroc": 0.78}, "concepts": {}},
                    "ood": None,
                },
                {
                    "run_name": "r_bb",
                    "model_type": "blackbox",
                    "concept_set": "rich",
                    "task": "both",
                    "ptbxl_test": {"age": {"mae": 7.4, "r2": 0.68}, "sex": {"auroc": 0.91}},
                    "ood": None,
                },
                {
                    "run_name": "r_sex_cem",
                    "model_type": "cem",
                    "concept_set": "rich",
                    "task": "sex",
                    "ptbxl_test": {"sex": {"auroc": 0.90}},
                    "ood": None,
                },
            ]
        }
        best = explorer_app_mod.compute_best_models(synth_models, synth_summary)
        self.assertGreaterEqual(len(best), 4)
        age_best = next(b for b in best if b["id"] == "age_overall")
        self.assertNotIn("Zero task-grad", age_best["detail"])

        # Live /infer deterministic prediction matches /intervene baseline exactly
        r_inf = self.client.post("/infer", json={"dataset": "ptbxl_test", "idx": 0, "run_name": "smoke_both", "n_mc": 6})
        r_int = self.client.post("/intervene", json={"dataset": "ptbxl_test", "idx": 0, "run_name": "smoke_both", "overrides_raw": {}})
        self.assertEqual(r_inf.status_code, 200)
        self.assertEqual(r_int.status_code, 200)
        self.assertAlmostEqual(r_inf.json()["age"]["pred"], r_int.json()["baseline"]["age"]["pred"], places=4)
        self.assertAlmostEqual(r_inf.json()["sex"]["prob_male"], r_int.json()["baseline"]["sex"]["prob_male"], places=4)

    def test_native_500hz_infer_and_intervene(self) -> None:
        if not ((SMOKE_BOTH_500 / "best_model.pt").exists() and (DEV_CACHE_500 / "ptbxl_test.h5").exists()):
            self.skipTest("runs/smoke_both_500hz or data/cache/dev_500hz not built.")
        r500_inf = self.client.post(
            "/infer", json={"dataset": "ptbxl_test", "idx": 0, "run_name": "smoke_both_500hz", "n_mc": 3}
        )
        self.assertEqual(r500_inf.status_code, 200)
        self.assertEqual(r500_inf.json()["input_sr"], 500)
        r500_int = self.client.post(
            "/intervene",
            json={
                "dataset": "ptbxl_test",
                "idx": 0,
                "run_name": "smoke_both_500hz",
                "overrides_raw": {"HR_bpm": 140.0, "QT_dur": 520.0, "QRS_axis_deg": 175.0},
            },
        )
        self.assertEqual(r500_int.status_code, 200)
        self.assertEqual(r500_int.json()["intervened"]["input_sr"], 500)

    def test_counterfactual_endpoint(self) -> None:
        for preset in ("flip_sex", "age_younger_15", "flip_both"):
            r_cf = self.client.post(
                "/counterfactual",
                json={
                    "dataset": "ptbxl_test",
                    "idx": 0,
                    "run_name": "smoke_both",
                    "preset": preset,
                    "max_concepts": 5,
                    "preserve_coupling": True,
                    "keep_other_task": True,
                },
            )
            self.assertEqual(r_cf.status_code, 200, r_cf.text)
            payload = r_cf.json()
            for key in ("baseline", "intervened", "delta", "applied_raw", "applied_mask", "overrides_raw", "counterfactual"):
                self.assertIn(key, payload)
            self.assertEqual(payload["counterfactual"]["preset"], preset)
            self.assertIsInstance(payload["counterfactual"]["achieved"], bool)
            self.assertLessEqual(payload["counterfactual"]["n_changed"], 5)

            # Applying overrides_raw via /intervene matches /counterfactual intervened predictions
            r_int = self.client.post(
                "/intervene",
                json={
                    "dataset": "ptbxl_test",
                    "idx": 0,
                    "run_name": "smoke_both",
                    "overrides_raw": payload["overrides_raw"],
                    "preserve_coupling": True,
                },
            )
            self.assertEqual(r_int.status_code, 200)
            self.assertAlmostEqual(
                r_int.json()["intervened"]["age"]["pred"],
                payload["intervened"]["age"]["pred"],
                places=3,
            )
            self.assertAlmostEqual(
                r_int.json()["intervened"]["sex"]["prob_male"],
                payload["intervened"]["sex"]["prob_male"],
                places=3,
            )

        # Invalid preset -> 400
        r_bad = self.client.post(
            "/counterfactual",
            json={"dataset": "ptbxl_test", "idx": 0, "run_name": "smoke_both", "preset": "not_a_preset"},
        )
        self.assertEqual(r_bad.status_code, 400)

        # Task mismatch: flip_sex on smoke_age -> 400
        if (SMOKE_AGE / "best_model.pt").exists():
            r_mis = self.client.post(
                "/counterfactual",
                json={"dataset": "ptbxl_test", "idx": 0, "run_name": "smoke_age", "preset": "flip_sex"},
            )
            self.assertEqual(r_mis.status_code, 400)

        # Non-bottleneck run (black_box_sex / smoke_sex): verify graceful response or 400 if no concept bottleneck
        if (SMOKE_SEX / "best_model.pt").exists():
            r_sex = self.client.post(
                "/counterfactual",
                json={"dataset": "ptbxl_test", "idx": 0, "run_name": "smoke_sex", "preset": "flip_sex"},
            )
            self.assertEqual(r_sex.status_code, 200)
            self.assertIsInstance(r_sex.json()["counterfactual"]["achieved"], bool)


DEFAULT_PRECALC = Path("explorer/precalc")


class TestExplorerPrecalcMode(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = None
        if (DEFAULT_PRECALC / "manifest.json.gz").exists():
            cls.precalc_dir = DEFAULT_PRECALC
        elif (DEV_CACHE / "ptbxl_test.h5").exists() and (SMOKE_BOTH / "best_model.pt").exists():
            from explorer.build_vercel import build_vercel_bundle

            cls._tmpdir = tempfile.TemporaryDirectory()
            tmp_root = Path(cls._tmpdir.name)
            cls.precalc_dir = tmp_root / "precalc"
            build_vercel_bundle(
                cache_dir=DEV_CACHE,
                cache_dir_500hz=DEV_CACHE_500 if (DEV_CACHE_500 / "ptbxl_test.h5").exists() else None,
                runs_dir=Path("runs"),
                out_dir=tmp_root / "vercel",
                n_ptbxl=2,
                n_ood=1,
                precalc_dir=cls.precalc_dir,
            )
        else:
            raise unittest.SkipTest("Neither explorer/precalc nor dev+smoke runs available.")

        cls._prev_env = {}
        for key, val in (
            ("ECG_EXPLORER_MODE", "precalc"),
            ("ECG_PRECALC_DIR", str(cls.precalc_dir)),
        ):
            cls._prev_env[key] = os.environ.get(key)
            os.environ[key] = val

        from explorer import app as mod

        cls.mod = importlib.reload(mod)
        cls._ctx = TestClient(cls.mod.app)
        cls.client = cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_ctx"):
            cls._ctx.__exit__(None, None, None)
        for key, orig in getattr(cls, "_prev_env", {}).items():
            if orig is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = orig
        if hasattr(cls, "mod"):
            importlib.reload(cls.mod)
        if getattr(cls, "_tmpdir", None) is not None:
            cls._tmpdir.cleanup()

    def test_precalc_health_records_benchmarks_and_security(self) -> None:
        rh = self.client.get("/health")
        self.assertEqual(rh.status_code, 200)
        h = rh.json()
        self.assertEqual(h["status"], "ok")
        self.assertEqual(h["mode"], "precalc")
        self.assertTrue(h["precalculated_counterfactuals"])
        self.assertIn("ptbxl_test", h["available_datasets"])

        rds = self.client.get("/datasets")
        self.assertEqual(rds.status_code, 200)
        ds = rds.json()
        self.assertGreaterEqual(len(ds["datasets"]), 1)
        self.assertGreaterEqual(len(ds["models"]), 1)

        rlist = self.client.get("/records?dataset=ptbxl_test&limit=10&offset=0")
        self.assertEqual(rlist.status_code, 200)
        recs = rlist.json()["records"]
        self.assertGreaterEqual(len(recs), 1)
        idx0 = recs[0]["idx"]

        rrec = self.client.get(f"/records/ptbxl_test/{idx0}")
        self.assertEqual(rrec.status_code, 200)
        rjson = rrec.json()
        self.assertEqual(rjson["idx"], idx0)
        self.assertEqual(len(rjson["signal"]), 12)

        rbm = self.client.get("/benchmarks")
        self.assertEqual(rbm.status_code, 200)

        # Path traversal & split isolation preserved in precalc mode
        for bad_ds in ("ptbxl_train", "../full/ptbxl_test", "/etc/passwd"):
            r404 = self.client.get(f"/records?dataset={bad_ds}")
            self.assertEqual(r404.status_code, 404)

    def test_precalc_infer_intervene_and_counterfactual(self) -> None:
        ds = self.client.get("/datasets").json()
        recs = self.client.get("/records?dataset=ptbxl_test&limit=5").json()["records"]
        idx0 = recs[0]["idx"]
        both_run = next(
            m["run_name"]
            for m in ds["models"]
            if m["task"] == "both" and m["model_type"] in {"cbm_independent", "cbm_sequential", "cbm_joint", "cem"}
        )

        r_inf = self.client.post("/infer", json={"dataset": "ptbxl_test", "idx": idx0, "run_name": both_run, "n_mc": 5})
        self.assertEqual(r_inf.status_code, 200, r_inf.text)
        inf_j = r_inf.json()
        self.assertGreater(len(inf_j["concepts"]), 0)
        self.assertIsNotNone(inf_j["age"])
        self.assertIsNotNone(inf_j["sex"])

        # Intervene + validation checks
        r_int = self.client.post(
            "/intervene",
            json={
                "dataset": "ptbxl_test",
                "idx": idx0,
                "run_name": both_run,
                "overrides_raw": {"HR_bpm": 120.0, "T_amp_V2": 0.25},
                "preserve_coupling": True,
            },
        )
        self.assertEqual(r_int.status_code, 200, r_int.text)
        self.assertAlmostEqual(r_int.json()["baseline"]["age"]["pred"], inf_j["age"]["pred"], places=3)

        r_bad_c = self.client.post(
            "/intervene",
            json={"dataset": "ptbxl_test", "idx": idx0, "run_name": both_run, "overrides_raw": {"nonexistent": 1.0}},
        )
        self.assertEqual(r_bad_c.status_code, 400)

        # Default max_concepts=5 (uses precalculated counterfactual) + custom max_concepts=3 (pure-NumPy solve)
        for max_k in (5, 3):
            r_cf = self.client.post(
                "/counterfactual",
                json={
                    "dataset": "ptbxl_test",
                    "idx": idx0,
                    "run_name": both_run,
                    "preset": "flip_sex",
                    "max_concepts": max_k,
                    "preserve_coupling": True,
                    "keep_other_task": True,
                },
            )
            self.assertEqual(r_cf.status_code, 200, r_cf.text)
            cf_j = r_cf.json()
            self.assertEqual(cf_j["counterfactual"]["preset"], "flip_sex")
            self.assertLessEqual(cf_j["counterfactual"]["n_changed"], max_k)

            # Replaying counterfactual overrides_raw via /intervene must match /counterfactual intervened outputs
            r_replay = self.client.post(
                "/intervene",
                json={
                    "dataset": "ptbxl_test",
                    "idx": idx0,
                    "run_name": both_run,
                    "overrides_raw": cf_j["overrides_raw"],
                    "preserve_coupling": True,
                },
            )
            self.assertEqual(r_replay.status_code, 200)
            self.assertAlmostEqual(
                r_replay.json()["intervened"]["sex"]["prob_male"],
                cf_j["intervened"]["sex"]["prob_male"],
                places=4,
            )

        # Invalid preset -> 400; task mismatch -> 400
        r_bad_p = self.client.post(
            "/counterfactual",
            json={"dataset": "ptbxl_test", "idx": idx0, "run_name": both_run, "preset": "bad_preset"},
        )
        self.assertEqual(r_bad_p.status_code, 400)

        age_only = next((m["run_name"] for m in ds["models"] if m["task"] == "age"), None)
        if age_only is not None:
            r_mis = self.client.post(
                "/counterfactual",
                json={"dataset": "ptbxl_test", "idx": idx0, "run_name": age_only, "preset": "flip_sex"},
            )
            self.assertEqual(r_mis.status_code, 400)

    def test_zero_pytorch_subprocess_isolation(self) -> None:
        script = """
import sys
sys.modules["torch"] = None
sys.modules["h5py"] = None
sys.modules["yaml"] = None
sys.modules["scipy"] = None
sys.modules["sklearn"] = None
from fastapi.testclient import TestClient
from explorer.app import app

with TestClient(app) as c:
    rh = c.get("/health")
    assert rh.status_code == 200 and rh.json()["mode"] == "precalc", rh.text
    ds = c.get("/datasets").json()
    recs = c.get("/records?dataset=ptbxl_test&limit=1").json()["records"]
    idx0 = recs[0]["idx"]
    rname = next(
        m["run_name"] for m in ds["models"]
        if m["task"] == "both" and m["model_type"] in {"cbm_independent", "cbm_sequential", "cbm_joint", "cem"}
    )
    ri = c.post("/infer", json={"dataset": "ptbxl_test", "idx": idx0, "run_name": rname})
    assert ri.status_code == 200, ri.text
    rv = c.post("/intervene", json={"dataset": "ptbxl_test", "idx": idx0, "run_name": rname, "overrides_raw": {"HR_bpm": 115.0}})
    assert rv.status_code == 200, rv.text
    rc = c.post("/counterfactual", json={"dataset": "ptbxl_test", "idx": idx0, "run_name": rname, "preset": "flip_sex", "max_concepts": 5})
    assert rc.status_code == 200, rc.text
print("ZERO_TORCH_OK")
"""
        env = os.environ.copy()
        env["EXPLORER_MODE"] = "precalc"
        env["PRECALC_DIR"] = str(self.precalc_dir)
        env.pop("ECG_EXPLORER_MODE", None)
        env.pop("ECG_PRECALC_DIR", None)
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("ZERO_TORCH_OK", proc.stdout)

    def test_build_vercel_from_precalc_stdlib(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "vercel_out"
            script = f"""
import sys
for blocked in ("torch", "numpy", "h5py", "scipy", "sklearn", "yaml", "fastapi"):
    sys.modules[blocked] = None
from pathlib import Path
from explorer.build_vercel_from_precalc import build_from_precalc
build_from_precalc(precalc_dir=Path({str(self.precalc_dir)!r}), out_dir=Path({str(out_dir)!r}))
print("STDLIB_BUILD_OK")
"""
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("STDLIB_BUILD_OK", proc.stdout)
            html = (out_dir / "index.html").read_text(encoding="utf-8")
            self.assertIn("window.ECG_STATIC_MODE = true", html)
            for marker in (
            "tab-overview",
            "What You Can Do Here",
            "Main Study Findings",
            "best-models-drawer",
            "record-browser-drawer",
            "toggle-groups-btn",
            "zenodo-audit-drawer",
            "tab-architecture",
            "active-arch-banner",
            "cbm_independent",
            "arch-card-cbm_independent",
            "cbm_sequential",
            "arch-card-cbm_sequential",
            "6-Family Architectural Comparison",
            "ConceptEmbeddingLayer",
            "arch-training-section",
            "train-card-independent",
            "train-card-sequential",
        ):
                self.assertIn(marker, html)
            self.assertTrue((out_dir / "static" / "manifest.json").is_file())
            self.assertTrue((out_dir / "static" / "benchmarks.json").is_file())
            self.assertTrue(any((out_dir / "static" / "records").rglob("*.json")))
            self.assertTrue((out_dir / "assets" / "benchmark_ptbxl.png").is_file())
            self.assertIn("figures-gallery", html)
            self.assertIn("figure-lightbox", html)


if __name__ == "__main__":
    unittest.main()
