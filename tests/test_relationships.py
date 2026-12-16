"""Unit tests for T22: Concept–Task Relationship Analysis & relationship figures."""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from src.concept_relationships import run_concept_task_analysis
from src.visualize import (
    plot_concept_task_specificity_map,
    plot_cross_cohort_and_trajectories,
    plot_model_vs_physiology_alignment,
)

DEV_CACHE = Path("data/cache/dev")
RUNS_DIR = Path("runs")


@unittest.skipUnless((DEV_CACHE / "ptbxl_train.h5").exists(), "Run T4 dev cache build first.")
class TestConceptRelationships(unittest.TestCase):
    def test_relationship_analysis_and_plots_on_dev_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "results"
            fig_dir = Path(tmp) / "figs"
            fig_dir.mkdir(parents=True, exist_ok=True)

            report = run_concept_task_analysis(
                cache_dir=DEV_CACHE,
                runs_dir=RUNS_DIR if RUNS_DIR.exists() else None,
                out_dir=out_dir,
            )

            json_path = out_dir / "concept_task_relationships.json"
            md_path = out_dir / "concept_task_relationships.md"
            self.assertTrue(json_path.exists())
            self.assertTrue(md_path.exists())

            # Strict allow_nan=False JSON validation
            raw_text = json_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_text)
            json.dumps(parsed, allow_nan=False)

            self.assertEqual(len(parsed["schema_rich"]), 38)
            primary_key = parsed["primary_cohort"]
            self.assertIn(primary_key, parsed["cohorts"])
            primary_concepts = parsed["cohorts"][primary_key]["concepts"]
            self.assertEqual(len(primary_concepts), 42)

            # Circular-linear correlation bound [0, 1] for angle concepts
            for ang_name in ("QRS_axis_deg", "T_axis_deg"):
                cr = primary_concepts[ang_name]["age_circular_r"]
                if cr is not None:
                    self.assertTrue(0.0 <= cr <= 1.0 and math.isfinite(cr))

            # 7 physiological groups Standalone + LOGO
            gp = parsed["group_predictive_power"]
            self.assertEqual(set(gp["schemas"].keys()), {"rich", "minimal_subset", "minimal"})
            self.assertEqual(len(gp["groups"]), 7)
            for gkey, gd in gp["groups"].items():
                self.assertIn("standalone_ptbxl", gd, gkey)
                self.assertIn("logo_ptbxl", gd, gkey)
                self.assertIn("unique_delta", gd, gkey)

            # Decade trajectories (6 bins x male/female)
            traj = parsed["trajectories"][primary_key]
            self.assertEqual(len(traj["bin_labels"]), 6)
            self.assertEqual(len(traj["concepts"]["T_amp_V2"]["male"]), 6)
            self.assertEqual(len(traj["concepts"]["T_amp_V2"]["female"]), 6)

            # 38x38 collinearity symmetry and unit diagonal
            mat = parsed["collinearity"]["matrix"]
            self.assertEqual(len(mat), 38)
            for i in range(38):
                self.assertAlmostEqual(mat[i][i], 1.0, places=4)
                for j in range(i + 1, 38):
                    self.assertAlmostEqual(mat[i][j], mat[j][i], places=4)
                    self.assertTrue(-1.0 <= mat[i][j] <= 1.0)

            # Markdown contains all 7 tables
            md_text = md_path.read_text(encoding="utf-8")
            for tid in ("Table R1", "Table R2", "Table R3", "Table R4", "Table R5", "Table R6", "Table R7"):
                self.assertIn(tid, md_text)

            # All 3 new relationship figures render cleanly
            plot_concept_task_specificity_map(parsed, fig_dir)
            plot_cross_cohort_and_trajectories(parsed, fig_dir)
            plot_model_vs_physiology_alignment(parsed, fig_dir)
            for fname in (
                "concept_task_specificity_map.png",
                "concept_cross_cohort_and_trajectories.png",
                "concept_model_vs_physiology_alignment.png",
            ):
                fp = fig_dir / fname
                self.assertTrue(fp.exists(), fname)
                self.assertGreater(fp.stat().st_size, 10_000, fname)
