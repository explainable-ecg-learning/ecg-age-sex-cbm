"""Unit tests for T2: concept schemas, normalizer, interventions, and demographic utilities."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.concepts.interventions import apply_intervention
from src.concepts.schema import CANONICAL_42, ConceptNormalizer, get_schema
from src.utils import AgeNormalizer, age_to_bin, compute_ece, parse_sex_is_male


class TestSchemasAndTargets(unittest.TestCase):
    def test_schema_sizes_and_strict_subset(self) -> None:
        canon = get_schema("canonical")
        rich = get_schema("rich")
        min_sub = get_schema("minimal_subset")
        minimal = get_schema("minimal")

        self.assertEqual(canon.num_concepts, 42)
        self.assertEqual(len(CANONICAL_42), 42)
        self.assertEqual(rich.num_concepts, 38)
        self.assertEqual(min_sub.num_concepts, 12)
        self.assertEqual(minimal.num_concepts, 12)

        # minimal_subset must be a strict subset of rich
        self.assertTrue(set(min_sub.names) < set(rich.names))
        # minimal includes interval presence flags outside rich
        self.assertIn("PR_present", minimal.names)
        self.assertNotIn("PR_present", rich.names)

        # Slicing from (N, 42) works cleanly
        arr = np.arange(42, dtype=np.float32)[None, :]
        self.assertEqual(rich.slice_canonical(arr).shape, (1, 38))
        self.assertEqual(min_sub.slice_canonical(arr).shape, (1, 12))
        self.assertEqual(minimal.slice_canonical(arr).shape, (1, 12))

    def test_normalizer_train_mask_roundtrip_and_slicing(self) -> None:
        canon = get_schema("canonical")
        rng = np.random.default_rng(7)
        vals = np.zeros((100, 42), dtype=np.float32)
        mask = np.ones((100, 42), dtype=np.float32)

        for k, spec in enumerate(canon.specs):
            if spec.kind == "presence":
                vals[:, k] = rng.uniform(0.0, 1.0, size=100)
            elif spec.kind == "angle_deg":
                vals[:, k] = rng.uniform(-180.0, 180.0, size=100)
            else:
                mid = 0.5 * (spec.clamp_lo + spec.clamp_hi)
                span = 0.15 * (spec.clamp_hi - spec.clamp_lo)
                vals[:, k] = rng.normal(mid, span, size=100)

        # Corrupt masked-out entries with huge outliers; normalizer must ignore them!
        mask[:20, canon.index("HR_bpm")] = 0.0
        vals[:20, canon.index("HR_bpm")] = 9999.0

        norm42 = ConceptNormalizer(canon).fit(vals, mask)
        z = norm42.transform(vals, mask)
        self.assertTrue(np.allclose(z[:20, canon.index("HR_bpm")], 0.0))

        # Angles map to radians [-pi, pi]
        qrs_ang_idx = canon.index("QRS_axis_deg")
        self.assertTrue(np.all(np.abs(z[:, qrs_ang_idx]) <= math.pi + 1e-5))
        rec = norm42.inverse_transform(z)
        ang_diff = np.abs(((rec[20:, qrs_ang_idx] - vals[20:, qrs_ang_idx] + 180.0) % 360.0) - 180.0)
        self.assertLess(float(ang_diff.max()), 1e-3)

        # Slicing to rich & minimal_subset preserves exact stats
        rich = get_schema("rich")
        norm_rich = norm42.slice_to_schema(rich)
        self.assertEqual(norm_rich.mean_.shape, (38,))
        self.assertAlmostEqual(
            float(norm_rich.mean_[rich.index("HR_bpm")]),
            float(norm42.mean_[canon.index("HR_bpm")]),
            places=5,
        )

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "norm.json"
            norm_rich.save(p)
            loaded = ConceptNormalizer.load(p)
            self.assertEqual(loaded.schema.name, "rich")
            self.assertTrue(np.allclose(loaded.mean_, norm_rich.mean_))

    def test_interventions_and_coupling(self) -> None:
        rich = get_schema("rich")
        vals = np.zeros(38, dtype=np.float32)
        mask = np.ones(38, dtype=np.float32)
        vals[rich.index("P_present")] = 1.0
        vals[rich.index("P_dur")] = 100.0
        vals[rich.index("P_amp_II")] = 0.15
        vals[rich.index("PR_dur")] = 160.0
        vals[rich.index("HR_bpm")] = 60.0
        vals[rich.index("QT_dur")] = 400.0

        # Ablating P_present masks P_dur, P_amp_II, PR_dur
        v2, m2 = apply_intervention(vals, mask, {"P_present": 0.0}, rich, preserve_coupling=True)
        self.assertEqual(m2[rich.index("P_dur")], 0.0)
        self.assertEqual(m2[rich.index("PR_dur")], 0.0)
        self.assertEqual(v2[rich.index("P_amp_II")], 0.0)

        # Changing HR_bpm to 120 (RR=0.5s) updates QTc_Fridericia = 400 / 0.5^(1/3) ~ 503.97
        v3, m3 = apply_intervention(vals, mask, {"HR_bpm": 120.0}, rich, preserve_coupling=True)
        self.assertAlmostEqual(float(v3[rich.index("QTc_Fridericia")]), 400.0 / (0.5 ** (1.0 / 3.0)), places=1)
        self.assertEqual(m3[rich.index("QTc_Fridericia")], 1.0)

    def test_harmonized_sex_and_age_utils(self) -> None:
        # PTB-XL: 0 -> Male (1), 1 -> Female (0)
        self.assertEqual(parse_sex_is_male(0, "ptbxl"), 1)
        self.assertEqual(parse_sex_is_male(1, "ptbxl"), 0)
        self.assertIsNone(parse_sex_is_male(2, "ptbxl"))

        # Georgia & Chapman-Shaoxing
        self.assertEqual(parse_sex_is_male("M", "georgia_ecg"), 1)
        self.assertEqual(parse_sex_is_male("Female", "chapman_shaoxing"), 0)

        # CODE-15%
        self.assertEqual(parse_sex_is_male(True, "code15"), 1)
        self.assertEqual(parse_sex_is_male(False, "code15"), 0)

        # Age bins
        self.assertEqual(age_to_bin(18), 0)
        self.assertEqual(age_to_bin(45), 1)
        self.assertEqual(age_to_bin(55), 2)
        self.assertEqual(age_to_bin(65), 3)
        self.assertEqual(age_to_bin(75), 4)
        self.assertEqual(age_to_bin(89), 5)

        an = AgeNormalizer().fit([20.0, 40.0, 60.0, 80.0])
        self.assertAlmostEqual(an.mean_, 50.0, places=4)
        self.assertAlmostEqual(float(an.inverse_transform(an.transform(63.0))), 63.0, places=4)

        ece = compute_ece(np.array([0.1, 0.9]), np.array([0, 1]))
        self.assertAlmostEqual(ece, 0.1, places=5)


if __name__ == "__main__":
    unittest.main()
