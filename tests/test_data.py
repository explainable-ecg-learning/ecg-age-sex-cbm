"""Unit tests for T4: dev cache integrity, zero split leakage, sex mapping, and calibrated physical mV."""
from __future__ import annotations

import unittest
from pathlib import Path

import h5py
import numpy as np

from src.concepts.schema import ConceptNormalizer
from src.data.datasets import ECGAgeSexDataset
from src.utils import AgeNormalizer

DEV_CACHE = Path("data/cache/dev")


@unittest.skipUnless((DEV_CACHE / "ptbxl_train.h5").exists(), "Run build_cache --preset dev first.")
class TestDataCache(unittest.TestCase):
    def test_zero_patient_leakage_and_demographics(self) -> None:
        splits = {}
        for s in ("train", "val", "test"):
            with h5py.File(DEV_CACHE / f"ptbxl_{s}.h5", "r") as f:
                pids = {x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in f["patient_id"][:]}
                ages = f["age"][:]
                sexes = f["sex"][:]
                sigs = f["signals"][:]
                splits[s] = pids
                self.assertTrue(np.all((ages >= 18.0) & (ages <= 89.0)))
                self.assertTrue(np.all(np.isin(sexes, [0.0, 1.0])))
                self.assertEqual(sigs.shape[1:], (12, 1000))
                self.assertTrue(np.isfinite(sigs).all())
                # Calibrated physical mV must NOT have unit per-record std == 1.0 across records
                rec_stds = sigs.astype(np.float32).std(axis=(1, 2))
                self.assertFalse(np.allclose(rec_stds, 1.0, atol=1e-2))
                self.assertLess(float(np.mean(rec_stds)), 0.7)

        self.assertTrue(splits["train"].isdisjoint(splits["val"]))
        self.assertTrue(splits["train"].isdisjoint(splits["test"]))
        self.assertTrue(splits["val"].isdisjoint(splits["test"]))

    def test_ood_caches_and_dataset_slicing(self) -> None:
        norm42 = ConceptNormalizer.load(DEV_CACHE / "normalizer_42.json")
        age_stats = AgeNormalizer.load(DEV_CACHE / "age_stats.json")

        for cset, expected_k in (("minimal", 12), ("minimal_subset", 12), ("rich", 38)):
            ds = ECGAgeSexDataset(DEV_CACHE / "ptbxl_train.h5", cset, norm42, age_stats)
            item = ds[0]
            self.assertEqual(tuple(item["signal"].shape), (12, 1000))
            self.assertEqual(tuple(item["concepts_norm"].shape), (expected_k,))
            self.assertEqual(tuple(item["concept_mask"].shape), (expected_k,))

        for cohort in ("georgia_ecg", "chapman_shaoxing", "code15"):
            p = DEV_CACHE / f"ood_{cohort}.h5"
            self.assertTrue(p.exists(), f"Missing {p}")
            ds_ood = ECGAgeSexDataset(p, "rich", norm42, age_stats)
            self.assertGreater(len(ds_ood), 0)
            item = ds_ood[0]
            self.assertTrue(np.isfinite(item["signal"].numpy()).all())

    @unittest.skipUnless((Path("data/cache/dev_500hz") / "ptbxl_test.h5").exists(), "Run build_cache --sampling-rate 500 first.")
    def test_dev_500hz_cache_alignment(self) -> None:
        dev500 = Path("data/cache/dev_500hz")
        norm42 = ConceptNormalizer.load(dev500 / "normalizer_42.json")
        age_stats = AgeNormalizer.load(dev500 / "age_stats.json")
        for fname in (
            "ptbxl_train.h5",
            "ptbxl_val.h5",
            "ptbxl_test.h5",
            "ood_georgia_ecg.h5",
            "ood_chapman_shaoxing.h5",
            "ood_code15.h5",
        ):
            with h5py.File(DEV_CACHE / fname, "r") as f100, h5py.File(dev500 / fname, "r") as f500:
                self.assertEqual(int(f500["signals"].shape[2]), 5000)
                self.assertEqual(list(f100["record_id"][:]), list(f500["record_id"][:]))
                self.assertTrue(np.allclose(f100["concepts_raw"][:], f500["concepts_raw"][:]))
        ds = ECGAgeSexDataset(dev500 / "ptbxl_test.h5", "rich", norm42, age_stats)
        self.assertEqual(ds.sampling_rate, 500)
        self.assertEqual(ds.shift_max, 125)
        self.assertEqual(tuple(ds[0]["signal"].shape), (12, 5000))


if __name__ == "__main__":
    unittest.main()
