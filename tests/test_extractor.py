"""Unit tests for the 500 Hz NeuroKit2 concept extractor using synthetic calibrated ECG waveforms."""
from __future__ import annotations

import unittest

import numpy as np

from src.concepts.extractor import extract_concepts_500hz
from src.concepts.schema import CANONICAL_42

_NAME_TO_IDX = {s.name: i for i, s in enumerate(CANONICAL_42)}


def _make_synthetic_ecg_500hz(fs: int = 500, dur_s: float = 10.0, hr_bpm: float = 70.0, qs_lead2: bool = False) -> np.ndarray:
    T = int(fs * dur_s)
    t = np.arange(T, dtype=np.float64) / float(fs)
    sig = np.zeros((12, T), dtype=np.float32)

    rr = 60.0 / hr_bpm
    beat_times = np.arange(0.45, dur_s - 0.5, rr)

    def _gauss(tc: float, w: float, amp: float) -> np.ndarray:
        return amp * np.exp(-0.5 * ((t - tc) / w) ** 2)

    lead_ii = np.zeros(T, dtype=np.float64)
    lead_i = np.zeros(T, dtype=np.float64)
    lead_v2 = np.zeros(T, dtype=np.float64)
    lead_v5 = np.zeros(T, dtype=np.float64)
    lead_v1 = np.zeros(T, dtype=np.float64)

    for bt in beat_times:
        # P wave (-160 ms), QRS complex (0 ms), T wave (+260 ms)
        lead_ii += _gauss(bt - 0.16, 0.022, 0.14)
        if qs_lead2:
            lead_ii += _gauss(bt, 0.014, -0.80)  # Deep QS pattern (R_amp_II ~ 0 < 0.05 mV)
        else:
            lead_ii += _gauss(bt - 0.022, 0.008, -0.10) + _gauss(bt, 0.012, 1.10) + _gauss(bt + 0.024, 0.009, -0.18)
        lead_ii += _gauss(bt + 0.25, 0.045, 0.30)

        lead_i += _gauss(bt - 0.16, 0.022, 0.10) + _gauss(bt, 0.012, 0.70) + _gauss(bt + 0.25, 0.045, 0.22)
        lead_v5 += _gauss(bt - 0.16, 0.022, 0.08) + _gauss(bt, 0.012, 1.35) + _gauss(bt + 0.25, 0.045, 0.35)
        lead_v2 += _gauss(bt, 0.012, 0.45) + _gauss(bt + 0.24, 0.045, 0.40)
        lead_v1 += _gauss(bt, 0.012, -0.90)

    # Slight physiologic baseline stability + negligible sensor noise
    rng = np.random.default_rng(7)
    sig[0] = (lead_i + rng.normal(0, 0.004, T)).astype(np.float32)      # I
    sig[1] = (lead_ii + rng.normal(0, 0.004, T)).astype(np.float32)     # II
    sig[2] = sig[1] - sig[0]                                            # III = II - I
    sig[3] = -0.5 * (sig[0] + sig[1])                                   # aVR
    sig[4] = sig[0] - 0.5 * sig[1]                                      # aVL
    sig[5] = sig[1] - 0.5 * sig[0]                                      # aVF
    sig[6] = (lead_v1 + rng.normal(0, 0.004, T)).astype(np.float32)     # V1
    sig[7] = (lead_v2 + rng.normal(0, 0.004, T)).astype(np.float32)     # V2
    sig[8] = (0.7 * lead_v2 + rng.normal(0, 0.004, T)).astype(np.float32)  # V3
    sig[10] = (lead_v5 + rng.normal(0, 0.004, T)).astype(np.float32)    # V5
    sig[11] = (0.85 * lead_v5 + rng.normal(0, 0.004, T)).astype(np.float32)  # V6
    return sig


class TestExtractor(unittest.TestCase):
    def test_synthetic_normal_ecg_extraction(self) -> None:
        sig = _make_synthetic_ecg_500hz(hr_bpm=72.0, qs_lead2=False)
        vals, mask = extract_concepts_500hz(sig, fs=500)
        self.assertEqual(vals.shape, (42,))
        self.assertEqual(mask.shape, (42,))

        hr_i = _NAME_TO_IDX["HR_bpm"]
        self.assertEqual(mask[hr_i], 1.0)
        self.assertAlmostEqual(float(vals[hr_i]), 72.0, delta=6.0)
        self.assertEqual(float(vals[_NAME_TO_IDX["R_present"]]), 1.0)
        self.assertGreaterEqual(float(vals[_NAME_TO_IDX["Sokolow_Lyon"]]), 0.0)
        self.assertGreaterEqual(float(vals[_NAME_TO_IDX["Cornell_voltage"]]), 0.0)

    def test_qs_lead2_yields_non_degenerate_r_present(self) -> None:
        sig_qs = _make_synthetic_ecg_500hz(hr_bpm=68.0, qs_lead2=True)
        vals, mask = extract_concepts_500hz(sig_qs, fs=500)
        r_idx = _NAME_TO_IDX["R_present"]
        self.assertEqual(mask[r_idx], 1.0)
        self.assertLess(float(vals[r_idx]), 0.5)

    def test_flat_signal_returns_zero_mask(self) -> None:
        flat = np.zeros((12, 5000), dtype=np.float32)
        vals, mask = extract_concepts_500hz(flat, fs=500)
        self.assertEqual(float(mask.sum()), 0.0)
        self.assertEqual(float(np.abs(vals).sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
