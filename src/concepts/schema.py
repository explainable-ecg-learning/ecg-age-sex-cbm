"""Concept schemas (minimal, minimal_subset, rich, canonical 42) and mask-aware ConceptNormalizer."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ConceptSpec:
    name: str
    kind: str       # "presence" | "continuous" | "angle_deg"
    group: str
    unit: str
    clamp_lo: float
    clamp_hi: float


# Unified 42-feature canonical vector:
# Indices 0..37 are the exact 38 `rich` concepts; 38..41 add interval presence fractions for `minimal`.
CANONICAL_42: Tuple[ConceptSpec, ...] = (
    # Group 1: Wave Presence (0..5)
    ConceptSpec("P_present", "presence", "1_wave_presence", "frac", 0.0, 1.0),
    ConceptSpec("Q_present", "presence", "1_wave_presence", "frac", 0.0, 1.0),
    ConceptSpec("R_present", "presence", "1_wave_presence", "frac", 0.0, 1.0),
    ConceptSpec("S_present", "presence", "1_wave_presence", "frac", 0.0, 1.0),
    ConceptSpec("T_present", "presence", "1_wave_presence", "frac", 0.0, 1.0),
    ConceptSpec("U_present", "presence", "1_wave_presence", "frac", 0.0, 1.0),
    # Group 2: Wave Durations (6..11)
    ConceptSpec("P_dur", "continuous", "2_wave_durations", "ms", 40.0, 200.0),
    ConceptSpec("Q_dur", "continuous", "2_wave_durations", "ms", 10.0, 100.0),
    ConceptSpec("R_dur", "continuous", "2_wave_durations", "ms", 20.0, 140.0),
    ConceptSpec("S_dur", "continuous", "2_wave_durations", "ms", 15.0, 140.0),
    ConceptSpec("T_dur", "continuous", "2_wave_durations", "ms", 80.0, 320.0),
    ConceptSpec("U_dur", "continuous", "2_wave_durations", "ms", 40.0, 220.0),
    # Group 3: Intervals (12..17)
    ConceptSpec("PR_dur", "continuous", "3_intervals", "ms", 80.0, 360.0),
    ConceptSpec("QRS_dur", "continuous", "3_intervals", "ms", 50.0, 220.0),
    ConceptSpec("ST_dur", "continuous", "3_intervals", "ms", 30.0, 220.0),
    ConceptSpec("QT_dur", "continuous", "3_intervals", "ms", 240.0, 620.0),
    ConceptSpec("QTc_Bazett", "continuous", "3_intervals", "ms", 300.0, 620.0),
    ConceptSpec("QTc_Fridericia", "continuous", "3_intervals", "ms", 300.0, 600.0),
    # Group 4: Lead-II + Precordial U Amplitudes (18..23)
    ConceptSpec("P_amp_II", "continuous", "4_lead2_u_amps", "mV", -0.5, 0.8),
    ConceptSpec("Q_amp_II", "continuous", "4_lead2_u_amps", "mV", -1.5, 0.0),
    ConceptSpec("R_amp_II", "continuous", "4_lead2_u_amps", "mV", 0.0, 4.0),
    ConceptSpec("S_amp_II", "continuous", "4_lead2_u_amps", "mV", -3.0, 0.0),
    ConceptSpec("T_amp_II", "continuous", "4_lead2_u_amps", "mV", -1.5, 2.0),
    ConceptSpec("U_amp_V2V3", "continuous", "4_lead2_u_amps", "mV", -0.3, 0.6),
    # Group 5: Precordial Voltages (24..29)
    ConceptSpec("R_amp_V5", "continuous", "5_precordial_voltages", "mV", 0.0, 5.0),
    ConceptSpec("S_amp_V1", "continuous", "5_precordial_voltages", "mV", -4.0, 0.0),
    ConceptSpec("Sokolow_Lyon", "continuous", "5_precordial_voltages", "mV", 0.0, 7.0),
    ConceptSpec("Cornell_voltage", "continuous", "5_precordial_voltages", "mV", 0.0, 6.0),
    ConceptSpec("T_amp_V2", "continuous", "5_precordial_voltages", "mV", -1.5, 2.5),
    ConceptSpec("T_amp_V5", "continuous", "5_precordial_voltages", "mV", -1.5, 2.0),
    # Group 6: Axes & Repolarization (30..34)
    ConceptSpec("QRS_axis_deg", "angle_deg", "6_axes_repol", "deg", -180.0, 180.0),
    ConceptSpec("T_axis_deg", "angle_deg", "6_axes_repol", "deg", -180.0, 180.0),
    ConceptSpec("QRS_T_angle_deg", "continuous", "6_axes_repol", "deg", 0.0, 180.0),
    ConceptSpec("ST_dev_ant", "continuous", "6_axes_repol", "mV", -0.8, 1.0),
    ConceptSpec("T_symmetry", "continuous", "6_axes_repol", "ratio", 0.1, 5.0),
    # Group 7: Rhythm & HRV (35..37)
    ConceptSpec("HR_bpm", "continuous", "7_rhythm_hrv", "bpm", 35.0, 180.0),
    ConceptSpec("RR_std_ms", "continuous", "7_rhythm_hrv", "ms", 0.0, 300.0),
    ConceptSpec("RMSSD_ms", "continuous", "7_rhythm_hrv", "ms", 0.0, 300.0),
    # Extra interval presence fractions for `minimal` (38..41)
    ConceptSpec("PR_present", "presence", "1_interval_presence", "frac", 0.0, 1.0),
    ConceptSpec("QRS_present", "presence", "1_interval_presence", "frac", 0.0, 1.0),
    ConceptSpec("ST_present", "presence", "1_interval_presence", "frac", 0.0, 1.0),
    ConceptSpec("QT_present", "presence", "1_interval_presence", "frac", 0.0, 1.0),
)

_CANONICAL_NAME_TO_IDX: Dict[str, int] = {s.name: i for i, s in enumerate(CANONICAL_42)}

_SCHEMA_DEFINITIONS: Dict[str, Tuple[str, ...]] = {
    "canonical": tuple(s.name for s in CANONICAL_42),
    "rich": tuple(s.name for s in CANONICAL_42[:38]),
    "minimal_subset": (
        "P_present", "Q_present", "R_present", "S_present", "T_present", "U_present",
        "PR_dur", "QRS_dur", "ST_dur", "QT_dur",
        "HR_bpm", "QTc_Fridericia",
    ),
    "minimal": (
        "P_present", "Q_present", "R_present", "S_present", "T_present", "U_present",
        "PR_present", "QRS_present", "ST_present", "QT_present",
        "HR_bpm", "QTc_Fridericia",
    ),
}

CONCEPT_SET_NAMES: Tuple[str, ...] = ("minimal", "minimal_subset", "rich")


class ConceptSchema:
    """Ordered concept schema with canonical index mapping and typed masks."""

    def __init__(self, name: str, specs: Sequence[ConceptSpec], canonical_indices: Sequence[int]) -> None:
        self.name = name
        self.specs: Tuple[ConceptSpec, ...] = tuple(specs)
        self.canonical_indices: Tuple[int, ...] = tuple(canonical_indices)
        self.names: Tuple[str, ...] = tuple(s.name for s in self.specs)
        self.kinds: Tuple[str, ...] = tuple(s.kind for s in self.specs)
        self._name_to_idx: Dict[str, int] = {s.name: i for i, s in enumerate(self.specs)}
        self.presence_indices: Tuple[int, ...] = tuple(
            i for i, s in enumerate(self.specs) if s.kind == "presence"
        )
        self.continuous_indices: Tuple[int, ...] = tuple(
            i for i, s in enumerate(self.specs) if s.kind == "continuous"
        )
        self.angle_indices: Tuple[int, ...] = tuple(
            i for i, s in enumerate(self.specs) if s.kind == "angle_deg"
        )

    @property
    def num_concepts(self) -> int:
        return len(self.specs)

    def index(self, concept_name: str) -> int:
        return self._name_to_idx[concept_name]

    def slice_canonical(self, arr: np.ndarray) -> np.ndarray:
        """Slice (..., 42) array into (..., K) matching this schema."""
        return arr[..., list(self.canonical_indices)]

    def clamp_raw(self, values_raw: np.ndarray) -> np.ndarray:
        out = np.asarray(values_raw, dtype=np.float32).copy()
        for k, spec in enumerate(self.specs):
            if spec.kind == "angle_deg":
                out[..., k] = ((out[..., k] + 180.0) % 360.0) - 180.0
            else:
                out[..., k] = np.clip(out[..., k], spec.clamp_lo, spec.clamp_hi)
        return out


def get_schema(name: str) -> ConceptSchema:
    key = name.strip().lower()
    if key not in _SCHEMA_DEFINITIONS:
        raise ValueError(f"Unknown concept schema '{name}'. Expected one of {list(_SCHEMA_DEFINITIONS)}")
    names = _SCHEMA_DEFINITIONS[key]
    idxs = [_CANONICAL_NAME_TO_IDX[n] for n in names]
    specs = [CANONICAL_42[i] for i in idxs]
    return ConceptSchema(key, specs, idxs)


def wrap_deg(deg: np.ndarray | float) -> np.ndarray | float:
    return ((deg + 180.0) % 360.0) - 180.0


class ConceptNormalizer:
    """Train-only quantile-clipped z-normalizer for continuous concepts, passthrough for presence,
    and degree<->radian conversion for circular frontal-axis angles.
    """

    def __init__(
        self,
        schema: ConceptSchema,
        q_lo: float = 0.01,
        q_hi: float = 0.99,
        clip_z: float = 4.0,
    ) -> None:
        self.schema = schema
        self.q_lo = float(q_lo)
        self.q_hi = float(q_hi)
        self.clip_z = float(clip_z)
        K = schema.num_concepts
        self.lo_ = np.array([s.clamp_lo for s in schema.specs], dtype=np.float32)
        self.hi_ = np.array([s.clamp_hi for s in schema.specs], dtype=np.float32)
        self.mean_ = np.zeros(K, dtype=np.float32)
        self.std_ = np.ones(K, dtype=np.float32)
        self.fitted_ = False

    def fit(self, values_raw: np.ndarray, mask: np.ndarray) -> "ConceptNormalizer":
        vals = np.asarray(values_raw, dtype=np.float64)
        msk = np.asarray(mask, dtype=np.float64) > 0.5
        K = self.schema.num_concepts
        if vals.shape[-1] != K or msk.shape != vals.shape:
            raise ValueError(f"Expected shape (..., {K}), got values={vals.shape}, mask={msk.shape}")

        lo = np.array([s.clamp_lo for s in self.schema.specs], dtype=np.float64)
        hi = np.array([s.clamp_hi for s in self.schema.specs], dtype=np.float64)
        mean = np.zeros(K, dtype=np.float64)
        std = np.ones(K, dtype=np.float64)

        for k, spec in enumerate(self.schema.specs):
            if spec.kind != "continuous":
                continue
            obs = vals[..., k][msk[..., k]]
            obs = obs[np.isfinite(obs)]
            if obs.size < 10:
                mean[k] = 0.5 * (spec.clamp_lo + spec.clamp_hi)
                std[k] = max(0.25 * (spec.clamp_hi - spec.clamp_lo), 1.0)
                continue
            obs = np.clip(obs, spec.clamp_lo, spec.clamp_hi)
            ql = float(np.quantile(obs, self.q_lo))
            qh = float(np.quantile(obs, self.q_hi))
            if qh <= ql:
                ql, qh = spec.clamp_lo, spec.clamp_hi
            lo[k] = max(spec.clamp_lo, ql)
            hi[k] = min(spec.clamp_hi, qh)
            clipped = np.clip(obs, lo[k], hi[k])
            mean[k] = float(clipped.mean())
            std[k] = float(max(clipped.std(), 1e-6))

        self.lo_ = lo.astype(np.float32)
        self.hi_ = hi.astype(np.float32)
        self.mean_ = mean.astype(np.float32)
        self.std_ = std.astype(np.float32)
        self.fitted_ = True
        return self

    def transform(self, values_raw: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        vals = np.asarray(values_raw, dtype=np.float32)
        out = np.zeros_like(vals, dtype=np.float32)
        for k, spec in enumerate(self.schema.specs):
            col = vals[..., k]
            if spec.kind == "presence":
                out[..., k] = np.clip(col, 0.0, 1.0)
            elif spec.kind == "angle_deg":
                wrapped = wrap_deg(col)
                out[..., k] = wrapped * (math.pi / 180.0)
            else:
                z = (col - self.mean_[k]) / self.std_[k]
                out[..., k] = np.clip(z, -self.clip_z, self.clip_z)
        if mask is not None:
            m = np.asarray(mask, dtype=np.float32) > 0.5
            out = np.where(m, out, 0.0).astype(np.float32)
        return out

    def inverse_transform(self, values_norm: np.ndarray) -> np.ndarray:
        vals = np.asarray(values_norm, dtype=np.float32)
        out = np.zeros_like(vals, dtype=np.float32)
        for k, spec in enumerate(self.schema.specs):
            col = vals[..., k]
            if spec.kind == "presence":
                out[..., k] = np.clip(col, 0.0, 1.0)
            elif spec.kind == "angle_deg":
                deg = col * (180.0 / math.pi)
                out[..., k] = wrap_deg(deg)
            else:
                raw = col * self.std_[k] + self.mean_[k]
                out[..., k] = np.clip(raw, spec.clamp_lo, spec.clamp_hi)
        return out

    def slice_to_schema(self, target_schema: ConceptSchema) -> "ConceptNormalizer":
        """Create a normalizer for a subset schema (e.g., canonical 42 -> rich/minimal/minimal_subset)."""
        idx = []
        for s in target_schema.specs:
            idx.append(self.schema.index(s.name))
        sliced = ConceptNormalizer(target_schema, q_lo=self.q_lo, q_hi=self.q_hi, clip_z=self.clip_z)
        sliced.lo_ = self.lo_[idx].copy()
        sliced.hi_ = self.hi_[idx].copy()
        sliced.mean_ = self.mean_[idx].copy()
        sliced.std_ = self.std_[idx].copy()
        sliced.fitted_ = self.fitted_
        return sliced

    def to_dict(self) -> dict:
        return {
            "schema": self.schema.name,
            "names": list(self.schema.names),
            "q_lo": self.q_lo,
            "q_hi": self.q_hi,
            "clip_z": self.clip_z,
            "lo": self.lo_.tolist(),
            "hi": self.hi_.tolist(),
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
            "fitted": self.fitted_,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ConceptNormalizer":
        schema = get_schema(data["schema"])
        norm = cls(schema, q_lo=data["q_lo"], q_hi=data["q_hi"], clip_z=data["clip_z"])
        norm.lo_ = np.asarray(data["lo"], dtype=np.float32)
        norm.hi_ = np.asarray(data["hi"], dtype=np.float32)
        norm.mean_ = np.asarray(data["mean"], dtype=np.float32)
        norm.std_ = np.asarray(data["std"], dtype=np.float32)
        norm.fitted_ = bool(data.get("fitted", True))
        return norm

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "ConceptNormalizer":
        return cls.from_dict(json.loads(Path(path).read_text()))
