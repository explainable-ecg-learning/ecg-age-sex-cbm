"""Mask-aware physiological concept interventions and coupling rules."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

from .schema import ConceptSchema

_WAVE_DEPENDENTS: Dict[str, Tuple[str, ...]] = {
    "P_present": ("P_dur", "P_amp_II", "PR_dur", "PR_present"),
    "Q_present": ("Q_dur", "Q_amp_II"),
    "R_present": (
        "R_dur", "R_amp_II", "R_amp_V5", "QRS_dur", "QRS_present",
        "PR_dur", "PR_present", "ST_dur", "ST_present",
        "QT_dur", "QT_present", "QTc_Bazett", "QTc_Fridericia",
        "Sokolow_Lyon", "Cornell_voltage", "QRS_axis_deg", "QRS_T_angle_deg", "ST_dev_ant",
    ),
    "S_present": ("S_dur", "S_amp_II", "S_amp_V1"),
    "T_present": (
        "T_dur", "T_amp_II", "T_amp_V2", "T_amp_V5", "T_symmetry",
        "ST_dur", "ST_present", "QT_dur", "QT_present", "QTc_Bazett", "QTc_Fridericia",
        "T_axis_deg", "QRS_T_angle_deg",
    ),
    "U_present": ("U_dur", "U_amp_V2V3"),
    "QRS_present": ("PR_present", "ST_present", "QT_present", "QTc_Fridericia"),
}


def apply_intervention(
    values_raw: np.ndarray,
    mask: np.ndarray,
    overrides_raw: Dict[str, float],
    schema: ConceptSchema,
    preserve_coupling: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply concept overrides in physical units with optional physiological coupling.

    Supports both 1D ``(K,)`` and 2D ``(B, K)`` arrays.
    """
    vals = np.asarray(values_raw, dtype=np.float32).copy()
    msk = np.asarray(mask, dtype=np.float32).copy()
    squeezed = False
    if vals.ndim == 1:
        vals = vals[None, :]
        msk = msk[None, :]
        squeezed = True

    pinned = set(overrides_raw.keys())

    # 1. Apply explicit overrides clamped to schema limits
    for name, raw_val in overrides_raw.items():
        if name not in schema.names:
            raise KeyError(f"Concept '{name}' not in schema '{schema.name}'")
        idx = schema.index(name)
        spec = schema.specs[idx]
        if spec.kind == "angle_deg":
            v = ((float(raw_val) + 180.0) % 360.0) - 180.0
        else:
            v = float(np.clip(raw_val, spec.clamp_lo, spec.clamp_hi))
        vals[:, idx] = v
        msk[:, idx] = 1.0

    # 2. Apply physiological coupling rules
    if preserve_coupling:
        for pres_name, deps in _WAVE_DEPENDENTS.items():
            if pres_name in overrides_raw and pres_name in schema.names:
                p_idx = schema.index(pres_name)
                absent = vals[:, p_idx] < 0.5
                if np.any(absent):
                    for dep in deps:
                        if dep in pinned or dep not in schema.names:
                            continue
                        d_idx = schema.index(dep)
                        if schema.specs[d_idx].kind == "presence":
                            vals[absent, d_idx] = 0.0
                        else:
                            vals[absent, d_idx] = 0.0
                            msk[absent, d_idx] = 0.0

        # Recompute QTc if HR_bpm or QT_dur changed and QTc_* was not explicitly pinned
        if ("HR_bpm" in pinned or "QT_dur" in pinned) and (
            "HR_bpm" in schema.names and "QT_dur" in schema.names
        ):
            hr = np.clip(vals[:, schema.index("HR_bpm")], 35.0, 180.0)
            qt = vals[:, schema.index("QT_dur")]
            rr_s = 60.0 / hr
            valid = (msk[:, schema.index("HR_bpm")] > 0.5) & (msk[:, schema.index("QT_dur")] > 0.5) & (qt > 0.0)
            if "QTc_Fridericia" in schema.names and "QTc_Fridericia" not in pinned:
                idx = schema.index("QTc_Fridericia")
                spec = schema.specs[idx]
                qtc_f = np.clip(qt / np.cbrt(rr_s), spec.clamp_lo, spec.clamp_hi)
                vals[valid, idx] = qtc_f[valid]
                msk[valid, idx] = 1.0
            if "QTc_Bazett" in schema.names and "QTc_Bazett" not in pinned:
                idx = schema.index("QTc_Bazett")
                spec = schema.specs[idx]
                qtc_b = np.clip(qt / np.sqrt(rr_s), spec.clamp_lo, spec.clamp_hi)
                vals[valid, idx] = qtc_b[valid]
                msk[valid, idx] = 1.0

    if squeezed:
        return vals[0], msk[0]
    return vals, msk
