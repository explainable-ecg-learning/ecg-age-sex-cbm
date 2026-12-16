"""500 Hz NeuroKit2 multi-lead heartbeat concept extractor producing the canonical 42-feature vector."""
from __future__ import annotations

import math
import warnings
from typing import Dict, List, Optional, Tuple

import neurokit2 as nk
import numpy as np

from src.concepts.schema import CANONICAL_42, wrap_deg

_NAME_TO_IDX: Dict[str, int] = {s.name: i for i, s in enumerate(CANONICAL_42)}

# Canonical 12-lead indices
_I, _II, _III, _AVR, _AVL, _AVF, _V1, _V2, _V3, _V4, _V5, _V6 = range(12)


def _safe_nan_array(arr: object, n_beats: int) -> np.ndarray:
    if arr is None:
        return np.full(n_beats, np.nan, dtype=np.float64)
    out = np.asarray(arr, dtype=np.float64).ravel()
    if len(out) < n_beats:
        pad = np.full(n_beats - len(out), np.nan, dtype=np.float64)
        out = np.concatenate([out, pad])
    return out[:n_beats]


def _detect_rpeaks_consensus(signal: np.ndarray, fs: int) -> np.ndarray:
    """Detect R-peaks using Lead II with fallback to V5, V2, and multi-lead RMS."""
    candidates = [signal[_II], signal[_V5], signal[_V2], np.sqrt(np.mean(signal ** 2, axis=0))]
    best_peaks = np.array([], dtype=np.int64)
    for ch in candidates:
        if not np.isfinite(ch).all() or np.std(ch) < 1e-5:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, info = nk.ecg_peaks(ch, sampling_rate=fs, method="neurokit")
            peaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=np.int64)
            peaks = peaks[(peaks >= 0) & (peaks < signal.shape[1])]
            if len(peaks) >= 3:
                rr_s = np.diff(peaks) / float(fs)
                valid_rr = (rr_s >= 0.25) & (rr_s <= 2.5)
                if valid_rr.mean() >= 0.6:
                    return peaks
            if len(peaks) > len(best_peaks):
                best_peaks = peaks
        except Exception:
            continue
    return best_peaks


def _delineate_lead(lead_sig: np.ndarray, rpeaks: np.ndarray, fs: int) -> Dict[str, np.ndarray]:
    """Run NeuroKit2 DWT delineation safely on a single lead."""
    n_beats = len(rpeaks)
    keys = (
        "ECG_P_Onsets", "ECG_P_Peaks", "ECG_P_Offsets",
        "ECG_Q_Peaks", "ECG_R_Onsets", "ECG_R_Offsets", "ECG_S_Peaks",
        "ECG_T_Onsets", "ECG_T_Peaks", "ECG_T_Offsets",
    )
    empty = {k: np.full(n_beats, np.nan, dtype=np.float64) for k in keys}
    if n_beats < 2 or not np.isfinite(lead_sig).all() or np.std(lead_sig) < 1e-5:
        return empty
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, waves = nk.ecg_delineate(
                lead_sig, rpeaks, sampling_rate=fs, method="dwt", show=False
            )
        return {k: _safe_nan_array(waves.get(k), n_beats) for k in keys}
    except Exception:
        return empty


def _valid_idx(val: float, T: int) -> Optional[int]:
    if not np.isfinite(val):
        return None
    iv = int(round(val))
    if 0 <= iv < T:
        return iv
    return None


def _beat_tp_baseline(
    lead_sig: np.ndarray,
    r_idx: int,
    t_off: Optional[int],
    next_p_on: Optional[int],
    qrs_on: Optional[int],
    fs: int,
) -> float:
    """Compute per-beat TP-segment isoelectric baseline (fallback pre-QRS PR/baseline)."""
    T = lead_sig.shape[0]
    if t_off is not None and next_p_on is not None:
        a = t_off + int(0.02 * fs)
        b = next_p_on - int(0.02 * fs)
        if b - a >= max(5, int(0.02 * fs)) and 0 <= a and b <= T:
            return float(np.median(lead_sig[a:b]))
    if qrs_on is not None:
        a = max(0, qrs_on - int(0.04 * fs))
        b = max(a + 1, qrs_on - int(0.008 * fs))
        if b <= T and b > a:
            return float(np.median(lead_sig[a:b]))
    a = max(0, r_idx - int(0.12 * fs))
    b = max(a + 1, r_idx - int(0.06 * fs))
    return float(np.median(lead_sig[a:b]))


def extract_concepts_500hz(signal_500hz: np.ndarray, fs: int = 500) -> Tuple[np.ndarray, np.ndarray]:
    """Extract canonical 42 ECG heartbeat concepts and binary masks from a (12, T) calibrated-mV ECG.

    Returns:
        values: float32 array of shape ``(42,)`` in physical units (``0.0`` where unobserved).
        mask: float32 array of shape ``(42,)`` in ``{0.0, 1.0}``.
    """
    values = np.zeros(len(CANONICAL_42), dtype=np.float32)
    mask = np.zeros(len(CANONICAL_42), dtype=np.float32)

    if signal_500hz.ndim != 2 or signal_500hz.shape[0] != 12 or signal_500hz.shape[1] < fs:
        return values, mask

    sig = np.asarray(signal_500hz, dtype=np.float64)
    if not np.isfinite(sig).all():
        sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
    T = sig.shape[1]

    def _set(name: str, val: float) -> None:
        if not np.isfinite(val):
            return
        idx = _NAME_TO_IDX[name]
        spec = CANONICAL_42[idx]
        if spec.kind == "angle_deg":
            values[idx] = float(wrap_deg(val))
        else:
            values[idx] = float(np.clip(val, spec.clamp_lo, spec.clamp_hi))
        mask[idx] = 1.0

    rpeaks = _detect_rpeaks_consensus(sig, fs)
    n_beats = len(rpeaks)
    if n_beats < 2:
        return values, mask

    # Rhythm & HRV
    rr_s = np.diff(rpeaks) / float(fs)
    rr_valid_mask = (rr_s >= 0.30) & (rr_s <= 2.0)
    rr_valid = rr_s[rr_valid_mask]
    if rr_valid.size >= 1:
        med_rr_s = float(np.median(rr_valid))
        hr_bpm = 60.0 / med_rr_s
        _set("HR_bpm", hr_bpm)
        if rr_valid.size >= 2:
            rr_ms = rr_valid * 1000.0
            _set("RR_std_ms", float(np.std(rr_ms)))
        adj_mask = rr_valid_mask[1:] & rr_valid_mask[:-1]
        if adj_mask.any():
            adj_diff_ms = (rr_s[1:] - rr_s[:-1])[adj_mask] * 1000.0
            _set("RMSSD_ms", float(np.sqrt(np.mean(adj_diff_ms ** 2))))
    else:
        med_rr_s = float(np.median(rr_s)) if rr_s.size > 0 else 0.85

    # DWT delineation on Lead II + consensus fallback on V2 and V5
    w_ii = _delineate_lead(sig[_II], rpeaks, fs)
    w_v2 = _delineate_lead(sig[_V2], rpeaks, fs)
    w_v5 = _delineate_lead(sig[_V5], rpeaks, fs)

    def _pick(key: str, b: int) -> Optional[int]:
        for w in (w_ii, w_v5, w_v2):
            v = _valid_idx(w[key][b], T)
            if v is not None:
                return v
        return None

    def _pick_same_lead(keys: Tuple[str, ...], b: int) -> Tuple[Optional[int], Dict[str, Optional[int]]]:
        for lead_idx, w in ((_II, w_ii), (_V5, w_v5), (_V2, w_v2)):
            cand = {k: _valid_idx(w[k][b], T) for k in keys}
            if all(v is not None for v in cand.values()):
                return lead_idx, cand
        return None, {k: _pick(k, b) for k in keys}

    def _refine_lead_idx(lead_idx: int, approx_idx: Optional[int], polarity: int, win_ms: float = 15.0) -> Optional[int]:
        if approx_idx is None:
            return None
        hw = int(round(win_ms * 0.001 * fs))
        a = max(0, approx_idx - hw)
        b_i = min(T, approx_idx + hw + 1)
        if b_i <= a:
            return approx_idx
        seg = sig[lead_idx, a:b_i]
        rel = int(np.argmax(seg) if polarity >= 0 else np.argmin(seg))
        return a + rel

    ms_per_sample = 1000.0 / float(fs)

    # Beat-level accumulators
    p_cnt = q_cnt = r_cnt = s_cnt = t_cnt = u_cnt = 0
    pr_cnt = qrs_cnt = st_cnt = qt_cnt = 0

    p_durs: List[float] = []
    q_durs: List[float] = []
    r_durs: List[float] = []
    s_durs: List[float] = []
    t_durs: List[float] = []
    u_durs: List[float] = []
    pr_durs: List[float] = []
    qrs_durs: List[float] = []
    st_durs: List[float] = []
    qt_durs: List[float] = []

    p_amps_ii: List[float] = []
    q_amps_ii: List[float] = []
    r_amps_ii: List[float] = []
    s_amps_ii: List[float] = []
    t_amps_ii: List[float] = []
    u_amps_v2v3: List[float] = []

    r_amps_v5: List[float] = []
    r_amps_v6: List[float] = []
    r_amps_avl: List[float] = []
    s_amps_v1: List[float] = []
    s_amps_v3: List[float] = []
    t_amps_v2: List[float] = []
    t_amps_v5: List[float] = []

    qrs_area_i: List[float] = []
    qrs_area_avf: List[float] = []
    t_area_i: List[float] = []
    t_area_avf: List[float] = []
    st_dev_ant_list: List[float] = []
    t_sym_list: List[float] = []

    for b in range(n_beats):
        r_pk = int(rpeaks[b])
        _, p_map = _pick_same_lead(("ECG_P_Onsets", "ECG_P_Offsets"), b)
        p_on = p_map["ECG_P_Onsets"]
        p_off = p_map["ECG_P_Offsets"]
        p_pk_ii = _valid_idx(w_ii["ECG_P_Peaks"][b], T)
        p_pk = p_pk_ii if p_pk_ii is not None else _refine_lead_idx(_II, _pick("ECG_P_Peaks", b), +1)

        q_pk_ii = _valid_idx(w_ii["ECG_Q_Peaks"][b], T)
        q_pk = q_pk_ii if q_pk_ii is not None else _refine_lead_idx(_II, _pick("ECG_Q_Peaks", b), -1)
        s_pk_ii = _valid_idx(w_ii["ECG_S_Peaks"][b], T)
        s_pk = s_pk_ii if s_pk_ii is not None else _refine_lead_idx(_II, _pick("ECG_S_Peaks", b), -1)

        _, qrs_map = _pick_same_lead(("ECG_R_Onsets", "ECG_R_Offsets"), b)
        qrs_on = qrs_map["ECG_R_Onsets"]
        qrs_off = qrs_map["ECG_R_Offsets"]

        _, t_map = _pick_same_lead(("ECG_T_Onsets", "ECG_T_Offsets"), b)
        t_on = t_map["ECG_T_Onsets"]
        t_off = t_map["ECG_T_Offsets"]
        t_pk_ii = _valid_idx(w_ii["ECG_T_Peaks"][b], T)
        t_pk_v2 = _valid_idx(w_v2["ECG_T_Peaks"][b], T)
        t_pk_v5 = _valid_idx(w_v5["ECG_T_Peaks"][b], T)
        t_pk_any = _pick("ECG_T_Peaks", b)
        t_pk = t_pk_ii if t_pk_ii is not None else _refine_lead_idx(_II, t_pk_any, +1)

        next_p_on = _pick("ECG_P_Onsets", b + 1) if b + 1 < n_beats else None

        # Per-lead TP baseline for this beat
        def _bl(ch: int) -> float:
            return _beat_tp_baseline(sig[ch], r_pk, t_off, next_p_on, qrs_on, fs)

        bl_ii = _bl(_II)

        # R-wave is present in Lead II when a clear positive R deflection (>= 0.05 mV) exists
        r_win_a = max(0, r_pk - int(0.03 * fs))
        r_win_b = min(T, r_pk + int(0.03 * fs) + 1)
        r_amp_ii_b = float(np.max(sig[_II, r_win_a:r_win_b]) - bl_ii)
        if r_amp_ii_b >= 0.05:
            r_cnt += 1
        r_amps_ii.append(max(0.0, r_amp_ii_b))

        # P-wave
        if p_pk is not None:
            p_cnt += 1
            p_amps_ii.append(float(sig[_II, p_pk] - bl_ii))
        if p_on is not None and p_off is not None and 20 <= (p_off - p_on) * ms_per_sample <= 240:
            p_durs.append((p_off - p_on) * ms_per_sample)

        # Q-wave & S-wave on Lead II
        if q_pk is not None and (sig[_II, q_pk] - bl_ii) < -0.01:
            q_cnt += 1
            q_amps_ii.append(float(sig[_II, q_pk] - bl_ii))
            if qrs_on is not None and q_pk >= qrs_on:
                qd = max(10.0, 2.0 * (q_pk - qrs_on) * ms_per_sample)
                if qd <= 120.0:
                    q_durs.append(qd)

        if s_pk is not None and (sig[_II, s_pk] - bl_ii) < -0.01:
            s_cnt += 1
            s_amps_ii.append(float(sig[_II, s_pk] - bl_ii))
            if qrs_off is not None and qrs_off >= s_pk:
                sd = max(15.0, 2.0 * (qrs_off - s_pk) * ms_per_sample)
                if sd <= 150.0:
                    s_durs.append(sd)

        if q_pk is not None and s_pk is not None and s_pk > q_pk:
            rd = (s_pk - q_pk) * ms_per_sample * 0.65
            if 15.0 <= rd <= 150.0:
                r_durs.append(rd)
        elif qrs_on is not None and qrs_off is not None and qrs_off > qrs_on:
            rd = (qrs_off - qrs_on) * ms_per_sample * 0.55
            if 15.0 <= rd <= 150.0:
                r_durs.append(rd)

        # Intervals
        if p_on is not None and qrs_on is not None:
            pr = (qrs_on - p_on) * ms_per_sample
            if 60.0 <= pr <= 400.0:
                pr_cnt += 1
                pr_durs.append(pr)

        if qrs_on is not None and qrs_off is not None:
            qrs = (qrs_off - qrs_on) * ms_per_sample
            if 40.0 <= qrs <= 240.0:
                qrs_cnt += 1
                qrs_durs.append(qrs)

                # Precordial voltages & frontal QRS areas
                bl_v1 = _bl(_V1)
                bl_v3 = _bl(_V3)
                bl_v5 = _bl(_V5)
                bl_v6 = _bl(_V6)
                bl_avl = _bl(_AVL)
                bl_i = _bl(_I)
                bl_avf = _bl(_AVF)

                r_amps_v5.append(float(np.max(sig[_V5, qrs_on : qrs_off + 1]) - bl_v5))
                r_amps_v6.append(float(np.max(sig[_V6, qrs_on : qrs_off + 1]) - bl_v6))
                r_amps_avl.append(float(np.max(sig[_AVL, qrs_on : qrs_off + 1]) - bl_avl))
                s_amps_v1.append(float(np.min(sig[_V1, qrs_on : qrs_off + 1]) - bl_v1))
                s_amps_v3.append(float(np.min(sig[_V3, qrs_on : qrs_off + 1]) - bl_v3))

                qrs_area_i.append(float(np.sum(sig[_I, qrs_on : qrs_off + 1] - bl_i)))
                qrs_area_avf.append(float(np.sum(sig[_AVF, qrs_on : qrs_off + 1] - bl_avf)))

                # ST_dev_ant at J + 60 ms across V2 & V3
                j60 = qrs_off + int(0.06 * fs)
                if j60 + 2 < T:
                    bl_v2 = _bl(_V2)
                    st_v2 = float(np.median(sig[_V2, j60 - 2 : j60 + 3]) - bl_v2)
                    st_v3 = float(np.median(sig[_V3, j60 - 2 : j60 + 3]) - bl_v3)
                    st_dev_ant_list.append(0.5 * (st_v2 + st_v3))

        # T-wave & ST/QT intervals
        if t_pk_any is not None:
            t_cnt += 1
        if t_pk is not None:
            t_amps_ii.append(float(sig[_II, t_pk] - bl_ii))
        t_idx_v2 = t_pk_v2 if t_pk_v2 is not None else t_pk_any
        t_idx_v5 = t_pk_v5 if t_pk_v5 is not None else t_pk_any
        if t_idx_v2 is not None:
            t_amps_v2.append(float(sig[_V2, t_idx_v2] - _bl(_V2)))
        if t_idx_v5 is not None:
            t_amps_v5.append(float(sig[_V5, t_idx_v5] - _bl(_V5)))

        if t_on is not None and t_off is not None and 60.0 <= (t_off - t_on) * ms_per_sample <= 350.0:
            t_durs.append((t_off - t_on) * ms_per_sample)
            t_area_i.append(float(np.sum(sig[_I, t_on : t_off + 1] - _bl(_I))))
            t_area_avf.append(float(np.sum(sig[_AVF, t_on : t_off + 1] - _bl(_AVF))))
            if t_pk is not None and t_on < t_pk < t_off:
                sym = (t_off - t_pk) / float(max(t_pk - t_on, 1))
                t_sym_list.append(sym)

        if qrs_off is not None and t_on is not None:
            st = (t_on - qrs_off) * ms_per_sample
            if 15.0 <= st <= 250.0:
                st_cnt += 1
                st_durs.append(st)

        if qrs_on is not None and t_off is not None:
            qt = (t_off - qrs_on) * ms_per_sample
            if 200.0 <= qt <= 660.0:
                qt_cnt += 1
                qt_durs.append(qt)

        # Precordial V2/V3 consensus U-wave post T_offset (40..220 ms)
        if t_off is not None:
            u_a = t_off + int(0.03 * fs)
            u_b = min(T - 1, t_off + int(0.24 * fs))
            if next_p_on is not None:
                u_b = min(u_b, next_p_on - int(0.015 * fs))
            if u_b - u_a >= int(0.04 * fs):
                v2_seg = sig[_V2, u_a:u_b] - _bl(_V2)
                v3_seg = sig[_V3, u_a:u_b] - _bl(_V3)
                u_avg = 0.5 * (v2_seg + v3_seg)
                pk_rel = int(np.argmax(u_avg))
                pk_val = float(u_avg[pk_rel])
                if pk_val >= 0.025 and 2 <= pk_rel <= len(u_avg) - 3:
                    u_cnt += 1
                    u_amps_v2v3.append(pk_val)
                    half = 0.5 * pk_val
                    above = np.where(u_avg >= half)[0]
                    if len(above) >= 2:
                        ud = (above[-1] - above[0] + 1) * ms_per_sample * 1.4
                        if 35.0 <= ud <= 240.0:
                            u_durs.append(ud)

    # Beat-level presence fractions [0, 1]
    denom = float(n_beats)
    _set("P_present", p_cnt / denom)
    _set("Q_present", q_cnt / denom)
    _set("R_present", r_cnt / denom)
    _set("S_present", s_cnt / denom)
    _set("T_present", t_cnt / denom)
    _set("U_present", u_cnt / denom)
    _set("PR_present", pr_cnt / denom)
    _set("QRS_present", qrs_cnt / denom)
    _set("ST_present", st_cnt / denom)
    _set("QT_present", qt_cnt / denom)

    # Durations & Intervals
    if p_durs:
        _set("P_dur", float(np.median(p_durs)))
    if q_durs:
        _set("Q_dur", float(np.median(q_durs)))
    if r_durs:
        _set("R_dur", float(np.median(r_durs)))
    if s_durs:
        _set("S_dur", float(np.median(s_durs)))
    if t_durs:
        _set("T_dur", float(np.median(t_durs)))
    if u_durs:
        _set("U_dur", float(np.median(u_durs)))

    if pr_durs:
        _set("PR_dur", float(np.median(pr_durs)))
    if qrs_durs:
        _set("QRS_dur", float(np.median(qrs_durs)))
    if st_durs:
        _set("ST_dur", float(np.median(st_durs)))
    if qt_durs:
        qt_med = float(np.median(qt_durs))
        _set("QT_dur", qt_med)
        if med_rr_s > 0.2:
            _set("QTc_Bazett", qt_med / math.sqrt(med_rr_s))
            _set("QTc_Fridericia", qt_med / (med_rr_s ** (1.0 / 3.0)))

    # Lead-II + U Amplitudes
    if p_amps_ii:
        _set("P_amp_II", float(np.median(p_amps_ii)))
    if q_amps_ii:
        _set("Q_amp_II", float(np.median(q_amps_ii)))
    if r_amps_ii:
        _set("R_amp_II", float(np.median(r_amps_ii)))
    if s_amps_ii:
        _set("S_amp_II", float(np.median(s_amps_ii)))
    if t_amps_ii:
        _set("T_amp_II", float(np.median(t_amps_ii)))
    if u_amps_v2v3:
        _set("U_amp_V2V3", float(np.median(u_amps_v2v3)))

    # Precordial Voltages (clipped negative-S / positive-R terms per clinical definitions)
    if r_amps_v5 and r_amps_v6 and s_amps_v1:
        r_v5 = float(np.median(r_amps_v5))
        r_v6 = float(np.median(r_amps_v6))
        s_v1 = float(np.median(s_amps_v1))
        _set("R_amp_V5", r_v5)
        _set("S_amp_V1", s_v1)
        _set("Sokolow_Lyon", max(0.0, -s_v1) + max(0.0, r_v5, r_v6))
    if r_amps_avl and s_amps_v3:
        r_avl = float(np.median(r_amps_avl))
        s_v3 = float(np.median(s_amps_v3))
        _set("Cornell_voltage", max(0.0, r_avl) + max(0.0, -s_v3))
    if t_amps_v2:
        _set("T_amp_V2", float(np.median(t_amps_v2)))
    if t_amps_v5:
        _set("T_amp_V5", float(np.median(t_amps_v5)))

    # Axes & Repolarization
    qrs_ax: Optional[float] = None
    t_ax: Optional[float] = None
    if qrs_area_i and qrs_area_avf:
        ai = float(np.median(qrs_area_i))
        aavf = float(np.median(qrs_area_avf))
        if abs(ai) + abs(aavf) > 1e-6:
            qrs_ax = math.degrees(math.atan2(2.0 * aavf / math.sqrt(3.0), ai))
            _set("QRS_axis_deg", qrs_ax)
    if t_area_i and t_area_avf:
        ti = float(np.median(t_area_i))
        tavf = float(np.median(t_area_avf))
        if abs(ti) + abs(tavf) > 1e-6:
            t_ax = math.degrees(math.atan2(2.0 * tavf / math.sqrt(3.0), ti))
            _set("T_axis_deg", t_ax)
    if qrs_ax is not None and t_ax is not None:
        diff = abs(((qrs_ax - t_ax + 180.0) % 360.0) - 180.0)
        _set("QRS_T_angle_deg", diff)
    if st_dev_ant_list:
        _set("ST_dev_ant", float(np.median(st_dev_ant_list)))
    if t_sym_list:
        _set("T_symmetry", float(np.median(t_sym_list)))

    return values, mask
