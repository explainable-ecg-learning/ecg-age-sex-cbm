/* ── ECG-AgeSex-CBM Interactive Explorer — main.js ──────────────────────────
 * D3 v7 frontend supporting live/precalc FastAPI backend (?api=... or root)
 * and sharded static Vercel bundle (window.ECG_STATIC_MODE === true -> static/manifest.json).
 * ────────────────────────────────────────────────────────────────────────── */

const URL_PARAMS = new URLSearchParams(window.location.search);
function _sanitizeApiBase(raw) {
  if (!raw) return "";
  try {
    const u = new URL(raw, window.location.origin);
    if (u.protocol === "http:" || u.protocol === "https:") {
      return (u.origin + u.pathname).replace(/\/$/, "");
    }
  } catch (_e) {
    return "";
  }
  return "";
}
const _API_OVERRIDE = _sanitizeApiBase(URL_PARAMS.get("api"));
const API_BASE = _API_OVERRIDE || _sanitizeApiBase(window.EXPLORER_API_BASE || "");
const STATIC_MODE = Boolean(!_API_OVERRIDE && window.ECG_STATIC_MODE === true);

const PAGE_SIZE = 12;

const AGE_BIN_LABELS = ["<40", "40-49", "50-59", "60-69", "70-79", "80+"];

const CANONICAL_42_NAMES = [
  "P_present", "Q_present", "R_present", "S_present", "T_present", "U_present",
  "P_dur", "Q_dur", "R_dur", "S_dur", "T_dur", "U_dur",
  "PR_dur", "QRS_dur", "ST_dur", "QT_dur", "QTc_Bazett", "QTc_Fridericia",
  "P_amp_II", "Q_amp_II", "R_amp_II", "S_amp_II", "T_amp_II", "U_amp_V2V3",
  "R_amp_V5", "S_amp_V1", "Sokolow_Lyon", "Cornell_voltage", "T_amp_V2", "T_amp_V5",
  "QRS_axis_deg", "T_axis_deg", "QRS_T_angle_deg", "ST_dev_ant", "T_symmetry",
  "HR_bpm", "RR_std_ms", "RMSSD_ms",
  "PR_present", "QRS_present", "ST_present", "QT_present",
];
const CANONICAL_INDEX = Object.fromEntries(CANONICAL_42_NAMES.map((n, i) => [n, i]));

const GROUP_LABELS = {
  "1_wave_presence": "1. Wave Presence",
  "1_interval_presence": "1b. Interval Presence",
  "2_wave_durations": "2. Wave Durations",
  "3_intervals": "3. Intervals",
  "4_lead2_u_amps": "4. Lead-II + U Amplitudes",
  "5_precordial_voltages": "5. Precordial Voltages",
  "6_axes_repol": "6. Axes & Repolarization",
  "7_rhythm_hrv": "7. Rhythm & HRV",
};

const WAVE_DEPENDENTS = {
  P_present: ["P_dur", "P_amp_II", "PR_dur", "PR_present"],
  Q_present: ["Q_dur", "Q_amp_II"],
  R_present: [
    "R_dur", "R_amp_II", "R_amp_V5", "QRS_dur", "QRS_present",
    "PR_dur", "PR_present", "ST_dur", "ST_present",
    "QT_dur", "QT_present", "QTc_Bazett", "QTc_Fridericia",
    "Sokolow_Lyon", "Cornell_voltage", "QRS_axis_deg", "QRS_T_angle_deg", "ST_dev_ant",
  ],
  S_present: ["S_dur", "S_amp_II", "S_amp_V1"],
  T_present: [
    "T_dur", "T_amp_II", "T_amp_V2", "T_amp_V5", "T_symmetry",
    "ST_dur", "ST_present", "QT_dur", "QT_present", "QTc_Bazett", "QTc_Fridericia",
    "T_axis_deg", "QRS_T_angle_deg",
  ],
  U_present: ["U_dur", "U_amp_V2V3"],
  QRS_present: ["PR_present", "ST_present", "QT_present", "QTc_Fridericia"],
};

const CLINICAL_4X3_LAYOUT = [
  ["I", "AVR", "V1", "V4"],
  ["II", "AVL", "V2", "V5"],
  ["III", "AVF", "V3", "V6"],
];

const DEFAULT_COLLAPSED_RICH_GROUPS = [
  "1_wave_presence",
  "1_interval_presence",
  "2_wave_durations",
  "3_intervals",
  "7_rhythm_hrv",
];

const state = {
  activeTab: "overview",
  datasets: [],
  models: [],
  bestModels: [],
  dataset: "",
  runName: "",
  filters: {
    superclass: "",
    sex: "",
    ageMin: "",
    ageMax: "",
    cleanOnly: false,
    q: "",
  },
  pageOffset: 0,
  totalRecords: 0,
  recordsPage: [],
  selectedIdx: null,
  currentRecord: null,

  ecgView: "single", // "single" | "grid4x3"
  selectedLeadIdx: 1, // Default Lead II
  fixedScale: false,

  baselineInfer: null,
  currentInfer: null,
  overrides: {},      // { conceptName: number }
  preserveCoupling: true,
  useGtAll: false,
  appliedRaw: null,   // { conceptName: number }
  appliedMask: null,  // { conceptName: number }
  collapsedGroups: new Set(DEFAULT_COLLAPSED_RICH_GROUPS),
  groupsInitialized: false,
  conceptsRenderKey: "",

  activeCfPreset: null,
  cfMaxConcepts: 5,
  cfKeepOtherTask: true,
  lastCounterfactual: null,

  benchmarks: null,
  benchConceptSetFilter: "ALL",
  benchSrFilter: "ALL",
  benchRunName: "",
  benchCurveMetric: "age_mae",

  relCohort: "ptbxl_all",
  relRoleFilter: "ALL",
  relGroupMetric: "age_r2",
  relTrajConcept: "T_amp_V2",
  relRightTab: "stability",
  relSortKey: "specificity_abs",
  relSortAsc: false,
};

let _manifestPromise = null;
let _benchmarksPromise = null;
const _staticRecordCache = new Map();
let _globalLoadCount = 0;
let _interveneTimer = null;
let _filterDebTimer = null;
let _recordsPageSeq = 0;
let _recordSeq = 0;
let _inferSeq = 0;
let _interveneSeq = 0;

// ── Math & Physiological Coupling (Static Mode Parity) ─────────────────────
function clamp(x, lo, hi) {
  return Math.max(lo, Math.min(hi, x));
}

function sigmoid(x) {
  const c = clamp(x, -30, 30);
  return 1.0 / (1.0 + Math.exp(-c));
}

function softmax(arr) {
  if (!arr || !arr.length) return [];
  const mx = Math.max(...arr);
  const exps = arr.map(v => Math.exp(clamp(v - mx, -40, 40)));
  const sum = exps.reduce((a, b) => a + b, 0) || 1.0;
  return exps.map(e => e / sum);
}

function dot(a, b) {
  let s = 0.0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

function wrapDeg(deg) {
  return ((((deg + 180.0) % 360.0) + 360.0) % 360.0) - 180.0;
}

function transformSingleJS(val, spec, normalizer, k) {
  if (spec.kind === "presence") return clamp(val, 0.0, 1.0);
  if (spec.kind === "angle_deg") return wrapDeg(val) * (Math.PI / 180.0);
  const mean = normalizer.mean[k];
  const std = normalizer.std[k] || 1.0;
  const clipZ = normalizer.clip_z ?? 5.0;
  return clamp((val - mean) / std, -clipZ, clipZ);
}

function inverseTransformSingleJS(valNorm, spec, normalizer, k) {
  if (spec.kind === "presence") return clamp(valNorm, 0.0, 1.0);
  if (spec.kind === "angle_deg") return wrapDeg(valNorm * (180.0 / Math.PI));
  const raw = valNorm * (normalizer.std[k] || 1.0) + normalizer.mean[k];
  return clamp(raw, spec.clamp_lo, spec.clamp_hi);
}

function normalizerTransformJS(valuesRaw, mask, normalizer, specs) {
  return specs.map((spec, k) => {
    if (mask && mask[k] <= 0.5) return 0.0;
    return transformSingleJS(valuesRaw[k], spec, normalizer, k);
  });
}

function applyCouplingJS(valuesRaw, mask, overridesRaw, specs, preserveCoupling = true) {
  const vals = [...valuesRaw];
  const msk = [...mask];
  const nameToIdx = Object.fromEntries(specs.map((s, i) => [s.name, i]));
  const cleanOverrides = {};
  Object.entries(overridesRaw || {}).forEach(([k, v]) => {
    if (v !== null && v !== undefined && Number.isFinite(Number(v))) {
      cleanOverrides[k] = Number(v);
    }
  });
  const pinned = new Set(Object.keys(cleanOverrides));

  // 1. Explicit overrides clamped to schema bounds
  Object.entries(cleanOverrides).forEach(([name, rawVal]) => {
    const idx = nameToIdx[name];
    if (idx === undefined) return;
    const spec = specs[idx];
    const v = spec.kind === "angle_deg"
      ? wrapDeg(rawVal)
      : clamp(rawVal, spec.clamp_lo, spec.clamp_hi);
    vals[idx] = v;
    msk[idx] = 1.0;
  });

  // 2. Physiological coupling rules
  if (preserveCoupling) {
    Object.entries(WAVE_DEPENDENTS).forEach(([presName, deps]) => {
      if (!pinned.has(presName) || !(presName in nameToIdx)) return;
      const pIdx = nameToIdx[presName];
      if (vals[pIdx] < 0.5) {
        deps.forEach(dep => {
          if (pinned.has(dep) || !(dep in nameToIdx)) return;
          const dIdx = nameToIdx[dep];
          if (specs[dIdx].kind === "presence") {
            vals[dIdx] = 0.0;
          } else {
            vals[dIdx] = 0.0;
            msk[dIdx] = 0.0;
          }
        });
      }
    });

    if ((pinned.has("HR_bpm") || pinned.has("QT_dur")) && ("HR_bpm" in nameToIdx) && ("QT_dur" in nameToIdx)) {
      const hrIdx = nameToIdx.HR_bpm;
      const qtIdx = nameToIdx.QT_dur;
      const hr = clamp(vals[hrIdx], 35.0, 180.0);
      const qt = vals[qtIdx];
      const rrS = 60.0 / hr;
      const valid = (msk[hrIdx] > 0.5) && (msk[qtIdx] > 0.5) && (qt > 0.0);
      if (valid && ("QTc_Fridericia" in nameToIdx) && !pinned.has("QTc_Fridericia")) {
        const idx = nameToIdx.QTc_Fridericia;
        const spec = specs[idx];
        vals[idx] = clamp(qt / Math.cbrt(rrS), spec.clamp_lo, spec.clamp_hi);
        msk[idx] = 1.0;
      }
      if (valid && ("QTc_Bazett" in nameToIdx) && !pinned.has("QTc_Bazett")) {
        const idx = nameToIdx.QTc_Bazett;
        const spec = specs[idx];
        vals[idx] = clamp(qt / Math.sqrt(rrS), spec.clamp_lo, spec.clamp_hi);
        msk[idx] = 1.0;
      }
    }
  }

  return { vals, msk };
}

const COUNTERFACTUAL_PRESETS = [
  { id: "flip_sex", label: "Flip Sex (Male ↔ Female)", targetsAge: false, targetsSex: true, description: "Steer minimal ECG concepts to flip P(Male) across 0.50 with margin." },
  { id: "age_younger_15", label: "Younger (−15 yr)", targetsAge: true, targetsSex: false, description: "Steer age-associated ECG concepts toward 15 years younger." },
  { id: "age_older_15", label: "Older (+15 yr)", targetsAge: true, targetsSex: false, description: "Steer age-associated ECG concepts toward 15 years older." },
  { id: "age_young_adult", label: "Decade → <40", targetsAge: true, targetsSex: false, description: "Steer ECG concepts into the <40 decade class." },
  { id: "age_senior", label: "Decade → 75+", targetsAge: true, targetsSex: false, description: "Steer ECG concepts into the senior (>=75 yr) range." },
  { id: "flip_both", label: "Flip Sex + Shift Age", targetsAge: true, targetsSex: true, description: "Simultaneously flip predicted Sex and shift ECG-Age by ±15 yr." },
];

function roundClinicalJS(val, unit, kind, lo, hi) {
  if (kind === "angle_deg") return Number(wrapDeg(val).toFixed(1));
  const digits = (kind === "presence" || unit === "frac" || unit === "mV" || unit === "ratio") ? 2 : 1;
  return Number(clamp(val, lo, hi).toFixed(digits));
}

function solveCounterfactualJS(
  presetId,
  model,
  predEntry,
  rec,
  cAct,
  maxConcepts = 5,
  maxZ = 2.5,
  preserveCoupling = true,
  keepOtherTask = true
) {
  const pmeta = COUNTERFACTUAL_PRESETS.find(p => p.id === presetId);
  if (!pmeta) throw new Error(`Unknown preset: ${presetId}`);

  const specs = model.schema_specs || [];
  const norm = model.normalizer;
  const ageStd = Math.max(Number(model.age_stats?.std || 16.0), 1.0);
  const K = specs.length;
  const baseC = specs.map((_, k) => cAct[k] ?? 0.0);
  const baseRaw = specs.map((spec, k) => inverseTransformSingleJS(baseC[k], spec, norm, k));
  const baseMask = new Array(K).fill(1.0);

  const evalVec = cUsed => {
    const tr = evalHeadJS(model, cUsed, predEntry, rec, false);
    const sp = tr.sex?.prob_male ?? null;
    const logit = sp != null ? Math.log(clamp(sp, 1e-6, 1.0 - 1e-6) / (1.0 - clamp(sp, 1e-6, 1.0 - 1e-6))) : null;
    return {
      agePred: tr.age ? tr.age.pred : null,
      sexProb: sp,
      sexLogit: logit,
      ageBinProbs: tr.age?.bin_probs || null,
    };
  };

  const baseEv = evalVec(baseC);
  const hasAge = baseEv.agePred != null;
  const hasSex = baseEv.sexProb != null && baseEv.sexLogit != null;
  if (pmeta.targetsAge && !hasAge) throw new Error(`Preset '${presetId}' requires Age head`);
  if (pmeta.targetsSex && !hasSex) throw new Error(`Preset '${presetId}' requires Sex head`);

  const baseAge = hasAge ? baseEv.agePred : 60.0;
  const baseProb = hasSex ? baseEv.sexProb : 0.5;
  const baseLogit = hasSex ? baseEv.sexLogit : 0.0;

  let sexGoalMale = null;
  let targetSexLogit = null;
  if (presetId === "flip_sex" || presetId === "flip_both") {
    sexGoalMale = baseProb < 0.5;
    targetSexLogit = sexGoalMale ? 0.85 : -0.85;
  }

  let targetAge = null;
  let ageMode = "none";
  if (presetId === "age_younger_15") {
    targetAge = Math.max(22.0, baseAge - 15.0);
    ageMode = "exact";
  } else if (presetId === "age_older_15") {
    targetAge = Math.min(85.0, baseAge + 15.0);
    ageMode = "exact";
  } else if (presetId === "age_young_adult") {
    targetAge = 33.0;
    ageMode = "upper";
  } else if (presetId === "age_senior") {
    targetAge = 78.0;
    ageMode = "lower";
  } else if (presetId === "flip_both") {
    targetAge = baseAge >= 55.0 ? Math.max(22.0, baseAge - 15.0) : Math.min(85.0, baseAge + 15.0);
    ageMode = "exact";
  }

  let targetDesc = pmeta.description;
  if (presetId === "flip_sex") targetDesc = sexGoalMale ? "Male (P ≥ 0.50)" : "Female (P < 0.50)";
  else if (presetId === "age_younger_15") targetDesc = `ECG-Age ≈ ${targetAge.toFixed(1)} yr (−15 yr)`;
  else if (presetId === "age_older_15") targetDesc = `ECG-Age ≈ ${targetAge.toFixed(1)} yr (+15 yr)`;
  else if (presetId === "age_young_adult") targetDesc = "ECG-Age < 40 yr (Decade Bin 0)";
  else if (presetId === "age_senior") targetDesc = "ECG-Age ≥ 75 yr (Senior)";
  else targetDesc = `${sexGoalMale ? "Male" : "Female"} & Age ≈ ${targetAge.toFixed(1)} yr`;

  const bounds = specs.map((spec, k) => {
    const br = baseRaw[k];
    if (spec.kind === "presence") {
      const lo = (preserveCoupling && spec.name === "R_present") ? 0.55 : 0.0;
      return [Math.min(lo, br), 1.0];
    }
    if (spec.kind === "angle_deg") return [br - 120.0, br + 120.0];
    const qLo = Math.min(norm.lo[k], br);
    const qHi = Math.max(norm.hi[k], br);
    const std = norm.std[k] || 1.0;
    const zLo = norm.mean[k] - maxZ * std;
    const zHi = norm.mean[k] + maxZ * std;
    let lo = Math.min(Math.max(spec.clamp_lo, Math.min(qLo, zLo)), br);
    let hi = Math.max(Math.min(spec.clamp_hi, Math.max(qHi, zHi)), br);
    if (hi <= lo + 1e-6) {
      lo = Math.max(spec.clamp_lo, br - 1e-3);
      hi = Math.min(spec.clamp_hi, br + 1e-3);
    }
    return [lo, hi];
  });

  const buildCUsed = ov => {
    if (!ov || !Object.keys(ov).length) return [...baseC];
    const { vals: appRaw, msk: appMask } = applyCouplingJS(baseRaw, baseMask, ov, specs, preserveCoupling);
    const intNorm = normalizerTransformJS(appRaw, appMask, norm, specs);
    const fwdMask = computeForwardInterventionMaskJS(specs, baseRaw, baseMask, appRaw, appMask, ov, preserveCoupling, false);
    return specs.map((_, k) => (fwdMask[k] > 0.5 ? intNorm[k] : baseC[k]));
  };

  const isAchieved = ev => {
    let sexOk = true;
    if (sexGoalMale !== null) {
      sexOk = sexGoalMale ? ev.sexProb >= 0.5 : ev.sexProb < 0.5;
    }
    let ageOk = true;
    if (targetAge !== null) {
      const ap = ev.agePred;
      if (presetId === "age_younger_15") ageOk = ap <= targetAge + 1.5;
      else if (presetId === "age_older_15") ageOk = ap >= targetAge - 1.5;
      else if (presetId === "age_young_adult") ageOk = ap < 40.0;
      else if (presetId === "age_senior") ageOk = ap >= 75.0;
      else ageOk = Math.abs(ap - targetAge) <= 2.5;
    }
    return sexOk && ageOk;
  };

  const objective = ov => {
    const cUsed = buildCUsed(ov);
    const ev = evalVec(cUsed);
    let loss = 0.0;
    if (targetSexLogit !== null && ev.sexLogit !== null) {
      const h = sexGoalMale ? Math.max(0.0, targetSexLogit - ev.sexLogit) : Math.max(0.0, ev.sexLogit - targetSexLogit);
      loss += h * h;
    }
    if (targetAge !== null && ev.agePred !== null) {
      let diff = ev.agePred - targetAge;
      if (ageMode === "upper") diff = Math.max(0.0, ev.agePred - 35.0);
      else if (ageMode === "lower") diff = Math.max(0.0, 76.0 - ev.agePred);
      const zErr = diff / ageStd;
      loss += zErr * zErr;
      if (presetId === "age_young_adult" && ev.ageBinProbs?.length) {
        const p0 = ev.ageBinProbs[0] || 0.0;
        loss += 0.25 * Math.pow(Math.max(0.0, 0.55 - p0), 2);
      } else if (presetId === "age_senior" && ev.ageBinProbs?.length >= 6) {
        const pSr = (ev.ageBinProbs[4] || 0.0) + (ev.ageBinProbs[5] || 0.0);
        loss += 0.25 * Math.pow(Math.max(0.0, 0.55 - pSr), 2);
      }
    }
    if (keepOtherTask && hasAge && hasSex) {
      if (!pmeta.targetsAge) {
        const da = (ev.agePred - baseAge) / ageStd;
        loss += 0.15 * da * da;
      }
      if (!pmeta.targetsSex) {
        const ds = ev.sexLogit - baseLogit;
        loss += 0.15 * ds * ds;
      }
    }
    let l2 = 0.0;
    for (let k = 0; k < K; k++) {
      const d = cUsed[k] - baseC[k];
      l2 += d * d;
    }
    loss += 0.002 * (l2 / Math.max(K, 1));
    return { loss, ev };
  };

  const candGrid = (k, nPts = 9) => {
    const [lo, hi] = bounds[k];
    const spec = specs[k];
    if (spec.kind === "presence") {
      if (preserveCoupling && spec.name === "R_present") {
        return Array.from(new Set([baseRaw[k], 0.6, 0.8, 1.0]));
      }
      return [0.0, 0.25, 0.5, 0.75, 1.0];
    }
    const pts = [];
    for (let i = 0; i < nPts; i++) pts.push(lo + ((hi - lo) * i) / (nPts - 1));
    return pts;
  };

  const active = [];
  let overrides = {};
  let cur = objective(overrides);
  const limit = clamp(Number(maxConcepts) || 5, 1, K);

  for (let step = 0; step < limit; step++) {
    if (isAchieved(cur.ev)) break;
    let best = null;
    for (let k = 0; k < K; k++) {
      const cname = specs[k].name;
      if (cname in overrides) continue;
      const grid = candGrid(k, 9);
      for (const val of grid) {
        const candOv = { ...overrides, [cname]: val };
        const candRes = objective(candOv);
        const thresh = best ? best.loss : cur.loss;
        if (candRes.loss + 1e-7 < thresh) {
          best = { loss: candRes.loss, ev: candRes.ev, name: cname, val };
        }
      }
    }
    if (!best) break;
    overrides[best.name] = best.val;
    active.push(best.name);
    cur = { loss: best.loss, ev: best.ev };
  }

  for (let sweep = 0; sweep < 4; sweep++) {
    let improved = false;
    for (const cname of active) {
      const k = specs.findIndex(s => s.name === cname);
      const [lo, hi] = bounds[k];
      const curV = overrides[cname];
      const grid = candGrid(k, 11);
      const span = Math.max(hi - lo, 1e-4);
      [0.15, 0.05].forEach(frac => {
        const step = span * frac;
        [curV - step, curV + step].forEach(cand => {
          if (cand >= lo - 1e-6 && cand <= hi + 1e-6) grid.push(clamp(cand, lo, hi));
        });
      });
      for (const val of grid) {
        const candOv = { ...overrides, [cname]: val };
        const candRes = objective(candOv);
        if (candRes.loss + 1e-7 < cur.loss) {
          cur = candRes;
          overrides[cname] = val;
          improved = true;
        }
      }
    }
    if (!improved) break;
  }

  const wasAchieved = isAchieved(cur.ev);
  active.forEach(cname => {
    const k = specs.findIndex(s => s.name === cname);
    const spec = specs[k];
    const candOv = { ...overrides };
    delete candOv[cname];
    const candRes = objective(candOv);
    let zDelta = Math.abs(overrides[cname] - baseRaw[k]);
    if (spec.kind === "continuous") {
      zDelta /= Math.max(norm.std[k] || 1.0, 1e-6);
    } else if (spec.kind === "angle_deg") {
      zDelta = (Math.abs(wrapDeg(overrides[cname] - baseRaw[k])) / 180.0) * Math.PI;
    }
    if (zDelta < 0.04 || (wasAchieved && isAchieved(candRes.ev) && candRes.loss <= cur.loss + 0.01)) {
      overrides = candOv;
      cur = candRes;
    }
  });

  const roundedOv = {};
  specs.forEach((spec, k) => {
    if (!(spec.name in overrides)) return;
    const rv = roundClinicalJS(overrides[spec.name], spec.unit, spec.kind, spec.clamp_lo, spec.clamp_hi);
    if (Math.abs(rv - baseRaw[k]) > 1e-5) roundedOv[spec.name] = rv;
  });

  const finalRes = objective(roundedOv);
  const achieved = isAchieved(finalRes.ev);

  const changes = [];
  specs.forEach((spec, k) => {
    if (!(spec.name in roundedOv)) return;
    const fr = baseRaw[k];
    const to = roundedOv[spec.name];
    const delta = spec.kind === "angle_deg" ? wrapDeg(to - fr) : (to - fr);
    const dgt = (spec.kind === "presence" || spec.unit === "frac" || spec.unit === "mV" || spec.unit === "ratio") ? 3 : 1;
    changes.push({
      name: spec.name,
      group: spec.group,
      kind: spec.kind,
      unit: spec.unit,
      from_raw: Number(fr.toFixed(dgt)),
      to_raw: to,
      delta_raw: Number(delta.toFixed(dgt)),
    });
  });

  const note = achieved
    ? `Steered ${changes.length} concept(s) within physiological bounds to reach target.`
    : `Best bounded ${changes.length}-concept steering moved partway toward target, but concept-only edits could not cross threshold (e.g., high baseline confidence or CEM waveform residual).`;

  return {
    preset: presetId,
    label: pmeta.label,
    target_description: targetDesc,
    achieved,
    n_changed: changes.length,
    overrides_raw: roundedOv,
    changes,
    note,
  };
}

function buildHeadInputJS(model, cUsed, predEntry) {
  const head = model.head || {};
  const specs = model.schema_specs || [];
  const K = specs.length;
  if (head.kind === "linear") {
    const feat = [];
    for (let k = 0; k < K; k++) {
      const ck = cUsed[k];
      if (specs[k].kind === "angle_deg") {
        feat.push(Math.sin(ck), Math.cos(ck));
      } else {
        feat.push(ck);
      }
    }
    return feat;
  }
  if (head.kind === "cem_linear") {
    const E = head.emb_size || 16;
    const cPos = predEntry.c_pos;
    const cNeg = predEntry.c_neg;
    const wCont = head.w_cont;
    if (!cPos || !cNeg) return null;

    const eFlat = new Array(K * E);
    for (let k = 0; k < K; k++) {
      const kind = specs[k].kind;
      const ck = cUsed[k];
      let gate = 0.0;
      let lin = 0.0;
      if (kind === "presence") {
        gate = ck;
        lin = 0.0;
      } else if (kind === "angle_deg") {
        gate = 0.5 * (1.0 + Math.cos(ck));
        lin = Math.sin(ck);
      } else {
        gate = sigmoid(ck);
        lin = ck;
      }
      const posK = cPos[k];
      const negK = cNeg[k];
      const wcK = wCont ? wCont[k] : null;
      const base = k * E;
      for (let e = 0; e < E; e++) {
        let val = gate * posK[e] + (1.0 - gate) * negK[e];
        if (lin !== 0.0 && wcK) val += lin * wcK[e];
        eFlat[base + e] = val;
      }
    }
    return eFlat;
  }
  return null;
}

function evalHeadJS(model, cUsed, predEntry, record, isBaseline) {
  const head = model.head || {};
  const ageStats = model.age_stats || { mean: 60.0, std: 15.0 };
  const feat = buildHeadInputJS(model, cUsed, predEntry);

  const baseAgeObj = (predEntry.age && typeof predEntry.age === "object")
    ? predEntry.age
    : (typeof predEntry.age === "number" ? { pred: predEntry.age } : null);
  const baseSexObj = (predEntry.sex && typeof predEntry.sex === "object")
    ? predEntry.sex
    : (typeof predEntry.sex === "number" ? { prob_male: predEntry.sex } : null);

  let ageOut = null;
  if (model.task === "age" || model.task === "both") {
    if (feat && head.age_w) {
      const muNorm = dot(head.age_w, feat) + (head.age_b || 0.0);
      const predYr = muNorm * ageStats.std + ageStats.mean;
      let aleStd = 0.0;
      if (head.age_logvar_w) {
        const lv = clamp(dot(head.age_logvar_w, feat) + (head.age_logvar_b || 0.0), -6.0, 4.0);
        aleStd = Math.sqrt(Math.exp(lv)) * ageStats.std;
      } else if (baseAgeObj?.aleatoric_std != null) {
        aleStd = baseAgeObj.aleatoric_std;
      }
      const epiStd = isBaseline && baseAgeObj?.epistemic_std != null ? baseAgeObj.epistemic_std : 0.0;
      const totStd = isBaseline && baseAgeObj?.total_std != null
        ? baseAgeObj.total_std
        : Math.sqrt(aleStd * aleStd + epiStd * epiStd);

      let binProbs = null;
      if (head.age_bin_w && head.age_bin_b) {
        const logits = head.age_bin_w.map((row, b) => dot(row, feat) + head.age_bin_b[b]);
        binProbs = softmax(logits);
      } else if (isBaseline && baseAgeObj?.bin_probs) {
        binProbs = baseAgeObj.bin_probs;
      }

      const finalPred = (isBaseline && baseAgeObj?.pred != null) ? baseAgeObj.pred : predYr;
      ageOut = {
        pred: finalPred,
        aleatoric_std: isBaseline && baseAgeObj?.aleatoric_std != null ? baseAgeObj.aleatoric_std : aleStd,
        epistemic_std: epiStd,
        total_std: totStd,
        true: record.age,
        delta_age: finalPred - record.age,
        bin_probs: binProbs,
      };
    } else if (baseAgeObj) {
      const p = baseAgeObj.pred;
      ageOut = {
        pred: p,
        aleatoric_std: baseAgeObj.aleatoric_std ?? 0.0,
        epistemic_std: baseAgeObj.epistemic_std ?? 0.0,
        total_std: baseAgeObj.total_std ?? baseAgeObj.aleatoric_std ?? 0.0,
        true: record.age,
        delta_age: p - record.age,
        bin_probs: baseAgeObj.bin_probs ?? null,
      };
    }
  }

  let sexOut = null;
  if (model.task === "sex" || model.task === "both") {
    if (feat && head.sex_w) {
      const logit = dot(head.sex_w, feat) + (head.sex_b || 0.0);
      const probMale = (isBaseline && baseSexObj?.prob_male != null) ? baseSexObj.prob_male : sigmoid(logit);
      sexOut = {
        prob_male: probMale,
        epistemic_std: isBaseline && baseSexObj?.epistemic_std != null ? baseSexObj.epistemic_std : 0.0,
        true_is_male: record.sex_is_male,
      };
    } else if (baseSexObj) {
      sexOut = {
        prob_male: baseSexObj.prob_male,
        epistemic_std: baseSexObj.epistemic_std ?? 0.0,
        true_is_male: record.sex_is_male,
      };
    }
  }

  return { age: ageOut, sex: sexOut };
}

function computeConceptWeightsJS(model, cAct, predEntry) {
  const head = model.head || {};
  const specs = model.schema_specs || [];
  const K = specs.length;
  const ageStd = model.age_stats?.std || 15.0;
  const ageWeights = new Array(K).fill(null);
  const sexWeights = new Array(K).fill(null);

  if (head.kind === "linear") {
    let pos = 0;
    for (let k = 0; k < K; k++) {
      if (specs[k].kind === "angle_deg") {
        const theta = Number(cAct[k] ?? 0.0);
        if (head.age_w) ageWeights[k] = (head.age_w[pos] * Math.cos(theta) - head.age_w[pos + 1] * Math.sin(theta)) * ageStd;
        if (head.sex_w) sexWeights[k] = head.sex_w[pos] * Math.cos(theta) - head.sex_w[pos + 1] * Math.sin(theta);
        pos += 2;
      } else {
        if (head.age_w) ageWeights[k] = head.age_w[pos] * ageStd;
        if (head.sex_w) sexWeights[k] = head.sex_w[pos];
        pos += 1;
      }
    }
  } else if (head.kind === "cem_linear" && predEntry.c_pos && predEntry.c_neg) {
    const E = head.emb_size || 16;
    for (let k = 0; k < K; k++) {
      const kind = specs[k].kind;
      const ck = cAct[k];
      const posK = predEntry.c_pos[k];
      const negK = predEntry.c_neg[k];
      const wcK = head.w_cont ? head.w_cont[k] : null;
      const base = k * E;

      let dAge = 0.0;
      let dSex = 0.0;
      if (kind === "presence") {
        for (let e = 0; e < E; e++) {
          const deDc = posK[e] - negK[e];
          if (head.age_w) dAge += head.age_w[base + e] * deDc;
          if (head.sex_w) dSex += head.sex_w[base + e] * deDc;
        }
      } else if (kind === "angle_deg") {
        const sinK = Math.sin(ck);
        const cosK = Math.cos(ck);
        for (let e = 0; e < E; e++) {
          const deDc = -0.5 * sinK * (posK[e] - negK[e]) + (wcK ? cosK * wcK[e] : 0.0);
          if (head.age_w) dAge += head.age_w[base + e] * deDc;
          if (head.sex_w) dSex += head.sex_w[base + e] * deDc;
        }
      } else {
        const g = sigmoid(ck);
        const dgate = g * (1.0 - g);
        for (let e = 0; e < E; e++) {
          const deDc = dgate * (posK[e] - negK[e]) + (wcK ? wcK[e] : 0.0);
          if (head.age_w) dAge += head.age_w[base + e] * deDc;
          if (head.sex_w) dSex += head.sex_w[base + e] * deDc;
        }
      }
      if (head.age_w) ageWeights[k] = dAge * ageStd;
      if (head.sex_w) sexWeights[k] = dSex;
    }
  }

  return { ageWeights, sexWeights };
}

// ── Sharded Static Bundle Loader & API Layer ───────────────────────────────
async function loadManifest() {
  if (!_manifestPromise) {
    _manifestPromise = (async () => {
      const res = await fetch("static/manifest.json");
      if (res.ok) {
        const data = await res.json();
        return { mode: "sharded", data };
      }
      // Transparent fallback to legacy monolithic bundle.json if present
      const leg = await fetch("static/bundle.json");
      if (!leg.ok) {
        throw new Error(`Failed to fetch static/manifest.json (HTTP ${res.status})`);
      }
      const b = await leg.json();
      b.records_index = (b.records || []).map(r => ({
        dataset: r.dataset,
        idx: r.idx,
        record_id: r.record_id,
        age: r.age,
        sex_is_male: r.sex_is_male,
        age_bin: r.age_bin,
        is_clean: r.is_clean,
        superclasses: r.superclasses || [],
      }));
      return { mode: "legacy", data: b };
    })().catch(err => {
      _manifestPromise = null;
      throw err;
    });
  }
  return _manifestPromise;
}

async function loadStaticRecord(dataset, idx) {
  const key = `${dataset}:${idx}`;
  if (_staticRecordCache.has(key)) {
    return _staticRecordCache.get(key);
  }
  const mf = await loadManifest();
  if (mf.mode === "legacy") {
    const rec = (mf.data.records || []).find(r => r.dataset === dataset && r.idx === idx);
    if (!rec) throw new Error(`Record not found in bundle: ${dataset}/${idx}`);
    _staticRecordCache.set(key, rec);
    return rec;
  }
  const url = `static/records/${encodeURIComponent(dataset)}/${encodeURIComponent(String(idx))}.json`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch record ${dataset}/${idx} (HTTP ${res.status})`);
  const rec = await res.json();
  _staticRecordCache.set(key, rec);
  return rec;
}

async function loadStaticBenchmarks() {
  if (!_benchmarksPromise) {
    _benchmarksPromise = (async () => {
      const mf = await loadManifest();
      if (mf.mode === "legacy") {
        return mf.data.benchmarks || { summary: null, zenodo_audit: null };
      }
      const res = await fetch("static/benchmarks.json");
      if (!res.ok) throw new Error(`Failed to fetch static/benchmarks.json (HTTP ${res.status})`);
      return res.json();
    })().catch(err => {
      _benchmarksPromise = null;
      throw err;
    });
  }
  return _benchmarksPromise;
}

function beginLoad() {
  _globalLoadCount += 1;
  document.getElementById("global-loading-bar")?.classList.add("active");
}
function endLoad() {
  _globalLoadCount = Math.max(0, _globalLoadCount - 1);
  if (_globalLoadCount === 0) {
    document.getElementById("global-loading-bar")?.classList.remove("active");
  }
}

async function apiGet(path) {
  beginLoad();
  try {
    if (!STATIC_MODE) {
      const res = await fetch(`${API_BASE}${path}`);
      if (!res.ok) throw new Error(await res.text());
      return await res.json();
    }
    return await staticGet(path);
  } finally {
    endLoad();
  }
}

async function apiPost(path, body) {
  beginLoad();
  try {
    if (!STATIC_MODE) {
      const res = await fetch(`${API_BASE}${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) throw new Error(await res.text());
      return await res.json();
    }
    return await staticPost(path, body);
  } finally {
    endLoad();
  }
}

async function staticGet(path) {
  const mf = await loadManifest();
  const bundle = mf.data;
  const u = new URL(path, "http://local");
  const p = u.pathname;

  if (p === "/datasets") {
    return {
      datasets: bundle.datasets || [],
      models: (bundle.models || []).map(m => ({
        run_name: m.run_name,
        concept_set: m.concept_set,
        model_type: m.model_type,
        input_sr: m.input_sr || 100,
        task: m.task,
        age_bins: m.age_bins,
      })),
      best_models: bundle.best_models || [],
    };
  }

  if (p === "/records") {
    const ds = u.searchParams.get("dataset") || "";
    const sc = (u.searchParams.get("superclass") || "").trim().toUpperCase();
    const sex = u.searchParams.get("sex");
    const ageMin = u.searchParams.get("age_min");
    const ageMax = u.searchParams.get("age_max");
    const cleanOnly = u.searchParams.get("clean_only") === "true";
    const q = (u.searchParams.get("q") || "").trim().toLowerCase();
    const limit = parseInt(u.searchParams.get("limit") || String(PAGE_SIZE), 10);
    const offset = parseInt(u.searchParams.get("offset") || "0", 10);

    let list = (bundle.records_index || []).filter(r => !ds || r.dataset === ds);
    if (sc) list = list.filter(r => (r.superclasses || []).includes(sc));
    if (sex !== null && sex !== "") list = list.filter(r => String(r.sex_is_male) === String(sex));
    if (ageMin !== null && ageMin !== "") list = list.filter(r => r.age >= Number(ageMin));
    if (ageMax !== null && ageMax !== "") list = list.filter(r => r.age <= Number(ageMax));
    if (cleanOnly) list = list.filter(r => Number(r.is_clean) === 1);
    if (q) {
      list = list.filter(r =>
        String(r.record_id).toLowerCase().includes(q) ||
        String(r.idx).includes(q) ||
        (r.superclasses || []).join(" ").toLowerCase().includes(q)
      );
    }

    const total = list.length;
    const sliced = list.slice(offset, offset + limit).map(r => ({
      idx: r.idx,
      record_id: r.record_id,
      age: r.age,
      sex_is_male: r.sex_is_male,
      age_bin: r.age_bin,
      is_clean: r.is_clean,
      superclasses: r.superclasses || [],
    }));
    return { total, records: sliced };
  }

  if (p.startsWith("/records/")) {
    const parts = p.slice(9).split("/").filter(Boolean);
    const ds = decodeURIComponent(parts[0]);
    const idx = parseInt(parts[1], 10);
    const rec = await loadStaticRecord(ds, idx);
    const conceptsRaw = {};
    const conceptMask = {};
    CANONICAL_42_NAMES.forEach((name, i) => {
      conceptsRaw[name] = rec.concepts_raw_42 ? rec.concepts_raw_42[i] : 0.0;
      conceptMask[name] = rec.concept_mask_42 ? rec.concept_mask_42[i] : 0.0;
    });
    return {
      dataset: rec.dataset,
      idx: rec.idx,
      record_id: rec.record_id,
      fs: rec.fs || 100,
      leads: rec.leads || ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"],
      signal: rec.signal,
      age: rec.age,
      sex_is_male: rec.sex_is_male,
      age_bin: rec.age_bin,
      is_clean: rec.is_clean,
      superclasses: rec.superclasses || [],
      concepts_raw: conceptsRaw,
      concept_mask: conceptMask,
    };
  }

  if (p === "/benchmarks") {
    return await loadStaticBenchmarks();
  }

  throw new Error(`Unsupported static GET: ${path}`);
}

function computeForwardInterventionMaskJS(
  specs,
  baseRaw,
  baseMask,
  appliedRaw,
  appliedMask,
  cleanOverrides,
  preserveCoupling,
  useGtAll
) {
  const K = specs.length;
  const nameToIdx = Object.fromEntries(specs.map((s, i) => [s.name, i]));
  const coupledAblated = new Array(K).fill(false);

  if (preserveCoupling) {
    Object.entries(WAVE_DEPENDENTS).forEach(([presName, deps]) => {
      if ((presName in cleanOverrides) && (presName in nameToIdx)) {
        const pIdx = nameToIdx[presName];
        if (appliedRaw[pIdx] < 0.5) {
          deps.forEach(dep => {
            if ((dep in nameToIdx) && !(dep in cleanOverrides)) {
              coupledAblated[nameToIdx[dep]] = true;
            }
          });
        }
      }
    });
  }

  if (useGtAll) {
    return specs.map((_, k) => (appliedMask[k] > 0.5 || coupledAblated[k]) ? 1.0 : 0.0);
  }

  return specs.map((spec, k) => {
    const overridden = spec.name in cleanOverrides;
    const changedVal = Math.abs(appliedRaw[k] - baseRaw[k]) > 1e-6;
    const changedMsk = Math.abs(appliedMask[k] - baseMask[k]) > 0.5;
    return (overridden || coupledAblated[k] || changedVal || changedMsk) ? 1.0 : 0.0;
  });
}

function buildStaticInferPayload(
  bundle,
  rec,
  model,
  cUsed,
  isBaseline,
  appliedRaw = null,
  appliedMask = null,
  fwdMask = null
) {
  const predEntry = rec.predictions?.[model.run_name] || {};
  const specs = model.schema_specs || [];
  const norm = model.normalizer;
  const cAct = predEntry.c_act || [];
  const cStd = predEntry.c_total_std || [];

  const hasConcepts = (model.model_type !== "blackbox") && cAct.length > 0;
  const taskRes = evalHeadJS(model, cUsed, predEntry, rec, isBaseline);
  const { ageWeights, sexWeights } = hasConcepts
    ? computeConceptWeightsJS(model, cUsed.length ? cUsed : cAct, predEntry)
    : { ageWeights: [], sexWeights: [] };

  const stdMask = fwdMask || appliedMask;
  const concepts = hasConcepts
    ? specs.map((spec, k) => {
        const canonIdx = CANONICAL_INDEX[spec.name];
        const gtRaw = (rec.concepts_raw_42 && canonIdx !== undefined) ? rec.concepts_raw_42[canonIdx] : 0.0;
        const gtMask = (rec.concept_mask_42 && canonIdx !== undefined) ? rec.concept_mask_42[canonIdx] : 0.0;
        const gtNorm = gtMask > 0.5 ? transformSingleJS(gtRaw, spec, norm, k) : 0.0;

        const actNorm = cUsed.length ? cUsed[k] : (cAct[k] ?? 0.0);
        const actRaw = appliedRaw ? appliedRaw[k] : inverseTransformSingleJS(actNorm, spec, norm, k);
        const stdNorm = isBaseline ? (cStd[k] ?? 0.0) : (stdMask && stdMask[k] > 0.5 ? 0.0 : (cStd[k] ?? 0.0));

        return {
          name: spec.name,
          kind: spec.kind,
          group: spec.group,
          unit: spec.unit,
          clamp_lo: spec.clamp_lo,
          clamp_hi: spec.clamp_hi,
          pred_raw: actRaw,
          pred_norm: actNorm,
          gt_raw: gtRaw,
          gt_norm: gtNorm,
          mask: gtMask,
          std_norm: stdNorm,
          age_weight: ageWeights[k] ?? null,
          sex_weight: sexWeights[k] ?? null,
        };
      })
    : [];

  return {
    run_name: model.run_name,
    model_type: model.model_type,
    input_sr: model.input_sr || 100,
    concept_set: model.concept_set,
    task: model.task,
    age: taskRes.age,
    sex: taskRes.sex,
    concepts,
  };
}

async function staticPost(path, body) {
  const mf = await loadManifest();
  const bundle = mf.data;
  const rec = await loadStaticRecord(body.dataset, body.idx);
  const model = (bundle.models || []).find(m => m.run_name === body.run_name) || bundle.models?.[0];
  if (!model) throw new Error(`Model not found: ${body.run_name}`);

  const predEntry = rec.predictions?.[model.run_name] || {};
  const cAct = predEntry.c_act || [];

  if (path === "/infer") {
    return buildStaticInferPayload(bundle, rec, model, cAct, true);
  }

  if (path === "/intervene") {
    const baseline = buildStaticInferPayload(bundle, rec, model, cAct, true);
    const specs = model.schema_specs || [];
    const norm = model.normalizer;

    if (!specs.length || model.model_type === "blackbox" || model.model_type === "multitask") {
      return {
        baseline,
        intervened: baseline,
        delta: { age_yr: baseline.age ? 0.0 : null, sex_prob_male: baseline.sex ? 0.0 : null },
        applied_raw: {},
        applied_mask: {},
      };
    }

    const baseRaw = specs.map((spec, k) => {
      if (body.use_gt_all) {
        const ci = CANONICAL_INDEX[spec.name];
        return (rec.concepts_raw_42 && ci !== undefined) ? rec.concepts_raw_42[ci] : 0.0;
      }
      return inverseTransformSingleJS(cAct[k] ?? 0.0, spec, norm, k);
    });
    const baseMask = specs.map(spec => {
      if (body.use_gt_all) {
        const ci = CANONICAL_INDEX[spec.name];
        return (rec.concept_mask_42 && ci !== undefined) ? rec.concept_mask_42[ci] : 0.0;
      }
      return 1.0;
    });

    const cleanOverrides = {};
    Object.entries(body.overrides_raw || {}).forEach(([k, v]) => {
      if (v !== null && v !== undefined && Number.isFinite(Number(v)) && specs.some(s => s.name === k)) {
        cleanOverrides[k] = Number(v);
      }
    });

    const preserveCoupling = body.preserve_coupling !== false;
    const useGtAll = Boolean(body.use_gt_all);
    const { vals: appRaw, msk: appMask } = applyCouplingJS(
      baseRaw, baseMask, cleanOverrides, specs, preserveCoupling
    );
    const cNorm = normalizerTransformJS(appRaw, appMask, norm, specs);
    const fwdMask = computeForwardInterventionMaskJS(
      specs, baseRaw, baseMask, appRaw, appMask, cleanOverrides, preserveCoupling, useGtAll
    );

    const cUsed = specs.map((spec, k) => (
      fwdMask[k] > 0.5 ? cNorm[k] : (cAct[k] ?? 0.0)
    ));
    const displayRaw = specs.map((spec, k) => (
      fwdMask[k] > 0.5 ? appRaw[k] : inverseTransformSingleJS(cUsed[k], spec, norm, k)
    ));

    const intervened = buildStaticInferPayload(bundle, rec, model, cUsed, false, displayRaw, appMask, fwdMask);
    const appliedRawMap = {};
    const appliedMaskMap = {};
    specs.forEach((s, k) => {
      appliedRawMap[s.name] = appRaw[k];
      appliedMaskMap[s.name] = appMask[k];
    });

    return {
      baseline,
      intervened,
      delta: {
        age_yr: (baseline.age && intervened.age) ? (intervened.age.pred - baseline.age.pred) : null,
        sex_prob_male: (baseline.sex && intervened.sex) ? (intervened.sex.prob_male - baseline.sex.prob_male) : null,
      },
      applied_raw: appliedRawMap,
      applied_mask: appliedMaskMap,
    };
  }

  if (path === "/counterfactual") {
    const baseline = buildStaticInferPayload(bundle, rec, model, cAct, true);
    const specs = model.schema_specs || [];
    const presetId = body.preset || "flip_sex";
    const pmeta = COUNTERFACTUAL_PRESETS.find(p => p.id === presetId);
    if (!pmeta) throw new Error(`Unknown preset: ${presetId}`);

    if (!specs.length || model.model_type === "blackbox" || model.model_type === "multitask") {
      return {
        baseline,
        intervened: baseline,
        delta: { age_yr: baseline.age ? 0.0 : null, sex_prob_male: baseline.sex ? 0.0 : null },
        applied_raw: {},
        applied_mask: {},
        overrides_raw: {},
        counterfactual: {
          preset: presetId,
          label: pmeta.label,
          target_description: pmeta.description,
          achieved: false,
          n_changed: 0,
          overrides_raw: {},
          changes: [],
          note: `${model.model_type} has no causal concept bottleneck to steer.`,
        },
      };
    }

    const maxK = body.max_concepts ?? 5;
    const preserveCoupling = body.preserve_coupling !== false;
    const keepOtherTask = body.keep_other_task !== false;
    const precalcCf = predEntry.counterfactuals?.[presetId];
    const cfRes = (maxK === 5 && preserveCoupling && keepOtherTask && precalcCf)
      ? precalcCf
      : solveCounterfactualJS(
          presetId,
          model,
          predEntry,
          rec,
          cAct,
          maxK,
          2.5,
          preserveCoupling,
          keepOtherTask
        );
    const intRes = await staticPost("/intervene", {
      dataset: body.dataset,
      idx: body.idx,
      run_name: body.run_name,
      overrides_raw: cfRes.overrides_raw,
      preserve_coupling: body.preserve_coupling !== false,
      use_gt_all: false,
    });
    return {
      ...intRes,
      overrides_raw: cfRes.overrides_raw,
      counterfactual: cfRes,
    };
  }

  throw new Error(`Unsupported static POST: ${path}`);
}

// ── Boot & Navigation ──────────────────────────────────────────────────────
async function init() {
  setupTabs();
  setupEventListeners();

  try {
    const dsData = await apiGet("/datasets");
    state.datasets = dsData.datasets || [];
    state.models = dsData.models || [];
    state.bestModels = dsData.best_models || [];

    const badge = document.getElementById("mode-badge");
    if (badge) {
      badge.className = `badge ${STATIC_MODE ? "badge--static" : "badge--live"}`;
      badge.textContent = `${STATIC_MODE ? "STATIC BUNDLE" : "LIVE FASTAPI"} · ${state.models.length} models · ${state.datasets.length} datasets`;
    }

    populateDatasetSelect();
    populateModelSelect();
    renderBestModelsBar();
    syncArchitectureActionButtons();

    await loadRecordsPage();
    if (state.recordsPage.length > 0) {
      await selectRecord(state.recordsPage[0].idx);
    }

    const reqTab = URL_PARAMS.get("tab");
    if (reqTab && ["overview", "workspace", "benchmarks", "architecture"].includes(reqTab)) {
      switchTab(reqTab);
    }
    await loadBenchmarks();
  } catch (err) {
    const badge = document.getElementById("mode-badge");
    if (badge) badge.textContent = `Error: ${err.message}`;
    console.error(err);
  }
}

function switchTab(target, focusFamily = null, scrollTargetId = null) {
  state.activeTab = target;
  document.querySelectorAll(".nav-tab").forEach(b => {
    const active = b.dataset.tab === target;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
  const ov = document.getElementById("tab-overview");
  const ws = document.getElementById("tab-workspace");
  const bm = document.getElementById("tab-benchmarks");
  const ar = document.getElementById("tab-architecture");
  if (ov) ov.style.display = target === "overview" ? "" : "none";
  if (ws) ws.style.display = target === "workspace" ? "" : "none";
  if (bm) bm.style.display = target === "benchmarks" ? "" : "none";
  if (ar) ar.style.display = target === "architecture" ? "" : "none";

  if (target === "benchmarks" && state.benchmarks) {
    requestAnimationFrame(() => {
      renderBenchmarksTab();
      if (scrollTargetId) {
        document.getElementById(scrollTargetId)?.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    });
  } else if (target === "workspace" && state.currentRecord) {
    requestAnimationFrame(() => {
      renderEcgViewer();
      renderPredictionCard();
      if (scrollTargetId) {
        document.getElementById(scrollTargetId)?.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    });
  } else if (target === "architecture") {
    const fam = focusFamily || (state.models.find(m => m.run_name === state.runName)?.model_type) || "cem";
    highlightArchCard(fam, Boolean(focusFamily) && !scrollTargetId);
    if (scrollTargetId) {
      requestAnimationFrame(() => {
        document.getElementById(scrollTargetId)?.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    }
  } else if (scrollTargetId) {
    requestAnimationFrame(() => {
      document.getElementById(scrollTargetId)?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }
}

function setupTabs() {
  document.querySelectorAll(".nav-tab").forEach(btn => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
}

function populateDatasetSelect() {
  const sel = document.getElementById("dataset-select");
  if (!sel) return;
  sel.innerHTML = "";
  state.datasets.forEach(d => {
    const oodTag = d.is_ood ? " [OOD]" : "";
    const opt = new Option(`${d.label}${oodTag} (${d.n_records.toLocaleString()})`, d.id);
    sel.appendChild(opt);
  });
  const pref = state.datasets.find(d => d.id === "ptbxl_test") || state.datasets[0];
  if (pref) {
    state.dataset = pref.id;
    sel.value = pref.id;
  }
}

function populateModelSelect() {
  const sel = document.getElementById("model-select");
  if (!sel) return;
  sel.innerHTML = "";

  const groupOrder = ["rich", "minimal_subset", "minimal"];
  const bySet = new Map();
  state.models.forEach(m => {
    const cs = m.concept_set || "other";
    if (!bySet.has(cs)) bySet.set(cs, []);
    bySet.get(cs).push(m);
  });

  const orderedKeys = [
    ...groupOrder.filter(k => bySet.has(k)),
    ...[...bySet.keys()].filter(k => !groupOrder.includes(k)),
  ];

  const bestTagsByRun = new Map();
  (state.bestModels || []).forEach(b => {
    if (!bestTagsByRun.has(b.run_name)) bestTagsByRun.set(b.run_name, []);
    bestTagsByRun.get(b.run_name).push(b.badge || b.title);
  });

  orderedKeys.forEach(cs => {
    const grp = document.createElement("optgroup");
    grp.label = `concept_set: ${cs}`;
    bySet.get(cs).forEach(m => {
      const tags = bestTagsByRun.get(m.run_name);
      const star = tags && tags.length ? `  ★ ${tags[0]}` : "";
      const sr = m.input_sr || 100;
      const label = `${m.run_name}  [${m.model_type} · ${m.task} · ${sr} Hz]${star}`;
      grp.appendChild(new Option(label, m.run_name));
    });
    sel.appendChild(grp);
  });

  // Prefer the top balanced CEM or faithful CBM `both` model if available
  const preferredBest =
    (state.bestModels || []).find(b => b.id === "both_cem") ||
    (state.bestModels || []).find(b => b.id === "both_faithful_cbm");
  const preferred =
    (preferredBest && state.models.find(m => m.run_name === preferredBest.run_name)) ||
    state.models.find(m => m.concept_set === "rich" && m.task === "both" && m.model_type === "cem") ||
    state.models.find(m => m.concept_set === "rich" && m.task === "both" && m.model_type === "cbm_sequential") ||
    state.models.find(m => m.concept_set === "rich" && m.task === "both" && m.model_type === "cbm_independent") ||
    state.models.find(m => m.task === "both") ||
    state.models[0];

  if (preferred) {
    state.runName = preferred.run_name;
    sel.value = preferred.run_name;
    updateModelMetaPills(preferred);
  }
}

function _modelToneClass(modelType, prefix) {
  if (modelType === "cem") return `${prefix}--cem`;
  if (modelType === "cbm_independent" || modelType === "cbm_sequential" || modelType === "cbm_joint") return `${prefix}--cbm`;
  return `${prefix}--bb`;
}

function syncBestPillActive() {
  document.querySelectorAll("#best-models-bar .best-pill").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.run === state.runName);
  });
}

async function selectModelRun(runName) {
  if (!runName) return;
  state.runName = runName;
  const sel = document.getElementById("model-select");
  if (sel && sel.value !== runName) sel.value = runName;
  state.overrides = {};
  state.useGtAll = false;
  state.activeCfPreset = null;
  state.lastCounterfactual = null;
  state.baselineInfer = null;
  state.currentInfer = null;
  state.appliedRaw = null;
  state.appliedMask = null;
  state.conceptsRenderKey = "";
  const m = state.models.find(x => x.run_name === runName);
  updateModelMetaPills(m);
  syncBestPillActive();
  await runBaselineInference();
}

function renderBestModelsBar() {
  const bar = document.getElementById("best-models-bar");
  if (!bar) return;
  const items = state.bestModels || [];
  if (!items.length) {
    bar.style.display = "none";
    return;
  }
  bar.style.display = "";

  const groups = [
    { key: "both", label: "Best Both:" },
    { key: "age", label: "Best Age:" },
    { key: "sex", label: "Best Sex:" },
  ];

  bar.innerHTML = groups
    .map(g => {
      const subset = items.filter(b => b.task_group === g.key);
      if (!subset.length) return "";
      const pills = subset
        .map(b => {
          const tone = _modelToneClass(b.model_type, "best-pill");
          const active = b.run_name === state.runName ? " active" : "";
          return `<button type="button" class="best-pill ${tone}${active}" data-run="${escapeHtml(b.run_name)}" title="${escapeHtml(`${b.run_name} (${b.concept_set} · ${b.model_type}) — ${b.detail}`)}">
            <span class="best-pill-title">${escapeHtml(b.title)}</span>
            <span class="best-pill-metric">${escapeHtml(b.metric_summary)}</span>
          </button>`;
        })
        .join("");
      return `<div class="best-task-group"><span class="best-task-label">${g.label}</span>${pills}</div>`;
    })
    .filter(Boolean)
    .join("");

  bar.querySelectorAll(".best-pill").forEach(btn => {
    btn.addEventListener("click", () => selectModelRun(btn.dataset.run));
  });
}

const ARCH_FAMILY_META = {
  cbm_independent: {
    label: "2-Stage Independent CBM",
    tone: "cbm",
    trainGroup: "independent",
    trainBadge: "2-Stage Independent: 35 ep Concept → Freeze → 25 ep Linear on GT c_gt",
    flow: (k, sr) => `${sr} Hz mV → ResNet-1D → ConceptHead (${k}) || Frozen ← Stage 2 TaskHead trained strictly on GT c_gt`,
    summary: "Koh et al. (2020) Independent CBM: Stage 1 learns ConceptHead only; Stage 2 trains linear TaskHead directly on ground-truth standardized concepts (c_gt → y) without seeing predicted concept noise.",
  },
  cbm_sequential: {
    label: "2-Stage Sequential CBM",
    tone: "cbm",
    trainGroup: "sequential",
    trainBadge: "2-Stage Sequential: 35 ep Concept → Freeze → 25 ep Linear on ĉ.detach()",
    flow: (k, sr) => `${sr} Hz mV → ResNet-1D (512d) → ConceptHead (${k}) → .detach() → Linear TaskHead`,
    summary: "Koh et al. (2020) Sequential CBM: Stage 1 trains concepts only (val_concept_loss), Stage 2 freezes the encoder in .eval() and fits linear task weights on detached predicted concepts ĉ (zero task-gradient leakage, decisive 1–2-concept counterfactuals).",
  },
  cbm_joint: {
    label: "Joint End-to-End CBM",
    tone: "cbm",
    trainGroup: "joint",
    trainBadge: "1-Stage Joint: 50 ep · λ_c 1.0→0.5 · RandInt 0.25",
    flow: (k, sr) => `${sr} Hz mV → ResNet-1D (512d) → ConceptHead (${k}, RandInt p=0.25) → Linear TaskHead`,
    summary: "End-to-end linear bottleneck: jointly minimizes L_task + λ_c(t)·L_concept with RandInt (p=0.25) and unobserved-slot .detach(); higher accuracy than cbm_sequential but task gradients can leak cues through residuals.",
  },
  cem: {
    label: "Continuous CEM (Pareto Best)",
    tone: "cem",
    trainGroup: "joint",
    trainBadge: "1-Stage Joint: 50 ep · λ_c 1.0→0.5 · RandInt 0.25",
    flow: (k, sr) => `${sr} Hz mV → ResNet-1D → c_act (${k}) + (c⁺, c⁻) ∈ ℝ^(${k}×16) + c·w_cont → Linear TaskHead`,
    summary: "Trained end-to-end with RandInt (p=0.25) and cosine λ_c (1.0→0.5); interpolates contextual embeddings (c⁺, c⁻) plus non-saturating linear slopes c·w_cont, matching black-box accuracy at near-zero Excess Leakage.",
  },
  multitask: {
    label: "Multitask CNN + Aux Concepts",
    tone: "bb",
    trainGroup: "baseline",
    trainBadge: "1-Stage Baseline: 50 ep · L_task + λ_c·L_con",
    flow: (k, sr) => `${sr} Hz mV → ResNet-1D (512d) → [TaskHead (z) | Aux ConceptHead (${k})]`,
    summary: "Co-trains an auxiliary ConceptHead under λ_c (1.0→0.5) on the shared 512-d latent, while an MLP TaskHead reads z directly — strong accuracy/OOD baseline, not causally intervenable.",
  },
  blackbox: {
    label: "Unconstrained Black-Box CNN",
    tone: "bb",
    trainGroup: "baseline",
    trainBadge: "1-Stage Baseline: 50 ep · L_task Only",
    flow: (_k, sr) => `${sr} Hz mV → ResNet-1D (512d) → MLP TaskHead`,
    summary: "Supervised ResNet-1D baseline optimizing TaskLoss only (SmoothL1+NLL Age, BCE Sex, CE Decade Bins) with no concept supervision or bottleneck.",
  },
};

function highlightArchCard(family, doScroll = false) {
  ["cbm_independent", "cbm_sequential", "cbm_joint", "cem", "multitask", "blackbox"].forEach(f => {
    const el = document.getElementById(`arch-card-${f}`);
    if (el) el.classList.toggle("arch-card--highlight", f === family);
  });
  document.querySelectorAll("#arch-comparison-table tbody tr[data-arch-row]").forEach(tr => {
    tr.classList.toggle("arch-row--highlight", tr.dataset.archRow === family);
  });
  const tgroup = ARCH_FAMILY_META[family]?.trainGroup || "";
  ["independent", "sequential", "joint", "baseline"].forEach(tg => {
    const tel = document.getElementById(`train-card-${tg}`);
    if (tel) tel.classList.toggle("arch-mini-card--highlight", tg === tgroup);
  });
  if (doScroll && family) {
    const target = document.getElementById(`arch-card-${family}`);
    if (target) target.scrollIntoView({ behavior: "smooth", block: "center" });
  }
}

function renderActiveArchBanner(model) {
  const banner = document.getElementById("active-arch-banner");
  const mtype = model?.model_type || "";
  document.querySelectorAll(".paradigm-pills .p-pill[data-arch-family]").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.archFamily === mtype);
  });
  highlightArchCard(mtype, false);
  if (!banner) return;

  const meta = ARCH_FAMILY_META[mtype];
  if (!model || !meta) {
    banner.style.display = "none";
    return;
  }

  const csCount = model.concept_set === "rich" ? 38 : 12;
  const sr = model.input_sr || 100;
  const toneCls = meta.tone === "cbm" ? " arch-inline-banner--cbm" : (meta.tone === "cem" ? " arch-inline-banner--cem" : "");
  const flowStr = meta.flow(csCount, sr);
  banner.className = `arch-inline-banner${toneCls}`;
  banner.style.display = "";
  banner.title = `${flowStr} — ${meta.summary}`;
  banner.innerHTML = `
    <div class="arch-inline-main">
      <div class="arch-inline-top">
        <span class="arch-inline-badge">${escapeHtml(meta.label)}</span>
        <span class="arch-inline-train">${escapeHtml(meta.trainBadge)}</span>
        <span class="arch-inline-flow">${escapeHtml(csCount)} concepts · ${escapeHtml(sr)} Hz · hover for data flow</span>
      </div>
    </div>
    <button type="button" class="secondary-btn small-btn arch-inline-link" id="arch-banner-more-btn">
      Architecture &amp; Training →
    </button>
  `;
  document.getElementById("arch-banner-more-btn")?.addEventListener("click", () => {
    switchTab("architecture", mtype);
  });
}

function _pickBestRunForFamily(family) {
  const cands = (state.models || []).filter(m => m.model_type === family);
  if (!cands.length) return null;
  cands.sort((a, b) => {
    const score = m =>
      (m.task === "both" ? 0 : 10) +
      (m.concept_set === "rich" ? 0 : (m.concept_set === "minimal_subset" ? 2 : 4)) +
      (Number(m.input_sr || 100) === 500 ? 0 : 1);
    return score(a) - score(b);
  });
  return cands[0];
}

function syncArchitectureActionButtons() {
  document.querySelectorAll("#tab-architecture .arch-try-btn[data-try-family]").forEach(btn => {
    const fam = btn.dataset.tryFamily;
    const pick = _pickBestRunForFamily(fam);
    btn.disabled = !pick;
    btn.title = pick ? `Switch to ${pick.run_name}` : `No ${fam} run available in this bundle`;
  });
}

function updateModelMetaPills(model) {
  const csPill = document.getElementById("concept-set-pill");
  const infoPill = document.getElementById("model-info-pill");
  if (csPill) csPill.textContent = model ? `concept_set: ${model.concept_set}` : "—";
  if (infoPill) infoPill.textContent = model ? `${model.model_type} · ${model.input_sr || 100} Hz · task=${model.task}` : "—";
  renderActiveArchBanner(model);
}

// ── Record Browser & Pagination ────────────────────────────────────────────
async function loadRecordsPage() {
  const seq = ++_recordsPageSeq;
  const params = new URLSearchParams({
    dataset: state.dataset,
    limit: String(PAGE_SIZE),
    offset: String(state.pageOffset),
  });
  if (state.filters.superclass) params.set("superclass", state.filters.superclass);
  if (state.filters.sex !== "") params.set("sex", state.filters.sex);
  if (state.filters.ageMin !== "") params.set("age_min", state.filters.ageMin);
  if (state.filters.ageMax !== "") params.set("age_max", state.filters.ageMax);
  if (state.filters.cleanOnly) params.set("clean_only", "true");
  if (state.filters.q) params.set("q", state.filters.q);

  const data = await apiGet(`/records?${params.toString()}`);
  if (seq !== _recordsPageSeq) return;
  state.totalRecords = data.total || 0;
  state.recordsPage = data.records || [];
  renderRecordTable();
}

function renderRecordTable() {
  const tbody = document.getElementById("record-list-body");
  const totalLbl = document.getElementById("records-total-label");
  const drawerTotalLbl = document.getElementById("records-drawer-count");
  const pageLbl = document.getElementById("page-info-label");
  const prevPageBtn = document.getElementById("page-prev-btn");
  const nextPageBtn = document.getElementById("page-next-btn");

  const nPages = Math.max(1, Math.ceil(state.totalRecords / PAGE_SIZE));
  const curPage = Math.floor(state.pageOffset / PAGE_SIZE) + 1;

  if (totalLbl) totalLbl.textContent = `(${state.totalRecords.toLocaleString()} matches)`;
  if (drawerTotalLbl) drawerTotalLbl.textContent = `(${state.totalRecords.toLocaleString()} records)`;
  if (pageLbl) pageLbl.textContent = `Page ${curPage} / ${nPages}`;
  if (prevPageBtn) prevPageBtn.disabled = state.pageOffset <= 0;
  if (nextPageBtn) nextPageBtn.disabled = state.pageOffset + PAGE_SIZE >= state.totalRecords;

  if (!tbody) return;
  if (!state.recordsPage.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="hint-cell">No records match the current filters.</td></tr>`;
    return;
  }

  tbody.innerHTML = "";
  state.recordsPage.forEach(rec => {
    const tr = document.createElement("tr");
    if (rec.idx === state.selectedIdx) tr.classList.add("selected");
    const sexLabel = rec.sex_is_male === 1 ? "M (1)" : "F (0)";
    const decLabel = AGE_BIN_LABELS[rec.age_bin] || "—";
    const scHtml = (rec.superclasses && rec.superclasses.length)
      ? rec.superclasses.map(s => `<span class="sc-tag">${escapeHtml(s)}</span>`).join("")
      : `<span class="mono-muted">—</span>`;
    const qHtml = rec.is_clean === 1
      ? `<span class="sc-tag sc-tag--clean">0_clean</span>`
      : `<span class="sc-tag sc-tag--noisy">sev ≤ 2</span>`;

    tr.innerHTML = `
      <td class="mono-id">${escapeHtml(String(rec.record_id))}</td>
      <td>${Number(rec.age).toFixed(0)} yr</td>
      <td>${sexLabel}</td>
      <td>${decLabel}</td>
      <td>${scHtml}</td>
      <td>${qHtml}</td>
    `;
    tr.addEventListener("click", () => selectRecord(rec.idx));
    tbody.appendChild(tr);
  });
  updatePrevNextRecordButtons();
}

function updatePrevNextRecordButtons() {
  const prevBtn = document.getElementById("rec-prev-btn");
  const nextBtn = document.getElementById("rec-next-btn");
  const i = state.recordsPage.findIndex(r => r.idx === state.selectedIdx);
  if (prevBtn) prevBtn.disabled = i <= 0 && state.pageOffset <= 0;
  if (nextBtn) nextBtn.disabled = (i === -1 || i >= state.recordsPage.length - 1) && (state.pageOffset + PAGE_SIZE >= state.totalRecords);
}

async function selectRecord(idx) {
  const reqSeq = ++_recordSeq;
  state.selectedIdx = idx;
  state.overrides = {};
  state.useGtAll = false;
  state.activeCfPreset = null;
  state.lastCounterfactual = null;
  state.appliedRaw = null;
  state.appliedMask = null;
  state.baselineInfer = null;
  state.conceptsRenderKey = "";

  document.querySelectorAll("#record-list-body tr").forEach((tr, i) => {
    tr.classList.toggle("selected", state.recordsPage[i]?.idx === idx);
  });
  updatePrevNextRecordButtons();

  try {
    const rec = await apiGet(`/records/${encodeURIComponent(state.dataset)}/${idx}`);
    if (reqSeq !== _recordSeq) return;
    state.currentRecord = rec;
    updateRecordMetaHeader(rec);
    renderLeadPills(rec.leads);
    renderEcgViewer();
    await runBaselineInference();
  } catch (err) {
    if (reqSeq !== _recordSeq) return;
    showInferenceError(`Failed to load record: ${err.message || err}`);
  }
}

function updateRecordMetaHeader(rec) {
  const el = document.getElementById("record-meta");
  if (!el) return;
  const sexStr = rec.sex_is_male === 1 ? "Male" : "Female";
  const scStr = rec.superclasses?.length ? ` · ${rec.superclasses.join(", ")}` : "";
  const cleanStr = rec.is_clean === 1 ? "0_clean" : "sev ≤ 2";
  el.textContent = `— ${rec.record_id} · ${Math.round(rec.age)} yr ${sexStr}${scStr} · ${rec.fs || 100} Hz · ${cleanStr}`;
}

// ── 12-Lead Calibrated Physical mV ECG Viewer (D3 v7) ──────────────────────
function renderLeadPills(leads) {
  const bar = document.getElementById("lead-pills-bar");
  if (!bar) return;
  bar.style.display = state.ecgView === "single" ? "" : "none";
  bar.innerHTML = "";
  const list = leads || ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"];
  list.forEach((name, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `lead-pill${idx === state.selectedLeadIdx ? " active" : ""}`;
    btn.textContent = name;
    btn.addEventListener("click", () => {
      state.selectedLeadIdx = idx;
      renderLeadPills(list);
      renderEcgViewer();
    });
    bar.appendChild(btn);
  });
}

function renderEcgViewer() {
  const container = document.getElementById("ecg-svg-container");
  const rec = state.currentRecord;
  if (!container || !rec || !rec.signal) return;
  container.innerHTML = "";

  if (state.ecgView === "grid4x3") {
    renderEcgGrid4x3(container, rec);
  } else {
    renderEcgSingleLead(container, rec);
  }
}

function renderEcgSingleLead(container, rec) {
  const leads = rec.leads || ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"];
  const leadIdx = clamp(state.selectedLeadIdx, 0, rec.signal.length - 1);
  const leadName = leads[leadIdx] || `L${leadIdx}`;
  const sig = rec.signal[leadIdx];
  const fs = rec.fs || 100;
  const durS = sig.length / fs;

  const totalW = Math.max(540, container.clientWidth - 14);
  const margin = { top: 18, right: 20, bottom: 32, left: 52 };
  const W = totalW - margin.left - margin.right;
  const H = 220;

  const svg = d3.select(container).append("svg")
    .attr("width", totalW)
    .attr("height", H + margin.top + margin.bottom);
  const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);

  const xScale = d3.scaleLinear().domain([0, durS]).range([0, W]);
  let yLo, yHi;
  if (state.fixedScale) {
    yLo = -1.5; yHi = 1.5;
  } else {
    const minV = d3.min(sig), maxV = d3.max(sig);
    const pad = Math.max(0.15, (maxV - minV) * 0.14);
    yLo = Math.min(-0.3, minV - pad);
    yHi = Math.max(0.3, maxV + pad);
  }
  const yScale = d3.scaleLinear().domain([yLo, yHi]).range([H, 0]);

  // Standard ECG minor (0.04s, 0.1mV) & major (0.2s, 0.5mV) gridlines
  const minorX = d3.range(0, durS + 0.001, 0.04);
  const majorX = d3.range(0, durS + 0.001, 0.2);
  const yMinStep = 0.1;
  const yMajStep = 0.5;
  const minorY = d3.range(Math.ceil(yLo / yMinStep) * yMinStep, yHi + 1e-6, yMinStep);
  const majorY = d3.range(Math.ceil(yLo / yMajStep) * yMajStep, yHi + 1e-6, yMajStep);

  const gMinor = g.append("g").attr("class", "ecg-grid-minor");
  gMinor.selectAll("line.vx").data(minorX).enter().append("line")
    .attr("x1", d => xScale(d)).attr("x2", d => xScale(d)).attr("y1", 0).attr("y2", H);
  gMinor.selectAll("line.hy").data(minorY).enter().append("line")
    .attr("x1", 0).attr("x2", W).attr("y1", d => yScale(d)).attr("y2", d => yScale(d));

  const gMajor = g.append("g").attr("class", "ecg-grid-major");
  gMajor.selectAll("line.vx").data(majorX).enter().append("line")
    .attr("x1", d => xScale(d)).attr("x2", d => xScale(d)).attr("y1", 0).attr("y2", H);
  gMajor.selectAll("line.hy").data(majorY).enter().append("line")
    .attr("x1", 0).attr("x2", W).attr("y1", d => yScale(d)).attr("y2", d => yScale(d));

  if (yLo <= 0 && yHi >= 0) {
    g.append("line").attr("class", "ecg-zero-line")
      .attr("x1", 0).attr("x2", W).attr("y1", yScale(0)).attr("y2", yScale(0));
  }

  // Axes
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${H})`)
    .call(d3.axisBottom(xScale).ticks(10).tickFormat(d => `${d.toFixed(1)}s`));
  g.append("g").attr("class", "axis")
    .call(d3.axisLeft(yScale).ticks(6).tickFormat(d => `${d.toFixed(1)}`));

  g.append("text").attr("x", -margin.left + 8).attr("y", -5)
    .attr("fill", "#222222").attr("font-size", 11).attr("font-weight", 700).attr("font-family", "var(--font-mono)")
    .text(`Lead ${leadName} (mV)`);
  g.append("text").attr("x", W).attr("y", H + 27).attr("text-anchor", "end")
    .attr("fill", "#767676").attr("font-size", 10).attr("font-family", "var(--font-mono)")
    .text(`Time (s) · ${fs} Hz calibrated physical mV`);

  // Waveform path
  const lineGen = d3.line()
    .x((_, i) => xScale(i / fs))
    .y(d => yScale(d));
  g.append("path").datum(sig).attr("class", "ecg-trace").attr("d", lineGen);

  // Interactive hover crosshair
  const crosshair = g.append("line")
    .attr("stroke", "#b83b2a").attr("stroke-width", 1.2).attr("stroke-dasharray", "3,2")
    .attr("y1", 0).attr("y2", H).style("display", "none").style("pointer-events", "none");
  const focusDot = g.append("circle")
    .attr("r", 3.6).attr("fill", "#b83b2a").attr("stroke", "#ffffff").attr("stroke-width", 1.2)
    .style("display", "none").style("pointer-events", "none");

  const readoutEl = document.getElementById("ecg-hover-readout");
  g.append("rect")
    .attr("width", W).attr("height", H).attr("fill", "transparent").style("cursor", "crosshair")
    .on("mousemove", event => {
      const [mx] = d3.pointer(event);
      const t = clamp(xScale.invert(mx), 0, durS);
      const idx = clamp(Math.round(t * fs), 0, sig.length - 1);
      const val = sig[idx];
      const cx = xScale(idx / fs);
      const cy = yScale(val);
      crosshair.style("display", null).attr("x1", cx).attr("x2", cx);
      focusDot.style("display", null).attr("cx", cx).attr("cy", cy);
      if (readoutEl) {
        const sign = val >= 0 ? "+" : "";
        readoutEl.textContent = `Lead ${leadName} · t = ${(idx / fs).toFixed(2)} s · ${sign}${val.toFixed(3)} mV`;
      }
    })
    .on("mouseleave", () => {
      crosshair.style("display", "none");
      focusDot.style("display", "none");
      if (readoutEl) readoutEl.textContent = "Hover waveform for (t, mV)";
    });
}

function renderEcgGrid4x3(container, rec) {
  const leads = rec.leads || ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"];
  const leadNameToIdx = Object.fromEntries(leads.map((l, i) => [String(l).toUpperCase(), i]));
  const fs = rec.fs || 100;
  const durS = (rec.signal[0]?.length || 1000) / fs;

  const totalW = Math.max(600, container.clientWidth - 14);
  const cols = 4, rows = 3;
  const pad = { top: 8, right: 8, bottom: 22, left: 26 };
  const gapX = 12, gapY = 10;
  const cellW = Math.floor((totalW - pad.left - pad.right - gapX * (cols - 1)) / cols);
  const cellH = 88;
  const totalH = pad.top + pad.bottom + rows * cellH + (rows - 1) * gapY;

  const svg = d3.select(container).append("svg")
    .attr("width", totalW)
    .attr("height", totalH);

  let yLo = -1.5, yHi = 1.5;
  if (!state.fixedScale) {
    let minV = Infinity, maxV = -Infinity;
    rec.signal.forEach(ch => ch.forEach(v => {
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }));
    const padY = Math.max(0.15, (maxV - minV) * 0.08);
    yLo = Math.max(-3.5, Math.min(-0.5, minV - padY));
    yHi = Math.min(3.5, Math.max(0.5, maxV + padY));
  }

  const crosshairs = [];
  const readoutEl = document.getElementById("ecg-hover-readout");

  CLINICAL_4X3_LAYOUT.forEach((rowNames, rIdx) => {
    rowNames.forEach((lName, cIdx) => {
      const chIdx = leadNameToIdx[lName.toUpperCase()] ?? (cIdx * 3 + rIdx);
      const sig = rec.signal[chIdx] || [];
      const x0 = pad.left + cIdx * (cellW + gapX);
      const y0 = pad.top + rIdx * (cellH + gapY);

      const g = svg.append("g").attr("transform", `translate(${x0},${y0})`);
      const xScale = d3.scaleLinear().domain([0, durS]).range([0, cellW]);
      const yScale = d3.scaleLinear().domain([yLo, yHi]).range([cellH, 0]);

      // Background + 1.0s vertical gridlines + 0.5mV horizontal gridlines
      g.append("rect").attr("width", cellW).attr("height", cellH)
        .attr("fill", "#ffffff").attr("stroke", "#e2e2e2").attr("stroke-width", 0.8);

      d3.range(1, durS, 1).forEach(t => {
        g.append("line").attr("x1", xScale(t)).attr("x2", xScale(t)).attr("y1", 0).attr("y2", cellH)
          .attr("stroke", "#f2dfdc").attr("stroke-width", 0.7);
      });
      if (yLo <= 0 && yHi >= 0) {
        g.append("line").attr("class", "ecg-zero-line")
          .attr("x1", 0).attr("x2", cellW).attr("y1", yScale(0)).attr("y2", yScale(0));
      }

      const lineGen = d3.line().x((_, i) => xScale(i / fs)).y(d => yScale(d));
      g.append("path").datum(sig).attr("class", "ecg-trace-grid").attr("d", lineGen);

      // Lead label pill
      g.append("rect").attr("x", 4).attr("y", 4).attr("width", 28).attr("height", 14).attr("rx", 2)
        .attr("fill", "rgba(255,255,255,0.88)").attr("stroke", "#d0d0d0").attr("stroke-width", 0.6);
      g.append("text").attr("x", 18).attr("y", 14).attr("text-anchor", "middle")
        .attr("fill", "#222222").attr("font-size", 9.5).attr("font-weight", 700).attr("font-family", "var(--font-mono)")
        .text(leads[chIdx] || lName);

      if (cIdx === 0) {
        g.append("g").attr("class", "axis").call(d3.axisLeft(yScale).ticks(3).tickFormat(d => `${d.toFixed(1)}`));
      }
      if (rIdx === rows - 1) {
        g.append("g").attr("class", "axis").attr("transform", `translate(0,${cellH})`)
          .call(d3.axisBottom(xScale).ticks(5).tickFormat(d => `${d.toFixed(0)}s`));
      }

      const chLine = g.append("line")
        .attr("stroke", "#b83b2a").attr("stroke-width", 1).attr("y1", 0).attr("y2", cellH)
        .style("display", "none").style("pointer-events", "none");
      crosshairs.push({ chLine, xScale });

      g.append("rect")
        .attr("width", cellW).attr("height", cellH).attr("fill", "transparent").style("cursor", "pointer")
        .on("mousemove", event => {
          const [mx] = d3.pointer(event);
          const t = clamp(xScale.invert(mx), 0, durS);
          const idx = clamp(Math.round(t * fs), 0, sig.length - 1);
          const val = sig[idx];
          crosshairs.forEach(item => {
            const px = item.xScale(idx / fs);
            item.chLine.style("display", null).attr("x1", px).attr("x2", px);
          });
          if (readoutEl) {
            const sign = val >= 0 ? "+" : "";
            readoutEl.textContent = `Lead ${leads[chIdx] || lName} · t = ${(idx / fs).toFixed(2)} s · ${sign}${val.toFixed(3)} mV (click to zoom)`;
          }
        })
        .on("mouseleave", () => {
          crosshairs.forEach(item => item.chLine.style("display", "none"));
          if (readoutEl) readoutEl.textContent = "Hover waveform for (t, mV)";
        })
        .on("click", () => {
          state.selectedLeadIdx = chIdx;
          state.ecgView = "single";
          syncEcgViewButtons();
          renderLeadPills(leads);
          renderEcgViewer();
        });
    });
  });
}

function syncEcgViewButtons() {
  document.querySelectorAll("#ecg-view-toggle .tab-btn").forEach(b => {
    b.classList.toggle("active", b.dataset.view === state.ecgView);
  });
}

function showInferenceError(msg) {
  const noteEl = document.getElementById("intervention-note");
  if (noteEl) {
    noteEl.className = "intervention-note warn-note";
    noteEl.innerHTML = `<strong>Error:</strong> ${escapeHtml(String(msg))}`;
  }
  const predCards = document.getElementById("prediction-cards");
  if (predCards) {
    predCards.innerHTML = `<div class="hint">${escapeHtml(String(msg))}</div>`;
  }
}

// ── Inference & Live Interventions ─────────────────────────────────────────
async function runBaselineInference() {
  if (state.selectedIdx === null || !state.runName) return;
  const reqSeq = ++_inferSeq;
  _interveneSeq += 1;
  const loadEl = document.getElementById("prediction-loading");
  if (loadEl) loadEl.style.display = "inline-flex";
  try {
    const res = await apiPost("/infer", {
      dataset: state.dataset,
      idx: state.selectedIdx,
      run_name: state.runName,
      n_mc: 10,
    });
    if (reqSeq !== _inferSeq) return;
    state.baselineInfer = res;
    state.currentInfer = res;
    state.appliedRaw = null;
    state.appliedMask = null;
    renderPredictionCard();
    renderCounterfactualBar();
    renderConceptsPanel();
  } catch (err) {
    if (reqSeq !== _inferSeq) return;
    state.baselineInfer = null;
    state.currentInfer = null;
    showInferenceError(`Inference failed for ${state.runName}: ${err.message || err}`);
    const container = document.getElementById("concepts-container");
    if (container) container.innerHTML = `<div class="hint">Unable to run inference for this model/dataset.</div>`;
  } finally {
    if (reqSeq === _inferSeq && loadEl) loadEl.style.display = "none";
  }
}

async function runIntervention() {
  if (state.selectedIdx === null || !state.runName) return;
  const hasOverrides = Object.keys(state.overrides).length > 0;
  if (!hasOverrides && !state.useGtAll) {
    _interveneSeq += 1;
    state.currentInfer = state.baselineInfer;
    state.appliedRaw = null;
    state.appliedMask = null;
    renderPredictionCard();
    renderConceptsPanel();
    return;
  }

  const reqSeq = ++_interveneSeq;
  const loadEl = document.getElementById("prediction-loading");
  if (loadEl) loadEl.style.display = "inline-flex";
  try {
    const res = await apiPost("/intervene", {
      dataset: state.dataset,
      idx: state.selectedIdx,
      run_name: state.runName,
      overrides_raw: state.overrides,
      preserve_coupling: state.preserveCoupling,
      use_gt_all: state.useGtAll,
    });
    if (reqSeq !== _interveneSeq) return;
    // Preserve the n_mc=10 baseline with epistemic std fetched on initial /infer
    if (!state.baselineInfer) {
      state.baselineInfer = res.baseline;
    }
    state.currentInfer = res.intervened;
    state.appliedRaw = res.applied_raw || null;
    state.appliedMask = res.applied_mask || null;
    renderPredictionCard(res.delta);
    renderConceptsPanel();
  } catch (err) {
    if (reqSeq !== _interveneSeq) return;
    showInferenceError(`Intervention failed: ${err.message || err}`);
  } finally {
    if (reqSeq === _interveneSeq && loadEl) loadEl.style.display = "none";
  }
}

function scheduleIntervention(immediate = false) {
  clearTimeout(_interveneTimer);
  if (STATIC_MODE || immediate) {
    runIntervention();
  } else {
    _interveneTimer = setTimeout(runIntervention, 70);
  }
}

// ── Age & Sex Prediction Card (D3 v7) ──────────────────────────────────────
function renderPredictionCard(deltaObj = null) {
  const cur = state.currentInfer;
  const base = state.baselineInfer;
  if (!cur) return;

  // Baseline -> Intervened delta badges
  const badgesEl = document.getElementById("delta-badges");
  if (badgesEl) {
    const hasInt = Object.keys(state.overrides).length > 0 || state.useGtAll;
    if (!hasInt || !base) {
      badgesEl.innerHTML = `<span class="delta-badge neu">Baseline</span>`;
    } else {
      const parts = [];
      const dAge = deltaObj?.age_yr ?? ((cur.age && base.age) ? (cur.age.pred - base.age.pred) : null);
      if (dAge !== null && dAge !== undefined) {
        const cls = Math.abs(dAge) < 0.05 ? "neu" : (dAge > 0 ? "pos" : "neg");
        const sign = dAge > 0 ? "+" : "";
        parts.push(`<span class="delta-badge ${cls}">ΔAge: ${sign}${dAge.toFixed(2)} yr</span>`);
      }
      const dSex = deltaObj?.sex_prob_male ?? ((cur.sex && base.sex) ? (cur.sex.prob_male - base.sex.prob_male) : null);
      if (dSex !== null && dSex !== undefined) {
        const cls = Math.abs(dSex) < 0.005 ? "neu" : (dSex > 0 ? "pos" : "neg");
        const sign = dSex > 0 ? "+" : "";
        parts.push(`<span class="delta-badge ${cls}">ΔP(Male): ${sign}${(dSex * 100).toFixed(1)}%</span>`);
      }
      badgesEl.innerHTML = parts.join("");
    }
  }

  // Age block
  const ageBlock = document.getElementById("age-pred-block");
  if (cur.age) {
    if (ageBlock) ageBlock.style.display = "";
    const a = cur.age;
    document.getElementById("age-pred-val").textContent = `${a.pred.toFixed(1)} ± ${a.total_std.toFixed(1)} yr`;
    document.getElementById("age-true-val").textContent = `${Number(a.true).toFixed(1)} yr`;

    const gap = a.delta_age ?? (a.pred - a.true);
    const gapEl = document.getElementById("age-gap-val");
    gapEl.textContent = `${gap >= 0 ? "+" : ""}${gap.toFixed(1)} yr`;
    gapEl.className = `age-kpi-val ${Math.abs(gap) <= 5 ? "gap-ok" : (gap > 0 ? "gap-pos" : "gap-neg")}`;

    document.getElementById("age-unc-label").textContent =
      `aleatoric ${a.aleatoric_std.toFixed(2)} / epistemic ${a.epistemic_std.toFixed(2)} yr`;

    const cmpEl = document.getElementById("age-baseline-compare");
    if (cmpEl) {
      if ((Object.keys(state.overrides).length > 0 || state.useGtAll) && base?.age) {
        const diff = a.pred - base.age.pred;
        cmpEl.textContent = `Baseline ${base.age.pred.toFixed(1)} yr → Intervened ${a.pred.toFixed(1)} yr (${diff >= 0 ? "+" : ""}${diff.toFixed(2)} yr)`;
      } else {
        cmpEl.textContent = "";
      }
    }

    renderAgeBinsChart(a.bin_probs, state.currentRecord?.age_bin);
  } else {
    if (ageBlock) ageBlock.style.display = "none";
  }

  // Sex block
  const sexBlock = document.getElementById("sex-pred-block");
  if (cur.sex) {
    if (sexBlock) sexBlock.style.display = "";
    const s = cur.sex;
    const trueLbl = s.true_is_male === 1 ? "True: Male (1)" : "True: Female (0)";
    document.getElementById("sex-true-badge").textContent = trueLbl;

    const cmpEl = document.getElementById("sex-baseline-compare");
    if (cmpEl) {
      if ((Object.keys(state.overrides).length > 0 || state.useGtAll) && base?.sex) {
        const dp = (s.prob_male - base.sex.prob_male) * 100;
        cmpEl.textContent = `Baseline ${(base.sex.prob_male * 100).toFixed(1)}% → Intervened ${(s.prob_male * 100).toFixed(1)}% (${dp >= 0 ? "+" : ""}${dp.toFixed(1)}%)`;
      } else {
        cmpEl.textContent = "";
      }
    }

    renderSexGaugeChart(s.prob_male, s.epistemic_std || 0, s.true_is_male, base?.sex?.prob_male);
  } else {
    if (sexBlock) sexBlock.style.display = "none";
  }
}

function renderAgeBinsChart(binProbs, trueBin) {
  const container = document.getElementById("age-bins-chart");
  if (!container) return;
  container.innerHTML = "";

  if (!binProbs || !binProbs.length) {
    container.innerHTML = `<div class="hint">Decade classification head disabled on this run.</div>`;
    return;
  }

  const W = Math.max(260, container.clientWidth || 320);
  const H = 128;
  const pad = { top: 18, right: 10, bottom: 24, left: 32 };
  const iW = W - pad.left - pad.right;
  const iH = H - pad.top - pad.bottom;

  const svg = d3.select(container).append("svg").attr("width", W).attr("height", H);
  const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);

  const xScale = d3.scaleBand().domain(AGE_BIN_LABELS).range([0, iW]).padding(0.24);
  const yScale = d3.scaleLinear().domain([0, 1]).range([iH, 0]);

  g.append("g").attr("class", "grid").call(d3.axisLeft(yScale).tickSize(-iW).tickFormat("").ticks(4));
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${iH})`).call(d3.axisBottom(xScale).tickSize(0));
  g.append("g").attr("class", "axis").call(d3.axisLeft(yScale).ticks(4).tickFormat(d3.format(".0%")));

  binProbs.forEach((p, idx) => {
    const lbl = AGE_BIN_LABELS[idx];
    const x = xScale(lbl);
    const bw = xScale.bandwidth();
    const yT = yScale(clamp(p, 0, 1));
    const isTrue = idx === trueBin;

    g.append("rect").attr("x", x).attr("y", 0).attr("width", bw).attr("height", iH)
      .attr("fill", "#eeeeee").attr("rx", 2);
    g.append("rect").attr("x", x).attr("y", yT).attr("width", bw).attr("height", Math.max(0, iH - yT))
      .attr("fill", isTrue ? "#b83b2a" : "#2b5b84")
      .attr("opacity", isTrue ? 0.92 : 0.78)
      .attr("rx", 2);

    if (isTrue) {
      g.append("rect").attr("x", x - 1).attr("y", -2).attr("width", bw + 2).attr("height", iH + 4)
        .attr("fill", "none").attr("stroke", "#222222").attr("stroke-width", 1.2).attr("stroke-dasharray", "2,2").attr("rx", 2);
    }

    g.append("text").attr("x", x + bw / 2).attr("y", Math.max(yT - 4, 9))
      .attr("text-anchor", "middle").attr("fill", "#222222").attr("font-size", 9).attr("font-family", "var(--font-mono)")
      .text(`${(p * 100).toFixed(0)}%`);
  });
}

function renderSexGaugeChart(probMale, epiStd, trueIsMale, baseProbMale = null) {
  const container = document.getElementById("sex-gauge-chart");
  if (!container) return;
  container.innerHTML = "";

  const W = Math.max(260, container.clientWidth || 320);
  const H = 82;
  const pad = { top: 20, right: 18, bottom: 24, left: 18 };
  const iW = W - pad.left - pad.right;

  const svg = d3.select(container).append("svg").attr("width", W).attr("height", H);
  const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);
  const xScale = d3.scaleLinear().domain([0, 1]).range([0, iW]);

  const barY = 12;
  const barH = 16;

  // Gradient track (Female slate -> neutral -> Male terracotta)
  const defs = svg.append("defs");
  const grad = defs.append("linearGradient").attr("id", "sex-grad");
  grad.append("stop").attr("offset", "0%").attr("stop-color", "#2b5b84").attr("stop-opacity", 0.25);
  grad.append("stop").attr("offset", "50%").attr("stop-color", "#eeeeee").attr("stop-opacity", 0.9);
  grad.append("stop").attr("offset", "100%").attr("stop-color", "#b83b2a").attr("stop-opacity", 0.25);

  g.append("rect").attr("x", 0).attr("y", barY).attr("width", iW).attr("height", barH)
    .attr("rx", 4).attr("fill", "url(#sex-grad)").attr("stroke", "#d0d0d0");

  // 50% threshold rule
  g.append("line").attr("x1", xScale(0.5)).attr("x2", xScale(0.5))
    .attr("y1", barY - 4).attr("y2", barY + barH + 4)
    .attr("stroke", "#767676").attr("stroke-dasharray", "2,2");

  // Epistemic ±1σ band
  if (epiStd > 0) {
    const xLo = xScale(clamp(probMale - epiStd, 0, 1));
    const xHi = xScale(clamp(probMale + epiStd, 0, 1));
    g.append("rect").attr("x", xLo).attr("y", barY + 2).attr("width", Math.max(2, xHi - xLo)).attr("height", barH - 4)
      .attr("fill", "#a67c00").attr("opacity", 0.35).attr("rx", 2);
  }

  // Baseline marker if intervened
  if (baseProbMale != null && Math.abs(baseProbMale - probMale) > 0.002) {
    g.append("line").attr("x1", xScale(baseProbMale)).attr("x2", xScale(baseProbMale))
      .attr("y1", barY - 3).attr("y2", barY + barH + 3)
      .attr("stroke", "#767676").attr("stroke-width", 1.5);
  }

  // Current prediction needle
  const px = xScale(clamp(probMale, 0, 1));
  const predCol = probMale >= 0.5 ? "#b83b2a" : "#2b5b84";
  g.append("circle").attr("cx", px).attr("cy", barY + barH / 2).attr("r", 6.5)
    .attr("fill", predCol).attr("stroke", "#ffffff").attr("stroke-width", 1.8);

  // True sex diamond
  if (trueIsMale === 0 || trueIsMale === 1) {
    const tx = xScale(trueIsMale);
    g.append("polygon")
      .attr("points", `${tx},${barY - 9} ${tx + 4.5},${barY - 4} ${tx},${barY + 1} ${tx - 4.5},${barY - 4}`)
      .attr("fill", "#222222");
  }

  const predLabel = probMale >= 0.5 ? "Male" : "Female";
  g.append("text").attr("x", iW / 2).attr("y", -4).attr("text-anchor", "middle")
    .attr("fill", "#222222").attr("font-size", 10.5).attr("font-weight", 700).attr("font-family", "var(--font-mono)")
    .text(`P(Male) = ${(probMale * 100).toFixed(1)}% (±${(epiStd * 100).toFixed(1)}%) · Pred: ${predLabel}`);

  g.append("text").attr("x", 0).attr("y", barY + barH + 16).attr("text-anchor", "start")
    .attr("fill", "#2b5b84").attr("font-size", 9.5).attr("font-weight", 600).text("0% Female");
  g.append("text").attr("x", iW / 2).attr("y", barY + barH + 16).attr("text-anchor", "middle")
    .attr("fill", "#767676").attr("font-size", 9).text("50%");
  g.append("text").attr("x", iW).attr("y", barY + barH + 16).attr("text-anchor", "end")
    .attr("fill", "#b83b2a").attr("font-size", 9.5).attr("font-weight", 600).text("100% Male");
}

async function applyCounterfactualPreset(presetId) {
  if (state.selectedIdx === null || !state.runName) return;
  const reqSeq = ++_interveneSeq;
  const loadEl = document.getElementById("prediction-loading");
  if (loadEl) loadEl.style.display = "inline-flex";
  try {
    const res = await apiPost("/counterfactual", {
      dataset: state.dataset,
      idx: state.selectedIdx,
      run_name: state.runName,
      preset: presetId,
      max_concepts: state.cfMaxConcepts,
      preserve_coupling: state.preserveCoupling,
      keep_other_task: state.cfKeepOtherTask,
    });
    if (reqSeq !== _interveneSeq) return;
    if (!state.baselineInfer) {
      state.baselineInfer = res.baseline;
    }
    state.useGtAll = false;
    state.overrides = { ...(res.overrides_raw || {}) };
    state.activeCfPreset = presetId;
    state.lastCounterfactual = res;
    state.currentInfer = res.intervened;
    state.appliedRaw = res.applied_raw || null;
    state.appliedMask = res.applied_mask || null;
    renderPredictionCard();
    renderCounterfactualBar();
    renderConceptsPanel();
  } catch (err) {
    if (reqSeq !== _interveneSeq) return;
    showInferenceError(`Counterfactual steering failed: ${err.message || err}`);
  } finally {
    if (reqSeq === _interveneSeq && loadEl) loadEl.style.display = "none";
  }
}

function renderCounterfactualBar() {
  const bar = document.getElementById("counterfactual-bar");
  const btnsEl = document.getElementById("cf-preset-buttons");
  const bannerEl = document.getElementById("cf-result-banner");
  const keepWrap = document.getElementById("cf-keep-other-wrap");
  if (!bar || !btnsEl) return;

  const base = state.baselineInfer || state.currentInfer;
  if (!base) {
    btnsEl.innerHTML = "";
    if (bannerEl) bannerEl.style.display = "none";
    return;
  }

  const isIntervenable = base.model_type === "cbm_independent" || base.model_type === "cbm_sequential" || base.model_type === "cbm_joint" || base.model_type === "cem";
  const hasAge = base.task === "age" || base.task === "both";
  const hasSex = base.task === "sex" || base.task === "both";
  if (keepWrap) keepWrap.style.display = (hasAge && hasSex) ? "" : "none";

  const baseProb = base.sex?.prob_male;
  const sexTargetLabel = (baseProb != null && baseProb >= 0.5) ? "Flip Sex → Female" : "Flip Sex → Male";

  const visiblePresets = COUNTERFACTUAL_PRESETS.filter(p => (
    (!p.targetsAge || hasAge) && (!p.targetsSex || hasSex)
  ));

  btnsEl.innerHTML = visiblePresets
    .map(p => {
      const lbl = p.id === "flip_sex" ? sexTargetLabel : p.label;
      const actCls = state.activeCfPreset === p.id ? " active" : "";
      const disAttr = isIntervenable ? "" : " disabled";
      return `<button type="button" class="cf-pill${actCls}" data-cf-preset="${escapeHtml(p.id)}" title="${escapeHtml(p.description)}"${disAttr}>${escapeHtml(lbl)}</button>`;
    })
    .join("");

  btnsEl.querySelectorAll(".cf-pill").forEach(btn => {
    btn.addEventListener("click", () => applyCounterfactualPreset(btn.dataset.cfPreset));
  });

  if (!bannerEl) return;
  const cfResp = state.lastCounterfactual;
  const cf = cfResp?.counterfactual;
  if (!state.activeCfPreset || !cf) {
    bannerEl.style.display = "none";
    bannerEl.innerHTML = "";
    return;
  }

  const bAge = cfResp.baseline?.age?.pred;
  const iAge = cfResp.intervened?.age?.pred;
  const bSex = cfResp.baseline?.sex?.prob_male;
  const iSex = cfResp.intervened?.sex?.prob_male;
  const shiftParts = [];
  if (bSex != null && iSex != null) {
    const bCls = bSex >= 0.5 ? "Male" : "Female";
    const iCls = iSex >= 0.5 ? "Male" : "Female";
    shiftParts.push(`Sex: ${bCls} (${(bSex * 100).toFixed(1)}%) → ${iCls} (${(iSex * 100).toFixed(1)}%)`);
  }
  if (bAge != null && iAge != null) {
    const dYr = iAge - bAge;
    shiftParts.push(`Age: ${bAge.toFixed(1)} → ${iAge.toFixed(1)} yr (${dYr >= 0 ? "+" : ""}${dYr.toFixed(1)} yr)`);
  }

  const chipsHtml = (cf.changes || [])
    .map(ch => {
      const dStr = `${ch.delta_raw >= 0 ? "+" : ""}${ch.delta_raw}`;
      return `<span class="cf-chip"><code>${escapeHtml(ch.name)}</code>: ${ch.from_raw} → <strong>${ch.to_raw}</strong> ${escapeHtml(ch.unit)} (${escapeHtml(dStr)})</span>`;
    })
    .join("");

  bannerEl.className = `cf-banner ${cf.achieved ? "cf-banner--ok" : "cf-banner--warn"}`;
  bannerEl.style.display = "";
  bannerEl.innerHTML = `
    <div class="cf-banner-top">
      <span class="cf-status">${cf.achieved ? "✓ Target Reached" : "⚠ Partial Shift"}</span>
      <span><strong>${escapeHtml(cf.label)}</strong> · ${escapeHtml(shiftParts.join(" · "))}</span>
    </div>
    ${chipsHtml ? `<div class="cf-chips">${chipsHtml}</div>` : ""}
    <div class="cf-note">${escapeHtml(cf.note || "")}</div>
  `;
}

// ── Interactive Concept Intervention Panel ─────────────────────────────────
function renderConceptsPanel() {
  const container = document.getElementById("concepts-groups-container");
  const noteEl = document.getElementById("intervention-note");
  const resetBtn = document.getElementById("reset-int-btn");
  const applyGtBtn = document.getElementById("apply-gt-btn");

  const cur = state.currentInfer;
  if (!cur || !container) return;

  const isIntervenable = cur.model_type === "cbm_independent" || cur.model_type === "cbm_sequential" || cur.model_type === "cbm_joint" || cur.model_type === "cem";
  const nOverrides = Object.keys(state.overrides).length;
  if (resetBtn) resetBtn.disabled = nOverrides === 0 && !state.useGtAll;
  if (applyGtBtn) applyGtBtn.disabled = !isIntervenable || !cur.concepts?.length;

  if (noteEl) {
    if (!cur.concepts?.length) {
      noteEl.className = "intervention-note warn-note";
      noteEl.innerHTML = `<strong>${escapeHtml(cur.model_type)}</strong> does not expose a concept bottleneck. Switch to <code>cbm_independent</code>, <code>cbm_sequential</code>, <code>cbm_joint</code>, or <code>cem</code> to inspect concepts and intervene.`;
    } else if (!isIntervenable) {
      noteEl.className = "intervention-note warn-note";
      noteEl.innerHTML = `<strong>${escapeHtml(cur.model_type)}</strong> predicts concepts as an auxiliary task only (task head reads raw latent <code>z</code>, not concepts), so sliders are read-only.`;
    } else {
      noteEl.className = "intervention-note";
      const gtTxt = state.useGtAll ? " · <strong>GT Concepts Active</strong>" : "";
      const pinTxt = nOverrides > 0 ? ` · <strong>${nOverrides} pinned override${nOverrides > 1 ? "s" : ""}</strong>` : "";
      noteEl.innerHTML = `Active bottleneck: <code>${escapeHtml(cur.model_type)}</code> (${escapeHtml(cur.concept_set)}, ${cur.concepts.length} concepts)${gtTxt}${pinTxt}. Drag sliders to test causal counterfactuals.`;
    }
  }

  if (!cur.concepts?.length) {
    state.conceptsRenderKey = "";
    container.innerHTML = `<div class="hint">No concept bottleneck channels in <code>${escapeHtml(cur.model_type)}</code>.</div>`;
    return;
  }

  // Group concepts cleanly preserving order
  const groups = new Map();
  cur.concepts.forEach(c => {
    const gKey = c.group || "other";
    if (!groups.has(gKey)) groups.set(gKey, []);
    groups.get(gKey).push(c);
  });

  // Reset smart default group expansion whenever concept_set changes
  if (state._lastConceptSet !== cur.concept_set) {
    state._lastConceptSet = cur.concept_set;
    if (cur.concepts.length <= 16) {
      state.collapsedGroups = new Set();
    } else {
      state.collapsedGroups = new Set(DEFAULT_COLLAPSED_RICH_GROUPS.filter(g => groups.has(g)));
    }
  }
  // Always expand any group containing an active pin/override or counterfactual edit
  cur.concepts.forEach(c => {
    if (Object.prototype.hasOwnProperty.call(state.overrides, c.name)) {
      state.collapsedGroups.delete(c.group || "other");
    }
  });

  const toggleGroupsBtn = document.getElementById("toggle-groups-btn");
  if (toggleGroupsBtn) {
    const allCollapsed = groups.size > 0 && [...groups.keys()].every(gk => state.collapsedGroups.has(gk));
    const anyCollapsed = [...groups.keys()].some(gk => state.collapsedGroups.has(gk));
    toggleGroupsBtn.textContent = anyCollapsed ? "Expand All" : "Collapse All";
    toggleGroupsBtn.title = allCollapsed ? "Expand all concept groups" : "Collapse or expand all concept groups";
  }

  const renderKey = `${cur.run_name}|${state.dataset}|${state.selectedIdx}|${isIntervenable}|${[...state.collapsedGroups].sort().join(",")}|${cur.concepts.length}`;
  if (state.conceptsRenderKey === renderKey) {
    const rowByName = new Map();
    container.querySelectorAll(".concept-row[data-concept]").forEach(el => {
      rowByName.set(el.dataset.concept, el);
    });
    const visibleConcepts = cur.concepts.filter(c => !state.collapsedGroups.has(c.group || "other"));
    if (visibleConcepts.length === 0 || visibleConcepts.every(c => rowByName.has(c.name))) {
      visibleConcepts.forEach(c => updateConceptRowInPlace(rowByName.get(c.name), c, isIntervenable));
      return;
    }
  }

  container.innerHTML = "";
  groups.forEach((items, gKey) => {
    const grpEl = document.createElement("div");
    grpEl.className = "concept-group";

    const isCollapsed = state.collapsedGroups.has(gKey);
    const hdr = document.createElement("div");
    hdr.className = "concept-group-header";
    hdr.innerHTML = `
      <span class="concept-group-title">${escapeHtml(GROUP_LABELS[gKey] || gKey)}</span>
      <span class="concept-group-count">${items.length} concepts ${isCollapsed ? "▸" : "▾"}</span>
    `;
    hdr.addEventListener("click", () => {
      if (state.collapsedGroups.has(gKey)) state.collapsedGroups.delete(gKey);
      else state.collapsedGroups.add(gKey);
      renderConceptsPanel();
    });
    grpEl.appendChild(hdr);

    if (!isCollapsed) {
      const rowsEl = document.createElement("div");
      rowsEl.className = "concept-rows";
      items.forEach(c => rowsEl.appendChild(buildConceptRow(c, isIntervenable)));
      grpEl.appendChild(rowsEl);
    }
    container.appendChild(grpEl);
  });
  state.conceptsRenderKey = renderKey;
}

function _fmtConceptVal(c, v) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  const num = Number(v);
  if (c.kind === "presence") return num.toFixed(2);
  if (c.unit === "mV" || c.unit === "ratio") return num.toFixed(2);
  return num.toFixed(0);
}

function _isCoupledAblatedByParent(conceptName) {
  if (!state.preserveCoupling) return false;
  for (const [presName, deps] of Object.entries(WAVE_DEPENDENTS)) {
    if (!deps.includes(conceptName) || !(presName in state.overrides)) continue;
    const pv = state.appliedRaw && state.appliedRaw[presName] !== undefined
      ? Number(state.appliedRaw[presName])
      : Number(state.overrides[presName]);
    if (pv < 0.5) return true;
  }
  return false;
}

function _conceptRowState(c) {
  const isPinned = c.name in state.overrides;
  const appMask = state.appliedMask ? state.appliedMask[c.name] : null;
  const isCoupledZero = !isPinned
    && appMask !== null
    && appMask < 0.5
    && c.kind !== "presence"
    && (!state.useGtAll || _isCoupledAblatedByParent(c.name));
  // Use c.pred_raw (which holds model input: coupled zero if ablated, GT if observed, or predicted c_act if no-GT)
  const displayRaw = isPinned ? state.overrides[c.name] : c.pred_raw;
  return { isPinned, isCoupledZero, displayRaw };
}

function _conceptNameTagsHtml(c, isPinned, isCoupledZero) {
  let tagsHtml = "";
  if (isPinned) tagsHtml += `<span class="c-tag c-tag--pin">PIN</span>`;
  else if (isCoupledZero) tagsHtml += `<span class="c-tag c-tag--cpl">MASKED</span>`;
  if (c.mask <= 0.5) tagsHtml += `<span class="c-tag c-tag--unobs" title="Unobserved in 500 Hz GT">no-GT</span>`;
  return `
    <span class="c-name" title="${escapeHtml(c.name)}">${escapeHtml(c.name)}</span>
    <span class="c-unit">${escapeHtml(c.unit)}</span>
    ${tagsHtml}
  `;
}

function updateConceptRowInPlace(row, c, isIntervenable) {
  if (!row) return;
  const { isPinned, isCoupledZero, displayRaw } = _conceptRowState(c);
  row.classList.toggle("is-pinned", isPinned);
  row.classList.toggle("is-coupled", isCoupledZero);

  const nameCell = row.querySelector(".c-name-cell");
  if (nameCell) nameCell.innerHTML = _conceptNameTagsHtml(c, isPinned, isCoupledZero);

  const predEl = row.querySelector(".c-val-pred");
  if (predEl) predEl.textContent = isCoupledZero ? "0 (masked)" : _fmtConceptVal(c, displayRaw);

  const gtEl = row.querySelector(".c-val-gt");
  if (gtEl) gtEl.textContent = c.mask > 0.5 ? `GT ${_fmtConceptVal(c, c.gt_raw)}` : "GT —";

  const barCell = row.querySelector(".c-bar-cell");
  if (barCell) {
    barCell.innerHTML = "";
    renderMiniNormBar(barCell, c);
  }

  const wCell = row.querySelector(".c-weights-cell");
  if (wCell) {
    wCell.innerHTML = [
      formatWeightBadge("Age", c.age_weight, "yr"),
      formatWeightBadge("Sex", c.sex_weight, ""),
    ].join("");
  }

  const slider = row.querySelector(".c-slider");
  if (slider) {
    const lo = c.kind === "presence" ? 0.0 : c.clamp_lo;
    const hi = c.kind === "presence" ? 1.0 : c.clamp_hi;
    if (document.activeElement !== slider) {
      slider.value = String(clamp(displayRaw, lo, hi));
    }
    slider.disabled = !isIntervenable;
  }

  const unpinBtn = row.querySelector(".c-unpin-btn");
  if (unpinBtn) {
    unpinBtn.style.display = (isPinned && isIntervenable) ? "" : "none";
  }
}

function buildConceptRow(c, isIntervenable) {
  const { isPinned, isCoupledZero, displayRaw } = _conceptRowState(c);

  const row = document.createElement("div");
  row.className = `concept-row${isPinned ? " is-pinned" : ""}${isCoupledZero ? " is-coupled" : ""}`;
  row.dataset.concept = c.name;

  // 1. Name + unit + badges
  const nameCell = document.createElement("div");
  nameCell.className = "c-name-cell";
  nameCell.innerHTML = _conceptNameTagsHtml(c, isPinned, isCoupledZero);

  // 2. Numeric value + GT
  const valCell = document.createElement("div");
  valCell.className = "c-val-cell";
  const gtText = c.mask > 0.5 ? `GT ${_fmtConceptVal(c, c.gt_raw)}` : "GT —";
  valCell.innerHTML = `
    <span class="c-val-pred">${isCoupledZero ? "0 (masked)" : _fmtConceptVal(c, displayRaw)}</span>
    <span class="c-val-gt">${gtText}</span>
  `;

  // 3. Mini D3 ±1σ normalized bar + GT dot
  const barCell = document.createElement("div");
  barCell.className = "c-bar-cell";
  renderMiniNormBar(barCell, c);

  // 4. Learned Age & Sex weight badges
  const wCell = document.createElement("div");
  wCell.className = "c-weights-cell";
  wCell.innerHTML = [
    formatWeightBadge("Age", c.age_weight, "yr"),
    formatWeightBadge("Sex", c.sex_weight, ""),
  ].join("");

  // 5. Interactive slider + quick reset (never recreated mid-drag)
  const sliderCell = document.createElement("div");
  sliderCell.className = "c-slider-cell";

  const lo = c.kind === "presence" ? 0.0 : c.clamp_lo;
  const hi = c.kind === "presence" ? 1.0 : c.clamp_hi;
  const step = c.kind === "presence" ? 0.01 : (c.unit === "mV" || c.unit === "ratio" ? 0.02 : 1.0);

  const slider = document.createElement("input");
  slider.type = "range";
  slider.className = "c-slider";
  slider.min = String(lo);
  slider.max = String(hi);
  slider.step = String(step);
  slider.value = String(clamp(displayRaw, lo, hi));
  slider.disabled = !isIntervenable;

  slider.addEventListener("input", () => {
    const v = Number(slider.value);
    state.activeCfPreset = null;
    state.lastCounterfactual = null;
    renderCounterfactualBar();
    state.overrides[c.name] = v;
    const predEl = valCell.querySelector(".c-val-pred");
    if (predEl) predEl.textContent = _fmtConceptVal(c, v);
    row.classList.add("is-pinned");
    scheduleIntervention(false);
  });
  slider.addEventListener("change", () => {
    state.activeCfPreset = null;
    state.lastCounterfactual = null;
    state.overrides[c.name] = Number(slider.value);
    scheduleIntervention(true);
  });
  sliderCell.appendChild(slider);

  if (c.kind === "presence" && isIntervenable) {
    ["0", "1"].forEach(bit => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "c-pin-reset";
      b.textContent = bit;
      b.title = `Set ${c.name} = ${bit}`;
      b.addEventListener("click", () => {
        state.overrides[c.name] = Number(bit);
        scheduleIntervention(true);
      });
      sliderCell.appendChild(b);
    });
  }

  const unpinBtn = document.createElement("button");
  unpinBtn.type = "button";
  unpinBtn.className = "c-pin-reset c-unpin-btn";
  unpinBtn.textContent = "↺";
  unpinBtn.title = `Reset ${c.name}`;
  unpinBtn.style.display = (isPinned && isIntervenable) ? "" : "none";
  unpinBtn.addEventListener("click", () => {
    delete state.overrides[c.name];
    scheduleIntervention(true);
  });
  sliderCell.appendChild(unpinBtn);

  row.append(nameCell, valCell, barCell, wCell, sliderCell);
  return row;
}

function renderMiniNormBar(container, c) {
  const W = 112, H = 20;
  const svg = d3.select(container).append("svg").attr("width", W).attr("height", H);

  const isPres = c.kind === "presence";
  const isAng = c.kind === "angle_deg";
  const domLo = isPres ? 0.0 : (isAng ? -Math.PI : -3.0);
  const domHi = isPres ? 1.0 : (isAng ? Math.PI : 3.0);
  const xScale = d3.scaleLinear().domain([domLo, domHi]).range([6, W - 6]);

  const yMid = H / 2;
  svg.append("line").attr("x1", 6).attr("x2", W - 6).attr("y1", yMid).attr("y2", yMid)
    .attr("stroke", "#e2e2e2").attr("stroke-width", 4).attr("stroke-linecap", "round");

  if (!isPres) {
    const z0 = xScale(0);
    svg.append("line").attr("x1", z0).attr("x2", z0).attr("y1", 3).attr("y2", H - 3)
      .attr("stroke", "#d0d0d0").attr("stroke-width", 1);
  }

  const val = clamp(c.pred_norm, domLo, domHi);
  const sd = Math.max(0, c.std_norm || 0);
  const sLo = xScale(clamp(val - sd, domLo, domHi));
  const sHi = xScale(clamp(val + sd, domLo, domHi));
  svg.append("rect").attr("x", sLo).attr("y", yMid - 4).attr("width", Math.max(2, sHi - sLo)).attr("height", 8)
    .attr("rx", 2).attr("fill", "#a67c00").attr("opacity", 0.3);

  const x0 = isPres ? xScale(0) : xScale(0);
  const xv = xScale(val);
  svg.append("rect")
    .attr("x", Math.min(x0, xv))
    .attr("y", yMid - 2.5)
    .attr("width", Math.max(2, Math.abs(xv - x0)))
    .attr("height", 5)
    .attr("rx", 1.5)
    .attr("fill", isPres ? "#2d7a56" : (val >= 0 ? "#b83b2a" : "#2b5b84"))
    .attr("opacity", 0.85);

  if (c.mask > 0.5) {
    const xg = xScale(clamp(c.gt_norm, domLo, domHi));
    svg.append("circle").attr("cx", xg).attr("cy", yMid).attr("r", 3.1)
      .attr("fill", "#222222").attr("stroke", "#ffffff").attr("stroke-width", 1);
  }
}

function formatWeightBadge(prefix, w, unit) {
  if (w === null || w === undefined || !Number.isFinite(w)) {
    return `<span class="w-badge w-badge--neu">${prefix}: —</span>`;
  }
  const cls = Math.abs(w) < 0.01 ? "w-badge--neu" : (w > 0 ? "w-badge--pos" : "w-badge--neg");
  const sign = w > 0 ? "+" : "";
  return `<span class="w-badge ${cls}">${prefix}: ${sign}${w.toFixed(2)}${unit ? " " + unit : ""}</span>`;
}

// ── Benchmarks & Attributions Tab ──────────────────────────────────────────
async function loadBenchmarks() {
  try {
    state.benchmarks = await apiGet("/benchmarks");
    if (state.activeTab === "benchmarks") {
      renderBenchmarksTab();
    }
  } catch (err) {
    console.warn("Failed to load benchmarks:", err);
  }
}

function renderBenchmarksTab() {
  const b = state.benchmarks || {};
  renderBenchmarksBestModels();
  renderPtbxlBenchTable(b.summary);
  renderOodBenchTable(b.summary);
  populateBenchRunSelect(b.summary);
  renderBenchRunCharts(b.summary);
  renderZenodoAudit(b.zenodo_audit);
  renderConceptRelationships(b.concept_relationships);
  renderFiguresGallery(Array.isArray(b.figures) && b.figures.length ? b.figures : DEFAULT_PUBLICATION_FIGURES);
}

function renderBenchmarksBestModels() {
  const el = document.getElementById("benchmarks-best-models");
  if (!el) return;
  const items = state.bestModels || [];
  if (!items.length) {
    el.innerHTML = `<div class="hint">No task winners resolved yet.</div>`;
    return;
  }

  const groups = [
    { key: "both", label: "Both · Age + Sex" },
    { key: "age", label: "Age Regression" },
    { key: "sex", label: "Sex Classification" },
  ];

  el.innerHTML = groups
    .map(g => {
      const subset = items.filter(b => b.task_group === g.key);
      const cards = subset
        .map(b => {
          const tone = _modelToneClass(b.model_type, "best-card");
          return `<div class="best-card ${tone}">
            <div class="best-card-top">
              <span class="best-card-title">${escapeHtml(b.title)}</span>
              <span class="best-card-badge">${escapeHtml(b.badge)}</span>
            </div>
            <div class="best-card-metric">${escapeHtml(b.metric_summary)}</div>
            <div class="best-card-detail">${escapeHtml(b.detail)}</div>
            <div class="best-card-foot">
              <code>${escapeHtml(b.run_name)}</code>
              <button type="button" class="secondary-btn small-btn best-inspect-btn" data-run="${escapeHtml(b.run_name)}">Inspect →</button>
            </div>
          </div>`;
        })
        .join("");
      return `<div class="best-col"><div class="best-col-title">${g.label}</div>${cards || '<div class="hint">—</div>'}</div>`;
    })
    .join("");

  el.querySelectorAll(".best-inspect-btn").forEach(btn => {
    btn.addEventListener("click", async () => {
      const runName = btn.dataset.run;
      document.getElementById("tab-btn-workspace")?.click();
      await selectModelRun(runName);
    });
  });
}

function filteredBenchRuns(summary) {
  let runs = summary?.runs || [];
  if (state.benchConceptSetFilter !== "ALL") {
    runs = runs.filter(r => r.concept_set === state.benchConceptSetFilter);
  }
  if (state.benchSrFilter !== "ALL") {
    const targetSr = Number(state.benchSrFilter);
    runs = runs.filter(r => Number(r.input_sr || r.ptbxl_test?.input_sr || 100) === targetSr);
  }
  return runs;
}

function fmtNum(v, digits = 3) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  return Number(v).toFixed(digits);
}

function renderPtbxlBenchTable(summary) {
  const el = document.getElementById("benchmarks-ptbxl-table");
  const cntEl = document.getElementById("bench-runs-count");
  if (!el) return;

  const runs = filteredBenchRuns(summary);
  if (cntEl) cntEl.textContent = summary ? `(${runs.length} runs from ${summary.runs_dir || "runs"})` : "";

  if (!runs.length) {
    el.innerHTML = `<div class="hint">No PTB-XL Fold-10 evaluation runs found in summary.json yet.</div>`;
    return;
  }

  const bestMae = Math.min(...runs.map(r => r.ptbxl_test?.age?.mae ?? Infinity));
  const bestR2 = Math.max(...runs.map(r => r.ptbxl_test?.age?.r2 ?? -Infinity));
  const bestAuc = Math.max(...runs.map(r => r.ptbxl_test?.sex?.auroc ?? -Infinity));

  let html = `<table class="metrics-table"><thead><tr>
    <th>Run</th><th>SR</th><th>Concept Set</th><th>Model</th><th>Task</th>
    <th>Age MAE ↓</th><th>Age R² ↑</th><th>Pearson r ↑</th>
    <th>Sex AUROC ↑</th><th>Sex ECE ↓</th><th>Concept r ↑</th>
    <th>Excess Δ (Age / Sex)</th><th>OIS Excess ↓</th><th>Embed Probe</th>
  </tr></thead><tbody>`;

  runs.forEach(r => {
    const p = r.ptbxl_test || {};
    const age = p.age || {};
    const sex = p.sex || {};
    const con = p.concepts || {};
    const exc = p.excess_leakage || {};
    const ois = p.concept_ois || {};
    const probe = p.embedding_residual_probe || {};
    const sr = Number(r.input_sr || p.input_sr || 100);

    const excStr = (exc.excess_age_mae_delta !== undefined || exc.excess_sex_auroc_delta !== undefined)
      ? `${fmtNum(exc.excess_age_mae_delta, 3)} / ${fmtNum(exc.excess_sex_auroc_delta, 3)}`
      : "—";
    const probeStr = (probe.age_residual_gain !== undefined || probe.sex_residual_gain !== undefined)
      ? `${fmtNum(probe.age_residual_gain, 3)} / ${fmtNum(probe.sex_residual_gain, 3)}`
      : "—";

    html += `<tr>
      <td><code>${escapeHtml(r.run_name)}</code></td>
      <td><code>${sr} Hz</code></td>
      <td><code>${escapeHtml(r.concept_set || "—")}</code></td>
      <td>${escapeHtml(r.model_type || "—")}</td>
      <td>${escapeHtml(r.task || "—")}</td>
      <td class="${age.mae === bestMae ? "best" : ""}">${fmtNum(age.mae, 2)}</td>
      <td class="${age.r2 === bestR2 ? "best" : ""}">${fmtNum(age.r2, 3)}</td>
      <td>${fmtNum(age.pearson_r, 3)}</td>
      <td class="${sex.auroc === bestAuc ? "best" : ""}">${fmtNum(sex.auroc, 4)}</td>
      <td>${fmtNum(sex.ece, 4)}</td>
      <td>${fmtNum(con.continuous_r, 3)}</td>
      <td>${excStr}</td>
      <td>${fmtNum(ois.ois_excess, 4)}</td>
      <td>${probeStr}</td>
    </tr>`;
  });
  html += `</tbody></table>`;
  el.innerHTML = html;
}

function renderOodBenchTable(summary) {
  const el = document.getElementById("benchmarks-ood-table");
  if (!el) return;
  const runs = filteredBenchRuns(summary).filter(r => r.ood && r.ood.cohorts);
  if (!runs.length) {
    el.innerHTML = `<div class="hint">No zero-shot OOD evaluation summaries available yet.</div>`;
    return;
  }

  const fmtCohort = c => {
    if (!c) return "—";
    const am = c.age?.mae != null ? `${fmtNum(c.age.mae, 2)} yr` : "—";
    const sa = c.sex?.auroc != null ? fmtNum(c.sex.auroc, 4) : "—";
    return `${am} / ${sa}`;
  };

  let html = `<table class="metrics-table"><thead><tr>
    <th>Run</th><th>SR</th><th>Concept Set</th><th>Model</th>
    <th>Georgia (MAE / AUC)</th><th>Chapman-Shaoxing (MAE / AUC)</th><th>CODE-15% (MAE / AUC)</th>
    <th>Macro Avg (MAE / AUC)</th><th>OOD Concept r</th>
  </tr></thead><tbody>`;

  runs.forEach(r => {
    const ch = r.ood.cohorts || {};
    const mac = r.ood.macro_avg || {};
    const sr = Number(r.input_sr || r.ood?.input_sr || 100);
    html += `<tr>
      <td><code>${escapeHtml(r.run_name)}</code></td>
      <td><code>${sr} Hz</code></td>
      <td><code>${escapeHtml(r.concept_set || "—")}</code></td>
      <td>${escapeHtml(r.model_type || "—")}</td>
      <td>${fmtCohort(ch.georgia_ecg)}</td>
      <td>${fmtCohort(ch.chapman_shaoxing)}</td>
      <td>${fmtCohort(ch.code15)}</td>
      <td><strong>${fmtNum(mac.age_mae, 2)} / ${fmtNum(mac.sex_auroc, 4)}</strong></td>
      <td>${fmtNum(mac.concept_continuous_r, 3)}</td>
    </tr>`;
  });
  html += `</tbody></table>`;
  el.innerHTML = html;
}

function populateBenchRunSelect(summary) {
  const sel = document.getElementById("bench-run-select");
  if (!sel) return;
  const runs = filteredBenchRuns(summary);
  const prev = state.benchRunName;
  sel.innerHTML = "";
  runs.forEach(r => sel.appendChild(new Option(`${r.run_name} (${r.input_sr || 100} Hz · ${r.concept_set} · ${r.model_type})`, r.run_name)));
  if (!runs.length) {
    state.benchRunName = "";
    sel.appendChild(new Option("No matching runs", ""));
    sel.value = "";
  } else if (runs.some(r => r.run_name === prev)) {
    sel.value = prev;
  } else {
    const pref = runs.find(r => r.ptbxl_test?.interventions) || runs[0];
    state.benchRunName = pref.run_name;
    sel.value = pref.run_name;
  }
}

function renderBenchRunCharts(summary) {
  const runs = filteredBenchRuns(summary);
  const run = runs.find(r => r.run_name === state.benchRunName) || runs[0] || null;
  renderBenchInterventionChart(run, runs);
  renderBenchSuperclassChart(run);
  renderBenchCfChart(run);
}

function renderBenchInterventionChart(selectedRun, allRuns) {
  const el = document.getElementById("bench-intervention-chart");
  if (!el) return;
  el.innerHTML = "";

  // Collect runs sharing concept_set, task, and input_sr having intervention curves
  const cs = selectedRun?.concept_set;
  const task = selectedRun?.task;
  const sr = Number(selectedRun?.input_sr || 100);
  let curveRuns = (allRuns || []).filter(r =>
    (!cs || r.concept_set === cs)
    && (!task || r.task === task)
    && Number(r.input_sr || 100) === sr
    && r.ptbxl_test?.interventions?.uncertainty?.length
  );
  if (!curveRuns.length) {
    curveRuns = (allRuns || []).filter(r =>
      (!cs || r.concept_set === cs)
      && Number(r.input_sr || 100) === sr
      && r.ptbxl_test?.interventions?.uncertainty?.length
    );
  }
  if (!curveRuns.length) {
    curveRuns = (allRuns || []).filter(r =>
      (!cs || r.concept_set === cs) && r.ptbxl_test?.interventions?.uncertainty?.length
    );
  }
  if (!curveRuns.length) {
    el.innerHTML = `<div class="hint">No intervention curves present in summary.json.</div>`;
    return;
  }

  const metric = state.benchCurveMetric; // "age_mae" | "sex_auroc"
  const validRuns = curveRuns.filter(r => r.ptbxl_test.interventions.uncertainty[0][metric] !== undefined);
  if (!validRuns.length) {
    el.innerHTML = `<div class="hint">Selected metric (${metric}) not present in intervention curves.</div>`;
    return;
  }

  const W = Math.max(360, el.clientWidth || 440);
  const H = 225;
  const pad = { top: 20, right: 16, bottom: 34, left: 48 };
  const iW = W - pad.left - pad.right;
  const iH = H - pad.top - pad.bottom;

  const svg = d3.select(el).append("svg").attr("width", W).attr("height", H);
  const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);

  const vals = [];
  validRuns.forEach(r => {
    r.ptbxl_test.interventions.uncertainty.forEach(p => vals.push(p[metric]));
    (r.ptbxl_test.interventions.random || []).forEach(p => vals.push(p[metric]));
  });
  const yMin = Math.min(...vals);
  const yMax = Math.max(...vals);
  const yPad = Math.max(0.01, (yMax - yMin) * 0.14);

  const xScale = d3.scaleLinear().domain([0, 1]).range([0, iW]);
  const yScale = d3.scaleLinear().domain([yMin - yPad, yMax + yPad]).range([iH, 0]);

  g.append("g").attr("class", "grid").call(d3.axisLeft(yScale).tickSize(-iW).tickFormat("").ticks(5));
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${iH})`)
    .call(d3.axisBottom(xScale).ticks(6).tickFormat(d3.format(".0%")));
  g.append("g").attr("class", "axis")
    .call(d3.axisLeft(yScale).ticks(5).tickFormat(v => metric === "age_mae" ? `${v.toFixed(1)}` : v.toFixed(3)));

  g.append("text").attr("x", iW / 2).attr("y", iH + 29).attr("text-anchor", "middle")
    .attr("fill", "#767676").attr("font-size", 10).text("Fraction of Concepts Intervened (GT)");

  const colors = { cbm_independent: "#0e8a9c", cbm_sequential: "#2b5b84", cbm_joint: "#2d7a56", cem: "#b83b2a" };
  let ly = 8;
  validRuns.forEach((r, idx) => {
    const col = colors[r.model_type] || ["#0e8a9c", "#2b5b84", "#2d7a56", "#b83b2a"][idx % 4];
    const uncPts = r.ptbxl_test.interventions.uncertainty;
    const rndPts = r.ptbxl_test.interventions.random || [];

    const lineGen = d3.line().x(d => xScale(d.fraction)).y(d => yScale(d[metric]));
    g.append("path").datum(uncPts).attr("fill", "none").attr("stroke", col).attr("stroke-width", 2).attr("d", lineGen);
    if (rndPts.length) {
      g.append("path").datum(rndPts).attr("fill", "none").attr("stroke", col).attr("stroke-width", 1.3)
        .attr("stroke-dasharray", "4,3").attr("opacity", 0.65).attr("d", lineGen);
    }
    uncPts.forEach(p => {
      g.append("circle").attr("cx", xScale(p.fraction)).attr("cy", yScale(p[metric])).attr("r", 2.8).attr("fill", col);
    });

    g.append("circle").attr("cx", iW - 148).attr("cy", ly).attr("r", 3.2).attr("fill", col);
    g.append("text").attr("x", iW - 140).attr("y", ly + 3).attr("fill", "#222222").attr("font-size", 9.5)
      .attr("font-family", "var(--font-mono)").text(`${r.model_type} (${r.task || "both"})`);
    ly += 14;
  });
}

function renderBenchSuperclassChart(run) {
  const el = document.getElementById("bench-superclass-chart");
  if (!el) return;
  el.innerHTML = "";

  const scMap = run?.ptbxl_test?.age?.delta_age_by_superclass;
  if (!scMap || !Object.keys(scMap).length) {
    el.innerHTML = `<div class="hint">No superclass-stratified Δ_age data for this run.</div>`;
    return;
  }
  const rows = Object.entries(scMap).map(([k, v]) => ({ name: k, val: v.delta_age_mean, n: v.n, mae: v.mae }));
  const W = Math.max(320, el.clientWidth || 400);
  const H = 225;
  const pad = { top: 18, right: 20, bottom: 32, left: 56 };
  const iW = W - pad.left - pad.right;
  const iH = H - pad.top - pad.bottom;

  const svg = d3.select(el).append("svg").attr("width", W).attr("height", H);
  const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);

  const maxAbs = Math.max(1.5, d3.max(rows, d => Math.abs(d.val)) * 1.25);
  const xScale = d3.scaleLinear().domain([-maxAbs, maxAbs]).range([0, iW]);
  const yScale = d3.scaleBand().domain(rows.map(d => d.name)).range([0, iH]).padding(0.28);

  g.append("g").attr("class", "grid").call(d3.axisBottom(xScale).tickSize(iH).tickFormat("").ticks(5));
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${iH})`).call(d3.axisBottom(xScale).ticks(5));
  g.append("g").attr("class", "axis").call(d3.axisLeft(yScale).tickSize(0));

  g.append("line").attr("x1", xScale(0)).attr("x2", xScale(0)).attr("y1", 0).attr("y2", iH)
    .attr("stroke", "#767676").attr("stroke-width", 1.1);

  rows.forEach(d => {
    const x0 = xScale(0);
    const xv = xScale(d.val);
    const y = yScale(d.name);
    const bh = yScale.bandwidth();
    g.append("rect")
      .attr("x", Math.min(x0, xv)).attr("y", y)
      .attr("width", Math.max(2, Math.abs(xv - x0))).attr("height", bh)
      .attr("fill", d.val >= 0 ? "#b83b2a" : "#2b5b84").attr("rx", 2).attr("opacity", 0.86);
    g.append("text")
      .attr("x", d.val >= 0 ? xv + 4 : xv - 4).attr("y", y + bh / 2 + 3)
      .attr("text-anchor", d.val >= 0 ? "start" : "end")
      .attr("fill", "#222222").attr("font-size", 9.5).attr("font-family", "var(--font-mono)")
      .text(`${d.val >= 0 ? "+" : ""}${d.val.toFixed(2)} yr (n=${d.n})`);
  });
}

function renderBenchCfChart(run) {
  const el = document.getElementById("bench-cf-chart");
  if (!el) return;
  el.innerHTML = "";

  const cf = run?.ptbxl_test?.counterfactual_sensitivity;
  if (!cf || !Object.keys(cf).length) {
    el.innerHTML = `<div class="hint">No counterfactual sensitivity records for this run (blackbox/multitask or skipped).</div>`;
    return;
  }

  const firstCf = cf[Object.keys(cf)[0]] || {};
  const hasAge = firstCf.abs_delta_age_yr !== undefined;
  const hasSex = firstCf.abs_delta_sex_prob !== undefined;
  const useAge = (hasAge && hasSex) ? (state.benchCurveMetric !== "sex_auroc") : hasAge;
  const items = Object.entries(cf)
    .map(([name, v]) => ({
      name,
      absVal: useAge ? (v.abs_delta_age_yr || 0) : (v.abs_delta_sex_prob || 0),
      signedVal: useAge ? (v.delta_age_yr || 0) : (v.delta_sex_prob || 0),
    }))
    .sort((a, b) => b.absVal - a.absVal)
    .slice(0, 12);

  const W = Math.max(480, el.clientWidth || 720);
  const H = 220;
  const pad = { top: 18, right: 56, bottom: 26, left: 132 };
  const iW = W - pad.left - pad.right;
  const iH = H - pad.top - pad.bottom;

  const svg = d3.select(el).append("svg").attr("width", W).attr("height", H);
  const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);
  g.append("text").attr("x", iW).attr("y", -5).attr("text-anchor", "end")
    .attr("fill", "#767676").attr("font-size", 9.5).attr("font-family", "var(--font-mono)")
    .text(useAge ? "Target: Age (ΔAge yr)" : "Target: Sex (ΔP(Male))");

  const xMax = Math.max(1e-3, d3.max(items, d => d.absVal) * 1.15);
  const xScale = d3.scaleLinear().domain([0, xMax]).range([0, iW]);
  const yScale = d3.scaleBand().domain(items.map(d => d.name)).range([0, iH]).padding(0.24);

  g.append("g").attr("class", "grid").call(d3.axisBottom(xScale).tickSize(iH).tickFormat("").ticks(5));
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${iH})`)
    .call(d3.axisBottom(xScale).ticks(5).tickFormat(v => useAge ? `${v.toFixed(1)} yr` : `${(v * 100).toFixed(1)}%`));
  g.append("g").attr("class", "axis").call(d3.axisLeft(yScale).tickSize(0));

  items.forEach(d => {
    const y = yScale(d.name);
    const bh = yScale.bandwidth();
    const w = xScale(d.absVal);
    g.append("rect").attr("x", 0).attr("y", y).attr("width", w).attr("height", bh)
      .attr("fill", d.signedVal >= 0 ? "#b83b2a" : "#2b5b84").attr("rx", 2).attr("opacity", 0.85);
    const lbl = useAge
      ? `${d.signedVal >= 0 ? "+" : ""}${d.signedVal.toFixed(2)} yr`
      : `${d.signedVal >= 0 ? "+" : ""}${(d.signedVal * 100).toFixed(1)}%`;
    g.append("text").attr("x", w + 5).attr("y", y + bh / 2 + 3)
      .attr("fill", "#222222").attr("font-size", 9).attr("font-family", "var(--font-mono)").text(lbl);
  });
}

function renderZenodoAudit(audit) {
  const kpiEl = document.getElementById("zenodo-kpi-strip");
  const ovEl = document.getElementById("zenodo-overlap-table");
  const sanEl = document.getElementById("zenodo-sanity-table");
  const metaEl = document.getElementById("zenodo-meta-label");
  if (!audit) {
    if (ovEl) ovEl.innerHTML = `<div class="hint">Zenodo 7610236 audit summary not found.</div>`;
    return;
  }

  if (metaEl) metaEl.textContent = `Audited on n = ${audit.n_records} PTB-XL records @ 500 Hz`;

  const ov = audit.zenodo_overlap || {};
  const san = audit.all_concepts_sanity || {};
  if (kpiEl) {
    const pF1 = ov.P_present?.presence_f1;
    const qrsF1 = ov.QRS_present?.presence_f1;
    const hrR = ov.HR_bpm?.pearson_r;
    const qtR = ov.QT_dur?.pearson_r;
    kpiEl.innerHTML = `
      <div class="kpi-card"><div class="kpi-val">${fmtNum(pF1, 3)}</div><div class="kpi-lbl">P-Wave Presence F1</div><div class="kpi-sub">vs Zenodo 7610236</div></div>
      <div class="kpi-card"><div class="kpi-val">${fmtNum(qrsF1, 3)}</div><div class="kpi-lbl">QRS Presence F1</div><div class="kpi-sub">vs Zenodo 7610236</div></div>
      <div class="kpi-card"><div class="kpi-val">${fmtNum(hrR, 3)}</div><div class="kpi-lbl">HR Pearson r</div><div class="kpi-sub">MAE ${fmtNum(ov.HR_bpm?.mae, 2)} bpm</div></div>
      <div class="kpi-card"><div class="kpi-val">${fmtNum(qtR, 3)}</div><div class="kpi-lbl">QT Duration r</div><div class="kpi-sub">MAE ${fmtNum(ov.QT_dur?.mae, 1)} ms</div></div>
    `;
  }

  if (ovEl) {
    let html = `<table class="metrics-table"><thead><tr>
      <th>Concept</th><th>n</th><th>Presence F1</th><th>MAE</th><th>Bias</th><th>Pearson r</th>
    </tr></thead><tbody>`;
    Object.entries(ov).forEach(([name, m]) => {
      html += `<tr>
        <td><code>${escapeHtml(name)}</code></td>
        <td>${escapeHtml(String(m.n ?? "—"))}</td>
        <td>${fmtNum(m.presence_f1, 4)}</td>
        <td>${fmtNum(m.mae, 3)}</td>
        <td>${fmtNum(m.bias, 3)}</td>
        <td>${fmtNum(m.pearson_r, 4)}</td>
      </tr>`;
    });
    html += `</tbody></table>`;
    ovEl.innerHTML = html;
  }

  if (sanEl) {
    let html = `<table class="metrics-table"><thead><tr>
      <th>Concept</th><th>Coverage</th><th>Mean ± SD</th><th>r(Age)</th><th>r(Male)</th>
    </tr></thead><tbody>`;
    Object.entries(san).forEach(([name, m]) => {
      html += `<tr>
        <td><code>${escapeHtml(name)}</code></td>
        <td>${m.coverage != null ? (m.coverage * 100).toFixed(1) + "%" : "—"}</td>
        <td>${fmtNum(m.mean, 2)} ± ${fmtNum(m.std, 2)}</td>
        <td>${fmtNum(m.r_with_age, 3)}</td>
        <td>${fmtNum(m.r_with_male, 3)}</td>
      </tr>`;
    });
    html += `</tbody></table>`;
    sanEl.innerHTML = html;
  }
}

// ── Section 05: Concept–Task Relationships (Age vs. Sex) ──────────────────
const REL_GROUP_COLORS = {
  "1_wave_presence": "#8c564b",
  "2_wave_durations": "#2ca02c",
  "3_intervals": "#17becf",
  "4_lead2_u_amps": "#1f77b4",
  "5_precordial_voltages": "#d62728",
  "6_axes_repol": "#ff7f0e",
  "7_rhythm_hrv": "#9467bd",
};

function fmtSigned(v, digits = 3) {
  if (v === null || v === undefined || !Number.isFinite(v)) return "—";
  return `${v >= 0 ? "+" : ""}${Number(v).toFixed(digits)}`;
}

function renderConceptRelationships(rel) {
  const metaEl = document.getElementById("rel-meta-label");
  const kpiEl = document.getElementById("rel-kpi-strip");
  const scatterEl = document.getElementById("rel-scatter-chart");
  const groupEl = document.getElementById("rel-group-chart");
  const trajEl = document.getElementById("rel-trajectory-chart");
  const stabEl = document.getElementById("rel-stability-box");
  const tblEl = document.getElementById("rel-concepts-table");

  if (!rel || !rel.cohorts || !Object.keys(rel.cohorts).length) {
    if (metaEl) metaEl.textContent = "Relationship report unavailable";
    if (tblEl) tblEl.innerHTML = `<div class="hint">Run <code>python -m src.concept_relationships</code> to populate concept–task relationship analysis.</div>`;
    [scatterEl, groupEl, trajEl, stabEl].forEach(el => { if (el) el.innerHTML = ""; });
    return;
  }

  const cohorts = rel.cohorts;
  const cohortSel = document.getElementById("rel-cohort-select");
  if (cohortSel) {
    const availKeys = Object.keys(cohorts);
    Array.from(cohortSel.options).forEach(opt => {
      opt.disabled = !availKeys.includes(opt.value);
    });
    if (!cohorts[state.relCohort]) {
      state.relCohort = rel.primary_cohort || availKeys[0];
    }
    cohortSel.value = state.relCohort;
  }

  const activeCohort = cohorts[state.relCohort] || cohorts[rel.primary_cohort];
  const primaryKey = rel.primary_cohort;
  const primaryAssoc = cohorts[primaryKey]?.concepts || {};
  const schemaRich = rel.schema_rich || [];

  if (metaEl && activeCohort) {
    metaEl.textContent = `${activeCohort.label} · n = ${Number(activeCohort.n).toLocaleString()} · 38 Rich Concepts`;
  }

  // Populate trajectory selector once
  const trajSel = document.getElementById("rel-traj-concept");
  if (trajSel && trajSel.options.length !== schemaRich.length) {
    trajSel.innerHTML = schemaRich
      .map(s => `<option value="${escapeHtml(s.name)}">${escapeHtml(s.name)} (${escapeHtml(s.unit)})</option>`)
      .join("");
  }
  if (trajSel) {
    if (!schemaRich.some(s => s.name === state.relTrajConcept) && schemaRich.length) {
      state.relTrajConcept = schemaRich[0].name;
    }
    trajSel.value = state.relTrajConcept;
  }

  if (kpiEl) {
    const rc = rel.role_counts_rich || {};
    const activeAssoc = activeCohort?.concepts || primaryAssoc;
    const rankedAge = schemaRich
      .map(s => activeAssoc[s.name])
      .filter(Boolean)
      .sort((a, b) => (b.age_strength || 0) - (a.age_strength || 0));
    const rankedSex = schemaRich
      .map(s => activeAssoc[s.name])
      .filter(Boolean)
      .sort((a, b) => (b.sex_strength || 0) - (a.sex_strength || 0));
    const topA = rankedAge[0];
    const topS = rankedSex[0];
    const gp = rel.group_predictive_power?.groups || {};
    const grpList = Object.values(gp);
    const bestAgeGrp = grpList
      .filter(g => g.standalone_ptbxl?.age_r2 != null)
      .sort((a, b) => b.standalone_ptbxl.age_r2 - a.standalone_ptbxl.age_r2)[0];
    const bestSexGrp = grpList
      .filter(g => g.standalone_ptbxl?.sex_auroc != null)
      .sort((a, b) => b.standalone_ptbxl.sex_auroc - a.standalone_ptbxl.sex_auroc)[0];
    const topSexGrp = bestSexGrp?.standalone_ptbxl?.sex_auroc;
    const topAgeGrp = bestAgeGrp?.standalone_ptbxl?.age_r2;

    kpiEl.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-val">${escapeHtml(String(rc["Age-Dominant"] ?? 0))} / ${escapeHtml(String(rc["Sex-Dominant"] ?? 0))} / ${escapeHtml(String(rc["Shared (Age & Sex)"] ?? 0))}</div>
        <div class="kpi-lbl">Age / Sex / Shared Roles</div>
        <div class="kpi-sub">across 38 rich concepts</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">${topA ? escapeHtml(topA.name) : "—"}</div>
        <div class="kpi-lbl">Top Age Concept (${escapeHtml(activeCohort?.label || primaryKey)})</div>
        <div class="kpi-sub">r(Age|Sex)=${fmtSigned(topA?.age_partial_r_given_sex)} · Slope ${fmtSigned(topA?.age_slope_per_decade, 2)}/10yr</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">${topS ? escapeHtml(topS.name) : "—"}</div>
        <div class="kpi-lbl">Top Sex Concept (${escapeHtml(activeCohort?.label || primaryKey)})</div>
        <div class="kpi-sub">d=${fmtSigned(topS?.sex_cohens_d)} · r(Male|Age)=${fmtSigned(topS?.sex_partial_r_given_age)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-val">${fmtNum(topSexGrp, 3)} AUC · ${fmtNum(topAgeGrp, 3)} R²</div>
        <div class="kpi-lbl">Best Standalone Groups</div>
        <div class="kpi-sub">${escapeHtml(bestSexGrp?.label || "Sex")} · ${escapeHtml(bestAgeGrp?.label || "Age")}</div>
      </div>
    `;
  }

  renderRelScatterChart(rel, activeCohort);
  renderRelGroupChart(rel);
  renderRelTrajectoryChart(rel);
  renderRelStabilityBox(rel);
  renderRelConceptsTable(rel, activeCohort);
}

function renderRelScatterChart(rel, activeCohort) {
  const el = document.getElementById("rel-scatter-chart");
  if (!el) return;
  el.innerHTML = "";

  const assoc = activeCohort?.concepts || {};
  const primaryAssoc = rel.cohorts?.[rel.primary_cohort]?.concepts || assoc;
  const schemaRich = rel.schema_rich || [];
  const points = schemaRich
    .map(s => {
      const d = assoc[s.name];
      const role = primaryAssoc[s.name]?.role || d?.role || "Weak / Modest";
      if (!d || d.age_partial_r_given_sex == null || d.sex_partial_r_given_age == null) return null;
      return {
        name: s.name,
        group: s.group,
        groupLabel: s.group_label,
        role,
        x: Number(d.age_partial_r_given_sex),
        y: Number(d.sex_partial_r_given_age),
        dSex: d.sex_cohens_d,
        slope: d.age_slope_per_decade,
        circAge: d.age_circular_r,
      };
    })
    .filter(p => p && (state.relRoleFilter === "ALL" || p.role === state.relRoleFilter));

  if (!points.length) {
    el.innerHTML = `<div class="hint">No concepts match the active cohort/role filter.</div>`;
    return;
  }

  const W = Math.max(360, el.clientWidth || 460);
  const H = 275;
  const pad = { top: 18, right: 18, bottom: 38, left: 50 };
  const iW = W - pad.left - pad.right;
  const iH = H - pad.top - pad.bottom;

  const maxAbsX = Math.max(0.38, ...points.map(p => Math.abs(p.x) + 0.04));
  const maxAbsY = Math.max(0.28, ...points.map(p => Math.abs(p.y) + 0.04));

  const svg = d3.select(el).append("svg").attr("width", W).attr("height", H);
  const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);
  const xScale = d3.scaleLinear().domain([-maxAbsX, maxAbsX]).range([0, iW]);
  const yScale = d3.scaleLinear().domain([-maxAbsY * 0.78, maxAbsY]).range([iH, 0]);

  g.append("g").attr("class", "grid").call(d3.axisLeft(yScale).tickSize(-iW).tickFormat("").ticks(5));
  g.append("line").attr("x1", 0).attr("x2", iW).attr("y1", yScale(0)).attr("y2", yScale(0))
    .attr("stroke", "#767676").attr("stroke-dasharray", "3,3");
  g.append("line").attr("x1", xScale(0)).attr("x2", xScale(0)).attr("y1", 0).attr("y2", iH)
    .attr("stroke", "#767676").attr("stroke-dasharray", "3,3");
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${iH})`).call(d3.axisBottom(xScale).ticks(6));
  g.append("g").attr("class", "axis").call(d3.axisLeft(yScale).ticks(5));

  g.append("text").attr("x", iW / 2).attr("y", iH + 31).attr("text-anchor", "middle")
    .attr("fill", "#767676").attr("font-size", 9.5).text("Partial r(Concept, Age | Sex)");
  g.append("text").attr("transform", "rotate(-90)").attr("x", -iH / 2).attr("y", -36).attr("text-anchor", "middle")
    .attr("fill", "#767676").attr("font-size", 9.5).text("Partial r(Concept, Male | Age)");

  points.forEach(p => {
    const cx = xScale(p.x);
    const cy = yScale(p.y);
    const col = REL_GROUP_COLORS[p.group] || "#4d4d4d";
    const isSel = p.name === state.relTrajConcept;
    const rad = isSel ? 7.5 : (4.2 + 10.0 * Math.max(Math.abs(p.x), Math.abs(p.y), p.circAge || 0));

    const dot = g.append("circle")
      .attr("cx", cx).attr("cy", cy).attr("r", rad)
      .attr("fill", col).attr("opacity", isSel ? 1.0 : 0.82)
      .attr("stroke", isSel ? "#111111" : "#ffffff")
      .attr("stroke-width", isSel ? 2.0 : 0.9)
      .style("cursor", "pointer");

    dot.append("title").text(
      `${p.name} (${p.groupLabel})\nRole: ${p.role}\nr(Age|Sex): ${fmtSigned(p.x)} | Slope: ${fmtSigned(p.slope, 3)}/10yr\nr(Male|Age): ${fmtSigned(p.y)} | Cohen d: ${fmtSigned(p.dSex)}` +
      (p.circAge != null ? `\nCircular Age R: ${p.circAge.toFixed(3)}` : "")
    );

    dot.on("click", () => {
      state.relTrajConcept = p.name;
      const selEl = document.getElementById("rel-traj-concept");
      if (selEl) selEl.value = p.name;
      renderRelScatterChart(rel, activeCohort);
      renderRelTrajectoryChart(rel);
    });

    if (isSel || Math.max(Math.abs(p.x), Math.abs(p.y)) >= 0.16) {
      g.append("text")
        .attr("x", cx + (p.x >= 0 ? -6 : 6))
        .attr("y", cy - rad - 3)
        .attr("text-anchor", p.x >= 0 ? "end" : "start")
        .attr("font-size", 8.5)
        .attr("font-family", "var(--font-mono)")
        .attr("font-weight", isSel ? 700 : 500)
        .attr("fill", "#222222")
        .text(p.name);
    }
  });
}

function renderRelGroupChart(rel) {
  const el = document.getElementById("rel-group-chart");
  if (!el) return;
  el.innerHTML = "";

  const gp = rel.group_predictive_power || {};
  const groups = gp.groups || {};
  const schemas = gp.schemas || {};
  const groupOrder = rel.group_order || Object.keys(groups);
  if (!groupOrder.length) {
    el.innerHTML = `<div class="hint">Group predictive power unavailable.</div>`;
    return;
  }

  const useSex = state.relGroupMetric === "sex_auroc";
  const rows = groupOrder
    .filter(g => groups[g])
    .map(g => {
      const ge = groups[g];
      const st = ge.standalone_ptbxl || {};
      const ud = ge.unique_delta || {};
      return {
        key: g,
        label: ge.label,
        val: useSex ? (st.sex_auroc ?? 0.5) : (st.age_r2 ?? 0.0),
        drop: useSex ? (ud.sex_auroc_drop ?? 0.0) : (ud.age_r2_drop ?? 0.0),
        mae: st.age_mae,
        oodVal: useSex ? ge.standalone_ood_macro?.sex_auroc : ge.standalone_ood_macro?.age_mae,
      };
    });

  const fullRich = schemas.rich?.metrics?.ptbxl_test || {};
  const fullRef = useSex ? fullRich.sex_auroc : fullRich.age_r2;

  const W = Math.max(360, el.clientWidth || 450);
  const H = 248;
  const pad = { top: 16, right: 118, bottom: 32, left: 138 };
  const iW = W - pad.left - pad.right;
  const iH = H - pad.top - pad.bottom;

  const svg = d3.select(el).append("svg").attr("width", W).attr("height", H);
  const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);

  const xMin = useSex ? 0.50 : 0.0;
  const xMax = useSex
    ? Math.min(1.0, Math.max(fullRef || 0.78, ...rows.map(r => r.val)) + 0.04)
    : Math.max(0.40, (fullRef || 0.38) * 1.08);
  const xScale = d3.scaleLinear().domain([xMin, xMax]).range([0, iW]);
  const yScale = d3.scaleBand().domain(rows.map(r => r.label)).range([0, iH]).padding(0.24);

  g.append("g").attr("class", "grid").call(d3.axisBottom(xScale).tickSize(iH).tickFormat("").ticks(5));
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${iH})`).call(d3.axisBottom(xScale).ticks(5));
  g.append("g").attr("class", "axis").call(d3.axisLeft(yScale).tickSize(0));

  if (fullRef != null) {
    const xr = xScale(fullRef);
    g.append("line").attr("x1", xr).attr("x2", xr).attr("y1", -4).attr("y2", iH)
      .attr("stroke", "#b83b2a").attr("stroke-dasharray", "4,3").attr("stroke-width", 1.3);
    g.append("text").attr("x", xr - 4).attr("y", -5).attr("text-anchor", "end")
      .attr("fill", "#b83b2a").attr("font-size", 8.2).attr("font-family", "var(--font-mono)")
      .text(`Full 38: ${fullRef.toFixed(3)}`);
  }

  rows.forEach(r => {
    const y = yScale(r.label);
    const bh = yScale.bandwidth();
    const w = Math.max(2, xScale(r.val) - xScale(xMin));
    const col = REL_GROUP_COLORS[r.key] || "#2b5b84";
    const bar = g.append("rect")
      .attr("x", 0).attr("y", y).attr("width", w).attr("height", bh)
      .attr("fill", col).attr("rx", 2).attr("opacity", 0.86);
    bar.append("title").text(
      `${r.label}\nStandalone: ${r.val.toFixed(3)} | Unique LOGO drop: ${r.drop.toFixed(4)}` +
      (r.mae != null ? `\nStandalone Age MAE: ${r.mae.toFixed(2)} yr` : "")
    );
    g.append("text")
      .attr("x", w + 5).attr("y", y + bh / 2 + 3)
      .attr("fill", "#222222").attr("font-size", 8.5).attr("font-family", "var(--font-mono)")
      .text(`${r.val.toFixed(3)} (Δ-${Math.max(0, r.drop).toFixed(3)})`);
  });

  g.append("text").attr("x", iW / 2).attr("y", iH + 26).attr("text-anchor", "middle")
    .attr("fill", "#767676").attr("font-size", 9.5)
    .text(useSex ? "Standalone Sex AUROC (and Unique LOGO ΔAUC)" : "Standalone Age R² (and Unique LOGO ΔR²)");
}

function renderRelTrajectoryChart(rel) {
  const el = document.getElementById("rel-trajectory-chart");
  if (!el) return;
  el.innerHTML = "";

  const useOodTraj = String(state.relCohort || "").startsWith("ood_") && rel.trajectories?.ood_pooled;
  const trajKey = useOodTraj ? "ood_pooled" : (rel.trajectories?.[rel.primary_cohort] ? rel.primary_cohort : Object.keys(rel.trajectories || {})[0]);
  const tRoot = rel.trajectories?.[trajKey];
  const trajSourceLabel = rel.cohorts?.[trajKey]?.label || trajKey || "";
  const cd = tRoot?.concepts?.[state.relTrajConcept];
  if (!cd) {
    el.innerHTML = `<div class="hint">Select a concept to view Age × Sex decade trajectories.</div>`;
    return;
  }

  const bins = tRoot.bin_labels || AGE_BIN_LABELS;
  const maleRows = cd.male || [];
  const femRows = cd.female || [];
  const bandVals = [];
  [...maleRows, ...femRows].forEach(r => {
    if (r.q25 != null) bandVals.push(r.q25);
    if (r.q75 != null) bandVals.push(r.q75);
    if (r.mean != null) bandVals.push(r.mean);
  });
  if (!bandVals.length) {
    el.innerHTML = `<div class="hint">Insufficient observed data for ${escapeHtml(state.relTrajConcept)}.</div>`;
    return;
  }

  const W = Math.max(360, el.clientWidth || 450);
  const H = 228;
  const pad = { top: 26, right: 20, bottom: 32, left: 52 };
  const iW = W - pad.left - pad.right;
  const iH = H - pad.top - pad.bottom;

  const yLo = Math.min(...bandVals);
  const yHi = Math.max(...bandVals);
  const yPad = Math.max(1e-3, (yHi - yLo) * 0.12);

  const svg = d3.select(el).append("svg").attr("width", W).attr("height", H);
  const g = svg.append("g").attr("transform", `translate(${pad.left},${pad.top})`);
  const xScale = d3.scalePoint().domain(bins).range([10, iW - 10]);
  const yScale = d3.scaleLinear().domain([yLo - yPad, yHi + yPad]).range([iH, 0]);

  g.append("g").attr("class", "grid").call(d3.axisLeft(yScale).tickSize(-iW).tickFormat("").ticks(5));
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${iH})`).call(d3.axisBottom(xScale));
  g.append("g").attr("class", "axis").call(d3.axisLeft(yScale).ticks(5));

  g.append("text").attr("x", 0).attr("y", -9).attr("font-size", 8.5).attr("font-family", "var(--font-mono)").attr("fill", "#555555")
    .text(
      `[${trajKey === "ood_pooled" ? "OOD Pooled" : "PTB-XL All"}] M ${fmtSigned(cd.slope_male_per_decade, 3)} | F ${fmtSigned(cd.slope_female_per_decade, 3)}/10yr` +
      (cd.interaction_t_stat != null ? ` · t=${fmtSigned(cd.interaction_t_stat, 1)}` : "")
    );
  g.append("text").attr("transform", "rotate(-90)").attr("x", -iH / 2).attr("y", -38).attr("text-anchor", "middle")
    .attr("fill", "#767676").attr("font-size", 9.2).text(cd.unit || "");

  [
    { rows: maleRows, col: "#2b5b84", label: "Male" },
    { rows: femRows, col: "#b83b2a", label: "Female" },
  ].forEach((ser, idx) => {
    const validPts = ser.rows.filter(r => r.mean != null);
    const bandPts = ser.rows.filter(r => r.q25 != null && r.q75 != null);
    if (bandPts.length > 1) {
      const areaGen = d3.area()
        .x(d => xScale(d.bin))
        .y0(d => yScale(d.q25))
        .y1(d => yScale(d.q75));
      g.append("path").datum(bandPts).attr("fill", ser.col).attr("opacity", 0.14).attr("d", areaGen);
    }
    if (validPts.length) {
      const lineGen = d3.line().x(d => xScale(d.bin)).y(d => yScale(d.mean));
      g.append("path").datum(validPts).attr("fill", "none").attr("stroke", ser.col).attr("stroke-width", 2.0).attr("d", lineGen);
      validPts.forEach(p => {
        const dot = g.append("circle").attr("cx", xScale(p.bin)).attr("cy", yScale(p.mean)).attr("r", 3.4).attr("fill", ser.col);
        dot.append("title").text(`${ser.label} · ${p.bin} (n=${p.n}): mean ${p.mean?.toFixed(3)} ${cd.unit || ""} [${p.q25?.toFixed(3)}–${p.q75?.toFixed(3)}]`);
      });
    }
    g.append("circle").attr("cx", iW - 92 + idx * 48).attr("cy", -12).attr("r", 3.5).attr("fill", ser.col);
    g.append("text").attr("x", iW - 85 + idx * 48).attr("y", -9).attr("font-size", 8.8).attr("fill", "#222222").text(ser.label);
  });
}

function renderRelStabilityBox(rel) {
  const el = document.getElementById("rel-stability-box");
  if (!el) return;

  const rtab = state.relRightTab || "stability";
  let html = "";

  if (rtab === "alignment") {
    const maRuns = rel.model_alignment?.runs || {};
    const pairMap = rel.model_alignment?.pairwise || {};
    const runKeys = Object.keys(maRuns);
    if (runKeys.length) {
      html += `<div style="margin-bottom:0.55rem"><strong>Model Counterfactuals vs. Empirical r &amp; GT Linear Weights</strong><table class="metrics-table"><thead><tr>
        <th>Run</th><th>SR</th><th>Age (Emp ρ / GT ρ)</th><th>Sex (Emp ρ / GT ρ)</th>
      </tr></thead><tbody>`;
      runKeys.forEach(rk => {
        const md = maRuns[rk];
        const ac = md.age_cf_alignment || {};
        const sc = md.sex_cf_alignment || {};
        const aStr = md.age_cf_alignment ? `${fmtNum(ac.spearman_vs_empirical_partial, 3)} / ${fmtNum(ac.spearman_vs_gt_linear, 3)}` : "—";
        const sStr = md.sex_cf_alignment ? `${fmtNum(sc.spearman_vs_empirical_partial, 3)} / ${fmtNum(sc.spearman_vs_gt_linear, 3)}` : "—";
        html += `<tr>
          <td><code>${escapeHtml(rk)}</code></td>
          <td>${escapeHtml(String(md.input_sr || 100))} Hz</td>
          <td>${escapeHtml(aStr)}</td>
          <td>${escapeHtml(sStr)}</td>
        </tr>`;
      });
      html += `</tbody></table></div>`;
    }
    const pairKeys = Object.keys(pairMap);
    if (pairKeys.length) {
      html += `<div><strong>Weight / Counterfactual Consistency (Single vs. Multi · 100 vs. 500 Hz)</strong><table class="metrics-table"><thead><tr>
        <th>Comparison</th><th>Run A vs. Run B</th><th>Spearman ρ</th><th>Cosine</th>
      </tr></thead><tbody>`;
      pairKeys.forEach(pk => {
        const pm = pairMap[pk];
        html += `<tr>
          <td><code>${escapeHtml(pk)}</code></td>
          <td>${escapeHtml(pm.run_a)} vs ${escapeHtml(pm.run_b)}</td>
          <td>${fmtNum(pm.spearman_rho, 3)}</td>
          <td>${fmtNum(pm.cosine_sim, 3)}</td>
        </tr>`;
      });
      html += `</tbody></table></div>`;
    }
    el.innerHTML = html || `<div class="hint">Model alignment summary unavailable.</div>`;
    return;
  }

  if (rtab === "collinearity") {
    const pairs = rel.collinearity?.top_pairs || [];
    if (pairs.length) {
      html += `<div><strong>Top Pairwise Concept–Concept Spearman Correlations (${escapeHtml(rel.primary_cohort || "ptbxl_all")})</strong><table class="metrics-table"><thead><tr>
        <th>Concept A</th><th>Concept B</th><th>Spearman ρ</th><th>n</th>
      </tr></thead><tbody>`;
      pairs.slice(0, 18).forEach(p => {
        html += `<tr>
          <td><code>${escapeHtml(p.concept_a)}</code></td>
          <td><code>${escapeHtml(p.concept_b)}</code></td>
          <td>${fmtSigned(p.spearman_rho, 3)}</td>
          <td>${escapeHtml(Number(p.n_obs || 0).toLocaleString())}</td>
        </tr>`;
      });
      html += `</tbody></table></div>`;
    }
    el.innerHTML = html || `<div class="hint">Concept collinearity pairs unavailable.</div>`;
    return;
  }

  const prof = rel.cross_cohort_stability?.profile_alignment_vs_ptbxl_test || {};
  const traj = rel.trajectories?.[rel.primary_cohort]?.concepts || {};
  const topInter = Object.entries(traj)
    .filter(([, td]) => td.interaction_t_stat != null)
    .sort((a, b) => Math.abs(b[1].interaction_t_stat) - Math.abs(a[1].interaction_t_stat))
    .slice(0, 8);

  const profKeys = Object.keys(prof);
  if (profKeys.length) {
    html += `<div style="margin-bottom:0.55rem"><strong>38-Concept Profile Alignment vs. PTB-XL Fold 10</strong><table class="metrics-table"><thead><tr>
      <th>OOD Cohort</th><th>Age Profile ρ / r</th><th>Sex Profile ρ / r</th>
    </tr></thead><tbody>`;
    profKeys.forEach(ck => {
      const m = prof[ck];
      const lbl = rel.cohorts?.[ck]?.label || ck;
      html += `<tr>
        <td>${escapeHtml(lbl)}</td>
        <td>${fmtNum(m.age_profile_spearman_rho, 3)} / ${fmtNum(m.age_profile_pearson_r, 3)}</td>
        <td>${fmtNum(m.sex_profile_spearman_rho, 3)} / ${fmtNum(m.sex_profile_pearson_r, 3)}</td>
      </tr>`;
    });
    html += `</tbody></table></div>`;
  }

  if (topInter.length) {
    html += `<div><strong>Strongest Age×Sex Decade Interactions (ΔSlope = M − F)</strong><table class="metrics-table"><thead><tr>
      <th>Concept</th><th>Fem / 10yr</th><th>Male / 10yr</th><th>t-stat</th><th>p-val</th>
    </tr></thead><tbody>`;
    topInter.forEach(([nm, td]) => {
      const pStr = td.interaction_p_val != null ? Number(td.interaction_p_val).toExponential(1) : "—";
      html += `<tr>
        <td><code>${escapeHtml(nm)}</code></td>
        <td>${fmtSigned(td.slope_female_per_decade, 3)}</td>
        <td>${fmtSigned(td.slope_male_per_decade, 3)}</td>
        <td>${fmtSigned(td.interaction_t_stat, 1)}</td>
        <td>${escapeHtml(pStr)}</td>
      </tr>`;
    });
    html += `</tbody></table></div>`;
  }

  el.innerHTML = html || `<div class="hint">Cross-cohort stability summary unavailable.</div>`;
}

function renderRelConceptsTable(rel, activeCohort) {
  const el = document.getElementById("rel-concepts-table");
  if (!el) return;

  const assoc = activeCohort?.concepts || {};
  const primaryAssoc = rel.cohorts?.[rel.primary_cohort]?.concepts || assoc;
  const stab = rel.cross_cohort_stability?.per_concept || {};
  const refRun = rel.reference_cbm_run;
  const refPc = (rel.model_alignment?.runs?.[refRun]?.per_concept) || {};
  const gtW = rel.gt_linear_weights || {};

  let rows = (rel.schema_rich || []).map(s => {
    const d = assoc[s.name] || {};
    const role = primaryAssoc[s.name]?.role || d.role || "Weak / Modest";
    const rp = refPc[s.name] || {};
    const gw = gtW[s.name] || {};
    const st = stab[s.name] || {};
    return {
      name: s.name,
      group: s.group_label,
      unit: s.unit,
      role,
      r_age: d.age_partial_r_given_sex,
      slope: d.age_slope_per_decade,
      circ_r: d.age_circular_r,
      d_sex: d.sex_cohens_d,
      r_sex: d.sex_partial_r_given_age,
      auc_sex: d.sex_auroc,
      gt_age: gw.gt_ridge_beta_age,
      cbm_age: rp.cf_delta_age_yr,
      cbm_sex: rp.cf_delta_sex_prob,
      age_sign: st.age_sign_agreement,
      sex_sign: st.sex_sign_agreement,
      specificity_abs: Math.max(Math.abs(d.age_partial_r_given_sex || 0), Math.abs(d.sex_partial_r_given_age || 0), d.age_circular_r || 0),
    };
  });

  if (state.relRoleFilter !== "ALL") {
    rows = rows.filter(r => r.role === state.relRoleFilter);
  }

  const key = state.relSortKey || "specificity_abs";
  const mult = state.relSortAsc ? 1 : -1;
  rows.sort((a, b) => {
    const va = a[key];
    const vb = b[key];
    if (va == null && vb == null) return 0;
    if (va == null) return 1;
    if (vb == null) return -1;
    if (typeof va === "string" || typeof vb === "string") {
      return mult * String(va).localeCompare(String(vb));
    }
    const diff = Number(va) - Number(vb);
    return diff === 0 ? 0 : mult * diff;
  });

  const cols = [
    { key: "name", label: "Concept" },
    { key: "group", label: "Group" },
    { key: "r_age", label: "r(Age|Sex)" },
    { key: "slope", label: "Slope/10yr" },
    { key: "d_sex", label: "Cohen d" },
    { key: "r_sex", label: "r(Male|Age)" },
    { key: "auc_sex", label: "Sex AUC" },
    { key: "role", label: "Role" },
    { key: "cbm_age", label: "CBM ΔAge" },
    { key: "cbm_sex", label: "CBM ΔSex" },
    { key: "age_sign", label: "Sign (Age/Sex)" },
  ];

  let html = `<table class="metrics-table rel-sort-table"><thead><tr>`;
  cols.forEach(c => {
    const arrow = state.relSortKey === c.key ? (state.relSortAsc ? " ▲" : " ▼") : "";
    html += `<th data-sort="${escapeHtml(c.key)}" style="cursor:pointer">${escapeHtml(c.label)}${arrow}</th>`;
  });
  html += `</tr></thead><tbody>`;

  rows.forEach(r => {
    const roleCls = r.role === "Age-Dominant" ? "role-age" : (r.role === "Sex-Dominant" ? "role-sex" : (r.role.startsWith("Shared") ? "role-shared" : "role-weak"));
    const ageLabel = r.circ_r != null ? `${fmtSigned(r.r_age)} (R=${r.circ_r.toFixed(2)})` : fmtSigned(r.r_age);
    const signStr = `${r.age_sign || "—"} / ${r.sex_sign || "—"}`;
    html += `<tr data-concept="${escapeHtml(r.name)}" style="cursor:pointer">
      <td><code>${escapeHtml(r.name)}</code> <span class="c-unit">${escapeHtml(r.unit)}</span></td>
      <td>${escapeHtml(r.group)}</td>
      <td>${escapeHtml(ageLabel)}</td>
      <td>${fmtSigned(r.slope, 3)}</td>
      <td>${fmtSigned(r.d_sex, 3)}</td>
      <td>${fmtSigned(r.r_sex, 3)}</td>
      <td>${fmtNum(r.auc_sex, 4)}</td>
      <td><span class="role-badge ${roleCls}">${escapeHtml(r.role)}</span></td>
      <td>${fmtSigned(r.cbm_age, 2)}</td>
      <td>${fmtSigned(r.cbm_sex, 4)}</td>
      <td>${escapeHtml(signStr)}</td>
    </tr>`;
  });
  html += `</tbody></table>`;
  el.innerHTML = html;

  el.querySelectorAll("th[data-sort]").forEach(th => {
    th.addEventListener("click", () => {
      const k = th.dataset.sort;
      if (state.relSortKey === k) {
        state.relSortAsc = !state.relSortAsc;
      } else {
        state.relSortKey = k;
        state.relSortAsc = (k === "name" || k === "group" || k === "role");
      }
      renderRelConceptsTable(rel, activeCohort);
    });
  });

  el.querySelectorAll("tr[data-concept]").forEach(tr => {
    tr.addEventListener("click", () => {
      state.relTrajConcept = tr.dataset.concept;
      const selEl = document.getElementById("rel-traj-concept");
      if (selEl) selEl.value = state.relTrajConcept;
      renderRelScatterChart(rel, activeCohort);
      renderRelTrajectoryChart(rel);
    });
  });
}

// ── Event Listeners ────────────────────────────────────────────────────────
function setupEventListeners() {
  document.getElementById("dataset-select")?.addEventListener("change", async e => {
    state.dataset = e.target.value;
    state.pageOffset = 0;
    const dsObj = state.datasets.find(d => d.id === state.dataset);
    if (dsObj?.is_ood && state.filters.superclass) {
      state.filters.superclass = "";
      const scEl = document.getElementById("filter-superclass");
      if (scEl) scEl.value = "";
    }
    await loadRecordsPage();
    if (state.recordsPage.length > 0) {
      await selectRecord(state.recordsPage[0].idx);
    } else {
      state.selectedIdx = null;
      state.currentRecord = null;
      state.baselineInfer = null;
      state.currentInfer = null;
      showInferenceError("No records match current filters in this dataset.");
    }
  });

  document.getElementById("model-select")?.addEventListener("change", async e => {
    await selectModelRun(e.target.value);
  });

  const applyFilterChange = () => {
    state.pageOffset = 0;
    loadRecordsPage().then(() => {
      if (state.recordsPage.length > 0 && !state.recordsPage.some(r => r.idx === state.selectedIdx)) {
        selectRecord(state.recordsPage[0].idx);
      }
    });
  };

  document.getElementById("filter-superclass")?.addEventListener("change", e => {
    state.filters.superclass = e.target.value;
    applyFilterChange();
  });
  document.getElementById("filter-sex")?.addEventListener("change", e => {
    state.filters.sex = e.target.value;
    applyFilterChange();
  });
  document.getElementById("filter-clean")?.addEventListener("change", e => {
    state.filters.cleanOnly = e.target.checked;
    applyFilterChange();
  });
  document.getElementById("filter-age-min")?.addEventListener("input", e => {
    state.filters.ageMin = e.target.value;
    clearTimeout(_filterDebTimer);
    _filterDebTimer = setTimeout(applyFilterChange, 250);
  });
  document.getElementById("filter-age-max")?.addEventListener("input", e => {
    state.filters.ageMax = e.target.value;
    clearTimeout(_filterDebTimer);
    _filterDebTimer = setTimeout(applyFilterChange, 250);
  });
  document.getElementById("filter-q")?.addEventListener("input", e => {
    state.filters.q = e.target.value;
    clearTimeout(_filterDebTimer);
    _filterDebTimer = setTimeout(applyFilterChange, 220);
  });

  document.getElementById("clear-filters-btn")?.addEventListener("click", () => {
    state.filters = { superclass: "", sex: "", ageMin: "", ageMax: "", cleanOnly: false, q: "" };
    document.getElementById("filter-superclass").value = "";
    document.getElementById("filter-sex").value = "";
    document.getElementById("filter-age-min").value = "";
    document.getElementById("filter-age-max").value = "";
    document.getElementById("filter-clean").checked = false;
    document.getElementById("filter-q").value = "";
    applyFilterChange();
  });

  document.getElementById("page-prev-btn")?.addEventListener("click", () => {
    state.pageOffset = Math.max(0, state.pageOffset - PAGE_SIZE);
    loadRecordsPage();
  });
  document.getElementById("page-next-btn")?.addEventListener("click", () => {
    if (state.pageOffset + PAGE_SIZE < state.totalRecords) {
      state.pageOffset += PAGE_SIZE;
      loadRecordsPage();
    }
  });
  document.getElementById("rec-prev-btn")?.addEventListener("click", async () => {
    const i = state.recordsPage.findIndex(r => r.idx === state.selectedIdx);
    if (i > 0) await selectRecord(state.recordsPage[i - 1].idx);
    else if (state.pageOffset > 0) {
      state.pageOffset = Math.max(0, state.pageOffset - PAGE_SIZE);
      await loadRecordsPage();
      if (state.recordsPage.length) await selectRecord(state.recordsPage[state.recordsPage.length - 1].idx);
    }
  });
  document.getElementById("rec-next-btn")?.addEventListener("click", async () => {
    const i = state.recordsPage.findIndex(r => r.idx === state.selectedIdx);
    if (i >= 0 && i < state.recordsPage.length - 1) await selectRecord(state.recordsPage[i + 1].idx);
    else if (state.pageOffset + PAGE_SIZE < state.totalRecords) {
      state.pageOffset += PAGE_SIZE;
      await loadRecordsPage();
      if (state.recordsPage.length) await selectRecord(state.recordsPage[0].idx);
    }
  });

  document.querySelectorAll("#ecg-view-toggle .tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      state.ecgView = btn.dataset.view;
      syncEcgViewButtons();
      renderLeadPills(state.currentRecord?.leads);
      renderEcgViewer();
    });
  });

  document.getElementById("ecg-fixed-scale-chk")?.addEventListener("change", e => {
    state.fixedScale = e.target.checked;
    renderEcgViewer();
  });

  document.getElementById("preserve-coupling-chk")?.addEventListener("change", e => {
    state.preserveCoupling = e.target.checked;
    if (Object.keys(state.overrides).length > 0 || state.useGtAll) {
      scheduleIntervention(true);
    }
  });

  document.getElementById("toggle-groups-btn")?.addEventListener("click", () => {
    const concepts = state.currentInfer?.concepts || [];
    const groupKeys = [...new Set(concepts.map(c => c.group || "other"))];
    const anyCollapsed = groupKeys.some(g => state.collapsedGroups.has(g));
    state.groupsInitialized = true;
    state.collapsedGroups = anyCollapsed ? new Set() : new Set(groupKeys);
    renderConceptsPanel();
  });

  document.getElementById("apply-gt-btn")?.addEventListener("click", () => {
    state.useGtAll = true;
    state.overrides = {};
    state.activeCfPreset = null;
    state.lastCounterfactual = null;
    renderCounterfactualBar();
    scheduleIntervention(true);
  });

  document.getElementById("reset-int-btn")?.addEventListener("click", () => {
    state.useGtAll = false;
    state.overrides = {};
    state.activeCfPreset = null;
    state.lastCounterfactual = null;
    renderCounterfactualBar();
    scheduleIntervention(true);
  });

  document.getElementById("cf-max-edits-select")?.addEventListener("change", e => {
    state.cfMaxConcepts = parseInt(e.target.value, 10) || 5;
    if (state.activeCfPreset) applyCounterfactualPreset(state.activeCfPreset);
  });

  document.getElementById("cf-keep-other-chk")?.addEventListener("change", e => {
    state.cfKeepOtherTask = e.target.checked;
    if (state.activeCfPreset) applyCounterfactualPreset(state.activeCfPreset);
  });

  // Overview quick-navigation & workflow launcher buttons
  document.querySelectorAll("[data-overview-action]").forEach(btn => {
    btn.addEventListener("click", async () => {
      const action = btn.dataset.overviewAction;
      if (action === "overview") {
        switchTab("overview");
      } else if (action === "workspace") {
        switchTab("workspace");
      } else if (action === "benchmarks") {
        switchTab("benchmarks");
      } else if (action === "ood-bench") {
        switchTab("benchmarks", null, "benchmarks-ood-table");
      } else if (action === "biology") {
        switchTab("benchmarks", null, "relationships-section");
      } else if (action === "arch-table") {
        switchTab("architecture", null, "arch-comparison-table");
      } else if (action === "arch-cbm") {
        switchTab("architecture", "cbm_independent", "arch-card-cbm_independent");
      } else if (action === "try-sequential" || action === "try-cf") {
        const pick = _pickBestRunForFamily("cbm_sequential");
        switchTab("workspace", null, action === "try-cf" ? "concepts-card" : null);
        if (pick && state.runName !== pick.run_name) {
          await selectModelRun(pick.run_name);
        }
        if (action === "try-cf") {
          await applyCounterfactualPreset("flip_sex");
        }
      } else if (action === "try-best-cem") {
        const bestCem = (state.bestModels || []).find(b => b.id === "both_cem" || b.model_type === "cem")
          || _pickBestRunForFamily("cem");
        switchTab("workspace");
        if (bestCem && state.runName !== bestCem.run_name) {
          await selectModelRun(bestCem.run_name);
        }
      }
    });
  });

  // Architecture guide buttons & masthead family pills
  document.querySelectorAll(".paradigm-pills .p-pill[data-arch-family]").forEach(btn => {
    btn.addEventListener("click", () => {
      switchTab("architecture", btn.dataset.archFamily);
    });
  });

  document.getElementById("arch-back-workspace-btn")?.addEventListener("click", () => {
    switchTab("workspace");
  });

  document.querySelectorAll("#tab-architecture .arch-try-btn[data-try-family]").forEach(btn => {
    btn.addEventListener("click", () => {
      const pick = _pickBestRunForFamily(btn.dataset.tryFamily);
      if (!pick) return;
      switchTab("workspace");
      selectModelRun(pick.run_name);
    });
  });

  // Benchmarks tab controls
  document.querySelectorAll("#bench-sr-filter .tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#bench-sr-filter .tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.benchSrFilter = btn.dataset.sr || "ALL";
      renderBenchmarksTab();
    });
  });

  document.querySelectorAll("#bench-cs-filter .tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#bench-cs-filter .tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.benchConceptSetFilter = btn.dataset.cs || "ALL";
      renderBenchmarksTab();
    });
  });

  document.getElementById("bench-run-select")?.addEventListener("change", e => {
    state.benchRunName = e.target.value;
    renderBenchRunCharts(state.benchmarks?.summary);
  });

  document.querySelectorAll("#bench-curve-metric-toggle .tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#bench-curve-metric-toggle .tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.benchCurveMetric = btn.dataset.metric || "age_mae";
      renderBenchRunCharts(state.benchmarks?.summary);
    });
  });

  document.getElementById("rel-cohort-select")?.addEventListener("change", e => {
    state.relCohort = e.target.value;
    renderConceptRelationships(state.benchmarks?.concept_relationships);
  });

  document.querySelectorAll("#rel-role-filter .tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#rel-role-filter .tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.relRoleFilter = btn.dataset.role || "ALL";
      renderConceptRelationships(state.benchmarks?.concept_relationships);
    });
  });

  document.querySelectorAll("#rel-group-metric-toggle .tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#rel-group-metric-toggle .tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.relGroupMetric = btn.dataset.gmetric || "age_r2";
      renderRelGroupChart(state.benchmarks?.concept_relationships);
    });
  });

  document.querySelectorAll("#rel-right-panel-toggle .tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#rel-right-panel-toggle .tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.relRightTab = btn.dataset.rtab || "stability";
      renderRelStabilityBox(state.benchmarks?.concept_relationships);
    });
  });

  document.getElementById("rel-traj-concept")?.addEventListener("change", e => {
    state.relTrajConcept = e.target.value;
    const rel = state.benchmarks?.concept_relationships;
    if (rel) {
      renderRelScatterChart(rel, rel.cohorts?.[state.relCohort] || rel.cohorts?.[rel.primary_cohort]);
      renderRelTrajectoryChart(rel);
    }
  });

  document.getElementById("figure-lightbox-close")?.addEventListener("click", closeFigureLightbox);
  document.getElementById("figure-lightbox-backdrop")?.addEventListener("click", closeFigureLightbox);
  document.addEventListener("keydown", e => {
    if (e.key === "Escape") closeFigureLightbox();
  });

  let _resizeDeb = null;
  window.addEventListener("resize", () => {
    clearTimeout(_resizeDeb);
    _resizeDeb = setTimeout(() => {
      if (state.activeTab === "workspace" && state.currentRecord) {
        renderEcgViewer();
        renderPredictionCard();
      } else if (state.activeTab === "benchmarks" && state.benchmarks) {
        renderBenchRunCharts(state.benchmarks.summary);
        renderConceptRelationships(state.benchmarks.concept_relationships);
      }
    }, 150);
  });
}

const DEFAULT_PUBLICATION_FIGURES = [
  { filename: "cohort_demographics_overview.png", url: "assets/cohort_demographics_overview.png", title: "Cohort Demographics Overview (138,338 ECGs)", category: "Cohorts & Splits", caption: "Age distributions, sex balance, and 0_clean quality stratification across PTB-XL (Folds 1–10) and zero-shot OOD cohorts (Georgia, Chapman-Shaoxing, CODE-15%)." },
  { filename: "benchmark_ptbxl.png", url: "assets/benchmark_ptbxl.png", title: "PTB-XL Fold-10 Benchmark (Age MAE & Sex AUROC)", category: "Benchmarks", caption: "Fold-10 ECG-Age MAE and Sex AUROC across minimal (12), minimal_subset (12), and rich (38) concept bottlenecks and all 6 model families." },
  { filename: "pareto_interpretability_vs_accuracy.png", url: "assets/pareto_interpretability_vs_accuracy.png", title: "Interpretability vs. Accuracy Pareto Frontier", category: "Benchmarks", caption: "Trade-off between Age/Sex accuracy, concept fidelity (r_c), and Excess Leakage Δ across Independent, Sequential, Joint CBM, CEM, Multi-Task, and Black-Box." },
  { filename: "ood_generalization.png", url: "assets/ood_generalization.png", title: "Zero-Shot OOD Generalization (117,857 ECGs)", category: "OOD Validation", caption: "Zero-shot Age MAE and Sex AUROC across Georgia (8,770), Chapman-Shaoxing (29,336), and CODE-15% (79,751) without OOD fine-tuning." },
  { filename: "ood_cohort_heatmap.png", url: "assets/ood_cohort_heatmap.png", title: "All-Run OOD Cohort Performance Heatmap", category: "OOD Validation", caption: "Per-cohort Age MAE and Sex AUROC matrix across all 33 models on PTB-XL Fold 10 and the three external cohorts." },
  { filename: "comparison_100hz_vs_500hz.png", url: "assets/comparison_100hz_vs_500hz.png", title: "Paired 100 Hz vs. Native 500 Hz Comparison", category: "Resolution (500 Hz)", caption: "Paired Fold-10, OOD, and concept fidelity gains from native 500 Hz (T = 5000) waveforms across 9 matched model pairs." },
  { filename: "concept_fidelity_heatmap.png", url: "assets/concept_fidelity_heatmap.png", title: "38-Concept Per-Concept Fidelity Heatmap", category: "Concept Fidelity", caption: "Per-concept Pearson r / F1 / circular accuracy across all 38 rich heartbeat biomarkers and training regimes." },
  { filename: "intervention_curves.png", url: "assets/intervention_curves.png", title: "Test-Time Concept Intervention Curves", category: "Interventions", caption: "Oracle GT concept intervention trajectories (k = 0 → K) for Age MAE and Sex AUROC across Independent, Sequential, Joint CBM, and CEM." },
  { filename: "concept_attributions_age_vs_sex.png", url: "assets/concept_attributions_age_vs_sex.png", title: "Age vs. Sex Concept Attributions", category: "Interpretability", caption: "Learned linear TaskHead weights and counterfactual sensitivities comparing ECG-Age drivers vs. biological Sex drivers." },
  { filename: "ecg_age_gap_superclasses.png", url: "assets/ecg_age_gap_superclasses.png", title: "ECG-Age Gap (Δ_age) Across Diagnostic Superclasses", category: "Clinical Gap", caption: "Mean ECG-Age gap (ŷ − y) stratified by PTB-XL diagnostic superclass (NORM, MI, STTC, CD, HYP) across model families." },
  { filename: "leakage_and_uncertainty_overview.png", url: "assets/leakage_and_uncertainty_overview.png", title: "Leakage Probes & Uncertainty Calibration", category: "Leakage & Calibration", caption: "Excess Leakage Δ, CEM embedding residual gain, heteroscedastic + MC-Dropout 1σ/2σ coverage, and error-detection AUROC." },
  { filename: "single_vs_multitask_and_ood_concepts.png", url: "assets/single_vs_multitask_and_ood_concepts.png", title: "Single- vs. Multi-Task & OOD Concept Transfer", category: "OOD Validation", caption: "Weight alignment between single-task and multi-task bottlenecks alongside zero-shot OOD concept Pearson r across cohorts." },
  { filename: "concept_task_specificity_map.png", url: "assets/concept_task_specificity_map.png", title: "Concept–Task Specificity Map & LOGO Ablation", category: "Concept Relationships", caption: "Age-dominant vs. Sex-dominant partial correlation quadrant, 7-group standalone power, and Leave-One-Group-Out (LOGO) drops." },
  { filename: "concept_cross_cohort_and_trajectories.png", url: "assets/concept_cross_cohort_and_trajectories.png", title: "Cross-Cohort Stability & Decade Trajectories", category: "Concept Relationships", caption: "Sex-stratified aging trajectories (mean & IQR) and cross-cohort effect-vector consistency across PTB-XL, Georgia, Chapman, and CODE-15%." },
  { filename: "concept_model_vs_physiology_alignment.png", url: "assets/concept_model_vs_physiology_alignment.png", title: "Model vs. Physiology Alignment & 38×38 Collinearity", category: "Concept Relationships", caption: "Rank/cosine alignment of CBM weights against ground-truth linear physiology alongside the 38×38 concept collinearity structure." },
];

function resolveAssetUrl(relUrl) {
  if (!relUrl) return "";
  return API_BASE ? `${API_BASE}/${relUrl.replace(/^\//, "")}` : relUrl;
}

function renderFiguresGallery(figures) {
  const el = document.getElementById("figures-gallery");
  const cntEl = document.getElementById("figures-count-label");
  if (!el) return;
  const list = Array.isArray(figures) ? figures : [];
  if (cntEl) cntEl.textContent = `(${list.length} 300-DPI figures)`;
  if (!list.length) {
    el.innerHTML = `<div class="hint">No publication figures found in assets/.</div>`;
    return;
  }

  el.innerHTML = list.map((fig, idx) => {
    const src = resolveAssetUrl(fig.url || `assets/${fig.filename}`);
    return `<article class="figure-card" data-fig-idx="${idx}">
      <div class="figure-thumb-wrap">
        <img src="${escapeHtml(src)}" alt="${escapeHtml(fig.title)}" loading="lazy" />
      </div>
      <div class="figure-card-body">
        <div class="figure-card-top">
          <span class="figure-card-title">${escapeHtml(fig.title)}</span>
          <span class="figure-card-cat">${escapeHtml(fig.category)}</span>
        </div>
        <p class="figure-card-caption">${escapeHtml(fig.caption)}</p>
      </div>
    </article>`;
  }).join("");

  el.querySelectorAll(".figure-card").forEach(card => {
    card.addEventListener("click", () => {
      const fig = list[Number(card.dataset.figIdx)];
      if (fig) openFigureLightbox(fig);
    });
  });
}

function openFigureLightbox(fig) {
  const modal = document.getElementById("figure-lightbox");
  if (!modal) return;
  const src = resolveAssetUrl(fig.url || `assets/${fig.filename}`);
  document.getElementById("figure-lightbox-cat").textContent = fig.category || "Figure";
  document.getElementById("figure-lightbox-title").textContent = fig.title || fig.filename;
  const img = document.getElementById("figure-lightbox-img");
  img.src = src;
  img.alt = fig.title || fig.filename;
  document.getElementById("figure-lightbox-caption").textContent = fig.caption || "";
  document.getElementById("figure-lightbox-download").href = src;
  modal.style.display = "flex";
}

function closeFigureLightbox() {
  const modal = document.getElementById("figure-lightbox");
  if (modal) modal.style.display = "none";
}

function escapeHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

init();
