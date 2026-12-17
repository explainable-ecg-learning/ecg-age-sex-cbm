# ECG Concept–Task Relationship Analysis (Age vs. Sex)

## Table R1. Top Age-Associated Heartbeat Concepts (`ptbxl_all`, `n = 20,481`)

| Rank | Concept | Group | Unit | Coverage | Pearson `r` | Spearman `ρ` | Partial `r(Age | Sex)` | Slope / 10 yr | Circ `R` | GT Ridge `β` (yr/σ) | Role |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `R_amp_II` | 4. Lead-II & U Amps | `mV` | 100.0% | -0.346 | -0.319 | -0.355 | -0.080 | — | -2.69 | Age-Dominant |
| 2 | `QRS_axis_deg` | 6. Axes & Repolarization | `deg` | 99.9% | -0.320 | -0.325 | -0.323 | -9.262 | 0.352 | -6.31 | Age-Dominant |
| 3 | `T_amp_II` | 4. Lead-II & U Amps | `mV` | 100.0% | -0.348 | -0.320 | -0.350 | -0.027 | — | -3.65 | Age-Dominant |
| 4 | `QRS_T_angle_deg` | 6. Axes & Repolarization | `deg` | 98.9% | +0.285 | +0.286 | +0.290 | +8.477 | — | -0.22 | Age-Dominant |
| 5 | `T_amp_V5` | 5. Precordial Voltages | `mV` | 100.0% | -0.287 | -0.288 | -0.285 | -0.034 | — | +0.56 | Age-Dominant |
| 6 | `Cornell_voltage` | 5. Precordial Voltages | `mV` | 99.9% | +0.238 | +0.240 | +0.249 | +0.117 | — | +0.92 | Age-Dominant |
| 7 | `T_axis_deg` | 6. Axes & Repolarization | `deg` | 99.0% | +0.005 | +0.069 | +0.004 | +0.144 | 0.247 | +4.81 | Age-Dominant |
| 8 | `U_dur` | 2. Wave Durations | `ms` | 81.9% | -0.218 | -0.227 | -0.214 | -5.303 | — | -1.24 | Age-Dominant |
| 9 | `T_dur` | 2. Wave Durations | `ms` | 99.0% | -0.188 | -0.211 | -0.188 | -3.286 | — | -0.38 | Age-Dominant |
| 10 | `P_dur` | 2. Wave Durations | `ms` | 100.0% | -0.177 | -0.205 | -0.173 | -2.606 | — | -2.08 | Age-Dominant |
| 11 | `S_amp_II` | 4. Lead-II & U Amps | `mV` | 99.2% | -0.162 | -0.154 | -0.163 | -0.020 | — | -0.33 | Age-Dominant |
| 12 | `U_amp_V2V3` | 4. Lead-II & U Amps | `mV` | 84.5% | +0.144 | +0.167 | +0.153 | +0.013 | — | +0.26 | Shared (Age & Sex) |
| 13 | `ST_dev_ant` | 6. Axes & Repolarization | `mV` | 99.9% | -0.157 | -0.208 | -0.150 | -0.010 | — | -0.60 | Shared (Age & Sex) |
| 14 | `HR_bpm` | 7. Rhythm & HRV | `bpm` | 100.0% | +0.154 | +0.160 | +0.150 | +1.537 | — | +2.34 | Age-Dominant |
| 15 | `RMSSD_ms` | 7. Rhythm & HRV | `ms` | 100.0% | +0.142 | +0.032 | +0.146 | +7.709 | — | +5.12 | Age-Dominant |

## Table R2. Top Sex-Associated Heartbeat Concepts (`ptbxl_all` — `1 = Male`, `0 = Female`)

| Rank | Concept | Group | Unit | Male Mean ± SD | Female Mean ± SD | Cohen's `d` | Partial `r(Male | Age)` | Sex AUROC | GT LogReg `β` | Role |
|---:|---|---|---|---|---|---:|---:|---:|---:|---|
| 1 | `T_amp_V2` | 5. Precordial Voltages | `mV` | 0.466 ± 0.308 | 0.309 ± 0.239 | +0.566 | +0.268 | 0.6673 | +0.683 | Sex-Dominant |
| 2 | `ST_dev_ant` | 6. Axes & Repolarization | `mV` | 0.079 ± 0.122 | 0.040 ± 0.093 | +0.357 | +0.170 | 0.6494 | +0.219 | Shared (Age & Sex) |
| 3 | `Cornell_voltage` | 5. Precordial Voltages | `mV` | 1.647 ± 0.802 | 1.416 ± 0.743 | +0.298 | +0.164 | 0.5974 | +0.198 | Age-Dominant |
| 4 | `R_amp_V5` | 5. Precordial Voltages | `mV` | 1.386 ± 0.643 | 1.195 ± 0.561 | +0.316 | +0.154 | 0.5972 | +1.313 | Sex-Dominant |
| 5 | `R_amp_II` | 4. Lead-II & U Amps | `mV` | 0.629 ± 0.380 | 0.712 ± 0.358 | -0.223 | -0.137 | 0.4250 | -0.797 | Age-Dominant |
| 6 | `S_dur` | 2. Wave Durations | `ms` | 43.307 ± 19.513 | 38.322 ± 16.829 | +0.273 | +0.137 | 0.5842 | +0.104 | Sex-Dominant |
| 7 | `U_amp_V2V3` | 4. Lead-II & U Amps | `mV` | 0.126 ± 0.152 | 0.093 ± 0.114 | +0.238 | +0.129 | 0.5719 | +0.027 | Shared (Age & Sex) |
| 8 | `Sokolow_Lyon` | 5. Precordial Voltages | `mV` | 2.313 ± 0.894 | 2.121 ± 0.806 | +0.225 | +0.110 | 0.5698 | -0.886 | Sex-Dominant |
| 9 | `U_present` | 1. Wave Presence | `frac` | 0.369 ± 0.283 | 0.308 ± 0.271 | +0.217 | +0.106 | 0.5632 | +0.278 | Sex-Dominant |
| 10 | `QRS_T_angle_deg` | 6. Axes & Repolarization | `deg` | 59.053 ± 49.686 | 51.516 ± 45.780 | +0.158 | +0.097 | 0.5404 | -0.007 | Age-Dominant |
| 11 | `PR_dur` | 3. Intervals | `ms` | 134.891 ± 34.661 | 129.014 ± 31.086 | +0.178 | +0.093 | 0.5482 | +0.120 | Weak / Modest |
| 12 | `QRS_axis_deg` | 6. Axes & Repolarization | `deg` | 9.457 ± 49.392 | 14.420 ± 44.204 | -0.106 | -0.073 | 0.4698 | -0.934 | Age-Dominant |
| 13 | `QRS_dur` | 3. Intervals | `ms` | 120.978 ± 37.151 | 114.406 ± 35.861 | +0.180 | +0.091 | 0.5555 | +0.122 | Weak / Modest |
| 14 | `S_present` | 1. Wave Presence | `frac` | 0.898 ± 0.204 | 0.932 ± 0.155 | -0.185 | -0.088 | 0.4615 | -0.690 | Weak / Modest |
| 15 | `ST_dur` | 3. Intervals | `ms` | 146.841 ± 42.239 | 154.160 ± 40.809 | -0.176 | -0.087 | 0.4438 | -0.149 | Weak / Modest |

## Table R3. Age vs. Sex Specificity Dissociation (All 38 `rich` Concepts, `ptbxl_all`)

| Concept | Group | `r(Age | Sex)` | `r(Male | Age)` | Specificity `(Age−Sex)/(Age+Sex)` | Role | `rich_both_cbm_sequential_500hz` ΔAge (yr) | `rich_both_cbm_sequential_500hz` ΔSex |
|---|---|---:|---:|---:|---|---:|---:|
| `P_present` | 1. Wave Presence | -0.003 | -0.017 | -0.707 | Weak / Modest | -3.66 | +0.0272 |
| `Q_present` | 1. Wave Presence | -0.139 | -0.057 | +0.423 | Age-Dominant | -0.35 | -0.0054 |
| `R_present` | 1. Wave Presence | -0.128 | -0.084 | +0.209 | Age-Dominant | +0.10 | -0.0082 |
| `S_present` | 1. Wave Presence | +0.072 | -0.088 | -0.101 | Weak / Modest | +2.04 | -0.0132 |
| `T_present` | 1. Wave Presence | -0.048 | +0.000 | +0.989 | Weak / Modest | +0.60 | +0.0164 |
| `U_present` | 1. Wave Presence | -0.034 | +0.106 | -0.520 | Sex-Dominant | +0.77 | +0.1528 |
| `P_dur` | 2. Wave Durations | -0.173 | +0.081 | +0.362 | Age-Dominant | -3.43 | +0.0585 |
| `Q_dur` | 2. Wave Durations | -0.011 | +0.067 | -0.720 | Weak / Modest | +3.43 | +0.0025 |
| `R_dur` | 2. Wave Durations | +0.119 | +0.067 | +0.275 | Weak / Modest | +3.64 | +0.0320 |
| `S_dur` | 2. Wave Durations | +0.035 | +0.137 | -0.593 | Sex-Dominant | -1.53 | +0.0557 |
| `T_dur` | 2. Wave Durations | -0.188 | +0.014 | +0.863 | Age-Dominant | +1.02 | -0.0299 |
| `U_dur` | 2. Wave Durations | -0.214 | +0.070 | +0.507 | Age-Dominant | -4.85 | -0.0519 |
| `PR_dur` | 3. Intervals | +0.090 | +0.093 | -0.018 | Weak / Modest | +3.85 | +0.0276 |
| `QRS_dur` | 3. Intervals | +0.027 | +0.091 | -0.536 | Weak / Modest | +0.03 | +0.0170 |
| `ST_dur` | 3. Intervals | +0.002 | -0.087 | -0.967 | Weak / Modest | +2.21 | -0.0705 |
| `QT_dur` | 3. Intervals | -0.054 | +0.017 | +0.523 | Weak / Modest | +2.34 | -0.0089 |
| `QTc_Bazett` | 3. Intervals | +0.048 | -0.048 | -0.004 | Weak / Modest | -2.08 | -0.0246 |
| `QTc_Fridericia` | 3. Intervals | +0.011 | -0.023 | -0.336 | Weak / Modest | -0.44 | +0.0014 |
| `P_amp_II` | 4. Lead-II & U Amps | -0.110 | -0.070 | +0.224 | Weak / Modest | +1.02 | -0.0298 |
| `Q_amp_II` | 4. Lead-II & U Amps | +0.029 | -0.023 | +0.105 | Weak / Modest | +0.57 | -0.0285 |
| `R_amp_II` | 4. Lead-II & U Amps | -0.355 | -0.137 | +0.443 | Age-Dominant | -1.70 | -0.1528 |
| `S_amp_II` | 4. Lead-II & U Amps | -0.163 | -0.019 | +0.794 | Age-Dominant | -1.08 | +0.0530 |
| `T_amp_II` | 4. Lead-II & U Amps | -0.350 | -0.059 | +0.711 | Age-Dominant | -4.59 | -0.0081 |
| `U_amp_V2V3` | 4. Lead-II & U Amps | +0.153 | +0.129 | +0.085 | Shared (Age & Sex) | +1.09 | -0.0104 |
| `R_amp_V5` | 5. Precordial Voltages | -0.041 | +0.154 | -0.576 | Sex-Dominant | +1.45 | +0.1170 |
| `S_amp_V1` | 5. Precordial Voltages | +0.020 | -0.009 | +0.387 | Weak / Modest | +1.88 | +0.0774 |
| `Sokolow_Lyon` | 5. Precordial Voltages | -0.028 | +0.110 | -0.592 | Sex-Dominant | -0.27 | +0.0262 |
| `Cornell_voltage` | 5. Precordial Voltages | +0.249 | +0.164 | +0.204 | Age-Dominant | +0.83 | +0.0122 |
| `T_amp_V2` | 5. Precordial Voltages | -0.144 | +0.268 | -0.301 | Sex-Dominant | -1.12 | +0.1387 |
| `T_amp_V5` | 5. Precordial Voltages | -0.285 | +0.045 | +0.729 | Age-Dominant | +1.81 | -0.0267 |
| `QRS_axis_deg` | 6. Axes & Repolarization | -0.323 | -0.073 | +0.581 | Age-Dominant | -2.62 | +0.0292 |
| `T_axis_deg` | 6. Axes & Repolarization | +0.004 | -0.013 | +0.541 | Age-Dominant | +1.48 | +0.0127 |
| `QRS_T_angle_deg` | 6. Axes & Repolarization | +0.290 | +0.097 | +0.500 | Age-Dominant | +0.24 | +0.0146 |
| `ST_dev_ant` | 6. Axes & Repolarization | -0.150 | +0.170 | -0.061 | Shared (Age & Sex) | -0.56 | +0.0940 |
| `T_symmetry` | 6. Axes & Repolarization | +0.098 | +0.030 | +0.529 | Weak / Modest | -1.24 | +0.1017 |
| `HR_bpm` | 7. Rhythm & HRV | +0.150 | -0.081 | +0.299 | Age-Dominant | +1.34 | -0.0173 |
| `RR_std_ms` | 7. Rhythm & HRV | +0.104 | +0.077 | +0.149 | Weak / Modest | -2.92 | +0.0129 |
| `RMSSD_ms` | 7. Rhythm & HRV | +0.146 | +0.069 | +0.355 | Age-Dominant | +2.73 | -0.0087 |

## Table R4. Multivariate Physiological Concept-Group Predictive Power (Fit strictly on PTB-XL Train Folds 1–8)

| Schema / Physiological Group | #C | Standalone PTB-XL Age MAE ↓ / R² ↑ | Standalone Sex AUC ↑ | LOGO (All−Group) Age MAE / R² | Unique ΔAge MAE ↑ | Unique ΔSex AUC ↑ | Standalone OOD Age MAE / Sex AUC |
|---|---:|---|---|---|---:|---:|---|
| **Schema: `rich`** | 38 | 10.861 / 0.375 | 0.7657 | — | — | — | 11.655 / 0.7703 |
| **Schema: `minimal_subset`** | 12 | 12.996 / 0.117 | 0.6138 | — | — | — | 14.449 / 0.6178 |
| **Schema: `minimal`** | 12 | 12.930 / 0.128 | 0.6005 | — | — | — | 14.291 / 0.5795 |
| 1. Wave Presence | 6 | 13.462 / 0.056 | 0.5832 | 10.873 / 0.374 | +0.012 | +0.0019 | 14.583 / 0.5668 |
| 2. Wave Durations | 6 | 13.185 / 0.095 | 0.5810 | 11.055 / 0.353 | +0.194 | +0.0022 | 14.657 / 0.5678 |
| 3. Intervals | 6 | 13.341 / 0.075 | 0.6014 | 11.017 / 0.362 | +0.156 | +0.0043 | 14.608 / 0.6156 |
| 4. Lead-II & U Amps | 6 | 12.119 / 0.242 | 0.5592 | 11.100 / 0.343 | +0.239 | +0.0264 | 12.905 / 0.5714 |
| 5. Precordial Voltages | 6 | 12.483 / 0.180 | 0.7060 | 11.015 / 0.362 | +0.155 | +0.0820 | 13.574 / 0.7448 |
| 6. Axes & Repolarization | 5 | 12.029 / 0.235 | 0.6417 | 11.247 / 0.341 | +0.386 | +0.0146 | 13.358 / 0.7113 |
| 7. Rhythm & HRV | 3 | 13.244 / 0.075 | 0.5626 | 11.003 / 0.364 | +0.142 | +0.0025 | 14.669 / 0.5623 |

## Table R5. Cross-Cohort Effect Stability (Top 15 Salient Concepts across PTB-XL Fold-10 & OOD Cohorts)

| Concept | Age `r` PTB-XL / Georgia / Chapman / CODE-15% | Age Sign | Sex `d` PTB-XL / Georgia / Chapman / CODE-15% | Sex Sign |
|---|---|---|---|---|
| `R_amp_II` | -0.396 / -0.285 / -0.353 / -0.453 | 4/4 | -0.112 / -0.153 / -0.127 / -0.017 | 4/4 |
| `QRS_axis_deg` | -0.363 / -0.212 / -0.176 / -0.411 | 4/4 | +0.036 / -0.105 / -0.132 / -0.025 | 1/4 |
| `T_amp_II` | -0.412 / -0.142 / -0.290 / -0.400 | 4/4 | +0.093 / -0.016 / +0.298 / +0.238 | 3/4 |
| `QRS_T_angle_deg` | +0.334 / +0.152 / +0.137 / +0.303 | 4/4 | -0.019 / +0.146 / +0.035 / +0.149 | 1/4 |
| `T_amp_V5` | -0.356 / -0.111 / -0.255 / -0.272 | 4/4 | +0.317 / +0.118 / +0.531 / +0.596 | 4/4 |
| `T_amp_V2` | -0.166 / -0.033 / -0.258 / -0.147 | 4/4 | +0.505 / +0.388 / +0.962 / +0.784 | 4/4 |
| `Cornell_voltage` | +0.317 / +0.093 / +0.181 / +0.182 | 4/4 | +0.114 / +0.322 / +0.565 / +0.425 | 4/4 |
| `T_axis_deg` | +0.012 / +0.020 / -0.012 / -0.008 | 2/4 | -0.038 / +0.039 / +0.126 / +0.028 | 1/4 |
| `U_dur` | -0.254 / -0.030 / -0.135 / -0.091 | 4/4 | +0.255 / +0.081 / +0.226 / +0.255 | 4/4 |
| `T_dur` | -0.209 / -0.062 / -0.169 / -0.150 | 4/4 | +0.106 / +0.009 / +0.146 / +0.221 | 4/4 |
| `P_dur` | -0.166 / -0.105 / -0.196 / -0.111 | 4/4 | +0.228 / -0.014 / +0.138 / +0.197 | 3/4 |
| `ST_dev_ant` | -0.149 / -0.122 / -0.232 / -0.274 | 4/4 | +0.378 / +0.253 / +0.742 / +0.883 | 4/4 |
| `S_amp_II` | -0.168 / -0.089 / +0.041 / -0.152 | 3/4 | +0.074 / -0.173 / -0.196 / -0.199 | 1/4 |
| `R_amp_V5` | -0.072 / -0.085 / +0.063 / -0.079 | 3/4 | +0.340 / +0.289 / +0.428 / +0.615 | 4/4 |
| `U_amp_V2V3` | +0.197 / +0.030 / +0.090 / +0.143 | 4/4 | +0.103 / +0.234 / +0.228 / +0.275 | 4/4 |

## Table R6. Strongest `Age × Sex` Decade Trajectory Interactions (`ptbxl_all`)

| Concept | Unit | Female Slope / 10 yr | Male Slope / 10 yr | `Age×Sex` ΔSlope (M − F) | `t`-stat | `p`-value |
|---|---|---:|---:|---:|---:|---:|
| `T_amp_V2` | `mV` | -0.004 | -0.050 | -0.045 | -19.41 | 3.45e-83 |
| `ST_dev_ant` | `mV` | -0.003 | -0.019 | -0.016 | -16.98 | 3.23e-64 |
| `Cornell_voltage` | `mV` | +0.164 | +0.059 | -0.105 | -16.37 | 7.66e-60 |
| `Sokolow_Lyon` | `mV` | +0.028 | -0.068 | -0.096 | -13.12 | 3.56e-39 |
| `S_amp_V1` | `mV` | -0.013 | +0.029 | +0.043 | +10.35 | 5.01e-25 |
| `R_amp_V5` | `mV` | +0.008 | -0.045 | -0.053 | -10.18 | 2.86e-24 |
| `R_amp_II` | `mV` | -0.068 | -0.096 | -0.028 | -9.36 | 8.75e-21 |
| `U_present` | `frac` | +0.003 | -0.017 | -0.020 | -8.43 | 3.57e-17 |
| `ST_dur` | `ms` | -1.129 | +1.508 | +2.637 | +7.40 | 1.41e-13 |
| `T_amp_V5` | `mV` | -0.029 | -0.040 | -0.011 | -7.08 | 1.49e-12 |
| `QRS_dur` | `ms` | +1.555 | -0.579 | -2.134 | -6.81 | 1.01e-11 |
| `T_amp_II` | `mV` | -0.024 | -0.030 | -0.007 | -6.72 | 1.85e-11 |

## Table R7. Model-Learned Concept Effects vs. Empirical Physiology Alignment (`rich` PTB-XL Fold 10)

| Run | Model | SR | Task | Age CF vs Emp `r` (Spearman ρ / Cos) | Age CF vs GT Ridge (ρ / Cos) | Sex CF vs Emp `r` (ρ / Cos) | Sex CF vs GT LogReg (ρ / Cos) |
|---|---|---:|---|---|---|---|---|
| `rich_age_cbm_independent` | `cbm_independent` | 100 Hz | `age` | 0.427 / 0.445 | 0.903 / 0.730 | — | — |
| `rich_age_cbm_sequential` | `cbm_sequential` | 100 Hz | `age` | 0.307 / 0.406 | 0.733 / 0.518 | — | — |
| `rich_age_cem` | `cem` | 100 Hz | `age` | -0.024 / -0.024 | 0.127 / 0.098 | — | — |
| `rich_age_cem_500hz` | `cem` | 500 Hz | `age` | 0.308 / 0.083 | 0.558 / 0.275 | — | — |
| `rich_both_cbm_independent` | `cbm_independent` | 100 Hz | `both` | 0.420 / 0.429 | 0.900 / 0.726 | 0.546 / 0.691 | 0.518 / 0.544 |
| `rich_both_cbm_independent_500hz` | `cbm_independent` | 500 Hz | `both` | 0.403 / 0.423 | 0.941 / 0.775 | 0.618 / 0.721 | 0.509 / 0.493 |
| `rich_both_cbm_joint` | `cbm_joint` | 100 Hz | `both` | 0.455 / 0.489 | 0.386 / 0.195 | 0.476 / 0.506 | 0.359 / 0.330 |
| `rich_both_cbm_joint_500hz` | `cbm_joint` | 500 Hz | `both` | 0.316 / 0.406 | 0.327 / 0.219 | 0.480 / 0.522 | 0.139 / -0.063 |
| `rich_both_cbm_sequential` | `cbm_sequential` | 100 Hz | `both` | 0.312 / 0.407 | 0.687 / 0.510 | 0.570 / 0.685 | 0.495 / 0.434 |
| `rich_both_cbm_sequential_500hz` | `cbm_sequential` | 500 Hz | `both` | 0.352 / 0.398 | 0.754 / 0.595 | 0.535 / 0.668 | 0.420 / 0.395 |
| `rich_both_cem` | `cem` | 100 Hz | `both` | 0.074 / 0.070 | 0.424 / 0.241 | 0.369 / 0.236 | 0.312 / 0.149 |
| `rich_both_cem_500hz` | `cem` | 500 Hz | `both` | 0.099 / 0.112 | 0.430 / 0.350 | 0.181 / 0.239 | 0.278 / 0.144 |
| `rich_sex_cbm_independent` | `cbm_independent` | 100 Hz | `sex` | — | — | 0.547 / 0.701 | 0.569 / 0.534 |
| `rich_sex_cbm_sequential` | `cbm_sequential` | 100 Hz | `sex` | — | — | 0.507 / 0.644 | 0.482 / 0.413 |
| `rich_sex_cem` | `cem` | 100 Hz | `sex` | — | — | 0.224 / 0.257 | 0.128 / 0.135 |
| `rich_sex_cem_500hz` | `cem` | 500 Hz | `sex` | — | — | 0.309 / 0.304 | 0.320 / 0.244 |
