# Spec: 12-Lead ECG Age & Sex Concept Bottleneck Models (ECG-AgeSex-CBM)

- **Owner**: `explainable-ecg-learning`
- **Status**: Active
- **Version**: `v0.9.2`
- **Updated**: `2026-12-17`

---

## Context

- **Workspace**: Repository root (`ecg-age-sex-cbm`) using `requirements.txt`, `explorer/requirements-explorer.txt`, a `src/` layout, and a project-local `.venv` (explicitly **no `pyproject.toml`**).
- **Read-only Data Repository**: `../ecg-data-repo` (overridable via `ECG_DATA_REPO`)
  - **Training / Validation / In-Domain Test (PTB-XL only)**: `../ecg-data-repo/ptbxl/`
    - `21,799` total records; excluding `293` HIPAA `age == 300` sentinels (`>89` yr) and `133` pediatric `<18` yr records leaves `21,373` valid adult records (`18 <= age <= 89`, valid `sex`).
    - Applying `ptbxl/quality/error_labels.csv` cutoff `max_error_severity <= 2` (dropping `3_severe_error`) **and** `exclude_error_flags=["err_longitudinal_demo_conflict"]` (verified `0` conflicts in `severity <= 2`) yields **`20,481`** usable adult records following official patient-disjoint folds: **`train` (folds `1–8`): `16,370`**, **`val` (fold `9`): `2,050`**, **`test` (fold `10`): `2,061`**.
    - Stratified evaluation also reports the **`0_clean`** subset (`10,154` total; `train: 7,586`, `val: 1,272`, `test` Fold 10: `1,296`).
    - Includes **Zenodo 7610236** 24-class soft segmentations (`ptbxl/data/ptbxl_segmentations_8bit.zip`) for concept-extractor auditing.
  - **Zero-Shot OOD External Validation**: All `0_clean` adult records (`18 <= age <= 89`, valid `sex`) from `../ecg-data-repo/combined/data/` (`22` sharded HDF5 files, preprocessed at `500 Hz`, `10 s`, calibrated physical mV, canonical lead order `["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]`):
    - **Georgia 12-Lead ECG**: `8,770` records
    - **Chapman-Shaoxing**: `29,336` records
    - **CODE-15%**: `79,751` records
    - **Total OOD**: **`117,857`** recordings (`mimic_iv_ecg` has `419,441` clean records in `combined`, all lacking age/sex metadata in `ecg-data-repo`, and is excluded). Both zero-shot Age/Sex predictions **and** `500 Hz` NeuroKit2 concept extraction run across all `117,857` OOD recordings.
  - **Exact Sex Encoding Harmonization (`sex_is_male` in `{0, 1}`, `1 = Male`, `0 = Female`)**:
    - **PTB-XL**: `sex == 0 -> Male (1)`, `sex == 1 -> Female (0)`.
    - **Georgia & Chapman-Shaoxing**: `M` / `Male` -> `1`, `F` / `Female` -> `0`.
    - **CODE-15%**: `is_male == True -> 1`, `is_male == False -> 0`.
- **Read-only Sibling Repository**: `../ecg-heartbeat-cbm` (overridable via `ECG_HEARTBEAT_CBM_REPO`)
  - Architectural and Explorer reference (CBM/CEM/BlackBox patterns, heteroscedastic concept uncertainty, RandInt, OIS/Excess Leakage audits, FastAPI + vendored D3 v7 Explorer). Strictly read-only.
- **Hardware & Environment**: `2× NVIDIA RTX A6000` (48 GB VRAM each), isolated project-local `.venv`.

---

## Goal

Build an interpretable Concept Bottleneck framework for 12-lead ECG **Age** and **Sex** prediction with a PTB-XL showcase and full zero-shot multi-cohort external validation:

1. **Configurable Target Modes (`--task age|sex|both`)**:
   - **`age`**: Continuous ECG-Age regression (`MAE`, `RMSE`, `R²`, Pearson `r`, heteroscedastic `±σ`, ECG-age gap `Δ_age = ŷ - y` overall and stratified by PTB-XL diagnostic superclass `NORM`, `MI`, `STTC`, `CD`, `HYP`) plus optional `--age-bins` 6-class decade classification (`<40`, `40–49`, `50–59`, `60–69`, `70–79`, `80+`). Age targets are standardized `(y - train_mean) / train_std` inside the loss (Huber + heteroscedastic Gaussian NLL) so `--task both` (`w_age = 1.0`, `w_sex = 1.0`) is balanced, then inverted to years for metrics and UI.
   - **`sex`**: Binary sex classification (`sex_is_male`, `AUROC`, `Acc`, `F1`, `ECE`, `Brier`).
   - **`both`**: Shared concept-bottleneck multi-task mode predicting Age and Sex jointly and comparing concept attributions across Age vs Sex.
2. **Three Heartbeat Concept Bottlenecks (`--concept-set minimal|minimal_subset|rich`)**:
   - Sliced cleanly from one unified `42`-feature extractor output computed from `500 Hz` 12-lead ECGs via `NeuroKit2` DWT + multi-lead consensus (`II, V2, V5` + J-point inflection + TP-segment baseline + precordial `V2/V3` `U`-wave detector).
   - Wave/interval presence concepts (`*_present`) on 10 s strips are **beat-level presence fractions in `[0, 1]`** (fraction of detected beats exhibiting that wave/interval), trained with soft BCE so intermittent P/Q/S/U waves remain informative rather than collapsing to near-constant `{0, 1}`.
   - Zenodo 7610236 benchmark audits Zenodo-overlapping wave/interval concepts (`P/PR/QRS/ST/T/QT` presence & durations + `HR_bpm`/`QTc_Fridericia`), while voltages, axes, `U`, and HRV undergo physiological sanity, age/sex correlation, and missingness audits.
3. **Six Controlled Model Families (`cbm_independent`, `cbm_sequential` [legacy alias `cbm_detached`], `cbm_joint`, `cem`, `multitask`, `blackbox`)**:
   - Operating on calibrated physical mV `100 Hz` `(12, 1000)` waveforms **or native `500 Hz` `(12, 5000)` waveforms** (`TemporalEncoder1D(input_sr=100|500)`, where `input_sr=500` uses a 3-stage `8×` high-resolution temporal stem before `stage1..4` to preserve `2 ms` QRS/ST-T fidelity)—explicitly preserving physical lead voltages rather than applying per-record z-normalization, because precordial/limb voltage amplitudes (e.g. Sokolow-Lyon, Cornell, `R_V5`, `S_V1`) are primary age and sex biomarkers.
   - **`cbm_sequential`** *(legacy alias `cbm_detached`)*: 2-stage sequential training (Stage 1 trains `TemporalEncoder1D` + concept head monitored on `val_concept_loss`; freeze encoder + concept head; Stage 2 trains transparent linear task head on `c_hat.detach()` monitored on `val_task_loss`).
   - **`cbm_independent`**: 2-stage independent training (Stage 1 trains `TemporalEncoder1D` + concept head monitored on `val_concept_loss` or reuses frozen Stage 1 via `--init-stage1-from`; Stage 2 trains linear task head strictly on ground-truth standardized concepts `b["concepts_norm"] * mask` monitored on `val_gt_task_loss`).
   - **Continuous `CEM`**: For presence concepts $k$, standard $\hat{e}_k = \hat{p}_k c_k^+ + (1 - \hat{p}_k) c_k^-$; for continuous standardized concepts $\hat{z}_k$, non-saturating embedding $\hat{e}_k = g_k c_k^+ + (1 - g_k) c_k^- + \hat{z}_k w_k$ with $g_k = \sigma(\hat{z}_k)$ and learned $w_k \in \mathbb{R}^{16}$; for circular angle concepts (`QRS_axis_deg`, `T_axis_deg`), smooth periodic mixing $g_k = \frac{1}{2}(1 + \cos \hat{\theta}_k)$ and $\sin(\hat{\theta}_k) w_k$.
   - **Frontal Axis Circular Representation & Periodic Loss**: `ConceptHead` predicts unconstrained 2D `(sin θ, cos θ)` vectors for `QRS_axis_deg` and `T_axis_deg` (`θ_hat = atan2(sin, cos)`), trained with periodic angular loss $1 - \cos(\hat{\theta} - \theta)$ + mild unit-norm regularization; linear CBM task heads expand angle slots to `(sin θ, cos θ)`, MC uncertainty uses circular mean & variance $2(1 - \bar{R})$, and `QRS_T_angle_deg` (`[0, 180]`) uses standard continuous heteroscedastic loss.
   - **Unobserved-Slot Isolation & Leakage Audits**: Unobserved (`mask == 0`) slots are detached during `cbm_joint`/`cem` training (with mild neutral-prior regularization) so task gradients cannot smuggle signal through unsupervised channels. Aleatoric + seeded MC-Dropout epistemic uncertainty, scale-normalized test-time interventions (and full-slot $K/K$ GT replacement), counterfactual sensitivity, **Excess Leakage $\Delta$**, patient-grouped CV (`GroupKFold` / `StratifiedGroupKFold`) **Concept OIS** (with `(sin, cos)` angle expansion), and **Embedding Residual Probe** quantify interpretability and leakage.
4. **Strict PTB-XL Training & Full Zero-Shot OOD External Validation**:
   - Train, validate, and test strictly on PTB-XL (`strat_fold 1–8 / 9 / 10`), executing both the `19`-run `100 Hz` matrix on `2× RTX A6000` and a focused `8`-run `500 Hz` `(12, 5000)` suite (all `5` model families × `rich` on `--task both --age-bins`, `minimal_subset_both_cem_500hz`, plus single-task `rich_age_cem_500hz` & `rich_sex_cem_500hz`) using `500 Hz` signal caches aligned to the exact same `record_id` indices and reusing the `500 Hz`-extracted concepts (`--reuse-concepts-from`).
   - Evaluate zero-shot (Age/Sex + `500 Hz` concept fidelity & GT interventions) across all `117,857` clean adult OOD ECGs (**Georgia `8,770`**, **Chapman-Shaoxing `29,336`**, **CODE-15% `79,751`**).
5. **Interactive PTB-XL Showcase Explorer (`explorer/`)**:
   - FastAPI + vendored D3 v7 web UI supporting dual-rate `100 Hz` and `500 Hz` models (`GET /health` reports both caches, `/infer` & `/intervene` route dynamically by `model.input_sr`), PTB-XL Fold 10 + OOD cohort switcher, `rich` / `minimal_subset` / `minimal` concept-set selector, **Best Models by Task** (`Both`, `Age`, `Sex` quick-pick strip in Workspace + overview cards in Benchmarks & Attributions), live concept interventions on predicted Age & Sex, benchmark panels (with `100 Hz` vs `500 Hz` filter), Docker Compose (CPU & GPU, `GET /health`), and a zero-cold-start static Vercel bundle (`explorer/build_vercel.py` -> `explorer/vercel/`, `< 50 MB`, `?api=` live backend passthrough) bundling `~48` curated ECGs (`100 Hz` display waveforms + precomputed `100 Hz` and `500 Hz` predictions) with exact `CBM` task weights and per-record `CEM` `(c+_k, c-_k)` embeddings for identical in-browser interventions.

---

## Concept Schema

All three schemas slice from a unified `42`-feature canonical vector (`38` `rich` fields + `PR_present`, `QRS_present`, `ST_present`, `QT_present`) using mask-aware representation (`mask m_j in {0, 1}`): when a wave is absent (`*_present == 0`) or delineation fails, dependent continuous features have `m_j = 0` and are zero-filled after standardization. `ConceptNormalizer` fits robust `[q_01, q_99]` clipping statistics `(mean, std)` exclusively on `train` observed (`m_j == 1`) entries, transforms inputs linearly `(x - mean) / std` clipped only at `±clip_z` (`±5.0`, without hard-clipping inputs at train `[q_01, q_99]`), and persists stats in checkpoints.

### 1. `minimal` Schema (`12` concepts — `ecg-heartbeat-cbm`-aligned)

| # | Name | Type / Units | Clamp / Domain | Reference & Definition |
|---:|---|---|---|---|
| 0 | `P_present` | fraction `[0, 1]` | `[0, 1]` | Beat-level fraction with P-wave detected on Lead II / V2 |
| 1 | `Q_present` | fraction `[0, 1]` | `[0, 1]` | Beat-level fraction with pre-R negative Q deflection on Lead II |
| 2 | `R_present` | fraction `[0, 1]` | `[0, 1]` | Beat-level fraction with consensus QRS R-peak |
| 3 | `S_present` | fraction `[0, 1]` | `[0, 1]` | Beat-level fraction with post-R negative S deflection on Lead II |
| 4 | `T_present` | fraction `[0, 1]` | `[0, 1]` | Beat-level fraction with T-wave detected on Lead II / V5 |
| 5 | `U_present` | fraction `[0, 1]` | `[0, 1]` | Beat-level fraction with precordial V2/V3 U-wave post-T-offset |
| 6 | `PR_present` | fraction `[0, 1]` | `[0, 1]` | Beat-level fraction with valid `P_onset` and `QRS_onset` |
| 7 | `QRS_present` | fraction `[0, 1]` | `[0, 1]` | Beat-level fraction with valid `QRS_onset` and `QRS_offset` |
| 8 | `ST_present` | fraction `[0, 1]` | `[0, 1]` | Beat-level fraction with valid `QRS_offset` and `T_onset` |
| 9 | `QT_present` | fraction `[0, 1]` | `[0, 1]` | Beat-level fraction with valid `QRS_onset` and `T_offset` |
| 10 | `HR_bpm` | `bpm` | `[35, 180]` | `60 / median(RR_s)` from multi-lead consensus R-peaks |
| 11 | `QTc_Fridericia` | `ms` | `[300, 600]` | `QT_ms / (RR_s ** (1/3))` |

### 2. `minimal_subset` Schema (`12` concepts — strict subset of `rich`)

| # | Name | Type / Units | Clamp / Domain | Reference & Definition |
|---:|---|---|---|---|
| 0–5 | `P_present, Q_present, R_present, S_present, T_present, U_present` | fraction `[0, 1]` | `[0, 1]` | Beat-level wave presence fractions (identical to `rich` Group 1) |
| 6 | `PR_dur` | `ms` | `[80, 360]` | `QRS_onset - P_onset` |
| 7 | `QRS_dur` | `ms` | `[50, 220]` | `QRS_offset - QRS_onset` |
| 8 | `ST_dur` | `ms` | `[30, 220]` | `T_onset - QRS_offset` |
| 9 | `QT_dur` | `ms` | `[240, 620]` | `T_offset - QRS_onset` |
| 10 | `HR_bpm` | `bpm` | `[35, 180]` | `60 / median(RR_s)` |
| 11 | `QTc_Fridericia` | `ms` | `[300, 600]` | `QT_ms / (RR_s ** (1/3))` |

### 3. `rich` Schema (`38` concepts across `7` physiological groups)

| Group | # | Concept | Units | Clamp | Reference Lead & Measurement |
|---|---:|---|---|---|---|
| 1. Wave Presence (`6`) | 0–5 | `P_present, Q_present, R_present, S_present, T_present, U_present` | fraction `[0, 1]` | `[0, 1]` | Beat-level fraction across detected beats (Lead II / V2–V3 consensus) |
| 2. Wave Durations (`6`) | 6 | `P_dur` | `ms` | `[40, 200]` | `P_offset - P_onset` (Lead II / V2 consensus) |
| | 7 | `Q_dur` | `ms` | `[10, 100]` | Lead II Q-wave duration (`QRS_onset` to Q-end) |
| | 8 | `R_dur` | `ms` | `[20, 140]` | Lead II R-wave half/base width |
| | 9 | `S_dur` | `ms` | `[15, 140]` | Lead II S-wave duration |
| | 10 | `T_dur` | `ms` | `[80, 320]` | `T_offset - T_onset` |
| | 11 | `U_dur` | `ms` | `[40, 220]` | Precordial V2/V3 U-wave onset to offset |
| 3. Intervals (`6`) | 12 | `PR_dur` | `ms` | `[80, 360]` | `QRS_onset - P_onset` |
| | 13 | `QRS_dur` | `ms` | `[50, 220]` | `QRS_offset - QRS_onset` |
| | 14 | `ST_dur` | `ms` | `[30, 220]` | `T_onset - QRS_offset` |
| | 15 | `QT_dur` | `ms` | `[240, 620]` | `T_offset - QRS_onset` |
| | 16 | `QTc_Bazett` | `ms` | `[300, 620]` | `QT_ms / sqrt(RR_s)` |
| | 17 | `QTc_Fridericia` | `ms` | `[300, 600]` | `QT_ms / (RR_s ** (1/3))` |
| 4. Lead-II + U Amplitudes (`6`) | 18 | `P_amp_II` | `mV` | `[-0.5, 0.8]` | Lead II TP-baseline P-peak |
| | 19 | `Q_amp_II` | `mV` | `[-1.5, 0.0]` | Lead II TP-baseline negative Q deflection |
| | 20 | `R_amp_II` | `mV` | `[0.0, 4.0]` | Lead II TP-baseline positive R-peak |
| | 21 | `S_amp_II` | `mV` | `[-3.0, 0.0]` | Lead II TP-baseline negative S deflection |
| | 22 | `T_amp_II` | `mV` | `[-1.5, 2.0]` | Lead II TP-baseline signed T-peak |
| | 23 | `U_amp_V2V3` | `mV` | `[-0.3, 0.6]` | Precordial V2/V3 consensus U-peak |
| 5. Precordial Voltages (`6`) | 24 | `R_amp_V5` | `mV` | `[0.0, 5.0]` | Lead V5 TP-baseline R-peak |
| | 25 | `S_amp_V1` | `mV` | `[-4.0, 0.0]` | Lead V1 TP-baseline signed S-trough |
| | 26 | `Sokolow_Lyon` | `mV` | `[0.0, 7.0]` | `abs(S_amp_V1) + max(R_amp_V5, R_amp_V6)` |
| | 27 | `Cornell_voltage` | `mV` | `[0.0, 6.0]` | `R_amp_aVL + abs(S_amp_V3)` |
| | 28 | `T_amp_V2` | `mV` | `[-1.5, 2.5]` | Lead V2 TP-baseline signed T-peak |
| | 29 | `T_amp_V5` | `mV` | `[-1.5, 2.0]` | Lead V5 TP-baseline signed T-peak |
| 6. Axes & Repolarization (`5`) | 30 | `QRS_axis_deg` | `deg` | `[-180, 180]` | Frontal-plane mean QRS axis (periodic angular loss $1 - \cos \Delta\theta$) |
| | 31 | `T_axis_deg` | `deg` | `[-180, 180]` | Frontal-plane T-wave axis (periodic angular loss $1 - \cos \Delta\theta$) |
| | 32 | `QRS_T_angle_deg` | `deg` | `[0, 180]` | Minimal frontal-plane angle `|QRS_axis - T_axis|` |
| | 33 | `ST_dev_ant` | `mV` | `[-0.8, 1.0]` | Signed J+60 ms TP-baseline elevation on V2/V3 |
| | 34 | `T_symmetry` | `ratio` | `[0.1, 5.0]` | `(T_offset - T_peak) / (T_peak - T_onset)` |
| 7. Rhythm & HRV (`3`) | 35 | `HR_bpm` | `bpm` | `[35, 180]` | `60 / median(RR_s)` |
| | 36 | `RR_std_ms` | `ms` | `[0, 300]` | Standard deviation of beat-to-beat RR intervals |
| | 37 | `RMSSD_ms` | `ms` | `[0, 300]` | Root mean square of successive RR differences |

### Physiological Intervention Coupling (`preserve_coupling=True`)

- Setting `P_present = 0` masks/zeros `P_dur`, `P_amp_II`, and `PR_dur` (and `PR_present = 0`).
- Setting `Q_present = 0`, `R_present = 0`, `S_present = 0`, `T_present = 0`, `U_present = 0`, or `QRS_present = 0` masks/zeros the corresponding wave/interval durations, amplitudes, axes/angles, and voltages (`ST_present`/`QT_present`/`QTc_*` when `QRS` or `T` is ablated).
- Modifying `HR_bpm` or `QT_dur` consistently updates `QTc_Fridericia` / `QTc_Bazett` unless those QTc concepts are explicitly pinned by the user.

---

## Architecture / Schema

```mermaid
flowchart LR
    subgraph Data["ecg-data-repo (Read-Only)"]
        PTB["PTB-XL (folds 1-8 / 9 / 10)\n20,481 adult records @ 500 Hz\n+ Zenodo 7610236 Segs"]
        OOD["Combined OOD (0_clean)\nGeorgia 8,770 | Chapman 29,336\nCODE-15% 79,751 @ 500 Hz"]
    end

    subgraph Concepts["500 Hz Extraction & Audit"]
        EXT["NeuroKit2 DWT + Consensus\n42-Feature Canonical Vector\n-> minimal / minimal_subset / rich"]
        AUD["Zenodo 7610236 Audit\n+ Voltage/Axis/HRV Sanity"]
        CACHE["HDF5 Caches (100 Hz & 500 Hz)\nCalibrated Physical mV\nTrain-Only ConceptNormalizer"]
    end

    subgraph Models["Model Families (6)"]
        ENC["TemporalEncoder1D(input_sr=100|500)\n(12, 1000) / (12, 5000) -> z in R^512\n(No Per-Record Z-Norm)"]
        BOT["cbm_independent | cbm_sequential | cbm_joint\ncem (continuous) | multitask | blackbox\nHeteroscedastic + MC-Dropout"]
        HEAD["Configurable Task Heads\n--task age | sex | both\n(+ optional --age-bins)"]
    end

    subgraph EvalUI["Evaluation & PTB-XL Showcase"]
        EVAL["PTB-XL Fold-10 + Full OOD Eval\nMAE / Δ_age / AUROC / Interventions\nOIS / Excess Leakage / Embed Probe"]
        EXP["Interactive Explorer\nFastAPI + Vendored D3 v7\nDocker + Static Vercel (<50 MB)"]
    end

    PTB --> EXT --> CACHE
    PTB --> AUD
    EXT --> AUD
    OOD --> EXT
    CACHE --> ENC --> BOT --> HEAD --> EVAL & EXP
```

- **Signal Preprocessing**: Raw waveforms are sanitized (isolated NaN/Inf interpolation), DC-offset / baseline-wander filtered (`0.5–40 Hz` zero-phase Butterworth bandpass), notch-denoised (`50/60 Hz`), Savitzky-Golay smoothed (`~14 ms` window), and stored either at native `500 Hz` `(12, 5000)` or polyphase-resampled `500 Hz -> 100 Hz` `(12, 1000)` in **calibrated physical millivolts** (PTB-XL matches `combined/preprocessing.py` so PTB-XL and OOD shards share identical signal physics without per-record amplitude normalization).

---

## Plan

1. **Setup & Configs (`T1`)**: Create project-local `.venv`, `requirements.txt`, `explorer/requirements-explorer.txt`, `.gitignore`, `src/__init__.py`, YAML configs (`configs/ptbxl_rich.yaml`, `configs/ptbxl_minimal.yaml`, `configs/ptbxl_minimal_subset.yaml`, `configs/dev.yaml`), and initial `README.md`.
2. **Concept Schema, Targets & Tests (`T2`)**: Implement `src/concepts/schema.py` (`42`-feature canonical vector sliced into `minimal` 12, `minimal_subset` 12, and `rich` 38 schemas, `ConceptNormalizer`), `src/concepts/interventions.py` (mask-aware overrides + physiological coupling), `src/utils.py` (seeding, harmonized `sex_is_male` / age-decade bins, bootstrap CIs), and `tests/test_schema.py`.
3. **Concept Extractor & Zenodo Audit (`T3`)**: Implement `src/concepts/extractor.py` (`500 Hz` NeuroKit2 multi-lead DWT + beat-level presence fractions + TP-baseline voltages/axes/HRV) and `src/concepts/validate_zenodo.py` (Zenodo 7610236 benchmark on overlapping wave/interval concepts + physiological sanity & missingness audit for voltages/axes/U/HRV).
4. **Data Bridge, Cache Builder & Datasets (`T4`)**: Implement `src/data/repo_bridge.py` (read-only `../ecg-data-repo` PTB-XL + Combined OOD Georgia/Chapman/CODE-15%), `src/data/build_cache.py` (`--preset dev|full`), `src/data/datasets.py`, and `tests/test_data.py`.
5. **Models, Losses & Unit Tests (`T5`)**: Implement `src/models/encoder.py`, `src/models/cbm.py` (`cbm_detached`, `cbm_joint`, continuous `cem`, `multitask`, `blackbox`), `src/models/losses.py` (soft BCE presence + masked heteroscedastic continuous + periodic angular `1 - cos Δθ` + standardized age Huber/NLL + sex BCE + optional age-bin CE), and `tests/test_models.py`.
6. **Training CLI (`T6`)**: Implement `src/train.py` supporting `--task age|sex|both`, `--age-bins`, `--concept-set minimal|minimal_subset|rich`, 2-stage sequential `cbm_detached`, BF16/TF32, early stopping, and dev smoke run.
7. **Evaluation, Interventions, Leakage & OOD (`T7`)**: Implement `src/evaluate.py`, `src/eval_ood.py`, and `tests/test_eval.py` (uncertainty decomposition, test-time interventions, counterfactual sensitivity, Excess Leakage `Δ`, Concept OIS, Embedding Residual Probe, superclass-stratified `Δ_age`, and full `117,857`-record OOD evaluation).
8. **Experiment Orchestrator & Publication Plots (`T8`)**: Implement `experiments/run_all.sh` (`19`-run focused matrix on `2× RTX A6000`), `experiments/collect_results.py`, and `src/visualize.py`.
9. **Full PTB-XL + Zero-Shot OOD Benchmark Execution (`T9`)**: Build full PTB-XL (`20,481`) + OOD (`117,857`) caches, run the `19`-run focused matrix on `2× RTX A6000`, evaluate PTB-XL Fold 10 and full zero-shot OOD cohorts, and record results in `.agents/evidence.md` and `README.md`.
10. **Interactive FastAPI + D3 v7 Explorer (`T10`)**: Build `explorer/{app.py,index.html,run.sh,static/}` with PTB-XL Fold 10 + OOD switcher, `rich` / `minimal_subset` / `minimal` selector, live concept interventions on Age & Sex, and benchmark panels.
11. **Docker & Static Vercel Packaging (`T11`)**: Add `GET /health`, `explorer/{Dockerfile,Dockerfile.dockerignore,docker-compose.yml,docker-compose.gpu.yml,.env.example}`, and `explorer/build_vercel.py` -> `explorer/vercel/` (`~48` curated ECGs with `CBM+CEM` JS interventions, `< 50 MB`, `?api=` live passthrough), verify full test suite, and sync `README.md`.
12. **Explorer Best Models by Task (`T12`)**: Expose `best_models` on `GET /datasets` and `bundle.json` across `both`, `age`, and `sex`, and surface quick-pick task pills in the Workspace alongside summary cards in the Benchmarks tab.
13. **Post-Review Bug Fixes & Parity Hardening (`T13`)**: Bernoulli aleatoric variance (`#1`, `#8`), in-place Explorer sliders (`#2`), static intervention mask/std parity (`#3`), `compute_best_models` safe formatting (`#4`), live/static CEM & baseline parity (`#5`, `#6`), eval angle wrap & normalizer reuse (`#7`, `#9`), Benchmarks chart fixes (`#10`), and script/hygiene hardening (`#13`–`#18`).
14. **Native `500 Hz` Encoder, Cache & Suite Runner (`T14`)**: Add `TemporalEncoder1D(input_sr=500)`, `500 Hz` aligned cache reuse (`--sampling-rate 500 --reuse-concepts-from`), `500 Hz` configs, `experiments/run_500hz.sh`, comparison plot, and `dev_500hz` smoke verification.
15. **Full `500 Hz` Benchmark Execution (`T15`)**: Build `data/cache/full_500hz`, run the focused 8-run `500 Hz` suite on `2× RTX A6000` with Fold-10 & full `117,857` OOD evaluation, update `summary.{json,md}` (`27` runs) & `assets/comparison_100hz_vs_500hz.png`.
16. **Dual-Rate Explorer & Vercel Packaging (`T16`)**: Add `500 Hz` inference/intervention routing to `explorer/app.py`, `explorer/build_vercel.py` (`< 50 MB` keeping `100 Hz` display waveforms), Explorer UI badges/SR filter, regression tests, and `README.md` sync.
17. **Comprehensive Overview Figures & Tables (`T17`)**: Expand `collect_results.py` to 9 Markdown tables + cohort demographics metadata and `src/visualize.py` to 12 300-DPI figures (`assets/`).
18. **Core ML, Data, Eval & Pipeline Hardening (`T18`)**: Upgrade circular `(sin θ, cos θ)` frontal axes, circular MC stats, `ConceptNormalizer` non-clipping `transform`, non-degenerate `R_present` + single-lead-consistent `extractor.py`, `interventions.py` coupling, sample-weighted losses, unobserved-slot gradient isolation, `input_sr` validation, patient-grouped leakage CV, and `visualize.py` / `run_*.sh` safety.
19. **Explorer Security, Parity, Packaging & Unit Tests (`T19`)**: Lock down `_get_dataset` whitelist, `?api=` origin / DOM escaping, `n_mc` bounds, CORS, non-finite overrides, HDF5 `lifespan` cleanup, `blackbox` & `Apply GT` UI fixes, strict `_detect_cache_dir_500hz`, `vercel.json` immutable rule order, `dev` smoke rebuild, and expanded `tests/`.
20. **Full `v0.5` Cache Rebuild, Zenodo Audit & 27-Run Retrain (`T20`)**: Run `validate_zenodo`, rebuild `data/cache/full/` & `full_500hz/`, and retrain + evaluate all `19` (`100 Hz`) + `8` (`500 Hz`) models cleanly.
21. **Final `v0.5` Verification, Static Vercel Bundle & Docs Sync (`T21`)**: Rebuild `explorer/vercel/` (`< 50 MB`), verify live-vs-static parity across `100 Hz` & `500 Hz` + circular angles, pass full `unittest` suite, visually inspect `assets/`, and synchronize `README.md`.
22. **Concept–Task Relationship Analysis (`T22`)**: Add `src/concept_relationships.py` computing univariate/partial/circular Age & Sex associations across PTB-XL & OOD cohorts, Age×Sex decade trajectories & interaction slopes, multivariate Ridge/LogReg physiological group & Leave-One-Group-Out (LOGO) predictive power, 38×38 concept collinearity, and model-learned vs empirical alignment -> `experiments/results/concept_task_relationships.{json,md}`, 3 new 300-DPI figures (`assets/`), interactive Explorer Section `05`, `tests/test_relationships.py`, static Vercel rebuild (`< 50 MB`), and synced docs.
23. **Predefined Counterfactual Steering (`T23`)**: Add `src/concepts/counterfactuals.py` (`solve_counterfactual` + `COUNTERFACTUAL_PRESETS`), `POST /counterfactual` in `explorer/app.py`, mirrored `solveCounterfactualJS` in `explorer/static/main.js`, one-click preset buttons + banner in Explorer Section `03`, `tests/test_counterfactuals.py`, `explorer/vercel/` rebuild (`< 50 MB`), and synced docs.
24. **Precalculated Explorer Store, Sharded Static Lazy Loading & Zero-PyTorch Deployment (`T24`)**: Optimize `explorer/build_vercel.py` with batched GPU inference and precalculated counterfactual presets, shard `explorer/vercel/static/` (`manifest.json`, `benchmarks.json`, `records/<ds>/<idx>.json`), export a gzipped snapshot under `explorer/precalc/`, add `ECG_EXPLORER_MODE=precalc` pure-NumPy mode + live response LRU caches to `explorer/app.py`, add `Dockerfile.precalc` / `docker-compose.precalc.yml` / `requirements-precalc.txt` / `./explorer/run.sh --precalc`, and verify zero-PyTorch parity tests.
25. **Independent CBM (`cbm_independent`) Training Procedure, 6-Run Benchmark Suite & Explorer Comparison (`T25`)**: Implement Koh et al. (2020) Independent CBM (`cbm_independent`, Stage 1 `ConceptLoss` + Stage 2 `TaskHead` trained strictly on ground-truth standardized concepts `b["concepts_norm"]`, supporting `--init-stage1-from` checkpoint reuse from matched `cbm_sequential` runs), train/evaluate `6` matched runs (`rich_both`, `minimal_subset_both`, `minimal_both`, `rich_age`, `rich_sex`, `rich_both_500hz`) expanding the matrix to `33` runs (`24` @ `100 Hz` + `9` @ `500 Hz`), add **Table 9: CBM Training Procedures Comparison (Independent vs. Sequential vs. Joint)** + plots + weight cosine pairs, and surface all 6 model families and all 3 CBM training procedures across the Explorer backend, `--reuse-precalc` builder, `explorer/precalc/`, `explorer/vercel/`, and UI.
26. **Rename `cbm_detached` -> `cbm_sequential` & Upgrade Section `04` Architectural Comparison Table (`T26`)**: Rename the 2-stage Sequential CBM model identifier across `src/`, `configs/`, `experiments/`, `explorer/`, `tests/`, `README.md`, and `.agents/` to `cbm_sequential` (maintaining backward-compatible `"cbm_detached"` alias normalization via `normalize_model_type`), migrate existing checkpoints and run JSONs in-place without retraining, regenerate `experiments/results/` & `assets/`, upgrade Explorer Section `04` into a data-backed **6-Family Architectural Comparison & Intervention Mechanics** table (`33` runs / `rich · 500 Hz` metrics, leakage badges, live active-row highlight), rebuild `explorer/precalc/` & `explorer/vercel/`, and pass full verification.
27. **Explorer Overview Tab & Progressive Disclosure Declutter (`T27`)**: Add a calm **Overview** landing tab (`#tab-overview`) highlighting **Main Findings** and **What You Can Do** with one-click deep-link jump actions across Workspace, Benchmarks, and Architecture; declutter Workspace via collapsible `<details>` drawers (`Best Models` & `Browse & Filter Records`), a slim 1-line active-family strip, and smart default collapsing of secondary `rich` concept groups (`1`, `2`, `3`, `7`) alongside `Expand All / Collapse All`; collapse the Zenodo audit drawer in Benchmarks; rebuild `explorer/vercel/` and verify full test suite & doc sync.

---

## Out of scope

- No `pyproject.toml` or PyPI distribution packaging.
- No modifications to sibling `../ecg-data-repo` or `../ecg-heartbeat-cbm`.
- No training or fine-tuning on MIMIC-IV-ECG, Georgia, Chapman-Shaoxing, or CODE-15% (Georgia, Chapman-Shaoxing, and CODE-15% are strictly zero-shot OOD evaluation; MIMIC-IV-ECG lacks age/sex in `ecg-data-repo`).
- No Jupyter showcase notebook (`cbm_inference.ipynb`) or generative ECG waveform synthesis unless added via a future spec bump.
- No clinical diagnostic, medical-device, or regulatory approval claims.

---

## Acceptance

- **AC-1 (Zero Leakage & Harmonized Targets)**: PTB-XL splits follow `strat_fold 1–8 / 9 / 10` (`20,481` valid adult `severity <= 2` and `err_longitudinal_demo_conflict == 0` records; `18 <= age <= 89`, `age == 300` excluded); `sex_is_male` maps `PTB-XL sex 0->1, 1->0` and `Georgia/Chapman/CODE-15%` identically; `ConceptNormalizer` is fit strictly on `train`.
- **AC-2 (Tri-Schema Concepts & Zenodo Audit)**: `minimal` (`12`), `minimal_subset` (`12`, strict subset of `rich`), and `rich` (`38`) slice cleanly from the `42`-feature extractor with mask-aware standardization and physiological coupling; Zenodo 7610236 benchmark reports presence F1, interval MAE (`ms`), and Pearson `r` on overlapping concepts alongside physiological sanity audits in `runs/validation/zenodo_extractor_audit/`.
- **AC-3 (Configurable Tasks)**: `src/train.py` and `src/evaluate.py` support `--task age`, `--task sex`, and `--task both` (plus `--age-bins`) across `minimal`, `minimal_subset`, and `rich`, logging standardized-loss-trained continuous age metrics (`MAE`, `R²`, `r`, superclass-stratified `Δ_age`) and sex metrics (`AUROC`, `Acc`, `F1`, `ECE`).
- **AC-4 (6-Family Benchmark, Interventions & Leakage)**: The `33`-run focused matrix (`24` @ `100 Hz` + `9` @ `500 Hz`) benchmarks all 6 model families (`cbm_independent` 2-stage GT-trained, `cbm_sequential` 2-stage Sequential [legacy alias `cbm_detached`], `cbm_joint`, continuous `cem`, `multitask`, `blackbox`) on PTB-XL Fold 10 with aleatoric/epistemic uncertainty, test-time concept intervention curves, counterfactual sensitivity, Excess Leakage `Δ`, patient-grouped Concept OIS, and Embedding Residual Probe.
- **AC-5 (Full Zero-Shot OOD Validation)**: PTB-XL-trained models evaluate zero-shot (Age/Sex + `500 Hz` concept fidelity & GT interventions) across all `117,857` clean adult OOD records: Georgia (`8,770`), Chapman-Shaoxing (`29,336`), and CODE-15% (`79,751`).
- **AC-6 (Interactive Explorer & Packaging)**: FastAPI + D3 v7 Explorer supports dual-rate `100 Hz` + `500 Hz` routing (plus zero-PyTorch `ECG_EXPLORER_MODE=precalc` backed by gzipped `explorer/precalc/`), PTB-XL Fold 10 + OOD inspection, `rich`/`minimal_subset`/`minimal` toggle, 6-family (`cbm_independent`, `cbm_sequential`, `cbm_joint`, `cem`, `multitask`, `blackbox`) Best Models by Task quick-picks, live & precalculated Age & Sex concept interventions, predefined counterfactual steering (`POST /counterfactual` + static JS parity), Architecture & Training Procedures Sections (`00`–`05` + **6-Family Architectural Comparison & Intervention Mechanics** table + Independent/Sequential/Joint comparison & Zenodo Audit; hardened against path traversal, DOM XSS, and DoS); Docker Compose (`Dockerfile` + lightweight zero-PyTorch `Dockerfile.precalc` / `docker-compose.precalc.yml`) and sharded static `explorer/vercel/` (`manifest.json`, `benchmarks.json`, `records/<ds>/<idx>.json`, `~48` curated records across `33` models, `< 50 MB`, `?api=` passthrough) build and pass parity checks.
- **AC-7 (Tests & Spec-Coding Hygiene)**: All `unittest` suites under `tests/` pass after final edits, `.agents/evidence.md` contains factual run logs, and `README.md` stays synchronized.

---

## Evidence

See [`tasks.md`](tasks.md) for the ordered task packet and [`evidence.md`](evidence.md) for the pre-merge checklist, recorded runs, and reproducibility log.

---

## Changelog

- **v0.9.2 (`2026-12-17`)**: Added **Overview** landing tab (**What You Can Do** & **Main Study Findings** with one-click jump actions) and progressive-disclosure decluttering (`Best Models` & `Browse/Filter Records` drawers, slim 1-line active-architecture strip, smart default concept-group collapsing with `Expand All / Collapse All`, and collapsible Zenodo audit drawer) in `explorer/` (`T27`).
- **v0.9.1 (`2026-12-17`)**: Renamed `cbm_detached` -> **`cbm_sequential`** across `src/`, `configs/`, `experiments/`, `explorer/`, `tests/`, `README.md`, and `.agents/` with backward-compatible `"cbm_detached"` alias normalization (`normalize_model_type`) and zero-retraining checkpoint migration (`T26`), and upgraded Explorer Section `04` into a scannable **6-Family Architectural Comparison & Intervention Mechanics** table (`33` runs / `rich · 500 Hz` metrics, leakage badges, live active-row highlight).
- **v0.9 (`2026-12-17`)**: Added **Independent CBM (`cbm_independent`)** (`T25`): Koh et al. (2020) Independent two-stage training (Stage 2 trained on ground-truth standardized concepts `b["concepts_norm"]` with `--init-stage1-from` checkpoint reuse from matched `cbm_detached` runs), `6` matched benchmark runs (`33` total = `24` @ `100 Hz` + `9` @ `500 Hz`), Table 10 (`Independent vs. Sequential vs. Joint`), updated `visualize.py` + `concept_relationships.py` weight alignment pairs, incremental `--reuse-precalc` builder, and Explorer 6-family / 3-CBM-procedure UI + `explorer/precalc/` & `explorer/vercel/` updates.
- **v0.8 (`2026-12-16`)**: Added **Precalculated Explorer Store, Sharded Static Lazy Loading & Zero-PyTorch Fast Deployment** (`T24`): batched GPU export + precalculated counterfactual presets in `explorer/build_vercel.py`, sharded `explorer/vercel/static/` (`manifest.json`, `benchmarks.json`, `records/<ds>/<idx>.json`), gzipped `explorer/precalc/` snapshot, pure-NumPy `eval_numpy_head`/`compute_numpy_concept_weights`, `ECG_EXPLORER_MODE=precalc` + live LRU response caches in `explorer/app.py`, lazy record/benchmark loading in `explorer/static/main.js`, and ultra-light `Dockerfile.precalc` / `docker-compose.precalc.yml` / `requirements-precalc.txt` / `./explorer/run.sh --precalc`.
- **v0.7 (`2026-12-16`)**: Added **Predefined Counterfactual Steering** (`T23`): `src/concepts/counterfactuals.py` (`solve_counterfactual`, `COUNTERFACTUAL_PRESETS`: `flip_sex`, `age_younger_15`, `age_older_15`, `age_young_adult`, `age_senior`, `flip_both`), `POST /counterfactual` in `explorer/app.py`, mirrored `solveCounterfactualJS` in `explorer/static/main.js`, one-click counterfactual buttons + result banner in Section `03` of `explorer/index.html`, and `tests/test_counterfactuals.py`.
- **v0.6 (`2026-12-16`)**: Added comprehensive **Concept–Task Relationship Analysis (Age vs. Sex)** (`T22`): `src/concept_relationships.py` emitting `experiments/results/concept_task_relationships.{json,md}` (partial correlations controlling for the other demographic, circular-linear Mardia $R$, cross-cohort OOD sign/effect stability, Sex×Age decade trajectories, 7 physiological group Standalone + LOGO predictive power, 38×38 Spearman collinearity, and model-learned vs empirical physiology alignment), 3 new 300-DPI figures (`concept_task_specificity_map.png`, `concept_cross_cohort_and_trajectories.png`, `concept_model_vs_physiology_alignment.png`), interactive Explorer Section `05` (Live FastAPI + Static Vercel), and `tests/test_relationships.py`.
- **v0.5 (`2026-12-09`)**: Comprehensive codebase hardening & modeling upgrade (`T17`–`T21`): smooth circular `(sin θ, cos θ)` frontal-axis representation & MC uncertainty, non-clipping `ConceptNormalizer.transform`, non-degenerate `R_present` + single-lead-consistent `extractor.py`, complete `interventions.py` coupling, sample-weighted batch losses, unobserved-slot gradient isolation & full-slot `Excess Leakage Δ`, `input_sr` dataset/model validation, patient-grouped leakage CV, 9 overview tables & 12 300-DPI figures, Explorer security & live/static parity fixes, expanded unit tests, and full `27`-run `v0.5` cache rebuild + retrain.
- **v0.4 (`2026-12-07`)**: Added native `500 Hz` `(12, 5000)` input model pipeline (`TemporalEncoder1D(input_sr=500)`, aligned `500 Hz` HDF5 caches reusing `500 Hz` concepts, focused `8`-run `500 Hz` benchmark suite with full OOD validation, `100 Hz` vs `500 Hz` comparison figure, and dual-rate Live Explorer + `< 50 MB` static Vercel integration (`T14`–`T16`)).
- **v0.3 (`2026-12-04`)**: Added Explorer **Best Models by Task** (`both`, `age`, `sex`) resolution on `/datasets` and `bundle.json` with Workspace quick-pick pills and Benchmarks overview cards (`T12`).
- **v0.2 (`2026-12-01`)**: Activated spec; added `minimal_subset` (`12`) strict subset alongside `minimal` (`12`) and `rich` (`38`) sliced from a unified `42`-feature extractor using `[0, 1]` beat-level presence fractions; added non-saturating continuous `CEM`, periodic angular loss for frontal axes, standardized age loss, 2-stage `cbm_detached`, explicit leakage formulas (`Excess Leakage Δ`, `Concept OIS`, `Embedding Residual Probe`), superclass-stratified `Δ_age`, `err_longitudinal_demo_conflict` exclusion, focused `19`-run matrix, full `117,857`-record OOD concept+task evaluation, Zenodo audit scoping, and `~48`-record `CBM+CEM` static Vercel bundle.
- **v0.1 (`2026-11-30`)**: Initial specification created.
