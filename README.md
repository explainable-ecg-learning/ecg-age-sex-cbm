# ECG Age & Sex Concept Bottleneck Models (`ecg-age-sex-cbm`)

Interpretable 12-lead ECG **Age** and **Sex** prediction using Concept Bottleneck Models (CBM), Continuous Concept Embedding Models (CEM), and matched Multi-Task / Black-Box baselines—trained strictly on **PTB-XL** (`strat_fold 1–8 / 9 / 10`) and evaluated zero-shot across **117,857** clean external ECGs (**Georgia 12-Lead ECG**, **Chapman-Shaoxing**, and **CODE-15%**) from [`explainable-ecg-learning/ecg-data-repo`](https://github.com/explainable-ecg-learning/ecg-data-repo).

> **Status**: Complete (`T1`–`T27` done, `v0.9.2`, `40/40` unit tests passing, `33`-run dual-rate `100 Hz` + `500 Hz` PTB-XL Fold-10 + `117,857`-record zero-shot OOD benchmark across `6` model families, `10` benchmark tables in [`experiments/results/summary.md`](experiments/results/summary.md), `7` Concept–Task Relationship tables in [`experiments/results/concept_task_relationships.md`](experiments/results/concept_task_relationships.md), `15` 300-DPI figures in `assets/`, sharded `21.22 MB` Vercel bundle & `3.39 MB` gzipped zero-PyTorch precalc store verified per [`.agents/spec.md`](.agents/spec.md)).

### Key Findings & Storyline

1. **Amplitude Physics & Rich Concepts Drive Linear Interpretability**: Preserving calibrated physical millivolts (`no per-record z-norm`) and expanding from `minimal` (`12`) → `rich` (`38`) drops `cbm_sequential` Fold-10 Age MAE (`13.04 → 10.83 yr`) and lifts Sex AUROC (`0.594 → 0.781`). Concept–Task relationship analysis shows **Age** and **Sex** rely on distinct physiological groups: `4. Lead-II & U Amps` + `6. Axes & Repolarization` drive Age (`R_amp_II`, `T_amp_II`, `QRS_axis_deg`), whereas `5. Precordial Voltages` (`T_amp_V2`, `ST_dev_ant`, `R_amp_V5`) dominate Sex (`0.706` standalone AUROC; removing it causes the largest LOGO drop of `-0.0820`).
2. **Pareto Frontier, CBM Training Procedures & Zero-Leakage Auditing**: Comparing Koh et al. (2020) **Independent** (`cbm_independent`: Stage 2 trained strictly on ground-truth concepts `c_gt`), **Sequential** (`cbm_sequential`: Stage 2 trained on frozen predicted `ĉ`), and **Joint** (`cbm_joint`: end-to-end with `RandInt p=0.25`) reveals a clear mechanistic trade-off: `cbm_independent` achieves the closest linear alignment with GT physiology (`Spearman ρ = 0.900–0.941` vs. GT Age Ridge) and best Oracle `k=K` linear head accuracy (`10.907–10.921 yr / 0.763 AUC`), `cbm_sequential` slightly improves un-intervened `k=0` Fold-10 accuracy by adapting to predicted `ĉ` noise (`10.762 yr / 0.777–0.781 AUC`) at zero leakage, `cbm_joint` reaches black-box accuracy (`7.14 yr`) only via heavy residual leakage (`Excess Δ = +6.72 yr / +0.333 AUROC`), and continuous `CEM` achieves top Pareto accuracy at near-zero Excess Leakage (`-0.037 to -0.004 yr`). Across all `33` models, **`minimal_subset_both_cem_500hz`** wins Fold-10 Age MAE (**`7.035 yr`**, `R² = 0.7182`), Fold-10 Sex AUROC (**`0.9246`**), `0_clean` (`6.880 yr / 0.9355`), and zero-shot OOD Age MAE (**`9.478 yr`** across `117,857` ECGs).
3. **Native `500 Hz` Precision & Biological Consistency**: Raising waveform resolution to `500 Hz` `(12, 5000)` improves Concept Pearson `r` across all `8/8` paired concept-supervised runs while preserving learned attributions (`cbm_sequential` `100` vs. `500 Hz` Cosine `0.921–0.962`; single- vs. multi-task Cosine `0.979–0.990`), and empirical Age/Sex biomarker profiles generalize strongly to Georgia, Chapman-Shaoxing, and CODE-15% (`r = 0.750–0.881`).
4. **Interactive Exploration, Counterfactuals & Static Parity**: Both the live FastAPI backend and `< 50 MB` static Vercel Explorer (`explorer/`) provide real-time causal concept interventions (`Preserve Coupling`, `Apply GT`, `100 Hz` & `500 Hz` routing, `Best Models` quick-picks) and **Auto Counterfactuals** (`Flip Sex`, `Younger −15 yr`, `Older +15 yr`, `Decade → <40`, `Decade → 75+`, `Flip Sex + Shift Age` via `POST /counterfactual` & mirrored static JS solver) alongside interactive Benchmarks (`00`–`05`) covering leakage audits, Zenodo validation, and Age-vs-Sex concept relationships.

---

## Overview & Capabilities

- **Configurable Prediction Tasks (`--task age|sex|both`, optional `--age-bins`)**:
  - **Age**: Continuous ECG-Age regression (`MAE`, `RMSE`, `R²`, `r`, heteroscedastic `±σ`, ECG-age gap `Δ_age = ŷ - y` stratified by PTB-XL diagnostic superclass `NORM`, `MI`, `STTC`, `CD`, `HYP`) plus optional 6-class decade bins (`<40`, `40–49`, `50–59`, `60–69`, `70–79`, `80+`).
  - **Sex**: Binary classification (`sex_is_male`: `1 = Male`, `0 = Female`; PTB-XL `sex 0 -> 1, 1 -> 0`), evaluated with `AUROC`, `Acc`, `F1`, `ECE`, and `Brier`.
  - **Both**: Shared concept bottleneck comparing concept attributions across Age and Sex jointly.
- **Three Heartbeat Concept Bottlenecks (`--concept-set minimal|minimal_subset|rich`)**:
  - Extracted at `500 Hz` via `NeuroKit2` DWT + single-lead-consistent multi-lead consensus (`II, V2, V5` + TP-segment baseline + precordial `V2/V3` U-wave detector + amplitude-thresholded `R_present`) as a unified `42`-feature canonical vector (using beat-level `[0, 1]` presence fractions for `*_present`):
    - **`minimal` (`12`)**: `P/Q/R/S/T/U/PR/QRS/ST/QT_present` + `HR_bpm` + `QTc_Fridericia`.
    - **`minimal_subset` (`12`, strict subset of `rich`)**: `P/Q/R/S/T/U_present` + `PR_dur, QRS_dur, ST_dur, QT_dur` + `HR_bpm` + `QTc_Fridericia`.
    - **`rich` (`38`)**: Wave presence (`6`), wave durations (`6`), intervals (`6`), Lead-II + precordial U amplitudes (`6`), age/sex-sensitive precordial voltages (`6`: `R_amp_V5, S_amp_V1, Sokolow_Lyon, Cornell_voltage, T_amp_V2, T_amp_V5`), frontal axes & repolarization (`5`, unconstrained `(sin θ, cos θ)` circular representation & periodic angular loss `1 - cos Δθ` on `QRS_axis_deg` / `T_axis_deg`), and rhythm/HRV (`3`).
- **Six Controlled Model Families**:
  - `cbm_independent` (2-stage Independent CBM: Stage 1 `ConceptLoss` + frozen Stage 2 linear `TaskHead` trained strictly on ground-truth standardized concepts `c_gt → y`), `cbm_sequential` (2-stage Sequential CBM: frozen Stage 2 trained on predicted `ĉ.detach()`), `cbm_joint` (end-to-end joint concept + task supervision), continuous `cem` (non-saturating continuous & `2π`-periodic angle embedding mixing), `multitask`, and `blackbox`.
  - Unobserved (`mask == 0`) concept slots are gradient-detached (with neutral-prior regularization) during `cbm_joint`/`cem` training, and linear CBM task heads expand frontal angle slots to `(sin θ, cos θ)` (`40` inputs for `rich`, `12` for `minimal`/`minimal_subset`).
  - Preserves calibrated physical millivolts (`100 Hz` `(12, 1000)` and native `500 Hz` `(12, 5000)` via `TemporalEncoder1D(..., input_sr=100|500)`) without per-record amplitude z-normalization so precordial/limb voltages and high-frequency QRS/P/T morphology remain intact.
- **PTB-XL Showcase & Zero-Shot OOD Protocol**:
  - **PTB-XL (Train / Val / Test)**: `20,481` valid adult records (`18 <= age <= 89`, `max_error_severity <= 2`, `err_longitudinal_demo_conflict == 0`) split by `strat_fold` (`train: 16,370`, `val: 2,050`, `test: 2,061`).
  - **Zero-Shot OOD (`117,857` `0_clean` adult records)**: Georgia (`8,770`), Chapman-Shaoxing (`29,336`), and CODE-15% (`79,751`).

---

## Benchmarks & Overview Figures

Full metrics across all **10** overview tables (`Tables 1`–`7`, `8a`, `8b`, `9`; `n = 33` runs, `0_clean` subset, per-run 95% CIs, paired `500 Hz` deltas, leakage/uncertainty calibration, OOD concept transfer, superclass `Δ_age`, and **Independent vs. Sequential vs. Joint CBM** comparison) are archived in [`experiments/results/summary.md`](experiments/results/summary.md).

### 1. Cohort Demographics & Best Models Leaderboard (`138,338` Adult ECGs)

| Cohort / Split | N | Age Mean ± SD (yr) | Median [IQR] | Male (%) | `0_clean` (%) | Role |
|---|---:|---:|---:|---:|---:|---|
| PTB-XL Train (Folds 1–8) | 16,370 | 59.6 ± 16.3 | 61.0 [50–72] | 52.2% | 46.3% | In-Domain Train |
| PTB-XL Val (Fold 9) | 2,050 | 60.0 ± 16.8 | 62.0 [50–73] | 52.6% | 62.0% | Validation / Early Stop |
| PTB-XL Fold-10 Test (`0_clean`: 1,296) | 2,061 | 60.9 ± 16.9 | 63.0 [50–74] | 51.9% | 62.9% | In-Domain Benchmark |
| Georgia 12-Lead ECG | 8,770 | 60.7 ± 15.4 | 62.0 [51–72] | 53.3% | 100.0% | Zero-Shot OOD |
| Chapman-Shaoxing | 29,336 | 57.8 ± 16.4 | 59.0 [47–70] | 53.5% | 100.0% | Zero-Shot OOD |
| CODE-15% | 79,751 | 48.9 ± 19.5 | 48.0 [32–65] | 40.0% | 100.0% | Zero-Shot OOD |
| **Grand Total (PTB-XL + OOD)** | **138,338** | **53.1 ± 18.9** | **54.0 [38–68]** | **45.5%** | **92.5%** | Full Corpus |

![Cohort Demographics Overview](assets/cohort_demographics_overview.png)

| Category | Winner (`run_name`) | SR | Model | Concept Set | Primary Score | Companion Metric |
|---|---|---|---|---|---|---|
| Best Overall Age MAE & Sex AUROC (Fold 10) | `minimal_subset_both_cem_500hz` | `500 Hz` | `cem` | `minimal_subset` | Age **`7.035`** yr · AUC **`0.9246`** | `0_clean` `6.880` / `0.9355` · `r_c=0.801` |
| Best OOD Macro Age MAE (Overall & CEM) | `minimal_subset_both_cem_500hz` | `500 Hz` | `cem` | `minimal_subset` | OOD Age MAE **`9.478`** yr | OOD Sex AUC `0.8575` · `ECE=0.0504` |
| Best OOD Macro Sex AUROC (Overall) | `rich_both_multitask_500hz` | `500 Hz` | `multitask` | `rich` | OOD Sex AUC **`0.8601`** | OOD Age `9.750` yr · Fold-10 `7.402 / 0.9186` |
| Best Strictly Bottlenecked (`cbm_sequential` / `cbm_independent`) | `rich_both_cbm_sequential_500hz` | `500 Hz` | `cbm_sequential` | `rich` | Age **`10.762`** yr · `r_c=0.876` | Sex AUC `0.7773` · (`cbm_independent` GT `ρ=0.941`) |
| Best Single-Task Age / Sex | `rich_age_cem_500hz` / `rich_sex_blackbox` | `500 Hz` / `100 Hz` | `cem` / `blackbox` | `rich` | `7.345` yr / `0.9134` AUC | OOD `10.079` yr / `0.8535` AUC |

### 2. PTB-XL Fold 10 (`n = 2,061`) & Interpretability–Accuracy Frontier — `100 Hz` Suite

| Run | Concept Set | Model | Task | Age MAE ↓ | Age R² ↑ | Sex AUROC ↑ | Sex ECE ↓ | Concept r ↑ | Excess Δ (Age / Sex) | OIS Excess ↓ |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|
| `minimal_both_cbm_independent` | `minimal` (12) | `cbm_independent` | `both` | 13.082 | 0.101 | 0.5968 | 0.0285 | **0.885** | 0.012 / 0.009 | 0.034 |
| `minimal_both_cbm_sequential` | `minimal` (12) | `cbm_sequential` | `both` | 13.040 | 0.106 | 0.5940 | 0.0231 | **0.885** | 0.083 / 0.017 | 0.034 |
| `minimal_both_cbm_joint` | `minimal` (12) | `cbm_joint` | `both` | **7.143** | **0.712** | 0.8945 | 0.1315 | 0.493 | 6.719 / 0.333 | -0.076 |
| `minimal_both_cem` | `minimal` (12) | `cem` | `both` | 7.737 | 0.659 | 0.9043 | 0.0365 | 0.674 | -0.024 / -0.001 | -0.029 |
| `minimal_both_multitask` | `minimal` (12) | `multitask` | `both` | 7.428 | 0.690 | 0.9111 | 0.0775 | 0.742 | — | -0.012 |
| `minimal_subset_both_cbm_independent` | `minimal_subset` (12) | `cbm_independent` | `both` | 12.995 | 0.115 | 0.6263 | 0.0409 | 0.853 | 0.019 / 0.020 | -0.025 |
| `minimal_subset_both_cbm_sequential` | `minimal_subset` (12) | `cbm_sequential` | `both` | 12.712 | 0.153 | 0.6237 | **0.0191** | 0.853 | 0.473 / 0.023 | -0.025 |
| `minimal_subset_both_cbm_joint` | `minimal_subset` (12) | `cbm_joint` | `both` | 7.456 | 0.688 | 0.9030 | 0.0416 | 0.480 | 6.525 / 0.305 | -0.085 |
| `minimal_subset_both_cem` | `minimal_subset` (12) | `cem` | `both` | 7.541 | 0.679 | 0.9114 | 0.0533 | 0.744 | -0.004 / -0.000 | -0.070 |
| `minimal_subset_both_multitask` | `minimal_subset` (12) | `multitask` | `both` | 7.539 | 0.675 | 0.9148 | 0.0570 | 0.709 | — | -0.079 |
| `rich_both_cbm_independent` | `rich` (38) | `cbm_independent` | `both` | 10.941 | 0.368 | 0.7760 | 0.0496 | 0.859 | -0.024 / 0.012 | -0.009 |
| `rich_both_cbm_sequential` | `rich` (38) | `cbm_sequential` | `both` | 10.829 | 0.380 | 0.7806 | 0.0383 | 0.859 | 0.488 / 0.046 | -0.009 |
| `rich_both_cbm_joint` | `rich` (38) | `cbm_joint` | `both` | 8.005 | 0.642 | 0.9102 | 0.0464 | 0.640 | 3.419 / 0.254 | -0.103 |
| `rich_both_cem` | `rich` (38) | `cem` | `both` | 7.550 | 0.682 | 0.9149 | 0.0647 | 0.761 | -0.037 / -0.001 | -0.068 |
| `rich_both_multitask` | `rich` (38) | `multitask` | `both` | 7.508 | 0.686 | **0.9171** | 0.0667 | 0.780 | — | -0.055 |
| `rich_both_blackbox` | `rich` (38) | `blackbox` | `both` | 7.486 | 0.686 | 0.9138 | 0.0545 | — | — | — |
| `rich_age_cbm_independent` | `rich` (38) | `cbm_independent` | `age` | 10.893 | 0.376 | — | — | 0.859 | 0.014 / — | -0.008 |
| `rich_age_cbm_sequential` | `rich` (38) | `cbm_sequential` | `age` | 10.758 | 0.388 | — | — | 0.859 | 0.716 / — | -0.008 |
| `rich_age_cem` | `rich` (38) | `cem` | `age` | 7.481 | 0.683 | — | — | 0.789 | -0.033 / — | -0.044 |
| `rich_age_blackbox` | `rich` (38) | `blackbox` | `age` | 7.772 | 0.658 | — | — | — | — | — |
| `rich_sex_cbm_independent` | `rich` (38) | `cbm_independent` | `sex` | — | — | 0.7745 | 0.0469 | 0.861 | — / 0.012 | -0.008 |
| `rich_sex_cbm_sequential` | `rich` (38) | `cbm_sequential` | `sex` | — | — | 0.7813 | 0.0375 | 0.861 | — / 0.051 | -0.008 |
| `rich_sex_cem` | `rich` (38) | `cem` | `sex` | — | — | 0.9088 | 0.0309 | 0.759 | — / -0.000 | -0.062 |
| `rich_sex_blackbox` | `rich` (38) | `blackbox` | `sex` | — | — | 0.9134 | 0.0516 | — | — | — |

| PTB-XL Fold-10 Benchmark | Interpretability vs. Accuracy Pareto Frontier |
|---|---|
| ![PTB-XL Fold-10 Benchmark](assets/benchmark_ptbxl.png) | ![Pareto Interpretability vs Accuracy](assets/pareto_interpretability_vs_accuracy.png) |

### 3. Zero-Shot External OOD Validation (`117,857` Clean Adult ECGs)

| Run | Georgia (`8,770`) Age MAE / Sex AUC | Chapman (`29,336`) Age MAE / Sex AUC | CODE-15% (`79,751`) Age MAE / Sex AUC | Macro Avg Age MAE ↓ / Sex AUC ↑ |
|---|---|---|---|---|
| `minimal_both_cbm_sequential` | 12.467 / 0.5540 | 13.060 / 0.6134 | 18.360 / 0.6774 | 14.629 / 0.6149 |
| `minimal_both_cem` | 10.471 / 0.7933 | 9.564 / 0.8617 | 10.044 / 0.8190 | 10.026 / 0.8247 |
| `minimal_subset_both_cbm_sequential` | 12.484 / 0.5894 | 12.335 / 0.6336 | 17.576 / 0.6873 | 14.132 / 0.6368 |
| `minimal_subset_both_cem` | 10.563 / 0.7976 | 9.512 / 0.8942 | 9.859 / 0.8665 | 9.978 / 0.8528 |
| `minimal_subset_both_cem_500hz` | 10.329 / 0.8117 | 8.850 / 0.8945 | **9.255** / 0.8662 | **9.478** / 0.8575 |
| `minimal_subset_both_multitask` | 10.429 / 0.8028 | 9.217 / 0.8944 | 9.628 / 0.8559 | 9.758 / 0.8510 |
| `rich_both_cbm_independent` | 11.503 / 0.7188 | 10.923 / 0.8215 | 12.901 / 0.8345 | 11.776 / 0.7916 |
| `rich_both_cbm_sequential` | 11.550 / 0.7170 | 10.811 / 0.8236 | 13.269 / 0.8482 | 11.877 / 0.7963 |
| `rich_both_cbm_joint` | 10.458 / 0.7926 | 9.148 / 0.8891 | 10.457 / 0.8508 | 10.021 / 0.8442 |
| `rich_both_cem` | 10.451 / 0.7944 | 8.940 / 0.8825 | 9.969 / 0.8750 | 9.787 / 0.8506 |
| `rich_both_multitask_500hz` | **9.957 / 0.8138** | **8.761 / 0.9000** | 10.532 / 0.8665 | 9.750 / **0.8601** |
| `rich_both_blackbox` | 10.617 / 0.7912 | 9.314 / 0.8909 | 9.866 / **0.8806** | 9.933 / 0.8542 |
| `rich_sex_cem_500hz` *(single-task)* | — / 0.8038 | — / 0.8982 | — / 0.8660 | — / 0.8560 |

> **CODE-15% Amplitude Calibration Note**: Because CODE-15% differs in acquisition gain/baseline characteristics relative to PTB-XL, purely linear bottlenecks over calibrated voltage/amplitude concepts (`cbm_sequential`) experience higher Age MAE on CODE-15% (`12.87–18.36 yr` vs. `10.75–13.06 yr` on Chapman), whereas continuous `CEM`, `multitask`, and `blackbox` representations maintain `9.25–10.53 yr` Age MAE and up to `0.8806` Sex AUROC.

![Zero-Shot OOD Generalization](assets/ood_generalization.png)

![All-Run OOD Cohort Heatmap](assets/ood_cohort_heatmap.png)

### 4. Native `500 Hz` vs. `100 Hz` Comparison & Per-Concept Fidelity (`9` Paired Runs)

Native `500 Hz` models use an `8×` high-resolution 3-layer convolutional stem (`T = 5000 → 625`) before `stage1..4` (`data/cache/full_500hz/` with exact `record_id` and concept-label parity against `data/cache/full/`):

| Model Pair | Task | `100 Hz` PTB-XL Age MAE / Sex AUC / Concept `r` | `500 Hz` PTB-XL Age MAE / Sex AUC / Concept `r` | `100 Hz` OOD Macro Age MAE / Sex AUC | `500 Hz` OOD Macro Age MAE / Sex AUC |
|---|---|---|---|---|---|
| `rich_both_cbm_independent` | `both` | 10.941 / **0.7760** / 0.859 | **10.893** / 0.7731 / **0.876** | 11.776 / **0.7916** | **11.672** / 0.7889 |
| `rich_both_cbm_sequential` | `both` | 10.829 / **0.7806** / 0.859 | **10.762** / 0.7773 / **0.876** | 11.877 / **0.7963** | **11.681** / 0.7893 |
| `rich_both_cbm_joint` | `both` | 8.005 / 0.9102 / 0.640 | **7.524 / 0.9170 / 0.675** | **10.021 / 0.8442** | 11.039 / 0.8268 |
| `rich_both_cem` | `both` | **7.550 / 0.9149** / 0.761 | 7.650 / 0.9137 / **0.792** | 9.787 / 0.8506 | **9.733 / 0.8533** |
| `rich_both_multitask` | `both` | 7.508 / 0.9171 / 0.780 | **7.402 / 0.9186 / 0.799** | **9.687** / 0.8564 | 9.750 / **0.8601** |
| `rich_both_blackbox` | `both` | 7.486 / 0.9138 / — | **7.170 / 0.9171** / — | 9.933 / **0.8542** | **9.661** / 0.8494 |
| `minimal_subset_both_cem` | `both` | 7.541 / 0.9114 / 0.744 | **7.035 / 0.9246 / 0.801** | 9.978 / 0.8528 | **9.478 / 0.8575** |
| `rich_age_cem` | `age` | 7.481 / — / 0.789 | **7.345** / — / **0.791** | **9.991** / — | 10.079 / — |
| `rich_sex_cem` | `sex` | — / **0.9088** / 0.759 | — / 0.9028 / **0.779** | — / 0.8503 | — / **0.8560** |

- **Highlights**: Native `500 Hz` improves Concept Pearson `r` across all **8** paired concept-supervised runs (`+0.002` to `+0.057`), lifts `minimal_subset_both_cem_500hz` to the overall best PTB-XL Fold-10 Age MAE (**`7.035 yr`**, `R² = 0.7182`), Fold-10 Sex AUROC (**`0.9246`**), `0_clean` performance (**`6.880 yr` / `0.9355`**), and zero-shot OOD Age MAE (**`9.478 yr`**), while `rich_both_multitask_500hz` achieves the highest zero-shot OOD Sex AUROC (**`0.8601`** across `117,857` ECGs).

### 4b. CBM Training Procedures Comparison (`cbm_independent` vs. `cbm_sequential` vs. `cbm_joint`)

Reusing the exact frozen Stage-1 `encoder` + `concept_head` checkpoints from `cbm_sequential` (`--init-stage1-from`) isolates the pure effect of Stage-2 supervision on the linear `TaskHead` (Koh et al., 2020):

| Setting (`rich · both`) | Procedure | Stage-2 Target | Fold-10 `k=0` Age MAE / Sex AUC | Oracle `k=K` GT Age MAE / Sex AUC | Excess Δ (Age / Sex) | GT Ridge / Emp. `ρ` (Age / Sex) | OOD Macro Age MAE / Sex AUC |
|---|---|---|---:|---:|---|---:|---|
| `100 Hz` | `cbm_independent` | GT `c_gt` | 10.941 / 0.7760 | **10.921 / 0.7631** | **-0.024 / 0.012** | **0.900 / 0.546** | **11.776** / 0.7916 |
| `100 Hz` | `cbm_sequential` (Sequential) | Predicted `ĉ.detach()` | **10.829 / 0.7806** | 11.323 / 0.7339 | 0.488 / 0.046 | 0.687 / **0.570** | 11.877 / **0.7963** |
| `100 Hz` | `cbm_joint` (Joint + `RandInt`) | Joint `L_t + λL_c` | 8.005 / 0.9102 | 11.422 / 0.6564 | 3.419 / 0.254 | 0.388 / 0.478 | 10.021 / 0.8442 |
| `500 Hz` | `cbm_independent` | GT `c_gt` | 10.893 / 0.7731 | **10.907 / 0.7630** | **0.011 / 0.010** | **0.941 / 0.618** | **11.672** / 0.7889 |
| `500 Hz` | `cbm_sequential` (Sequential) | Predicted `ĉ.detach()` | **10.762 / 0.7773** | 11.306 / 0.7363 | 0.544 / 0.041 | 0.754 / 0.535 | 11.681 / **0.7893** |
| `500 Hz` | `cbm_joint` (Joint + `RandInt`) | Joint `L_t + λL_c` | 7.524 / 0.9170 | 11.477 / 0.6747 | 3.950 / 0.242 | 0.328 / 0.481 | 11.039 / 0.8268 |

- **Key Takeaway**: `cbm_independent` avoids overfitting to Stage-1 encoder errors (delivering the strongest Oracle GT linear head and `ρ = 0.900–0.941` alignment with GT Ridge weights, plus Georgia GT-intervention `11.578 yr / 0.7027 AUC` vs. `12.499 yr / 0.6753 AUC` for Sequential and slightly lower OOD Macro Age MAE `11.672–11.776 yr`). Conversely, `cbm_sequential` calibrates to predicted `ĉ` uncertainty for slightly better un-intervened `k=0` Fold-10 performance (`10.762 vs. 10.893 yr`), while keeping strong weight alignment with `cbm_independent` (`Cos = 0.828–0.879` Age, `0.896–0.904` Sex).

![100 Hz vs 500 Hz Comparison](assets/comparison_100hz_vs_500hz.png)

![38-Concept Per-Concept Fidelity Heatmap](assets/concept_fidelity_heatmap.png)

### 5. Bottleneck Leakage, Uncertainty Calibration, Concept Attributions & OOD Concept Transfer

- **Concept Expressiveness (`cbm_sequential`)**: Expanding from `minimal` (`12`) → `minimal_subset` (`12`) → `rich` (`38`) lowers Fold-10 Age MAE (`13.04 → 12.71 → 10.83 yr` @ `100 Hz`; `10.76 yr` @ `500 Hz`) and raises Sex AUROC (`0.594 → 0.624 → 0.781`, reaching `0.848` zero-shot on CODE-15%). Top counterfactual drivers on `rich_both_cbm_sequential` are `U_dur (-4.72 yr)`, `T_amp_II (-4.47 yr)`, `P_dur (-3.89 yr)`, `PR_dur (+3.69 yr)`, `R_dur (+3.55 yr)` for Age, and `R_amp_II (-0.144)`, `T_amp_V2 (+0.123)`, `U_present (+0.117)`, `T_symmetry (+0.106)`, `R_amp_V5 (+0.095)` for Sex.
- **Leakage vs. Embedding Probe (Patient-Grouped CV)**: End-to-end `minimal_both_cbm_joint` achieves low MAE (`7.14 yr`) via heavy concept leakage (`Excess Δ = +6.72 yr / +0.333 AUROC`, concept `r` drops to `0.493`). Continuous `CEM` matches or beats `blackbox` accuracy with near-zero Excess Leakage (`-0.037 to -0.004 yr`), while the **Embedding Residual Probe** quantifies non-concept predictive capacity in `(c+, c-)` (`age_residual_gain = +0.263` on `rich_both_cem` vs `+0.556` on `minimal_subset_both_cem`; `sex_residual_gain = +0.111` vs `+0.297`).
- **ECG-Age Gap (`Δ_age`)**: Across `rich · both` runs in Table 8b, `NORM` records show positive `Δ_age` in `7` of `10` models (`+1.46` to `+2.84 yr`, exceptions: `-1.89 yr` in `cbm_joint`, `-0.42 yr` in `blackbox_500hz`, `-0.04 yr` in `cem`), whereas `MI` exhibits negative `Δ_age` across `9` of `10` models (`-0.00` to `-5.08 yr`, strongest in `cbm_sequential` at `-4.82` to `-5.08 yr` for `MI` and `-4.92` to `-5.09 yr` for `HYP`).

| Interventions (`rich`) | Age vs. Sex Concept Drivers | Superclass ECG-Age Gap `Δ_age` |
|---|---|---|
| ![Intervention Curves](assets/intervention_curves.png) | ![Age vs Sex Concept Attributions](assets/concept_attributions_age_vs_sex.png) | ![ECG-Age Gap Superclasses](assets/ecg_age_gap_superclasses.png) |

- **Leakage, Calibration & Single- vs. Multi-Task Transfer (`rich · both`)**: Empirical heteroscedastic + MC-Dropout `1σ / 2σ` coverage tracks nominal Gaussian targets (`59.7–69.0%` vs `68.3%`, `92.2–97.3%` vs `95.4%`), uncertainty Error-Detection AUROC reaches `0.666` (Age, `rich_both_cbm_sequential_500hz`) and `0.796` (Sex, `rich_sex_blackbox`; `0.792` in `rich_both_blackbox`), and native `500 Hz` raises zero-shot OOD concept `r_c` across Georgia (`0.831`), Chapman (`0.868`), and CODE-15% (`0.817`, `F1 = 0.906 / 0.931 / 0.944` on `rich_both_cbm_sequential_500hz`).

| Leakage Probes & Uncertainty Calibration | Single- vs. Multi-Task & OOD Concept Transfer |
|---|---|
| ![Leakage and Uncertainty Overview](assets/leakage_and_uncertainty_overview.png) | ![Single vs Multitask and OOD Concepts](assets/single_vs_multitask_and_ood_concepts.png) |

### 6. Concept–Task Relationship Analysis (Age vs. Sex)

Across all `20,481` PTB-XL adults and `117,857` OOD recordings ([`src/concept_relationships.py`](src/concept_relationships.py) → [`experiments/results/concept_task_relationships.md`](experiments/results/concept_task_relationships.md)), partial correlations controlling for the other demographic, circular-linear statistics, decade trajectories, and Leave-One-Group-Out (LOGO) ablations reveal clear task dissociation between ECG-Age and Sex:

- **Distinct Biomarker Roles (`15` Age-Dominant · `5` Sex-Dominant · `2` Shared · `16` Weak/Modest)**:
  - **ECG-Age** is driven most strongly by limb & precordial repolarization/voltage declines and leftward QRS axis rotation (`r(Age | Sex)` on `ptbxl_all`): `R_amp_II` (`-0.355`, `-0.080 mV/10yr`), `T_amp_II` (`-0.350`, `-0.027 mV/10yr`), `QRS_axis_deg` (`-0.323`, `-9.26°/10yr`, Mardia circular `R = 0.352`), `QRS_T_angle_deg` (`+0.290`, `+8.48°/10yr`), `T_amp_V5` (`-0.285`), `Cornell_voltage` (`+0.249`), `T_axis_deg` (`R = 0.247`), and `U_dur` (`-0.214`, `-5.30 ms/10yr`).
  - **Sex (`1 = Male`, `0 = Female`)** is driven primarily by precordial T-wave / ST / QRS voltages: `T_amp_V2` (`Cohen's d = +0.566`, `r(Male | Age) = +0.268`, univariate AUROC `0.6673`), `ST_dev_ant` (`d = +0.357`, `r = +0.170`, AUROC `0.6494`), `Cornell_voltage` (`d = +0.298`, `r = +0.164`), `R_amp_V5` (`d = +0.316`, `r = +0.154`), `R_amp_II` (`d = -0.223`, `r = -0.137`, higher in females), `S_dur` (`d = +0.273`, `r = +0.137`), `U_amp_V2V3` (`d = +0.238`, `r = +0.129`), `Sokolow_Lyon` (`d = +0.225`), and `U_present` (`d = +0.217`).
- **Physiological Group Predictive Power (`Train Folds 1–8 → Fold 10`, Linear Ridge / LogReg)**:
  - **Age**: `4. Lead-II & U Amps` achieves the highest standalone `R² = 0.242` (`MAE = 12.119 yr`), followed closely by `6. Axes & Repolarization` (`R² = 0.235`, `MAE = 12.029 yr`, whose Leave-One-Group-Out removal causes the largest Age error increase of `+0.386 yr` from `10.861 → 11.247 yr`).
  - **Sex**: `5. Precordial Voltages` dominates both standalone (`AUROC = 0.7060` vs. `0.7657` for full `38`; `0.7448` OOD) and unique Leave-One-Group-Out ablation (removing it drops Sex AUROC by `-0.0820` from `0.7657 → 0.6837`), explaining why `minimal` (`0.6005`) and `minimal_subset` (`0.6138`) lag `rich` (`0.7657`) under strictly linear heads.

| Schema / Physiological Group | #C | Standalone Age MAE ↓ / R² ↑ | Standalone Sex AUROC ↑ | LOGO Age MAE ↑ (+ΔMAE) | LOGO Sex AUROC (-ΔAUC) | Standalone OOD Age MAE / Sex AUC |
|---|---:|---|---|---:|---:|---|
| **Full `rich` Schema** | 38 | 10.861 / 0.375 | **0.7657** | — | — | **11.655 / 0.7703** |
| **Schema: `minimal_subset`** | 12 | 12.996 / 0.117 | 0.6138 | — | — | 14.449 / 0.6178 |
| **Schema: `minimal`** | 12 | 12.930 / 0.128 | 0.6005 | — | — | 14.291 / 0.5795 |
| `1. Wave Presence` | 6 | 13.462 / 0.056 | 0.5832 | 10.873 (+0.012) | 0.7638 (-0.0019) | 14.583 / 0.5668 |
| `2. Wave Durations` | 6 | 13.185 / 0.095 | 0.5810 | 11.055 (+0.194) | 0.7635 (-0.0022) | 14.657 / 0.5678 |
| `3. Intervals` | 6 | 13.341 / 0.075 | 0.6014 | 11.017 (+0.156) | 0.7614 (-0.0043) | 14.608 / 0.6156 |
| `4. Lead-II & U Amps` | 6 | 12.119 / **0.242** | 0.5592 | 11.100 (+0.240) | 0.7393 (-0.0264) | 12.905 / 0.5714 |
| `5. Precordial Voltages` | 6 | 12.483 / 0.180 | **0.7060** | 11.015 (+0.155) | **0.6837 (-0.0820)** | 13.574 / **0.7448** |
| `6. Axes & Repolarization` | 5 | **12.029** / 0.235 | 0.6417 | **11.247 (+0.386)** | 0.7511 (-0.0146) | 13.358 / 0.7113 |
| `7. Rhythm & HRV` | 3 | 13.244 / 0.075 | 0.5626 | 11.003 (+0.142) | 0.7632 (-0.0025) | 14.669 / 0.5623 |

- **Cross-Cohort Stability, `Age × Sex` Interactions & Model Alignment**:
  - Top Age (`R_amp_II`, `T_amp_II`, `QRS_axis_deg`, `QRS_T_angle_deg`, `T_amp_V5`, `Cornell_voltage`, `U_dur`, `T_dur`, `P_dur`) and Sex (`T_amp_V2`, `ST_dev_ant`, `R_amp_V5`, `Cornell_voltage`, `T_amp_V5`, `R_amp_II`, `U_amp_V2V3`) biomarkers maintain `4/4` directional sign consistency across PTB-XL Fold-10, Georgia, Chapman (`T_amp_V2 d = +0.962`), and CODE-15% (`ST_dev_ant d = +0.883`), with global 38-concept Age/Sex profile correlations vs. PTB-XL Fold-10 of `r = 0.750 / 0.827` (Georgia), `r = 0.845 / 0.818` (Chapman), and `r = 0.881 / 0.857` (CODE-15%).
  - Strongest `Age × Sex` interactions occur in `T_amp_V2` (Males `-0.050` vs. Females `-0.004 mV/10yr`, `t = -19.41`, `p = 3.45e-83`), `ST_dev_ant` (`t = -16.98`, `p = 3.23e-64`), and `Cornell_voltage` (Females `+0.164` vs. Males `+0.059 mV/10yr`, `t = -16.37`, `p = 7.66e-60`).
  - `rich_both_cbm_independent_500hz` achieves the strongest alignment with GT linear physiology (`Age vs GT Ridge ρ = 0.941`, `Sex vs Empirical r ρ = 0.618`, `Cos = 0.721`), `rich_both_cbm_sequential_500hz` follows closely (`ρ = 0.754 / 0.535`), Independent vs. Sequential weight vectors align strongly (`Cos = 0.879` Age / `0.904` Sex @ `500 Hz`), and `cbm_sequential` learned weight vectors remain highly consistent across single- vs. multi-task (`Cos = 0.990` Age / `0.979` Sex) and `100 Hz` vs. `500 Hz` (`Cos = 0.921` Age / `0.962` Sex).

![Concept-Task Specificity Map](assets/concept_task_specificity_map.png)

| Cross-Cohort Stability & Decade Trajectories | Model Alignment & 38×38 Concept Collinearity |
|---|---|
| ![Cross-Cohort and Trajectories](assets/concept_cross_cohort_and_trajectories.png) | ![Model vs Physiology Alignment](assets/concept_model_vs_physiology_alignment.png) |

---

## Extractor Validation Highlights (`runs/validation/zenodo_extractor_audit/`)

Audited on `500` PTB-XL records (`500 Hz` NeuroKit2 vs. `100 Hz` Zenodo 7610236 Lead II + demographic correlations):
- **`HR_bpm`**: MAE = `0.639 bpm`, Pearson `r = 0.9635`; **`P / QRS / T` presence F1**: `1.000 / 0.992 / 1.000` (with real beat-level `QRS_present`); **`QT_dur`**: `r = 0.5857`; **`PR_dur`**: `r = 0.5118`.
- **Physiological Age & Sex Correlations**: `T_amp_II` (`r_age = -0.431`), `R_amp_II` (`r_age = -0.401`), `QRS_axis_deg` (`r_age = -0.334`), `Cornell_voltage` (`r_age = +0.327`), `QRS_T_angle_deg` (`r_age = +0.305`), `T_amp_V2` (`r_male = +0.310`), and `ST_dev_ant` (`r_male = +0.233`, `r_age = -0.232`).

---

## Quickstart & Interactive Explorer

The FastAPI + vendored D3 v7 Explorer (`explorer/`) brings together every stage of the study across four views:
- **Overview (Landing Guide)**: Summarizes study scale (`138,338 ECGs`, `33` models across `6` families, `38` concepts, `100 & 500 Hz`), **What You Can Do Here** (4 one-click workflow cards launching `Sequential CBM`, `Flip Sex` counterfactuals, the 6-family comparison, and the Biomarker Specificity Map), and **Main Study Findings** (CEM Pareto accuracy, Independent vs. Sequential vs. Joint CBM, Age vs. Sex physiology separation, and native `500 Hz` OOD gains) with direct deep links.
- **Workspace**: Decluttered controls with Dataset / Model / Prev-Next stepper, slim 1-line active-family strip (`Architecture & Training →`), and collapsible drawers for **Quick Picks: Best Models by Task** and **Browse & Filter Records**; view calibrated physical-mV ECGs (`Single Lead` or `12-Lead 4×3`), trigger one-click **Auto Counterfactuals** (`Flip Sex`, `Younger −15 yr`, `Older +15 yr`, `Decade → <40`, `Decade → 75+`, `Flip Sex + Shift Age` with `Max Edits` and `Keep Other Task` controls), and steer **Causal Concept Interventions** (default-focused on the primary amplitude/axis groups for `rich` models with an `Expand All / Collapse All` toggle, `Preserve Coupling`, circular angle sliders, and `Apply GT Concepts`).
- **Benchmarks (`00`–`06`)**: Filterable `33`-run Fold-10 and OOD tables, Best-Models overview cards, interactive intervention curves, superclass `Δ_age` gaps, collapsible Zenodo 7610236 audit drawer (`04`), interactive **Concept–Task Relationships (`05`)** (Age-vs-Sex quadrant scatter, 7-group Predictive Power + LOGO drops, Sex×Age decade trajectories with IQR ribbons, Cross-Cohort Profile Alignment, Model Alignment, and Collinearity), and **Publication Figures Gallery (`06`, 15 300-DPI PNGs + lightbox)**.
- **Architecture & Training (`CBM & CEM`)**: Interactive visual flow diagrams, equations, gradient-isolation notes, side-by-side **6-Family Architectural Comparison & Intervention Mechanics** table (`33`-run `rich · 500 Hz` metrics, leakage badges, steerability & live active-row highlight) with one-click `Load Best →` actions, plus full 4-row training-schedule diagrams (`2-Stage Independent c_gt → y` vs. `2-Stage Sequential ĉ.detach() → y` vs. `1-Stage Joint + RandInt` vs. `Baselines`), `ConceptLoss` / `TaskLoss` breakdowns, and augmentation/split specs.
- **Zero-Cold-Start Sharded Static Vercel & Zero-PyTorch Precalc Mode**: Exports `48` curated ECGs (`100 Hz` display waveforms + precomputed `100/500 Hz` predictions across `33` models + JS CBM/CEM linear heads + precalculated default counterfactuals) into lazy-loaded shards (`explorer/vercel/static/`: `manifest.json` `513.1 KB`, first record `268.3 KB`, plus `15` PNGs in `assets/`, `21.22 MB < 50 MB` total) with `?api=https://...` live-backend passthrough, plus a gzipped `3.39 MB` precalculated store (`explorer/precalc/`) for ultra-fast zero-PyTorch/zero-HDF5 Docker & FastAPI deployment (`ECG_EXPLORER_MODE=precalc`, `./explorer/run.sh --precalc`, `docker-compose.precalc.yml`).

```bash
# 1. Activate environment
source .venv/bin/activate

# 2. Launch Interactive FastAPI + D3 v7 Explorer (http://127.0.0.1:8042)
./explorer/run.sh 8042 127.0.0.1
# Or ultra-fast zero-PyTorch precalculated mode (3.39 MB gzipped snapshot, ~20–42 ms latency)
./explorer/run.sh --precalc 8042 127.0.0.1

# Or via Docker Compose (Full Live CPU/GPU vs. Lightweight Zero-PyTorch Precalc)
cd explorer && cp .env.example .env
docker compose up --build
# GPU: docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
# Zero-PyTorch Precalc: docker compose -f docker-compose.precalc.yml up --build

# Or build sharded static Vercel bundle (21.22 MB < 50 MB) + gzipped precalc store (3.39 MB; use --reuse-precalc for ~3s incremental updates)
.venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --cache-dir-500hz data/cache/full_500hz --runs-dir runs/full --out-dir explorer/vercel --precalc-dir explorer/precalc
# Or unpack directly from committed explorer/precalc/ in < 1s (zero third-party deps; auto-run by explorer/vercel.json with Root Directory = explorer)
(cd explorer && python3 build_vercel_from_precalc.py --precalc-dir precalc --out-dir vercel)

# 3. Re-run 100 Hz (24 runs) or 500 Hz (9 runs) dual-GPU suites, relationship analysis, or unit tests (40 tests)
bash experiments/run_all.sh --full --gpu0 0 --gpu1 1 --workers 16
bash experiments/run_500hz.sh --full --gpu0 0 --gpu1 1 --workers 16
.venv/bin/python -m src.concept_relationships --cache-dir data/cache/full --runs-dir runs/full --out-dir experiments/results
.venv/bin/python -m unittest discover -s tests -v
```

Read-only sibling repositories default to `../ecg-data-repo` (`ECG_DATA_REPO`) and `../ecg-heartbeat-cbm` (`ECG_HEARTBEAT_CBM_REPO`).

---

## Project Layout

```text
.agents/                         # v0.9.2 spec, ordered tasks (T1-T27), evidence & AGENTS rules
assets/                          # 15 publication-grade 300 DPI benchmark, relationship, heatmap, Pareto, leakage & OOD PNGs
configs/                         # dev{_500hz}.yaml, ptbxl_{rich,minimal_subset,minimal}.yaml & *_500hz.yaml
experiments/
  run_all.sh                     # 24-run 100 Hz dual-GPU training + Fold-10 & OOD evaluation orchestrator
  run_500hz.sh                   # Aligned 500 Hz cache builder + 9-run dual-GPU training + Fold-10 & OOD suite
  collect_results.py             # Aggregates eval JSONs + cohort HDF5 demographics into 10 tables in summary.{json,md}
  results/                       # Observed 33-run summary.{json,md} (10 tables) & concept_task_relationships.{json,md} (7 tables)
explorer/
  app.py                         # FastAPI backend (live PyTorch + zero-PyTorch ECG_EXPLORER_MODE=precalc w/ LRU caches)
  index.html                     # Editorial D3 v7 UI (Overview, Workspace, Benchmarks & Relationships + Figures Gallery, and Architecture & Training)
  static/                        # Vendored d3.v7.min.js, styles.css, main.js (sharded lazy loader + static CBM/CEM JS)
  precalc/                       # Gzipped sharded precalculated snapshot (3.39 MB) for fast zero-PyTorch deployment
  run.sh                         # Local Uvicorn launcher ([--precalc] [PORT] [HOST])
  build_vercel.py                # Sharded Vercel + --precalc-dir + --reuse-precalc exporter
  build_vercel_from_precalc.py   # Zero-dependency stdlib unpacker (precalc/*.json.gz -> vercel/ in < 1s for explorer/vercel.json)
  Dockerfile* / docker-compose*.yml / vercel.json / .env.example / requirements-{explorer,precalc}.txt
src/
  __init__.py                    # Package version marker
  utils.py                       # Seeding, sex_is_male harmonization, age bins, ECE, bootstrap CIs
  concepts/                      # schema.py (42->12/12/38), interventions.py, counterfactuals.py, extractor.py, validate_zenodo.py
  concept_relationships.py       # Empirical partial/circular, decade trajectory, LOGO group, collinearity & model-alignment analysis
  data/                          # repo_bridge.py, build_cache.py (--sampling-rate 100|500, --reuse-concepts-from), datasets.py
  models/                        # encoder.py (input_sr 100|500), cbm.py (6 model families w/ circular angle heads), losses.py
  train.py                       # CLI trainer (2-stage cbm_independent/cbm_sequential w/ --init-stage1-from, BF16/TF32, --input-sr)
  evaluate.py                    # Fold-10 metrics, uncertainty, interventions, counterfactuals & patient-grouped leakage probes
  eval_ood.py                    # Zero-shot OOD evaluator (Georgia, Chapman-Shaoxing, CODE-15%)
  visualize.py                   # 300 DPI publication figure generator (15 PNGs in assets/)
tests/                           # test_{counterfactuals,schema,data,models,eval,explorer,extractor,pipeline,relationships}.py (40 tests)
.dockerignore                    # Docker context exclusions
requirements.txt                 # Core PyTorch & ECG dependencies
```

---

## Related Repositories

| Repository | Focus | Explorer Port |
|---|---|---|
| [`explainable-ecg-learning/ecg-data-repo`](https://github.com/explainable-ecg-learning/ecg-data-repo) | Harmonized PTB-XL, Zenodo 7610236, Georgia, Chapman-Shaoxing & CODE-15% datasets and quality audits | — |
| [`explainable-ecg-learning/ecg-heartbeat-cbm`](https://github.com/explainable-ecg-learning/ecg-heartbeat-cbm) | Per-timestamp 100 Hz soft-segmentation & window heartbeat completeness CBM/CEM | `8040` |
| [`explainable-ecg-learning/ecg-age-sex-cbm`](https://github.com/explainable-ecg-learning/ecg-age-sex-cbm) *(this repo)* | 12-lead calibrated-mV ECG Age & Sex CBM/CEM (`100/500 Hz`, 38 concepts) | `8042` |
| [`explainable-ecg-learning/ecg-conditions-cbm`](https://github.com/explainable-ecg-learning/ecg-conditions-cbm) | Multi-label cardiac conditions (`superdiagnostic`/`subdiagnostic`/`rhythm`) CBM/CEM (`100/500 Hz`, 12–87 concepts) | `8044` |

---

## References

- **PTB-XL Dataset**: Wagner et al., *PTB-XL, a large publicly available electrocardiography dataset*, Scientific Data (2020).
- **PTB-XL Soft Segmentations**: Wagner, Mehari et al., [Zenodo 7610236](https://zenodo.org/records/7610236) (U-Net distilled from [KIT-IBT/ECGdeli](https://github.com/KIT-IBT/ECGdeli)).
- **Concept Bottleneck Models**: Koh et al., *Concept Bottleneck Models*, ICML (2020).
- **Concept Embedding Models**: Espinosa Zarlenga et al., *Concept Embedding Models: Beyond the Accuracy-Explainability Trade-Off*, NeurIPS (2022).
- **Harmonized ECG Corpus & Quality Audits**: [`explainable-ecg-learning/ecg-data-repo`](https://github.com/explainable-ecg-learning/ecg-data-repo).
