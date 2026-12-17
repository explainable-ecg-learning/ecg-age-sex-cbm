# ECG-AgeSex-CBM Benchmark Summary (`n = 33` runs from `runs/full`)

## 1. Cohort & Dataset Overview

| Cohort / Split | N | Age Mean ± SD (yr) | Age Median [IQR] | Male (%) | `0_clean` (%) | Role |
|---|---:|---:|---:|---:|---:|---|
| PTB-XL Train (Folds 1–8) | 16,370 | 59.6 ± 16.3 | 61.0 [50–72] | 52.2% | 46.3% | In-Domain Train |
| PTB-XL Val (Fold 9) | 2,050 | 60.0 ± 16.8 | 62.0 [50–73] | 52.6% | 62.0% | Validation / Early Stop |
| PTB-XL Fold-10 Test | 2,061 | 60.9 ± 16.9 | 63.0 [50–74] | 51.9% | 62.9% | In-Domain Benchmark |
| PTB-XL Fold-10 (`0_clean`) | 1,296 | 60.1 ± 16.6 | 62.0 [50–72] | 51.2% | 100.0% | In-Domain Clean Subset |
| Georgia 12-Lead ECG | 8,770 | 60.7 ± 15.4 | 62.0 [51–72] | 53.3% | 100.0% | Zero-Shot OOD |
| Chapman-Shaoxing | 29,336 | 57.8 ± 16.4 | 59.0 [47–70] | 53.5% | 100.0% | Zero-Shot OOD |
| CODE-15% | 79,751 | 48.9 ± 19.5 | 48.0 [32–65] | 40.0% | 100.0% | Zero-Shot OOD |
| Total Zero-Shot OOD | 117,857 | 52.0 ± 19.0 | 53.0 [36–68] | 44.3% | 100.0% | Combined External OOD |
| Grand Total (PTB-XL + OOD) | 138,338 | 53.1 ± 18.9 | 54.0 [38–68] | 45.5% | 92.5% | Full Benchmark Corpus |

## 2. Best Models Leaderboard by Task & Regime

| Category | Task | Criterion | Winner (`run_name`) | SR | Concept Set | Model | Observed Score | Companion Metric |
|---|---|---|---|---|---|---|---|---|
| Best Overall (In-Domain) | `both` | Min Age MAE (Fold 10) | `minimal_subset_both_cem_500hz` | `500 Hz` | `minimal_subset` | `cem` | Age MAE `7.0354` yr | Sex AUC `0.9246` · `r_c=0.801` |
| Best Overall (In-Domain) | `both` | Max Sex AUROC (Fold 10) | `minimal_subset_both_cem_500hz` | `500 Hz` | `minimal_subset` | `cem` | Sex AUROC `0.9246` | Age MAE `7.0354` yr · ECE `0.0504` |
| Best Interpretable (`CEM`) | `both` | Max Sex AUROC (Fold 10) | `minimal_subset_both_cem_500hz` | `500 Hz` | `minimal_subset` | `cem` | Sex AUROC `0.9246` | Age MAE `7.0354` yr · `r_c=0.801` |
| Best Interpretable (`CEM`) | `both` | Min OOD Macro Age MAE | `minimal_subset_both_cem_500hz` | `500 Hz` | `minimal_subset` | `cem` | OOD Age MAE `9.4778` yr | OOD Sex AUC `0.8575` |
| Best Strictly Bottlenecked | `both` | Min Age MAE (`cbm_sequential` / `cbm_independent`) | `rich_both_cbm_sequential_500hz` | `500 Hz` | `rich` | `cbm_sequential` | Age MAE `10.7624` yr | Sex AUC `0.7773` · `r_c=0.876` |
| Best OOD Generalizer (Overall) | `both` | Min OOD Macro Age MAE | `minimal_subset_both_cem_500hz` | `500 Hz` | `minimal_subset` | `cem` | OOD Age MAE `9.4778` yr | OOD Sex AUC `0.8575` |
| Best OOD Generalizer (Overall) | `both` | Max OOD Macro Sex AUROC | `rich_both_multitask_500hz` | `500 Hz` | `rich` | `multitask` | OOD Sex AUROC `0.8601` | OOD Age MAE `9.7498` yr |
| Best Native `500 Hz` (`both`) | `both` | Max Fold-10 Sex AUROC | `minimal_subset_both_cem_500hz` | `500 Hz` | `minimal_subset` | `cem` | Sex AUROC `0.9246` (OOD `0.8575`) | Age MAE `7.0354` · `r_c=0.801` |
| Best Single-Task (`Age`) | `age` | Min Fold-10 Age MAE | `rich_age_cem_500hz` | `500 Hz` | `rich` | `cem` | Age MAE `7.3450` yr | OOD Age MAE `10.0788` yr |
| Best Single-Task (`Sex`) | `sex` | Max Fold-10 Sex AUROC | `rich_sex_blackbox` | `100 Hz` | `rich` | `blackbox` | Sex AUROC `0.9134` | OOD Sex AUC `0.8535` |

## 3. PTB-XL Fold 10 (`n = 2,061`) Performance — All Runs

| Run | Concept Set | Model | SR | Task | Age MAE [95% CI] ↓ | Age RMSE ↓ | Age R² ↑ | Age-Bin Acc ↑ | Sex AUROC [95% CI] ↑ | Sex Acc ↑ | Sex ECE ↓ | Concept `r` ↑ | Excess Δ (Age / Sex) | OIS Excess ↓ |
|---|---|---|---|---|---|---|---|---|---:|---:|---:|---:|---|---:|
| `minimal_both_cbm_independent` | `minimal` | `cbm_independent` | `100 Hz` | `both` | 13.08 [12.72, 13.49] | 16.06 | 0.1010 | 0.2373 | 0.5968 [0.5671, 0.6219] | 0.5653 | 0.0285 | 0.8850 | 0.012 / 0.0094 | 0.0335 |
| `minimal_both_cbm_joint` | `minimal` | `cbm_joint` | `100 Hz` | `both` | 7.14 [6.90, 7.44] | 9.09 | 0.7117 | 0.4454 | 0.8945 [0.8805, 0.9070] | 0.8224 | 0.1315 | 0.4925 | 6.719 / 0.3325 | -0.0760 |
| `minimal_both_cbm_sequential` | `minimal` | `cbm_sequential` | `100 Hz` | `both` | 13.04 [12.68, 13.44] | 16.01 | 0.1061 | 0.2314 | 0.5940 [0.5687, 0.6184] | 0.5677 | 0.0231 | 0.8850 | 0.083 / 0.0173 | 0.0335 |
| `minimal_both_cem` | `minimal` | `cem` | `100 Hz` | `both` | 7.74 [7.43, 8.04] | 9.89 | 0.6592 | 0.4377 | 0.9043 [0.8913, 0.9176] | 0.8248 | 0.0365 | 0.6735 | -0.024 / -0.0006 | -0.0292 |
| `minimal_both_multitask` | `minimal` | `multitask` | `100 Hz` | `both` | 7.43 [7.15, 7.69] | 9.44 | 0.6896 | 0.4362 | 0.9111 [0.8979, 0.9239] | 0.8098 | 0.0775 | 0.7416 | — | -0.0115 |
| `minimal_subset_both_cbm_independent` | `minimal_subset` | `cbm_independent` | `100 Hz` | `both` | 13.00 [12.59, 13.38] | 15.93 | 0.1150 | 0.2329 | 0.6263 [0.6010, 0.6509] | 0.5934 | 0.0409 | 0.8527 | 0.019 / 0.0202 | -0.0248 |
| `minimal_subset_both_cbm_joint` | `minimal_subset` | `cbm_joint` | `100 Hz` | `both` | 7.46 [7.18, 7.69] | 9.46 | 0.6881 | 0.4328 | 0.9030 [0.8875, 0.9155] | 0.8263 | 0.0416 | 0.4795 | 6.525 / 0.3052 | -0.0851 |
| `minimal_subset_both_cbm_sequential` | `minimal_subset` | `cbm_sequential` | `100 Hz` | `both` | 12.71 [12.33, 13.10] | 15.59 | 0.1528 | 0.2455 | 0.6237 [0.5978, 0.6472] | 0.5919 | 0.0191 | 0.8527 | 0.473 / 0.0227 | -0.0248 |
| `minimal_subset_both_cem` | `minimal_subset` | `cem` | `100 Hz` | `both` | 7.54 [7.28, 7.84] | 9.59 | 0.6793 | 0.4386 | 0.9114 [0.8992, 0.9250] | 0.8248 | 0.0533 | 0.7436 | -0.004 / -0.0003 | -0.0696 |
| `minimal_subset_both_cem_500hz` | `minimal_subset` | `cem` | `500 Hz` | `both` | 7.04 [6.78, 7.29] | 8.99 | 0.7182 | 0.4600 | 0.9246 [0.9117, 0.9358] | 0.8510 | 0.0504 | 0.8010 | -0.014 / 0.0001 | -0.0435 |
| `minimal_subset_both_multitask` | `minimal_subset` | `multitask` | `100 Hz` | `both` | 7.54 [7.27, 7.79] | 9.65 | 0.6751 | 0.4357 | 0.9148 [0.9034, 0.9269] | 0.8297 | 0.0570 | 0.7091 | — | -0.0785 |
| `rich_age_blackbox` | `rich` | `blackbox` | `100 Hz` | `age` | 7.77 [7.47, 8.06] | 9.91 | 0.6580 | 0.4357 | — | — | — | — | — | — |
| `rich_age_cbm_independent` | `rich` | `cbm_independent` | `100 Hz` | `age` | 10.89 [10.52, 11.22] | 13.38 | 0.3763 | 0.3246 | — | — | — | 0.8587 | 0.014 / — | -0.0075 |
| `rich_age_cbm_sequential` | `rich` | `cbm_sequential` | `100 Hz` | `age` | 10.76 [10.36, 11.11] | 13.25 | 0.3880 | 0.3387 | — | — | — | 0.8587 | 0.716 / — | -0.0075 |
| `rich_age_cem` | `rich` | `cem` | `100 Hz` | `age` | 7.48 [7.24, 7.75] | 9.54 | 0.6829 | 0.4362 | — | — | — | 0.7890 | -0.033 / — | -0.0437 |
| `rich_age_cem_500hz` | `rich` | `cem` | `500 Hz` | `age` | 7.34 [7.06, 7.59] | 9.30 | 0.6982 | 0.4313 | — | — | — | 0.7908 | -0.008 / — | -0.0350 |
| `rich_both_blackbox` | `rich` | `blackbox` | `100 Hz` | `both` | 7.49 [7.22, 7.76] | 9.50 | 0.6857 | 0.4508 | 0.9138 [0.9008, 0.9276] | 0.8316 | 0.0545 | — | — | — |
| `rich_both_blackbox_500hz` | `rich` | `blackbox` | `500 Hz` | `both` | 7.17 [6.91, 7.44] | 9.17 | 0.7067 | 0.4585 | 0.9171 [0.9043, 0.9281] | 0.8423 | 0.0503 | — | — | — |
| `rich_both_cbm_independent` | `rich` | `cbm_independent` | `100 Hz` | `both` | 10.94 [10.58, 11.30] | 13.46 | 0.3681 | 0.3086 | 0.7760 [0.7510, 0.7968] | 0.7230 | 0.0496 | 0.8588 | -0.024 / 0.0120 | -0.0086 |
| `rich_both_cbm_independent_500hz` | `rich` | `cbm_independent` | `500 Hz` | `both` | 10.89 [10.53, 11.21] | 13.38 | 0.3762 | 0.3212 | 0.7731 [0.7489, 0.7919] | 0.7084 | 0.0474 | 0.8760 | 0.011 / 0.0102 | -0.0005 |
| `rich_both_cbm_joint` | `rich` | `cbm_joint` | `100 Hz` | `both` | 8.01 [7.69, 8.30] | 10.13 | 0.6421 | 0.3988 | 0.9102 [0.8979, 0.9221] | 0.8302 | 0.0464 | 0.6403 | 3.419 / 0.2538 | -0.1030 |
| `rich_both_cbm_joint_500hz` | `rich` | `cbm_joint` | `500 Hz` | `both` | 7.52 [7.26, 7.83] | 9.67 | 0.6739 | 0.4304 | 0.9170 [0.9038, 0.9288] | 0.8472 | 0.0406 | 0.6749 | 3.950 / 0.2422 | -0.0691 |
| `rich_both_cbm_sequential` | `rich` | `cbm_sequential` | `100 Hz` | `both` | 10.83 [10.47, 11.17] | 13.34 | 0.3797 | 0.3231 | 0.7806 [0.7587, 0.7985] | 0.7230 | 0.0383 | 0.8588 | 0.488 / 0.0457 | -0.0086 |
| `rich_both_cbm_sequential_500hz` | `rich` | `cbm_sequential` | `500 Hz` | `both` | 10.76 [10.39, 11.07] | 13.24 | 0.3894 | 0.3241 | 0.7773 [0.7567, 0.7951] | 0.7171 | 0.0353 | 0.8760 | 0.544 / 0.0409 | -0.0005 |
| `rich_both_cem` | `rich` | `cem` | `100 Hz` | `both` | 7.55 [7.25, 7.81] | 9.55 | 0.6823 | 0.4129 | 0.9149 [0.9021, 0.9276] | 0.8336 | 0.0647 | 0.7614 | -0.037 / -0.0007 | -0.0675 |
| `rich_both_cem_500hz` | `rich` | `cem` | `500 Hz` | `both` | 7.65 [7.37, 7.89] | 9.66 | 0.6746 | 0.4279 | 0.9137 [0.8992, 0.9261] | 0.8302 | 0.0616 | 0.7917 | -0.030 / -0.0004 | -0.0381 |
| `rich_both_multitask` | `rich` | `multitask` | `100 Hz` | `both` | 7.51 [7.23, 7.76] | 9.49 | 0.6863 | 0.4338 | 0.9171 [0.9042, 0.9294] | 0.8394 | 0.0667 | 0.7803 | — | -0.0551 |
| `rich_both_multitask_500hz` | `rich` | `multitask` | `500 Hz` | `both` | 7.40 [7.13, 7.62] | 9.30 | 0.6987 | 0.4391 | 0.9186 [0.9057, 0.9308] | 0.8457 | 0.0484 | 0.7986 | — | -0.0353 |
| `rich_sex_blackbox` | `rich` | `blackbox` | `100 Hz` | `sex` | — | — | — | — | 0.9134 [0.9010, 0.9245] | 0.8297 | 0.0516 | — | — | — |
| `rich_sex_cbm_independent` | `rich` | `cbm_independent` | `100 Hz` | `sex` | — | — | — | — | 0.7745 [0.7513, 0.7939] | 0.7215 | 0.0469 | 0.8609 | — / 0.0116 | -0.0081 |
| `rich_sex_cbm_sequential` | `rich` | `cbm_sequential` | `100 Hz` | `sex` | — | — | — | — | 0.7813 [0.7592, 0.7993] | 0.7176 | 0.0375 | 0.8609 | — / 0.0513 | -0.0081 |
| `rich_sex_cem` | `rich` | `cem` | `100 Hz` | `sex` | — | — | — | — | 0.9088 [0.8962, 0.9207] | 0.8331 | 0.0309 | 0.7594 | — / -0.0003 | -0.0622 |
| `rich_sex_cem_500hz` | `rich` | `cem` | `500 Hz` | `sex` | — | — | — | — | 0.9028 [0.8900, 0.9160] | 0.8239 | 0.0387 | 0.7789 | — / -0.0003 | -0.0510 |

## 4. PTB-XL Fold 10 Clean-Quality Subset (`0_clean`, `n = 1,296`) Performance

| Run | SR | Task | `0_clean` Age MAE ↓ | `0_clean` Age R² ↑ | `0_clean` Sex AUROC ↑ | `0_clean` Sex Acc ↑ | `0_clean` Sex ECE ↓ |
|---|---|---|---:|---:|---:|---:|---:|
| `minimal_both_cbm_independent` | `100 Hz` | `both` | 12.8760 | 0.0916 | 0.6049 | 0.5617 | 0.0362 |
| `minimal_both_cbm_joint` | `100 Hz` | `both` | 7.0051 | 0.7148 | 0.9055 | 0.8356 | 0.1413 |
| `minimal_both_cbm_sequential` | `100 Hz` | `both` | 12.8193 | 0.0964 | 0.6095 | 0.5764 | 0.0383 |
| `minimal_both_cem` | `100 Hz` | `both` | 7.6285 | 0.6499 | 0.9133 | 0.8272 | 0.0544 |
| `minimal_both_multitask` | `100 Hz` | `both` | 7.2694 | 0.6868 | 0.9179 | 0.8194 | 0.0680 |
| `minimal_subset_both_cbm_independent` | `100 Hz` | `both` | 12.7732 | 0.1079 | 0.6264 | 0.5926 | 0.0365 |
| `minimal_subset_both_cbm_joint` | `100 Hz` | `both` | 7.3635 | 0.6808 | 0.9118 | 0.8418 | 0.0509 |
| `minimal_subset_both_cbm_sequential` | `100 Hz` | `both` | 12.5164 | 0.1452 | 0.6237 | 0.5949 | 0.0264 |
| `minimal_subset_both_cem` | `100 Hz` | `both` | 7.4584 | 0.6730 | 0.9196 | 0.8326 | 0.0549 |
| `minimal_subset_both_cem_500hz` | `500 Hz` | `both` | 6.8802 | 0.7201 | 0.9355 | 0.8665 | 0.0401 |
| `minimal_subset_both_multitask` | `100 Hz` | `both` | 7.4314 | 0.6706 | 0.9237 | 0.8449 | 0.0541 |
| `rich_age_blackbox` | `100 Hz` | `age` | 7.6207 | 0.6507 | — | — | — |
| `rich_age_cbm_independent` | `100 Hz` | `age` | 10.7256 | 0.3671 | — | — | — |
| `rich_age_cbm_sequential` | `100 Hz` | `age` | 10.6679 | 0.3717 | — | — | — |
| `rich_age_cem` | `100 Hz` | `age` | 7.4005 | 0.6737 | — | — | — |
| `rich_age_cem_500hz` | `500 Hz` | `age` | 7.1844 | 0.6971 | — | — | — |
| `rich_both_blackbox` | `100 Hz` | `both` | 7.4640 | 0.6714 | 0.9222 | 0.8434 | 0.0493 |
| `rich_both_blackbox_500hz` | `500 Hz` | `both` | 7.1393 | 0.6972 | 0.9326 | 0.8573 | 0.0465 |
| `rich_both_cbm_independent` | `100 Hz` | `both` | 10.7497 | 0.3603 | 0.8086 | 0.7438 | 0.0643 |
| `rich_both_cbm_independent_500hz` | `500 Hz` | `both` | 10.7421 | 0.3655 | 0.8070 | 0.7299 | 0.0599 |
| `rich_both_cbm_joint` | `100 Hz` | `both` | 7.8973 | 0.6332 | 0.9196 | 0.8372 | 0.0470 |
| `rich_both_cbm_joint_500hz` | `500 Hz` | `both` | 7.5124 | 0.6624 | 0.9248 | 0.8573 | 0.0460 |
| `rich_both_cbm_sequential` | `100 Hz` | `both` | 10.7470 | 0.3606 | 0.8114 | 0.7446 | 0.0440 |
| `rich_both_cbm_sequential_500hz` | `500 Hz` | `both` | 10.7026 | 0.3693 | 0.8098 | 0.7400 | 0.0410 |
| `rich_both_cem` | `100 Hz` | `both` | 7.5317 | 0.6671 | 0.9244 | 0.8503 | 0.0563 |
| `rich_both_cem_500hz` | `500 Hz` | `both` | 7.5846 | 0.6636 | 0.9266 | 0.8457 | 0.0646 |
| `rich_both_multitask` | `100 Hz` | `both` | 7.4118 | 0.6802 | 0.9271 | 0.8465 | 0.0640 |
| `rich_both_multitask_500hz` | `500 Hz` | `both` | 7.2864 | 0.6905 | 0.9309 | 0.8603 | 0.0464 |
| `rich_sex_blackbox` | `100 Hz` | `sex` | — | — | 0.9241 | 0.8434 | 0.0449 |
| `rich_sex_cbm_independent` | `100 Hz` | `sex` | — | — | 0.8070 | 0.7400 | 0.0522 |
| `rich_sex_cbm_sequential` | `100 Hz` | `sex` | — | — | 0.8106 | 0.7361 | 0.0415 |
| `rich_sex_cem` | `100 Hz` | `sex` | — | — | 0.9169 | 0.8426 | 0.0347 |
| `rich_sex_cem_500hz` | `500 Hz` | `sex` | — | — | 0.9172 | 0.8403 | 0.0343 |

## 5. Zero-Shot OOD Generalization (`117,857` Clean Adult ECGs — All Runs)

| Run | SR | Task | Georgia (`8,770`) Age MAE / Sex AUC | Chapman (`29,336`) Age MAE / Sex AUC | CODE-15% (`79,751`) Age MAE / Sex AUC | Macro Avg Age MAE ↓ / Sex AUC ↑ |
|---|---|---|---|---|---|---|
| `minimal_both_cbm_independent` | `100 Hz` | `both` | 12.5513 / 0.5474 | 13.0922 / 0.5985 | 18.4402 / 0.6603 | 14.6946 / 0.6021 |
| `minimal_both_cbm_joint` | `100 Hz` | `both` | 11.0367 / 0.7785 | 9.8812 / 0.8455 | 9.3803 / 0.8071 | 10.0994 / 0.8104 |
| `minimal_both_cbm_sequential` | `100 Hz` | `both` | 12.4666 / 0.5540 | 13.0599 / 0.6134 | 18.3603 / 0.6774 | 14.6289 / 0.6149 |
| `minimal_both_cem` | `100 Hz` | `both` | 10.4705 / 0.7933 | 9.5638 / 0.8617 | 10.0444 / 0.8190 | 10.0262 / 0.8247 |
| `minimal_both_multitask` | `100 Hz` | `both` | 10.5463 / 0.7985 | 9.8286 / 0.8903 | 10.8014 / 0.8623 | 10.3921 / 0.8504 |
| `minimal_subset_both_cbm_independent` | `100 Hz` | `both` | 12.5107 / 0.5854 | 12.6908 / 0.6227 | 18.0373 / 0.6912 | 14.4129 / 0.6331 |
| `minimal_subset_both_cbm_joint` | `100 Hz` | `both` | 10.5591 / 0.7784 | 9.7693 / 0.8784 | 11.2147 / 0.8302 | 10.5144 / 0.8290 |
| `minimal_subset_both_cbm_sequential` | `100 Hz` | `both` | 12.4837 / 0.5894 | 12.3352 / 0.6336 | 17.5756 / 0.6873 | 14.1315 / 0.6368 |
| `minimal_subset_both_cem` | `100 Hz` | `both` | 10.5630 / 0.7976 | 9.5123 / 0.8942 | 9.8589 / 0.8665 | 9.9781 / 0.8528 |
| `minimal_subset_both_cem_500hz` | `500 Hz` | `both` | 10.3289 / 0.8117 | 8.8500 / 0.8945 | 9.2546 / 0.8662 | 9.4778 / 0.8575 |
| `minimal_subset_both_multitask` | `100 Hz` | `both` | 10.4294 / 0.8028 | 9.2171 / 0.8944 | 9.6275 / 0.8559 | 9.7580 / 0.8510 |
| `rich_age_blackbox` | `100 Hz` | `age` | 10.6507 / — | 9.5755 / — | 9.6426 / — | 9.9563 / — |
| `rich_age_cbm_independent` | `100 Hz` | `age` | 11.5603 / — | 10.9208 / — | 13.1630 / — | 11.8814 / — |
| `rich_age_cbm_sequential` | `100 Hz` | `age` | 11.6299 / — | 10.8809 / — | 13.6435 / — | 12.0514 / — |
| `rich_age_cem` | `100 Hz` | `age` | 10.5845 / — | 9.0573 / — | 10.3310 / — | 9.9909 / — |
| `rich_age_cem_500hz` | `500 Hz` | `age` | 10.7554 / — | 9.7125 / — | 9.7684 / — | 10.0788 / — |
| `rich_both_blackbox` | `100 Hz` | `both` | 10.6174 / 0.7912 | 9.3139 / 0.8909 | 9.8664 / 0.8806 | 9.9326 / 0.8542 |
| `rich_both_blackbox_500hz` | `500 Hz` | `both` | 10.2276 / 0.8128 | 9.0504 / 0.8888 | 9.7035 / 0.8465 | 9.6605 / 0.8494 |
| `rich_both_cbm_independent` | `100 Hz` | `both` | 11.5026 / 0.7188 | 10.9232 / 0.8215 | 12.9009 / 0.8345 | 11.7756 / 0.7916 |
| `rich_both_cbm_independent_500hz` | `500 Hz` | `both` | 11.3905 / 0.7198 | 10.8736 / 0.8199 | 12.7524 / 0.8270 | 11.6722 / 0.7889 |
| `rich_both_cbm_joint` | `100 Hz` | `both` | 10.4578 / 0.7926 | 9.1476 / 0.8891 | 10.4574 / 0.8508 | 10.0209 / 0.8442 |
| `rich_both_cbm_joint_500hz` | `500 Hz` | `both` | 11.0793 / 0.7840 | 10.5070 / 0.8804 | 11.5307 / 0.8159 | 11.0390 / 0.8268 |
| `rich_both_cbm_sequential` | `100 Hz` | `both` | 11.5502 / 0.7170 | 10.8106 / 0.8236 | 13.2694 / 0.8482 | 11.8767 / 0.7963 |
| `rich_both_cbm_sequential_500hz` | `500 Hz` | `both` | 11.4208 / 0.7125 | 10.7533 / 0.8186 | 12.8701 / 0.8369 | 11.6814 / 0.7893 |
| `rich_both_cem` | `100 Hz` | `both` | 10.4505 / 0.7944 | 8.9400 / 0.8825 | 9.9691 / 0.8750 | 9.7865 / 0.8506 |
| `rich_both_cem_500hz` | `500 Hz` | `both` | 10.1793 / 0.8027 | 8.9645 / 0.8878 | 10.0561 / 0.8693 | 9.7333 / 0.8533 |
| `rich_both_multitask` | `100 Hz` | `both` | 10.3557 / 0.7972 | 9.0779 / 0.8975 | 9.6286 / 0.8744 | 9.6874 / 0.8564 |
| `rich_both_multitask_500hz` | `500 Hz` | `both` | 9.9569 / 0.8138 | 8.7607 / 0.9000 | 10.5319 / 0.8665 | 9.7498 / 0.8601 |
| `rich_sex_blackbox` | `100 Hz` | `sex` | — / 0.8062 | — / 0.8972 | — / 0.8571 | — / 0.8535 |
| `rich_sex_cbm_independent` | `100 Hz` | `sex` | — / 0.7226 | — / 0.8223 | — / 0.8327 | — / 0.7925 |
| `rich_sex_cbm_sequential` | `100 Hz` | `sex` | — / 0.7171 | — / 0.8228 | — / 0.8422 | — / 0.7940 |
| `rich_sex_cem` | `100 Hz` | `sex` | — / 0.7978 | — / 0.8815 | — / 0.8715 | — / 0.8503 |
| `rich_sex_cem_500hz` | `500 Hz` | `sex` | — / 0.8038 | — / 0.8982 | — / 0.8660 | — / 0.8560 |

## 6. Native `500 Hz` vs. `100 Hz` Paired Delta Comparison (`9` Pairs)

| Pair (`concept_set · model · task`) | Fold-10 Age MAE (100 → 500, Δ ↓) | Fold-10 Sex AUC (100 → 500, Δ ↑) | Concept `r` (100 → 500, Δ ↑) | OOD Age MAE (100 → 500, Δ ↓) | OOD Sex AUC (100 → 500, Δ ↑) |
|---|---|---|---|---|---|
| `rich · cbm_independent · both` | 10.941 → 10.893 (-0.048) | 0.7760 → 0.7731 (-0.0029) | 0.8588 → 0.8760 (+0.0172) | 11.776 → 11.672 (-0.103) | 0.7916 → 0.7889 (-0.0027) |
| `rich · cbm_sequential · both` | 10.829 → 10.762 (-0.066) | 0.7806 → 0.7773 (-0.0033) | 0.8588 → 0.8760 (+0.0172) | 11.877 → 11.681 (-0.195) | 0.7963 → 0.7893 (-0.0070) |
| `rich · cbm_joint · both` | 8.005 → 7.524 (-0.481) | 0.9102 → 0.9170 (+0.0068) | 0.6403 → 0.6749 (+0.0346) | 10.021 → 11.039 (+1.018) | 0.8442 → 0.8268 (-0.0174) |
| `rich · cem · both` | 7.550 → 7.650 (+0.100) | 0.9149 → 0.9137 (-0.0012) | 0.7614 → 0.7917 (+0.0303) | 9.787 → 9.733 (-0.053) | 0.8506 → 0.8533 (+0.0027) |
| `rich · multitask · both` | 7.508 → 7.402 (-0.106) | 0.9171 → 0.9186 (+0.0015) | 0.7803 → 0.7986 (+0.0183) | 9.687 → 9.750 (+0.062) | 0.8564 → 0.8601 (+0.0037) |
| `rich · blackbox · both` | 7.486 → 7.170 (-0.316) | 0.9138 → 0.9171 (+0.0033) | — | 9.933 → 9.661 (-0.272) | 0.8542 → 0.8494 (-0.0048) |
| `minimal_subset · cem · both` | 7.541 → 7.035 (-0.505) | 0.9114 → 0.9246 (+0.0132) | 0.7436 → 0.8010 (+0.0574) | 9.978 → 9.478 (-0.500) | 0.8528 → 0.8575 (+0.0047) |
| `rich · cem · age` | 7.481 → 7.345 (-0.136) | — | 0.7890 → 0.7908 (+0.0018) | 9.991 → 10.079 (+0.088) | — |
| `rich · cem · sex` | — | 0.9088 → 0.9028 (-0.0060) | 0.7594 → 0.7789 (+0.0195) | — | 0.8503 → 0.8560 (+0.0057) |

## 7. Bottleneck Faithfulness, Leakage Probes & Uncertainty Calibration

| Run | SR | Concept Pres. F1 ↑ | Excess Δ Age / Sex | OIS Excess ↓ | CEM Probe ΔR² Age / ΔAUC Sex | Age `1σ` Cov (68.3%) | Age `2σ` Cov (95.4%) | Err-Det AUC (Age / Sex) | Sex Brier ↓ |
|---|---|---:|---|---|---|---:|---:|---|---:|
| `minimal_both_cbm_independent` | `100 Hz` | 0.9377 | 0.012 / 0.0094 | 0.0335 | — | 64.1% | 95.6% | 0.588 / 0.562 | 0.2437 |
| `minimal_both_cbm_joint` | `100 Hz` | 0.8906 | 6.719 / 0.3325 | -0.0760 | — | 70.9% | 95.4% | 0.543 / 0.744 | 0.1497 |
| `minimal_both_cbm_sequential` | `100 Hz` | 0.9377 | 0.083 / 0.0173 | 0.0335 | — | 63.9% | 95.7% | 0.581 / 0.555 | 0.2433 |
| `minimal_both_cem` | `100 Hz` | 0.9190 | -0.024 / -0.0006 | -0.0292 | 0.537 / 0.305 | 71.9% | 96.9% | 0.656 / 0.770 | 0.1260 |
| `minimal_both_multitask` | `100 Hz` | 0.9419 | — | -0.0115 | — | 66.2% | 95.7% | 0.639 / 0.815 | 0.1315 |
| `minimal_subset_both_cbm_independent` | `100 Hz` | 0.8989 | 0.019 / 0.0202 | -0.0248 | — | 64.9% | 95.7% | 0.580 / 0.570 | 0.2391 |
| `minimal_subset_both_cbm_joint` | `100 Hz` | 0.8904 | 6.525 / 0.3052 | -0.0851 | — | 71.5% | 96.8% | 0.579 / 0.763 | 0.1252 |
| `minimal_subset_both_cbm_sequential` | `100 Hz` | 0.8989 | 0.473 / 0.0227 | -0.0248 | — | 64.9% | 96.1% | 0.618 / 0.569 | 0.2393 |
| `minimal_subset_both_cem` | `100 Hz` | 0.8996 | -0.004 / -0.0003 | -0.0696 | 0.556 / 0.297 | 63.5% | 92.5% | 0.626 / 0.798 | 0.1230 |
| `minimal_subset_both_cem_500hz` | `500 Hz` | 0.9238 | -0.014 / 0.0001 | -0.0435 | 0.588 / 0.307 | 65.2% | 95.0% | 0.637 / 0.790 | 0.1106 |
| `minimal_subset_both_multitask` | `100 Hz` | 0.9124 | — | -0.0785 | — | 67.6% | 96.2% | 0.620 / 0.796 | 0.1226 |
| `rich_age_blackbox` | `100 Hz` | — | — | — | — | 65.5% | 95.3% | 0.641 / — | — |
| `rich_age_cbm_independent` | `100 Hz` | 0.9126 | 0.014 / — | -0.0075 | — | 65.4% | 96.6% | 0.676 / — | — |
| `rich_age_cbm_sequential` | `100 Hz` | 0.9126 | 0.716 / — | -0.0075 | — | 67.0% | 96.5% | 0.661 / — | — |
| `rich_age_cem` | `100 Hz` | 0.9124 | -0.033 / — | -0.0437 | 0.277 / — | 58.8% | 90.9% | 0.603 / — | — |
| `rich_age_cem_500hz` | `500 Hz` | 0.9064 | -0.008 / — | -0.0350 | 0.293 / — | 69.0% | 96.0% | 0.647 / — | — |
| `rich_both_blackbox` | `100 Hz` | — | — | — | — | 63.5% | 93.5% | 0.623 / 0.792 | 0.1210 |
| `rich_both_blackbox_500hz` | `500 Hz` | — | — | — | — | 64.9% | 93.8% | 0.607 / 0.780 | 0.1179 |
| `rich_both_cbm_independent` | `100 Hz` | 0.9156 | -0.024 / 0.0120 | -0.0086 | — | 65.5% | 96.9% | 0.671 / 0.632 | 0.1943 |
| `rich_both_cbm_independent_500hz` | `500 Hz` | 0.9167 | 0.011 / 0.0102 | -0.0005 | — | 65.7% | 96.9% | 0.678 / 0.655 | 0.1956 |
| `rich_both_cbm_joint` | `100 Hz` | 0.9049 | 3.419 / 0.2538 | -0.1030 | — | 69.0% | 95.3% | 0.621 / 0.780 | 0.1234 |
| `rich_both_cbm_joint_500hz` | `500 Hz` | 0.9057 | 3.950 / 0.2422 | -0.0691 | — | 67.9% | 93.9% | 0.559 / 0.770 | 0.1140 |
| `rich_both_cbm_sequential` | `100 Hz` | 0.9156 | 0.488 / 0.0457 | -0.0086 | — | 67.6% | 97.3% | 0.653 / 0.644 | 0.1914 |
| `rich_both_cbm_sequential_500hz` | `500 Hz` | 0.9167 | 0.544 / 0.0409 | -0.0005 | — | 65.7% | 97.1% | 0.666 / 0.647 | 0.1930 |
| `rich_both_cem` | `100 Hz` | 0.9090 | -0.037 / -0.0007 | -0.0675 | 0.263 / 0.111 | 67.0% | 95.0% | 0.610 / 0.780 | 0.1236 |
| `rich_both_cem_500hz` | `500 Hz` | 0.9144 | -0.030 / -0.0004 | -0.0381 | 0.295 / 0.115 | 66.5% | 96.0% | 0.632 / 0.775 | 0.1223 |
| `rich_both_multitask` | `100 Hz` | 0.8966 | — | -0.0551 | — | 59.7% | 92.2% | 0.611 / 0.789 | 0.1196 |
| `rich_both_multitask_500hz` | `500 Hz` | 0.9210 | — | -0.0353 | — | 64.0% | 94.1% | 0.616 / 0.779 | 0.1150 |
| `rich_sex_blackbox` | `100 Hz` | — | — | — | — | — | — | — / 0.796 | 0.1218 |
| `rich_sex_cbm_independent` | `100 Hz` | 0.9116 | — / 0.0116 | -0.0081 | — | — | — | — / 0.632 | 0.1949 |
| `rich_sex_cbm_sequential` | `100 Hz` | 0.9116 | — / 0.0513 | -0.0081 | — | — | — | — / 0.656 | 0.1913 |
| `rich_sex_cem` | `100 Hz` | 0.8978 | — / -0.0003 | -0.0622 | — / 0.113 | — | — | — / 0.772 | 0.1215 |
| `rich_sex_cem_500hz` | `500 Hz` | 0.9059 | — / -0.0003 | -0.0510 | — / 0.109 | — | — | — / 0.772 | 0.1272 |

## 8a. Zero-Shot OOD Concept Fidelity & GT-Concept Interventions (`rich · both`)

| Run | SR | PTB-XL `r_c` | Georgia `r_c` / `F1` | Chapman `r_c` / `F1` | CODE-15% `r_c` / `F1` | Georgia GT-Int Age MAE / Sex AUC |
|---|---|---:|---|---|---|---|
| `rich_both_cbm_independent` | `100 Hz` | 0.8588 | 0.809 / 0.895 | 0.852 / 0.920 | 0.796 / 0.935 | 11.578 / 0.7027 |
| `rich_both_cbm_independent_500hz` | `500 Hz` | 0.8760 | 0.831 / 0.906 | 0.868 / 0.931 | 0.817 / 0.944 | 11.583 / 0.7034 |
| `rich_both_cbm_joint` | `100 Hz` | 0.6403 | 0.598 / 0.894 | 0.652 / 0.914 | 0.543 / 0.905 | 11.998 / 0.6212 |
| `rich_both_cbm_joint_500hz` | `500 Hz` | 0.6749 | 0.634 / 0.887 | 0.689 / 0.914 | 0.543 / 0.862 | 11.690 / 0.6456 |
| `rich_both_cbm_sequential` | `100 Hz` | 0.8588 | 0.809 / 0.895 | 0.852 / 0.920 | 0.796 / 0.935 | 12.499 / 0.6753 |
| `rich_both_cbm_sequential_500hz` | `500 Hz` | 0.8760 | 0.831 / 0.906 | 0.868 / 0.931 | 0.817 / 0.944 | 12.451 / 0.6749 |
| `rich_both_cem` | `100 Hz` | 0.7614 | 0.714 / 0.892 | 0.771 / 0.912 | 0.654 / 0.934 | 10.428 / 0.7951 |
| `rich_both_cem_500hz` | `500 Hz` | 0.7917 | 0.733 / 0.887 | 0.789 / 0.909 | 0.697 / 0.941 | 10.166 / 0.8033 |
| `rich_both_multitask` | `100 Hz` | 0.7803 | 0.724 / 0.871 | 0.780 / 0.890 | 0.671 / 0.882 | — |
| `rich_both_multitask_500hz` | `500 Hz` | 0.7986 | 0.740 / 0.891 | 0.796 / 0.915 | 0.654 / 0.925 | — |

## 8b. PTB-XL Fold-10 Superclass ECG-Age Gap `Δ_age = ŷ - y` (`rich · both`, years)

| Run | SR | `NORM` (n=909) | `MI` (n=534) | `STTC` (n=487) | `CD` (n=426) | `HYP` (n=253) | Overall `Δ_age` Mean ± SD |
|---|---|---:|---:|---:|---:|---:|---|
| `rich_both_blackbox` | `100 Hz` | 2.01 | -1.82 | -0.60 | -0.40 | -1.37 | 0.31 ± 9.49 |
| `rich_both_blackbox_500hz` | `500 Hz` | -0.42 | -2.48 | -1.46 | -1.74 | -1.75 | -1.32 ± 9.08 |
| `rich_both_cbm_independent` | `100 Hz` | 2.55 | -5.30 | -4.38 | -4.56 | -5.60 | -1.56 ± 13.37 |
| `rich_both_cbm_independent_500hz` | `500 Hz` | 2.42 | -5.18 | -4.05 | -4.36 | -5.37 | -1.52 ± 13.29 |
| `rich_both_cbm_joint` | `100 Hz` | -1.89 | -3.36 | -2.57 | -2.34 | -3.96 | -2.57 ± 9.80 |
| `rich_both_cbm_joint_500hz` | `500 Hz` | 1.46 | -0.00 | 1.53 | 0.05 | 0.91 | 0.92 ± 9.63 |
| `rich_both_cbm_sequential` | `100 Hz` | 2.47 | -4.82 | -3.80 | -3.93 | -4.92 | -1.30 ± 13.28 |
| `rich_both_cbm_sequential_500hz` | `500 Hz` | 2.06 | -5.08 | -4.05 | -3.79 | -5.09 | -1.58 ± 13.14 |
| `rich_both_cem` | `100 Hz` | -0.04 | -2.46 | -0.97 | -1.67 | -2.13 | -1.10 ± 9.48 |
| `rich_both_cem_500hz` | `500 Hz` | 2.84 | -1.45 | -1.48 | -1.01 | -2.10 | 0.47 ± 9.65 |
| `rich_both_multitask` | `100 Hz` | 2.30 | -1.59 | -0.51 | -0.76 | -1.13 | 0.50 ± 9.47 |
| `rich_both_multitask_500hz` | `500 Hz` | 1.87 | -2.97 | -1.64 | -2.37 | -1.93 | -0.40 ± 9.29 |

## 9. CBM Training Procedures Comparison: Independent vs. Sequential vs. Joint (Koh et al., 2020)

| Setting (`cset · SR · task`) | Procedure | Run | Fold-10 `k=0` Age MAE ↓ / Sex AUC ↑ | Oracle `k=K` GT Age MAE ↓ / Sex AUC ↑ | `Δ` Intervention Gain | Concept `r_c` ↑ | Excess Leakage `Δ` (Age / Sex) | OOD Macro Age MAE ↓ / Sex AUC ↑ |
|---|---|---|---|---|---|---|---|---|
| `rich · 100Hz · both` | Independent (`c_gt → y`) | `rich_both_cbm_independent` | 10.941 / 0.7760 | 10.921 / 0.7631 | -0.02 yr / -0.0129 | 0.8588 | -0.024 / 0.0120 | 11.776 / 0.7916 |
| `rich · 100Hz · both` | Sequential (`ĉ.detach() → y`) | `rich_both_cbm_sequential` | 10.829 / 0.7806 | 11.323 / 0.7339 | +0.49 yr / -0.0467 | 0.8588 | 0.488 / 0.0457 | 11.877 / 0.7963 |
| `rich · 100Hz · both` | Joint (`L_t + λL_c`, `RandInt`) | `rich_both_cbm_joint` | 8.005 / 0.9102 | 11.422 / 0.6564 | +3.42 yr / -0.2538 | 0.6403 | 3.419 / 0.2538 | 10.021 / 0.8442 |
| `rich · 500Hz · both` | Independent (`c_gt → y`) | `rich_both_cbm_independent_500hz` | 10.893 / 0.7731 | 10.907 / 0.7630 | +0.01 yr / -0.0101 | 0.8760 | 0.011 / 0.0102 | 11.672 / 0.7889 |
| `rich · 500Hz · both` | Sequential (`ĉ.detach() → y`) | `rich_both_cbm_sequential_500hz` | 10.762 / 0.7773 | 11.306 / 0.7363 | +0.54 yr / -0.0410 | 0.8760 | 0.544 / 0.0409 | 11.681 / 0.7893 |
| `rich · 500Hz · both` | Joint (`L_t + λL_c`, `RandInt`) | `rich_both_cbm_joint_500hz` | 7.524 / 0.9170 | 11.477 / 0.6747 | +3.95 yr / -0.2423 | 0.6749 | 3.950 / 0.2422 | 11.039 / 0.8268 |
| `minimal_subset · 100Hz · both` | Independent (`c_gt → y`) | `minimal_subset_both_cbm_independent` | 12.995 / 0.6263 | 13.011 / 0.6062 | +0.02 yr / -0.0201 | 0.8527 | 0.019 / 0.0202 | 14.413 / 0.6331 |
| `minimal_subset · 100Hz · both` | Sequential (`ĉ.detach() → y`) | `minimal_subset_both_cbm_sequential` | 12.714 / 0.6237 | 13.178 / 0.6008 | +0.46 yr / -0.0229 | 0.8527 | 0.473 / 0.0227 | 14.132 / 0.6368 |
| `minimal_subset · 100Hz · both` | Joint (`L_t + λL_c`, `RandInt`) | `minimal_subset_both_cbm_joint` | 7.457 / 0.9030 | 13.976 / 0.5979 | +6.52 yr / -0.3051 | 0.4795 | 6.525 / 0.3052 | 10.514 / 0.8290 |
| `minimal · 100Hz · both` | Independent (`c_gt → y`) | `minimal_both_cbm_independent` | 13.082 / 0.5968 | 13.092 / 0.5871 | +0.01 yr / -0.0097 | 0.8850 | 0.012 / 0.0094 | 14.695 / 0.6021 |
| `minimal · 100Hz · both` | Sequential (`ĉ.detach() → y`) | `minimal_both_cbm_sequential` | 13.041 / 0.5940 | 13.121 / 0.5766 | +0.08 yr / -0.0174 | 0.8850 | 0.083 / 0.0173 | 14.629 / 0.6149 |
| `minimal · 100Hz · both` | Joint (`L_t + λL_c`, `RandInt`) | `minimal_both_cbm_joint` | 7.143 / 0.8945 | 13.862 / 0.5618 | +6.72 yr / -0.3327 | 0.4925 | 6.719 / 0.3325 | 10.099 / 0.8104 |
| `rich · 100Hz · age` | Independent (`c_gt → y`) | `rich_age_cbm_independent` | 10.893 / — | 10.911 / — | +0.02 yr | 0.8587 | 0.014 / — | 11.881 / — |
| `rich · 100Hz · age` | Sequential (`ĉ.detach() → y`) | `rich_age_cbm_sequential` | 10.762 / — | 11.481 / — | +0.72 yr | 0.8587 | 0.716 / — | 12.051 / — |
| `rich · 100Hz · sex` | Independent (`c_gt → y`) | `rich_sex_cbm_independent` | — / 0.7745 | — / 0.7627 | -0.0118 | 0.8609 | — / 0.0116 | — / 0.7925 |
| `rich · 100Hz · sex` | Sequential (`ĉ.detach() → y`) | `rich_sex_cbm_sequential` | — / 0.7813 | — / 0.7298 | -0.0515 | 0.8609 | — / 0.0513 | — / 0.7940 |
