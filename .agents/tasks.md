# Tasks: 12-Lead ECG Age & Sex Concept Bottleneck Models (ECG-AgeSex-CBM)

- **Spec**: [`spec.md`](spec.md) (`v0.9.2`)
- **Evidence**: [`evidence.md`](evidence.md)
- **Updated**: `2026-12-17`

## Status Summary

| ID | Task | Status | Depends on |
|---|---|---|---|
| `T1` | Environment, configs & README scaffold | `done` | — |
| `T2` | Concept schemas (`minimal`/`minimal_subset`/`rich`), normalizer & utils | `done` | `T1` |
| `T3` | `500 Hz` NeuroKit2 concept extractor & Zenodo audit | `done` | `T2` |
| `T4` | Read-only data bridge, cache builder & PyTorch datasets | `done` | `T3` |
| `T5` | 5 model families, losses & core unit tests | `done` | `T2` |
| `T6` | Training CLI (`age` / `sex` / `both`, `--age-bins`) & dev smoke | `done` | `T4`, `T5` |
| `T7` | Evaluation, interventions, leakage probes & full zero-shot OOD | `done` | `T6` |
| `T8` | Dual-GPU experiment runner, collector & publication plots | `done` | `T7` |
| `T9` | Full PTB-XL training & Fold-10 + OOD benchmark execution | `done` | `T8` |
| `T10` | Interactive FastAPI + D3 v7 Explorer (PTB-XL & OOD showcase) | `done` | `T9` |
| `T11` | Docker Compose, static Vercel bundle & final regression sync | `done` | `T10` |
| `T12` | Explorer best-models-by-task quick-picks & summary cards | `done` | `T11` |
| `T13` | Post-review bug fixes & Explorer parity hardening | `done` | `T12` |
| `T14` | Native `500 Hz` encoder, cache reuse, configs & `dev_500hz` smoke | `done` | `T13` |
| `T15` | Full `500 Hz` cache build & 8-run Fold-10 + OOD benchmark suite | `done` | `T14` |
| `T16` | Dual-rate Explorer (`100 Hz` + `500 Hz`), Vercel bundle & sync | `done` | `T15` |
| `T17` | Comprehensive overview figures, tables & README showcase | `done` | `T16` |
| `T18` | `v0.5` core ML, extractor, normalizer, eval & visualizer upgrades | `done` | `T17` |
| `T19` | `v0.5` Explorer security/parity, packaging, `dev` smoke & expanded tests | `done` | `T18` |
| `T20` | `v0.5` full cache rebuild (`100`+`500 Hz`), Zenodo audit & 27-run retrain | `done` | `T19` |
| `T21` | `v0.5` final figures, 9 tables, static Vercel, tests & docs sync | `done` | `T20` |
| `T22` | Concept–task relationship analysis (Age & Sex) | `done` | `T21` |
| `T23` | Predefined counterfactual steering (Explorer & API) | `done` | `T22` |
| `T24` | Precalculated Explorer store, sharded Vercel & zero-PyTorch Docker | `done` | `T23` |
| `T25` | Independent CBM (`cbm_independent`) training, 6-run suite & Explorer comparison | `done` | `T24` |
| `T26` | Rename `cbm_detached` → `cbm_sequential` & upgrade Section `04` table | `done` | `T25` |
| `T27` | Explorer Overview landing tab & progressive-disclosure declutter | `done` | `T26` |

---

## T1: Environment, configs & README scaffold
- **Status**: `done`
- **Depends on**: —
- **Files**: `.venv/`, `requirements.txt`, `explorer/requirements-explorer.txt`, `.gitignore`, `src/__init__.py`, `configs/ptbxl_rich.yaml`, `configs/ptbxl_minimal.yaml`, `configs/ptbxl_minimal_subset.yaml`, `configs/dev.yaml`, `README.md`
- **Done when**: `.venv` installs all core & Explorer dependencies (including `torch` with CUDA, `neurokit2`, `wfdb`, `h5py`, `pyarrow`, `fastapi`, `uvicorn`, `scikit-learn`, `scipy`, `matplotlib`, `pyyaml`, `pandas`), all 4 YAML configs validate, and `.gitignore` excludes `.venv/`, `data/cache/`, `runs/`, `checkpoints/`, `*.pt`, `*.h5`, `*.parquet`, `explorer/vercel/`.
- **Run**: `.venv/bin/python -c "import torch, neurokit2, wfdb, h5py, pyarrow, fastapi, yaml, glob; cfgs = [yaml.safe_load(open(p)) for p in sorted(glob.glob('configs/*.yaml'))]; print('CUDA:', torch.cuda.is_available(), torch.cuda.device_count(), 'Torch:', torch.__version__, 'Configs:', len(cfgs))"`

## T2: Concept schemas (`minimal`/`minimal_subset`/`rich`), normalizer & utils
- **Status**: `done`
- **Depends on**: `T1`
- **Files**: `src/concepts/__init__.py`, `src/concepts/schema.py`, `src/concepts/interventions.py`, `src/utils.py`, `tests/__init__.py`, `tests/test_schema.py`
- **Done when**: Unified `42`-feature schema slices cleanly into `minimal` (`12`), `minimal_subset` (`12`, strict subset of `rich`), and `rich` (`38`) matching `spec.md`; `ConceptNormalizer` fits strictly on `train` observed (`mask == 1`) values; physiological coupling works in `apply_intervention`; `sex_is_male` + 6-class `--age-bins` helpers handle all 4 cohorts; `tests/test_schema.py` passes.
- **Run**: `.venv/bin/python -m unittest -v tests/test_schema.py`

## T3: `500 Hz` NeuroKit2 concept extractor & Zenodo audit
- **Status**: `done`
- **Depends on**: `T2`
- **Files**: `src/concepts/extractor.py`, `src/concepts/validate_zenodo.py`
- **Done when**: `500 Hz` extractor emits the `42`-feature canonical vector (beat-level presence fractions `[0, 1]`, TP-baseline physical mV, precordial voltages, frontal axes, HRV) slicing cleanly to `minimal`, `minimal_subset`, and `rich`; Zenodo 7610236 benchmark audits overlapping wave/interval concepts alongside physiological sanity & missingness checks under `runs/validation/zenodo_extractor_audit/`.
- **Run**: `.venv/bin/python -m src.concepts.validate_zenodo --max-records 500 --out-dir runs/validation/zenodo_extractor_audit`

## T4: Read-only data bridge, cache builder & PyTorch datasets
- **Status**: `done`
- **Depends on**: `T3`
- **Files**: `src/data/__init__.py`, `src/data/repo_bridge.py`, `src/data/build_cache.py`, `src/data/datasets.py`, `tests/test_data.py`
- **Done when**: `repo_bridge.py` loads PTB-XL (`strat_fold 1–8 / 9 / 10`, `18 <= age <= 89`, `sex == 0 -> Male (1)`, `max_error_severity <= 2`, `err_longitudinal_demo_conflict == 0`) and OOD `combined` shards (`georgia_ecg`, `chapman_shaoxing`, `code15`) read-only; `build_cache.py --preset dev` builds `100 Hz` calibrated-mV caches + train-only `ConceptNormalizer` with zero patient overlap; `tests/test_data.py` passes.
- **Run**: `.venv/bin/python -m src.data.build_cache --preset dev --out-dir data/cache/dev && .venv/bin/python -m unittest -v tests/test_data.py`

## T5: 5 model families, losses & core unit tests
- **Status**: `done`
- **Depends on**: `T2`
- **Files**: `src/models/__init__.py`, `src/models/encoder.py`, `src/models/cbm.py`, `src/models/losses.py`, `tests/test_models.py`
- **Done when**: `TemporalEncoder1D` and all 5 model families (`cbm_detached`, `cbm_joint`, continuous `cem`, `multitask`, `blackbox`) support `--task age|sex|both`, optional `--age-bins`, `minimal`/`minimal_subset`/`rich` bottlenecks, heteroscedastic concept uncertainty, MC-Dropout, soft BCE presence, periodic angular axis loss (`1 - cos Δθ`), and standardized age loss; `tests/test_models.py` passes.
- **Run**: `.venv/bin/python -m unittest -v tests/test_models.py`

## T6: Training CLI (`age` / `sex` / `both`, `--age-bins`) & dev smoke
- **Status**: `done`
- **Depends on**: `T4`, `T5`
- **Files**: `src/train.py`
- **Done when**: `src/train.py` trains all 5 model families (including 2-stage sequential `cbm_detached`) across `--task age|sex|both` (plus `--age-bins`) and `--concept-set minimal|minimal_subset|rich` with BF16/TF32, early stopping, and checkpoint saving (`model.pt`, `normalizer.json`, `config.yaml`); dev smoke runs pass for `age`, `sex`, and `both`.
- **Run**: `.venv/bin/python -m src.train --config configs/dev.yaml --task both --age-bins --concept-set rich --model-type cbm_detached --run-dir runs/smoke_both`

## T7: Evaluation, interventions, leakage probes & full zero-shot OOD
- **Status**: `done`
- **Depends on**: `T6`
- **Files**: `src/evaluate.py`, `src/eval_ood.py`, `tests/test_eval.py`
- **Done when**: `evaluate.py` reports Age (`MAE`, `RMSE`, `R²`, `r`, superclass-stratified ECG-age gap `Δ_age`), optional Age-bin (`Acc`, `Macro-F1`), Sex (`AUROC`, `Acc`, `F1`, `ECE`, `Brier`), concept accuracy/MAE, aleatoric/epistemic uncertainty, intervention curves, counterfactual sensitivity, Excess Leakage `Δ`, Concept OIS, and Embedding Residual Probe; `eval_ood.py` evaluates zero-shot Age/Sex + `500 Hz` concept fidelity across Georgia, Chapman-Shaoxing, and CODE-15%; `tests/test_eval.py` passes.
- **Run**: `.venv/bin/python -m unittest -v tests/test_eval.py`

## T8: Dual-GPU experiment runner, collector & publication plots
- **Status**: `done`
- **Depends on**: `T7`
- **Files**: `experiments/run_all.sh`, `experiments/collect_results.py`, `src/visualize.py`
- **Done when**: `experiments/run_all.sh --dry-run` prints the focused `19`-run dual-GPU matrix (`5` models × `3` concept sets on `--task both --age-bins` = `13` unique runs + `6` single-task `age`/`sex` `rich` runs + Fold-10 & full OOD eval), `collect_results.py` aggregates JSON/MD summaries, and `src/visualize.py` generates publication-grade figures in `assets/`.
- **Run**: `bash experiments/run_all.sh --dry-run && .venv/bin/python -m py_compile experiments/collect_results.py src/visualize.py`

## T9: Full PTB-XL training & Fold-10 + OOD benchmark execution
- **Status**: `done`
- **Depends on**: `T8`
- **Files**: `data/cache/full/`, `runs/full/`, `experiments/results/summary.json`, `experiments/results/summary.md`, `assets/`, `.agents/evidence.md`, `README.md`
- **Done when**: Full PTB-XL cache (`20,481` adult records) and full OOD caches (`117,857` clean adult records across Georgia `8,770`, Chapman-Shaoxing `29,336`, CODE-15% `79,751`) are built; all `19` training runs, Fold-10 evaluations, and full zero-shot OOD evaluations complete on `2× RTX A6000`; `experiments/results/summary.{json,md}`, `assets/` figures, `.agents/evidence.md`, and `README.md` are updated with observed metrics.
- **Run**: `.venv/bin/python experiments/collect_results.py --runs-dir runs/full --out-dir experiments/results`

## T10: Interactive FastAPI + D3 v7 Explorer (PTB-XL & OOD showcase)
- **Status**: `done`
- **Depends on**: `T9`
- **Files**: `explorer/app.py`, `explorer/index.html`, `explorer/run.sh`, `explorer/static/main.js`, `explorer/static/styles.css`, `explorer/static/d3.v7.min.js`, `tests/test_explorer.py`
- **Done when**: FastAPI backend exposes `/health`, `/datasets`, `/records`, `/records/{idx}`, `/infer`, `/intervene`, and `/benchmarks`; D3 v7 UI lets users switch PTB-XL Fold 10 and OOD cohorts (Georgia, Chapman-Shaoxing, CODE-15%), toggle `rich` / `minimal_subset` / `minimal` models, intervene on heartbeat concepts live to observe Age & Sex shifts with uncertainty bars, and inspect benchmark tables; `tests/test_explorer.py` passes.
- **Run**: `.venv/bin/python -m unittest -v tests/test_explorer.py`

## T11: Docker Compose, static Vercel bundle & final regression sync
- **Status**: `done`
- **Depends on**: `T10`
- **Files**: `explorer/Dockerfile`, `explorer/Dockerfile.dockerignore`, `explorer/docker-compose.yml`, `explorer/docker-compose.gpu.yml`, `explorer/.env.example`, `explorer/build_vercel.py`, `explorer/vercel/`, `.agents/evidence.md`, `README.md`
- **Done when**: Docker build/config validates with `GET /health`; `explorer/build_vercel.py` produces a self-contained static bundle under `explorer/vercel/` (`~48` curated records with `CBM+CEM` JS interventions, `< 50 MB`) with `?api=` live backend passthrough; full `unittest` suite passes after final edits; `.agents/evidence.md` checklist and `README.md` are completely synchronized.
- **Run**: `.venv/bin/python explorer/build_vercel.py --out-dir explorer/vercel && du -sh explorer/vercel && .venv/bin/python -m unittest discover -s tests -v`

## T12: Explorer best-models-by-task quick-picks & summary cards
- **Status**: `done`
- **Depends on**: `T11`
- **Files**: `explorer/app.py`, `explorer/build_vercel.py`, `explorer/index.html`, `explorer/static/styles.css`, `explorer/static/main.js`, `tests/test_explorer.py`
- **Done when**: `GET /datasets` and `bundle.json` include `best_models` across `both`, `age`, and `sex` tasks; Workspace shows one-click task quick-pick pills and Benchmarks shows summary cards; `tests/test_explorer.py` and full `unittest` suite pass, and `explorer/vercel/` is rebuilt (`< 50 MB`).
- **Run**: `.venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --runs-dir runs/full --out-dir explorer/vercel && du -sh explorer/vercel && .venv/bin/python -m unittest discover -s tests -v`

## T13: Post-review bug fixes & Explorer parity hardening
- **Status**: `done`
- **Depends on**: `T12`
- **Files**: `src/models/cbm.py`, `src/models/losses.py`, `src/data/datasets.py`, `src/data/build_cache.py`, `src/evaluate.py`, `src/eval_ood.py`, `src/concepts/validate_zenodo.py`, `src/visualize.py`, `experiments/run_all.sh`, `explorer/app.py`, `explorer/static/main.js`, `tests/test_models.py`, `tests/test_eval.py`, `tests/test_explorer.py`, `explorer/vercel/`, `.agents/evidence.md`, `README.md`
- **Done when**: Bernoulli aleatoric variance (`#1`, `#8`), Explorer in-place slider updates (`#2`), static intervention forward-mask/`std_norm` parity (`#3`), `compute_best_models` safe formatting (`#4`), live `/infer` vs `/intervene` baseline consistency (`#5`), signed CEM weights (`#6`), eval angle wrapping (`#7`), checkpoint normalizer reuse (`#9`), Benchmarks chart fixes (`#10`), and hygiene/script fixes (`#13`–`#18`) are applied without retraining; regression tests pass, `explorer/vercel/` rebuilds (`< 50 MB`), and docs sync.
- **Run**: `.venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --runs-dir runs/full --out-dir explorer/vercel && du -sh explorer/vercel && .venv/bin/python -m unittest discover -s tests -v && bash -n experiments/run_all.sh`

## T14: Native `500 Hz` encoder, cache reuse, configs & `dev_500hz` smoke
- **Status**: `done`
- **Depends on**: `T13`
- **Files**: `src/models/encoder.py`, `src/models/cbm.py`, `src/data/datasets.py`, `src/data/build_cache.py`, `configs/ptbxl_rich_500hz.yaml`, `configs/ptbxl_minimal_subset_500hz.yaml`, `configs/dev_500hz.yaml`, `src/train.py`, `src/evaluate.py`, `src/eval_ood.py`, `experiments/run_500hz.sh`, `experiments/collect_results.py`, `src/visualize.py`, `tests/test_models.py`
- **Done when**: `TemporalEncoder1D(input_sr=500)` keeps `100 Hz` stem bit-identical while handling `(B, 12, 5000)`; `build_cache.py --sampling-rate 500 --reuse-concepts-from` builds record-aligned `500 Hz` HDF5 caches without re-running NeuroKit2; `run_500hz.sh --dry-run` validates the 8-run matrix; `dev_500hz` cache + smoke run + `unittest` pass.
- **Run**: `bash -n experiments/run_500hz.sh && bash experiments/run_500hz.sh --dry-run && .venv/bin/python -m unittest discover -s tests -v`

## T15: Full `500 Hz` cache build & 8-run Fold-10 + OOD benchmark suite
- **Status**: `done`
- **Depends on**: `T14`
- **Files**: `data/cache/full_500hz/`, `runs/full/`, `experiments/results/summary.json`, `experiments/results/summary.md`, `assets/comparison_100hz_vs_500hz.png`, `.agents/evidence.md`
- **Done when**: `data/cache/full_500hz` builds with exact `record_id` parity against `data/cache/full`; all 8 `500 Hz` models train and finish Fold-10 (`2,061`) + full zero-shot OOD (`117,857`) evaluation on `2× RTX A6000`; `summary.{json,md}` lists all `27` runs (`19` @ `100 Hz` + `8` @ `500 Hz`) and `assets/comparison_100hz_vs_500hz.png` renders cleanly.
- **Run**: `bash experiments/run_500hz.sh --full --gpu0 0 --gpu1 1 --workers 16`

## T16: Dual-rate Explorer (`100 Hz` + `500 Hz`), Vercel bundle & sync
- **Status**: `done`
- **Depends on**: `T15`
- **Files**: `explorer/app.py`, `explorer/build_vercel.py`, `explorer/index.html`, `explorer/static/main.js`, `explorer/docker-compose.yml`, `explorer/.env.example`, `explorer/vercel/`, `tests/test_explorer.py`, `.agents/evidence.md`, `README.md`
- **Done when**: Live FastAPI Explorer routes `100 Hz` and `500 Hz` models dynamically via `CACHE_DIR_500HZ`, `build_vercel.py` exports precomputed `500 Hz` predictions while keeping `100 Hz` display waveforms (`< 50 MB`) with `< 1e-3` JS/PyTorch parity, UI surfaces `100 Hz` vs `500 Hz` badges/filter, all tests pass, and `README.md` is synchronized.
- **Run**: `.venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --cache-dir-500hz data/cache/full_500hz --runs-dir runs/full --out-dir explorer/vercel && du -sh explorer/vercel && .venv/bin/python -m unittest discover -s tests -v`

## T17: Comprehensive overview figures, tables & README showcase
- **Status**: `done`
- **Depends on**: `T16`
- **Files**: `experiments/collect_results.py`, `experiments/results/summary.json`, `experiments/results/summary.md`, `src/visualize.py`, `assets/`, `README.md`, `.agents/evidence.md`
- **Done when**: `experiments/collect_results.py` generates all overview tables in `experiments/results/summary.md` (plus `cohorts` metadata in `summary.json`); `src/visualize.py` generates all 12 300-DPI figures in `assets/` (verified visually via `read_file`); `explorer/vercel/` rebuilds (`< 50 MB`, `[Parity OK]`); full `unittest` suite passes and `README.md`/`.agents/evidence.md` are synced.
- **Run**: `.venv/bin/python experiments/collect_results.py --runs-dir runs/full --out-dir experiments/results --cache-dir data/cache/full && .venv/bin/python -m src.visualize --runs-dir runs/full --summary experiments/results/summary.json --out-dir assets --cache-dir data/cache/full && .venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --cache-dir-500hz data/cache/full_500hz --runs-dir runs/full --out-dir explorer/vercel && .venv/bin/python -m unittest discover -s tests -v`

## T18: `v0.5` core ML, extractor, normalizer, eval & visualizer upgrades
- **Status**: `done`
- **Depends on**: `T17`
- **Files**: `src/concepts/extractor.py`, `src/concepts/validate_zenodo.py`, `src/concepts/schema.py`, `src/concepts/interventions.py`, `src/models/cbm.py`, `src/models/losses.py`, `src/data/repo_bridge.py`, `src/data/build_cache.py`, `src/train.py`, `src/evaluate.py`, `src/eval_ood.py`, `src/visualize.py`, `experiments/collect_results.py`, `experiments/run_all.sh`, `experiments/run_500hz.sh`, `configs/*.yaml`
- **Done when**: Circular `(sin θ, cos θ)` frontal axes + MC stats, non-clipping `ConceptNormalizer.transform`, non-degenerate `R_present` + single-lead-consistent `extractor.py`, full coupling in `interventions.py`, sample-weighted losses, unobserved-slot detach + `Excess Leakage Δ` audit, `input_sr` guard, patient-grouped leakage CV, `visualize.py` edge-case safety, and `run_*.sh --force` / `--cache-dir` updates compile cleanly.
- **Run**: `.venv/bin/python -m py_compile $(find src experiments -name '*.py') && bash -n experiments/run_all.sh experiments/run_500hz.sh`

## T19: `v0.5` Explorer security/parity, packaging, `dev` smoke & expanded tests
- **Status**: `done`
- **Depends on**: `T18`
- **Files**: `explorer/app.py`, `explorer/build_vercel.py`, `explorer/static/main.js`, `explorer/requirements-explorer.txt`, `.dockerignore`, `.gitignore`, `explorer/docker-compose.yml`, `explorer/docker-compose.gpu.yml`, `explorer/.env.example`, `tests/*.py`
- **Done when**: Explorer whitelist, DOM XSS, `n_mc`/CORS, non-finite overrides, HDF5 `lifespan`, `blackbox`, `Apply GT`, `compute_best_models`, `_detect_cache_dir_500hz`, and `vercel.json` rule order are fixed; `dev`/`dev_500hz` + `runs/smoke_*` are rebuilt; all expanded unit tests pass (`unittest discover`).
- **Run**: `.venv/bin/python -m unittest discover -s tests -v`

## T20: `v0.5` full cache rebuild (`100`+`500 Hz`), Zenodo audit & 27-run retrain
- **Status**: `done`
- **Depends on**: `T19`
- **Files**: `runs/validation/zenodo_extractor_audit/`, `data/cache/full/`, `data/cache/full_500hz/`, `runs/full/`, `experiments/results/summary.{json,md}`, `assets/`
- **Done when**: Zenodo audit + `full`/`full_500hz` caches + all 19 (`100 Hz`) and 8 (`500 Hz`) models retrain cleanly on `2× RTX A6000` with Fold-10 (`2,061`) & OOD (`117,857`) evaluations, collecting `27` runs into `summary.{json,md}` & `12` PNGs in `assets/`.
- **Run**: `.venv/bin/python experiments/collect_results.py --runs-dir runs/full --out-dir experiments/results --cache-dir data/cache/full && .venv/bin/python -m src.visualize --runs-dir runs/full --summary experiments/results/summary.json --out-dir assets --cache-dir data/cache/full`

## T21: `v0.5` final figures, 9 tables, static Vercel, tests & docs sync
- **Status**: `done`
- **Depends on**: `T20`
- **Files**: `explorer/vercel/`, `README.md`, `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`
- **Done when**: Updated `assets/` figures visually verified; `explorer/vercel/` rebuilt (`< 50 MB`, `19/19` `[Parity OK]` < `1e-3`); live FastAPI vs static parity passes across `100 Hz`, `500 Hz`, `cbm_detached`, and `blackbox`; full `unittest` suite + Docker Compose config pass; `README.md` accurately reflects all `v0.5` metrics & fixes all prior doc drift.
- **Run**: `.venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --cache-dir-500hz data/cache/full_500hz --runs-dir runs/full --out-dir explorer/vercel && du -sh explorer/vercel && .venv/bin/python -m unittest discover -s tests -v`

## T22: Concept–task relationship analysis (Age & Sex)
- **Status**: `done`
- **Depends on**: `T21`
- **Files**: `src/concept_relationships.py`, `experiments/results/concept_task_relationships.{json,md}`, `src/visualize.py`, `assets/`, `experiments/run_all.sh`, `experiments/run_500hz.sh`, `explorer/app.py`, `explorer/build_vercel.py`, `explorer/index.html`, `explorer/static/main.js`, `explorer/static/styles.css`, `tests/test_relationships.py`, `tests/test_explorer.py`, `README.md`
- **Done when**: `src/concept_relationships.py` generates NaN-free `concept_task_relationships.{json,md}` across all `42`/`38` concepts, `6` cohorts, `7` physiological groups (Standalone & LOGO), Sex×Age decade trajectories, collinearity & model-physiology alignment; `3` new 300-DPI figures render cleanly (`15` total in `assets/`); Explorer Section `05` displays interactive scatter, group bar, trajectory, and table views in both Live FastAPI and static Vercel (`< 50 MB`); full `unittest` suite + live/static parity pass; `README.md` & `.agents/` are synchronized.
- **Run**: `.venv/bin/python -m src.concept_relationships --cache-dir data/cache/full --runs-dir runs/full --out-dir experiments/results && .venv/bin/python -m src.visualize --runs-dir runs/full --summary experiments/results/summary.json --out-dir assets --cache-dir data/cache/full && .venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --cache-dir-500hz data/cache/full_500hz --runs-dir runs/full --out-dir explorer/vercel && .venv/bin/python -m unittest discover -s tests -v`

## T23: Predefined counterfactual steering (Explorer & API)
- **Status**: `done`
- **Depends on**: `T22`
- **Files**: `src/concepts/counterfactuals.py`, `explorer/app.py`, `explorer/index.html`, `explorer/static/styles.css`, `explorer/static/main.js`, `tests/test_counterfactuals.py`, `tests/test_explorer.py`, `README.md`, `explorer/vercel/`
- **Done when**: `solve_counterfactual` and `COUNTERFACTUAL_PRESETS` steer concepts automatically within physiological bounds to flip Sex, shift Age / decade class, or flip both (`POST /counterfactual` + mirrored `solveCounterfactualJS` in static Vercel); Explorer Section `03` renders preset buttons + result banner; full `unittest` suite + parity checks pass; `README.md` & `.agents/` are synchronized.
- **Run**: `.venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --cache-dir-500hz data/cache/full_500hz --runs-dir runs/full --out-dir explorer/vercel && .venv/bin/python -m unittest discover -s tests -v`

## T24: Precalculated Explorer store, sharded Vercel & zero-PyTorch Docker
- **Status**: `done`
- **Depends on**: `T23`
- **Files**: `src/utils.py`, `src/concepts/counterfactuals.py`, `explorer/build_vercel.py`, `explorer/app.py`, `explorer/static/main.js`, `explorer/run.sh`, `explorer/requirements-precalc.txt`, `explorer/Dockerfile.precalc`, `explorer/docker-compose.precalc.yml`, `explorer/precalc/`, `explorer/vercel/`, `tests/test_explorer.py`, `README.md`
- **Done when**: `explorer/build_vercel.py` runs batched GPU inference + precalculates default counterfactuals into sharded `explorer/vercel/static/` (`manifest.json`, `benchmarks.json`, `records/<ds>/<idx>.json`; `< 50 MB`) and gzipped `explorer/precalc/` (`< 10 MB`); `explorer/app.py` supports pure-NumPy `ECG_EXPLORER_MODE=precalc` (tested with `torch`/`h5py` disabled) + live LRU response caches matching live PyTorch within `< 1e-3`; `explorer/static/main.js` lazy-loads shards and uses precalculated counterfactuals; `Dockerfile.precalc` / `docker-compose.precalc.yml` / `./explorer/run.sh --precalc` validate; full `unittest` suite & doc sync pass.
- **Run**: `.venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --cache-dir-500hz data/cache/full_500hz --runs-dir runs/full --out-dir explorer/vercel --precalc-dir explorer/precalc && .venv/bin/python -m unittest discover -s tests -v && docker compose -f explorer/docker-compose.precalc.yml config >/dev/null`

## T25: Independent CBM (`cbm_independent`) training, 6-run suite & Explorer comparison
- **Status**: `done`
- **Depends on**: `T24`
- **Files**: `src/models/cbm.py`, `src/train.py`, `src/evaluate.py`, `src/eval_ood.py`, `src/concept_relationships.py`, `src/visualize.py`, `experiments/run_all.sh`, `experiments/run_500hz.sh`, `experiments/collect_results.py`, `explorer/app.py`, `explorer/build_vercel.py`, `explorer/index.html`, `explorer/static/styles.css`, `explorer/static/main.js`, `explorer/precalc/`, `explorer/vercel/`, `tests/test_models.py`, `tests/test_explorer.py`, `README.md`
- **Done when**: `cbm_independent` (Stage 2 trained on ground-truth normalized concepts `b["concepts_norm"]`, with `--init-stage1-from` checkpoint reuse from matched `cbm_detached` runs) is implemented and unit-tested; all `6` matched runs (`rich_both`, `minimal_subset_both`, `minimal_both`, `rich_age`, `rich_sex`, `rich_both_500hz`) train and evaluate on PTB-XL Fold 10 + full OOD (`117,857` records); `collect_results.py` (`33` runs, Table 10), `concept_relationships.py`, and `visualize.py` update cleanly; Explorer (`app.py`, `--reuse-precalc` builder, UI Sections `00`–`05` + Workspace banner, `explorer/precalc/` `< 15 MB`, `explorer/vercel/` `< 50 MB`) passes live/precalc/static parity; full `unittest` suite, `py_compile`, `bash -n`, Docker Compose checks, `test ! -e pyproject.toml`, and doc sync pass.
- **Run**: `.venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --cache-dir-500hz data/cache/full_500hz --runs-dir runs/full --out-dir explorer/vercel --precalc-dir explorer/precalc --reuse-precalc explorer/precalc && (cd explorer && python3 build_vercel_from_precalc.py --precalc-dir precalc --out-dir vercel) && .venv/bin/python -m unittest discover -s tests -v`

## T26: Rename `cbm_detached` → `cbm_sequential` & upgrade Section `04` table
- **Status**: `done`
- **Depends on**: `T25`
- **Files**: `src/models/cbm.py`, `src/train.py`, `src/evaluate.py`, `src/eval_ood.py`, `src/concept_relationships.py`, `src/visualize.py`, `configs/*.yaml`, `experiments/run_all.sh`, `experiments/run_500hz.sh`, `experiments/collect_results.py`, `explorer/app.py`, `explorer/index.html`, `explorer/static/styles.css`, `explorer/static/main.js`, `explorer/precalc/`, `explorer/vercel/`, `assets/`, `tests/`, `README.md`
- **Done when**: Canonical model identifier `cbm_detached` is renamed to `cbm_sequential` across code, configs, orchestrators, Collector, Visualizer, Explorer, tests, and docs with legacy `"cbm_detached"` alias normalization (`normalize_model_type`); existing full and smoke checkpoints/JSONs are migrated in-place without retraining; `collect_results.py`, `concept_relationships.py`, and `visualize.py` regenerate cleanly; Explorer Section `04` displays the upgraded **6-Family Architectural Comparison & Intervention Mechanics** table (`33`-run metrics, badges, active-row highlight); `explorer/precalc/` & `explorer/vercel/` rebuild cleanly with `--reuse-precalc`; full `unittest` suite, `py_compile`, `bash -n`, Docker Compose configs, `test ! -e pyproject.toml`, and `README.md` sync pass.
- **Run**: `.venv/bin/python experiments/collect_results.py --runs-dir runs/full --out-dir experiments/results --cache-dir data/cache/full && .venv/bin/python -m src.concept_relationships --cache-dir data/cache/full --runs-dir runs/full --out-dir experiments/results && .venv/bin/python -m src.visualize --runs-dir runs/full --summary experiments/results/summary.json --out-dir assets --cache-dir data/cache/full --relationships experiments/results/concept_task_relationships.json && .venv/bin/python explorer/build_vercel.py --cache-dir data/cache/full --cache-dir-500hz data/cache/full_500hz --runs-dir runs/full --out-dir explorer/vercel --precalc-dir explorer/precalc --reuse-precalc explorer/precalc && (cd explorer && python3 build_vercel_from_precalc.py --precalc-dir precalc --out-dir vercel) && .venv/bin/python -m unittest discover -s tests -v`

## T27: Explorer Overview landing tab & progressive-disclosure declutter
- **Status**: `done`
- **Depends on**: `T26`
- **Files**: `explorer/index.html`, `explorer/static/styles.css`, `explorer/static/main.js`, `explorer/vercel/`, `tests/test_explorer.py`, `README.md`
- **Done when**: Explorer defaults to a calm **Overview** tab (`#tab-overview`) highlighting **What You Can Do** (4 clickable workflow launchers) and **Main Study Findings** (4 metric-backed takeaway cards with deep-link actions); Workspace declutters controls via collapsed `<details>` drawers (`#best-models-drawer`, `#record-browser-drawer`), slim 1-line `#active-arch-banner`, smart default concept-group collapsing (`1`, `2`, `3`, `7` collapsed on initial `rich` load; auto-expand on pin/CF; `#toggle-groups-btn`), and collapsed `#zenodo-audit-drawer` in Benchmarks; `explorer/vercel/` unpacks cleanly (`< 50 MB`, byte-identical CSS/JS); full `unittest` suite, `py_compile`, Docker Compose checks, `test ! -e pyproject.toml`, and `README.md` sync pass.
- **Run**: `(cd explorer && python3 build_vercel_from_precalc.py --precalc-dir precalc --out-dir vercel) && cmp -s explorer/static/main.js explorer/vercel/static/main.js && cmp -s explorer/static/styles.css explorer/vercel/static/styles.css && .venv/bin/python -m unittest discover -s tests -v`

---

## Not allowed

- **No `pyproject.toml`**: Use `requirements.txt`, `explorer/requirements-explorer.txt`, and the `src/` layout only.
- **No sibling repo edits**: Never modify, write to, or install packages into `../ecg-data-repo` or `../ecg-heartbeat-cbm`.
- **No amplitude-destroying normalization**: Never apply per-record or per-lead z-score normalization to input waveforms before `TemporalEncoder1D`; preserve calibrated physical mV amplitudes.
- **No OOD training or split leakage**: Never train, tune, or fit `ConceptNormalizer` on PTB-XL val/test folds (`9`, `10`) or on Georgia, Chapman-Shaoxing, CODE-15%, or MIMIC-IV-ECG.
- **No raw data or artifact commits**: Never commit `.venv/`, `data/cache/`, `runs/`, `checkpoints/`, `explorer/vercel/`, `*.pt`, `*.h5`, or `*.parquet`.
