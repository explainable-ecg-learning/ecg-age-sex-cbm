# Repository Agent Rules (`AGENTS.md` / `agent.md`)

> Always-on workspace rules for AI coding agents working in this repository (`ecg-age-sex-cbm`). Living inside `.agents/` alongside `spec.md`, `tasks.md`, and `evidence.md` (`agent.md` -> `AGENTS.md`, and `.agents/rules/AGENTS.md` -> `../AGENTS.md` for automatic rule discovery).

## 1. Spec-Coding Workflow (Mandatory on Every Task)

1. **Read before acting**: Before planning or editing code, read [`spec.md`](spec.md), [`tasks.md`](tasks.md), and [`evidence.md`](evidence.md).
2. **Respect spec boundaries**: Stay strictly within `spec.md` (`## Goal`, `## Concept Schema`, `## Out of scope`, `## Acceptance`) and `tasks.md` (`## Not allowed`). Never silently add unrequested scope, dependencies, or architectural changes. If requirements, schemas, or acceptance criteria change, update `spec.md` first (bump `Version`, update `Updated`, and append to `## Changelog`).
3. **Synchronize `tasks.md` continuously**:
   - Mark the active task `in_progress` in both the top `## Status Summary` table and the `## T<N>: ...` section when starting it.
   - Mark it `done` (or `blocked`) when its verification `Run` command passes after your final edit, updating `Files` if any paths changed.
4. **Record factual proof in `evidence.md`**:
   - After every test, audit, build, training run, evaluation, or Explorer check, append a row to `## Recorded runs` with the exact date, task ID, command, observed metrics/counts, artifact paths, and status.
   - Check off `- [x]` items in `## Before merge` **only** after directly observing the verification command pass after your final edit. Never extrapolate, estimate, or invent metrics.
5. **Keep `README.md` synchronized after every prompt**: Review and update [`README.md`](../README.md) after every prompt/task so capabilities, commands, architecture, project layout, and reported metrics stay accurate and consistent with the codebase.

## 2. Hard Repository Invariants

- **No `pyproject.toml`**: Use `requirements.txt`, `explorer/requirements-explorer.txt`, and the `src/` layout. Do not create `pyproject.toml`.
- **Read-only sibling repositories**: Never write to, modify, or install packages into sibling `../ecg-data-repo` or `../ecg-heartbeat-cbm`.
- **Calibrated Physical Millivolts**: Preserve calibrated physical mV amplitudes (`100 Hz` `(12, 1000)` and native `500 Hz` `(12, 5000)` waveforms); never apply per-record or per-lead z-score normalization before `TemporalEncoder1D`.
- **Exact Target Harmonization & Zero Leakage**: Enforce `sex_is_male` (`1 = Male`, `0 = Female`; PTB-XL `sex == 0 -> 1`, `sex == 1 -> 0`), exclude `age == 300`, `<18`, and `err_longitudinal_demo_conflict != 0`, train strictly on PTB-XL `strat_fold 1–8`, fit `ConceptNormalizer` strictly on `train` observed (`mask == 1`) concepts, and keep Georgia, Chapman-Shaoxing, and CODE-15% strictly as zero-shot OOD evaluation cohorts.
- **Clean git hygiene**: Keep `.venv/`, `data/cache/`, `runs/`, `checkpoints/`, `explorer/vercel/`, `*.pt`, `*.h5`, and `*.parquet` gitignored.

## 3. Definition of Done

A task is complete **only when**:
1. Its verification command in `tasks.md` runs and passes after the final edit;
2. `tasks.md` status is updated in both `## Status Summary` and the task detail section;
3. `evidence.md` contains the recorded run row and any newly satisfied checklist items;
4. `spec.md` remains consistent with the implementation; and
5. [`README.md`](../README.md) has been reviewed and updated to reflect any user-facing changes.
