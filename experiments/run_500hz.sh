#!/usr/bin/env bash
# Dual-GPU 500 Hz experiment suite orchestrator (focused 8-run matrix + Fold-10 & full OOD eval).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${REPO_ROOT}/.venv/bin/python"
MODE="full"
DRY_RUN=0
SKIP_CACHE=0
FORCE=0
GPU0=0
GPU1=1
WORKERS=16

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --dev) MODE="dev"; shift ;;
    --full) MODE="full"; shift ;;
    --skip-cache) SKIP_CACHE=1; shift ;;
    --force) FORCE=1; shift ;;
    --gpu0) GPU0="$2"; shift 2 ;;
    --gpu1) GPU1="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

if [[ "${MODE}" == "dev" ]]; then
  SRC_CACHE_DIR="data/cache/dev"
  CACHE_DIR="data/cache/dev_500hz"
  RUNS_DIR="runs/dev"
  RESULTS_DIR="experiments/results_dev"
  EXTRA_TRAIN_ARGS="--epochs 4 --stage1-epochs 2 --stage2-epochs 2 --batch-size 64"
else
  SRC_CACHE_DIR="data/cache/full"
  CACHE_DIR="data/cache/full_500hz"
  RUNS_DIR="runs/full"
  RESULTS_DIR="experiments/results"
  EXTRA_TRAIN_ARGS=""
fi

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN] $*"
  else
    eval "$@"
  fi
}

echo "=== ECG-AgeSex-CBM 500 Hz Suite (mode=${MODE}, gpu0=${GPU0}, gpu1=${GPU1}, workers=${WORKERS}) ==="

# 1. Build 500 Hz Cache reusing 500 Hz-extracted concepts from the aligned 100 Hz cache
if [[ "${SKIP_CACHE}" -eq 0 ]]; then
  FORCE_FLAG=""
  if [[ "${FORCE}" -eq 1 ]]; then
    FORCE_FLAG="--force"
  fi
  run_cmd "${PYTHON} -m src.data.build_cache --preset ${MODE} --sampling-rate 500 --reuse-concepts-from ${SRC_CACHE_DIR} --out-dir ${CACHE_DIR} --workers ${WORKERS} ${FORCE_FLAG}"
fi

# 2. Define focused 9-run 500 Hz suite: name|config|concept_set|model_type|task|age_bins_flag|optional_init_stage1_from
JOBS=(
  "rich_both_cbm_sequential_500hz|configs/ptbxl_rich_500hz.yaml|rich|cbm_sequential|both|--age-bins|"
  "rich_both_cbm_joint_500hz|configs/ptbxl_rich_500hz.yaml|rich|cbm_joint|both|--age-bins|"
  "rich_both_cem_500hz|configs/ptbxl_rich_500hz.yaml|rich|cem|both|--age-bins|"
  "rich_both_multitask_500hz|configs/ptbxl_rich_500hz.yaml|rich|multitask|both|--age-bins|"
  "rich_both_blackbox_500hz|configs/ptbxl_rich_500hz.yaml|rich|blackbox|both|--age-bins|"
  "minimal_subset_both_cem_500hz|configs/ptbxl_minimal_subset_500hz.yaml|minimal_subset|cem|both|--age-bins|"
  "rich_age_cem_500hz|configs/ptbxl_rich_500hz.yaml|rich|cem|age|--age-bins|"
  "rich_sex_cem_500hz|configs/ptbxl_rich_500hz.yaml|rich|cem|sex|--no-age-bins|"
  "rich_both_cbm_independent_500hz|configs/ptbxl_rich_500hz.yaml|rich|cbm_independent|both|--age-bins|rich_both_cbm_sequential_500hz"
)

run_single_job() {
  local gpu="$1"
  local spec="$2"
  IFS='|' read -r name cfg cset mtype task abflag init_s1 <<< "${spec}"
  local rdir="${RUNS_DIR}/${name}"
  if [[ "${DRY_RUN}" -eq 0 && "${FORCE}" -eq 0 && -f "${rdir}/best_model.pt" && -f "${rdir}/eval_ptbxl_test.json" && -f "${rdir}/eval_ood.json" ]]; then
    echo "[SKIP] ${name} already evaluated (${rdir}/eval_ood.json)"
    return 0
  fi
  local init_flag=""
  if [[ -n "${init_s1}" ]]; then
    init_flag="--init-stage1-from ${RUNS_DIR}/${init_s1}"
  fi
  local cmd="CUDA_VISIBLE_DEVICES=${gpu} ${PYTHON} -m src.train --config ${cfg} --input-sr 500 --concept-set ${cset} --model-type ${mtype} --task ${task} ${abflag} ${init_flag} --cache-dir ${CACHE_DIR} --run-dir ${rdir} ${EXTRA_TRAIN_ARGS} && \
CUDA_VISIBLE_DEVICES=${gpu} ${PYTHON} -m src.evaluate --run-dir ${rdir} --cache-dir ${CACHE_DIR} --split test && \
CUDA_VISIBLE_DEVICES=${gpu} ${PYTHON} -m src.eval_ood --run-dir ${rdir} --cache-dir ${CACHE_DIR}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN GPU ${gpu}] (${name}): ${cmd}"
  else
    mkdir -p "${rdir}"
    echo "[START GPU ${gpu}] ${name} -> ${rdir}/job.log"
    eval "${cmd}" > "${rdir}/job.log" 2>&1
    echo "[DONE  GPU ${gpu}] ${name}"
  fi
}

# Launch in parallel pairs across GPU0 and GPU1 with paired error tracking
idx=0
total=${#JOBS[@]}
while [[ "${idx}" -lt "${total}" ]]; do
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    run_single_job "${GPU0}" "${JOBS[$idx]}"
    if [[ $((idx + 1)) -lt "${total}" ]]; then
      run_single_job "${GPU1}" "${JOBS[$((idx + 1))]}"
    fi
  else
    run_single_job "${GPU0}" "${JOBS[$idx]}" &
    pid0=$!
    pid1=""
    if [[ $((idx + 1)) -lt "${total}" ]]; then
      run_single_job "${GPU1}" "${JOBS[$((idx + 1))]}" &
      pid1=$!
    fi
    status0=0
    status1=0
    wait "${pid0}" || status0=$?
    if [[ -n "${pid1}" ]]; then
      wait "${pid1}" || status1=$?
    fi
    if [[ "${status0}" -ne 0 || "${status1}" -ne 0 ]]; then
      echo "[ERROR] 500 Hz job pair failed (gpu0=${status0}, gpu1=${status1})" >&2
      exit 1
    fi
  fi
  idx=$((idx + 2))
done

# 3. Collect all results (100 Hz + 500 Hz), update concept-task relationships & render figures
run_cmd "${PYTHON} experiments/collect_results.py --runs-dir ${RUNS_DIR} --out-dir ${RESULTS_DIR} --cache-dir ${SRC_CACHE_DIR}"
run_cmd "${PYTHON} -m src.concept_relationships --cache-dir ${SRC_CACHE_DIR} --runs-dir ${RUNS_DIR} --out-dir ${RESULTS_DIR}"
if [[ "${MODE}" == "full" ]]; then
  run_cmd "${PYTHON} -m src.visualize --runs-dir ${RUNS_DIR} --summary ${RESULTS_DIR}/summary.json --out-dir assets --cache-dir ${SRC_CACHE_DIR} --relationships ${RESULTS_DIR}/concept_task_relationships.json"
fi

echo "=== 500 Hz Suite Complete (jobs=${total}) ==="
