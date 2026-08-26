#!/bin/bash
# LEGACY PROVENANCE ONLY: this standalone privacy runner predates the compact
# canonical-card reference contract and is intentionally inert. Use
# scripts/run_main_uci_oulad_mooc.sbatch for an audited full recomputation.
#SBATCH --job-name=summit_privacy
#SBATCH --account=nn0000k
#SBATCH --qos=nn0000k
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=2-00:00:00
#SBATCH --output=outputs/slurm/%x_%j.out
#SBATCH --error=outputs/slurm/%x_%j.err

set -euo pipefail

echo "[ERROR] Legacy privacy runner is disabled; use scripts/run_main_uci_oulad_mooc.sbatch." >&2
exit 2

# Historical implementation retained below for provenance; it is unreachable by design.

cd "${SLURM_SUBMIT_DIR:-$PWD}"

export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

PYTHON="${PYTHON:-.venv/bin/python}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)_exact_privacy}"
ROOT_OUT="outputs/${RUN_TAG}"
ORACLE_EPOCHS="${ORACLE_EPOCHS:-100}"
PRIVACY_BATCH_SIZE="${PRIVACY_BATCH_SIZE:-128}"
SEEDS="${SEEDS:-0 1 2 3 4}"
METHODS="${METHODS:-independent outcome_conditioned ipf summit ctgan tvae}"
read -r -a SEED_ARGS <<< "${SEEDS}"
read -r -a METHOD_ARGS <<< "${METHODS}"
export ROOT_OUT
mkdir -p "${ROOT_OUT}" outputs/slurm

echo "[INFO] host=$(hostname)"
echo "[INFO] job_id=${SLURM_JOB_ID:-local}"
echo "[INFO] gpu=${CUDA_VISIBLE_DEVICES:-none}"
echo "[INFO] output_root=${ROOT_OUT}"
echo "[INFO] python=${PYTHON}"
echo "[INFO] oracle_epochs=${ORACLE_EPOCHS}"
echo "[INFO] privacy_batch_size=${PRIVACY_BATCH_SIZE}"
echo "[INFO] seeds=${SEEDS}"
echo "[INFO] methods=${METHODS}"

"${PYTHON}" - <<'PY'
import sdv
import torch
print(f"[INFO] sdv={sdv.__version__}")
print(f"[INFO] torch_cuda_available={torch.cuda.is_available()}")
PY

"${PYTHON}" run_experiment.py \
  --dataset uci \
  --download --process \
  --uci_subject both \
  --uci_task early \
  --summary_levels S4 \
  --methods "${METHOD_ARGS[@]}" \
  --include_oracles \
  --oracle_epochs "${ORACLE_EPOCHS}" \
  --model logistic \
  --min_cell 10 \
  --seeds "${SEED_ARGS[@]}" \
  --compute_privacy \
  --privacy_batch_size "${PRIVACY_BATCH_SIZE}" \
  --output_dir "${ROOT_OUT}/uci_privacy"

"${PYTHON}" run_experiment.py \
  --dataset oulad \
  --download --process \
  --oulad_weeks 4 8 12 \
  --summary_levels S4 \
  --methods "${METHOD_ARGS[@]}" \
  --include_oracles \
  --oracle_epochs "${ORACLE_EPOCHS}" \
  --model logistic \
  --min_cell 10 \
  --seeds "${SEED_ARGS[@]}" \
  --compute_privacy \
  --privacy_batch_size "${PRIVACY_BATCH_SIZE}" \
  --output_dir "${ROOT_OUT}/oulad_privacy"

"${PYTHON}" run_experiment.py \
  --dataset mooc \
  --download --process \
  --mooc_sample_n 50000 \
  --mooc_seed 42 \
  --summary_levels S4 \
  --methods "${METHOD_ARGS[@]}" \
  --include_oracles \
  --oracle_epochs "${ORACLE_EPOCHS}" \
  --model logistic \
  --min_cell 10 \
  --seeds "${SEED_ARGS[@]}" \
  --compute_privacy \
  --privacy_batch_size "${PRIVACY_BATCH_SIZE}" \
  --output_dir "${ROOT_OUT}/mooc_privacy"

"${PYTHON}" scripts/build_paper_outputs.py --root "${ROOT_OUT}"

echo "[INFO] exact privacy experiment completed"
