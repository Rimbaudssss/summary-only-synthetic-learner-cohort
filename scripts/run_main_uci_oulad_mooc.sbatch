#!/bin/bash
#SBATCH --job-name=summit_main3
#SBATCH --account=nn0000k
#SBATCH --qos=nn0000k
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=outputs/slurm/%x_%j.out
#SBATCH --error=outputs/slurm/%x_%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"

export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

PYTHON="${PYTHON:-.venv/bin/python}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)_main3}"
ROOT_OUT="outputs/${RUN_TAG}"
export ROOT_OUT
mkdir -p "${ROOT_OUT}" outputs/slurm

echo "[INFO] host=$(hostname)"
echo "[INFO] job_id=${SLURM_JOB_ID:-local}"
echo "[INFO] gpu=${CUDA_VISIBLE_DEVICES:-none}"
echo "[INFO] output_root=${ROOT_OUT}"
echo "[INFO] python=${PYTHON}"

"${PYTHON}" run_experiment.py \
  --dataset uci \
  --download --process \
  --uci_subject both \
  --uci_task early \
  --summary_levels S1 S2 S3 S4 \
  --methods outcome_only independent outcome_conditioned group_outcome ipf ipf_moments summit real \
  --model logistic \
  --min_cell 10 \
  --seeds 0 1 2 3 4 \
  --output_dir "${ROOT_OUT}/uci_early" \
  --make_plots

"${PYTHON}" run_experiment.py \
  --dataset oulad \
  --download --process \
  --oulad_weeks 4 8 12 \
  --summary_levels S1 S2 S3 S4 \
  --methods outcome_only independent outcome_conditioned group_outcome ipf ipf_moments summit real \
  --model logistic \
  --min_cell 10 \
  --seeds 0 1 2 3 4 \
  --output_dir "${ROOT_OUT}/oulad_main" \
  --make_plots

"${PYTHON}" run_experiment.py \
  --dataset mooc \
  --download --process \
  --mooc_sample_n 50000 \
  --mooc_seed 42 \
  --summary_levels S1 S2 S3 S4 \
  --methods outcome_only independent outcome_conditioned group_outcome ipf ipf_moments summit real \
  --model logistic \
  --min_cell 10 \
  --seeds 0 1 2 3 4 \
  --output_dir "${ROOT_OUT}/mooc_harvardx_50k" \
  --make_plots

"${PYTHON}" scripts/build_paper_outputs.py --root "${ROOT_OUT}"

echo "[INFO] main three-dataset experiment completed"
