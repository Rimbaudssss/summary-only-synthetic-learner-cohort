#!/bin/bash
#SBATCH --job-name=summit_main
#SBATCH --account=nn0000k
#SBATCH --qos=nn0000k
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=220G
#SBATCH --time=3-00:00:00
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
ROOT_OUT="outputs/.main.incomplete"
CANONICAL_OUT="outputs/main"
ORACLE_EPOCHS="${ORACLE_EPOCHS:-300}"
TABDDPM_TRAINING_STEPS="${TABDDPM_TRAINING_STEPS:-5000}"
TABDDPM_BATCH_SIZE="${TABDDPM_BATCH_SIZE:-1024}"
TABDDPM_NUM_TIMESTEPS="${TABDDPM_NUM_TIMESTEPS:-1000}"
PRIVACY_BATCH_SIZE="${PRIVACY_BATCH_SIZE:-1024}"
SEEDS=(0 1 2 3 4)
SUMMARY_METHODS=(independent outcome_conditioned ipf summit)
RAW_REFERENCE_METHODS=(ctgan tvae tabddpm)
S4_PRIVACY_METHODS=(independent outcome_conditioned ipf summit ctgan tvae)

export ROOT_OUT
mkdir -p outputs/slurm

echo "[INFO] host=$(hostname)"
echo "[INFO] job_id=${SLURM_JOB_ID:-local}"
echo "[INFO] gpu=${CUDA_VISIBLE_DEVICES:-none}"
echo "[INFO] staging_output_root=${ROOT_OUT}"
echo "[INFO] canonical_output_root=${CANONICAL_OUT}"
echo "[INFO] python=${PYTHON}"
echo "[INFO] seeds=${SEEDS[*]}"
echo "[INFO] summary_methods=${SUMMARY_METHODS[*]}"
echo "[INFO] raw_reference_methods=${RAW_REFERENCE_METHODS[*]}"
echo "[INFO] s4_privacy_methods=${S4_PRIVACY_METHODS[*]}"
echo "[INFO] oracle_epochs=${ORACLE_EPOCHS}"
echo "[INFO] tabddpm_training_steps=${TABDDPM_TRAINING_STEPS}"
echo "[INFO] tabddpm_batch_size=${TABDDPM_BATCH_SIZE}"
echo "[INFO] tabddpm_num_timesteps=${TABDDPM_NUM_TIMESTEPS}"
echo "[INFO] privacy_batch_size=${PRIVACY_BATCH_SIZE}"

"${PYTHON}" - <<'PY'
import importlib.metadata as metadata
import sdv
import torch

print(f"[INFO] sdv={sdv.__version__}")
print(f"[INFO] synthyverse={metadata.version('synthyverse')}")
print(f"[INFO] torch={torch.__version__}")
print(f"[INFO] cuda_device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable'}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is required for the clean CTGAN/TVAE/TabDDPM main run")
PY

"${PYTHON}" scripts/manage_main_output.py prepare

echo "[INFO] phase=summary_grid dataset=uci"
"${PYTHON}" run_experiment.py \
  --dataset uci \
  --download --process \
  --uci_subject both \
  --uci_task early \
  --summary_levels S1 S2 S3 S4 \
  --methods "${SUMMARY_METHODS[@]}" \
  --model logistic \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --output_dir "${ROOT_OUT}/uci_summary_grid"

echo "[INFO] phase=summary_grid dataset=oulad"
"${PYTHON}" run_experiment.py \
  --dataset oulad \
  --download --process \
  --oulad_weeks 4 8 12 \
  --summary_levels S1 S2 S3 S4 \
  --methods "${SUMMARY_METHODS[@]}" \
  --model logistic \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --output_dir "${ROOT_OUT}/oulad_summary_grid"

echo "[INFO] phase=summary_grid dataset=mooc"
"${PYTHON}" run_experiment.py \
  --dataset mooc \
  --download --process \
  --mooc_sample_n 50000 \
  --mooc_seed 42 \
  --summary_levels S1 S2 S3 S4 \
  --methods "${SUMMARY_METHODS[@]}" \
  --model logistic \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --output_dir "${ROOT_OUT}/mooc_summary_grid"

"${PYTHON}" scripts/audit_numeric_reference_parity.py "${ROOT_OUT}"

echo "[INFO] phase=s4_privacy dataset=uci"
"${PYTHON}" run_experiment.py \
  --dataset uci \
  --uci_subject both \
  --uci_task early \
  --summary_levels S4 \
  --methods "${S4_PRIVACY_METHODS[@]}" \
  --include_oracles \
  --oracle_epochs "${ORACLE_EPOCHS}" \
  --model logistic \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --compute_privacy \
  --privacy_batch_size "${PRIVACY_BATCH_SIZE}" \
  --card_reference_dir "${ROOT_OUT}/uci_summary_grid/cards" \
  --output_dir "${ROOT_OUT}/uci_s4_raw_references"

echo "[INFO] phase=s4_privacy dataset=oulad"
"${PYTHON}" run_experiment.py \
  --dataset oulad \
  --oulad_weeks 4 8 12 \
  --summary_levels S4 \
  --methods "${S4_PRIVACY_METHODS[@]}" \
  --include_oracles \
  --oracle_epochs "${ORACLE_EPOCHS}" \
  --model logistic \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --compute_privacy \
  --privacy_batch_size "${PRIVACY_BATCH_SIZE}" \
  --card_reference_dir "${ROOT_OUT}/oulad_summary_grid/cards" \
  --output_dir "${ROOT_OUT}/oulad_s4_raw_references"

echo "[INFO] phase=s4_privacy dataset=mooc"
"${PYTHON}" run_experiment.py \
  --dataset mooc \
  --mooc_sample_n 50000 \
  --mooc_seed 42 \
  --summary_levels S4 \
  --methods "${S4_PRIVACY_METHODS[@]}" \
  --include_oracles \
  --oracle_epochs "${ORACLE_EPOCHS}" \
  --model logistic \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --compute_privacy \
  --privacy_batch_size "${PRIVACY_BATCH_SIZE}" \
  --card_reference_dir "${ROOT_OUT}/mooc_summary_grid/cards" \
  --output_dir "${ROOT_OUT}/mooc_s4_raw_references"

echo "[INFO] phase=s4_tabddpm_reference dataset=uci"
"${PYTHON}" run_experiment.py \
  --dataset uci \
  --uci_subject both \
  --uci_task early \
  --summary_levels S4 \
  --methods tabddpm \
  --include_oracles \
  --tabddpm_training_steps "${TABDDPM_TRAINING_STEPS}" \
  --tabddpm_batch_size "${TABDDPM_BATCH_SIZE}" \
  --tabddpm_num_timesteps "${TABDDPM_NUM_TIMESTEPS}" \
  --model logistic \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --card_reference_dir "${ROOT_OUT}/uci_summary_grid/cards" \
  --output_dir "${ROOT_OUT}/uci_s4_tabddpm_reference"

echo "[INFO] phase=s4_tabddpm_reference dataset=oulad"
"${PYTHON}" run_experiment.py \
  --dataset oulad \
  --oulad_weeks 4 8 12 \
  --summary_levels S4 \
  --methods tabddpm \
  --include_oracles \
  --tabddpm_training_steps "${TABDDPM_TRAINING_STEPS}" \
  --tabddpm_batch_size "${TABDDPM_BATCH_SIZE}" \
  --tabddpm_num_timesteps "${TABDDPM_NUM_TIMESTEPS}" \
  --model logistic \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --card_reference_dir "${ROOT_OUT}/oulad_summary_grid/cards" \
  --output_dir "${ROOT_OUT}/oulad_s4_tabddpm_reference"

echo "[INFO] phase=s4_tabddpm_reference dataset=mooc"
"${PYTHON}" run_experiment.py \
  --dataset mooc \
  --mooc_sample_n 50000 \
  --mooc_seed 42 \
  --summary_levels S4 \
  --methods tabddpm \
  --include_oracles \
  --tabddpm_training_steps "${TABDDPM_TRAINING_STEPS}" \
  --tabddpm_batch_size "${TABDDPM_BATCH_SIZE}" \
  --tabddpm_num_timesteps "${TABDDPM_NUM_TIMESTEPS}" \
  --model logistic \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --card_reference_dir "${ROOT_OUT}/mooc_summary_grid/cards" \
  --output_dir "${ROOT_OUT}/mooc_s4_tabddpm_reference"

"${PYTHON}" scripts/build_paper_outputs.py --root "${ROOT_OUT}"
"${PYTHON}" -B scripts/audit_clean_run.py "${ROOT_OUT}" --oracle-epochs "${ORACLE_EPOCHS}"
"${PYTHON}" scripts/manage_main_output.py publish

echo "[INFO] output_root=${CANONICAL_OUT}"
echo "[INFO] learner-disjoint five-seed main experiment completed"
