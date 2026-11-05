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
SEEDS=(0 1 2)
MODELS=(logistic mlp lightgbm)
LOCAL_SUMMARY_METHODS=(independent outcome_conditioned ipf conditional_moments censored_entropy summit)
NUMERIC_ATTRIBUTION_METHOD=summit_numeric_ablation
LLM_METHODS=(llm_chatgpt llm_deepseek llm_grok)
SUMMARY_METHODS=("${LOCAL_SUMMARY_METHODS[@]}" "${LLM_METHODS[@]}")
ATTRIBUTION_SUMMARY_METHODS=("${LOCAL_SUMMARY_METHODS[@]}" "${NUMERIC_ATTRIBUTION_METHOD}" "${LLM_METHODS[@]}")
S4_PRIVACY_METHODS=("${SUMMARY_METHODS[@]}" ctgan tvae)
LLM_ROOT="LLM/synthetic_data"

export ROOT_OUT
mkdir -p outputs/slurm

echo "[INFO] host=$(hostname)"
echo "[INFO] job_id=${SLURM_JOB_ID:-local}"
echo "[INFO] gpu=${CUDA_VISIBLE_DEVICES:-none}"
echo "[INFO] staging_output_root=${ROOT_OUT}"
echo "[INFO] canonical_output_root=${CANONICAL_OUT}"
echo "[INFO] python=${PYTHON}"
echo "[INFO] replicate_seeds=${SEEDS[*]}"
echo "[INFO] downstream_models=${MODELS[*]}"
echo "[INFO] summary_methods=${SUMMARY_METHODS[*]}"
echo "[INFO] numeric_attribution_method=${NUMERIC_ATTRIBUTION_METHOD} (OULAD/MOOC S3 only)"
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

"${PYTHON}" scripts/validate_llm_synthetic.py \
  --experiment_root "${CANONICAL_OUT}" \
  --llm_root "${LLM_ROOT}"
"${PYTHON}" scripts/manage_main_output.py prepare
"${PYTHON}" scripts/stage_preserved_cards.py
"${PYTHON}" scripts/validate_llm_synthetic.py \
  --experiment_root "${ROOT_OUT}" \
  --llm_root "${LLM_ROOT}" \
  --manifest "${ROOT_OUT}/llm_validation_manifest.json"
cp docs/RESULTS_README.md "${ROOT_OUT}/README.md"

echo "[INFO] phase=summary_grid dataset=uci"
"${PYTHON}" run_experiment.py \
  --dataset uci \
  --download --process \
  --uci_subject both \
  --uci_task early \
  --summary_levels S1 S2 S3 S4 \
  --methods "${SUMMARY_METHODS[@]}" \
  --models "${MODELS[@]}" \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --save_synthetic \
  --llm_root "${LLM_ROOT}" \
  --card_reference_dir "${ROOT_OUT}/uci_summary_grid/cards" \
  --output_dir "${ROOT_OUT}/uci_summary_grid"

echo "[INFO] phase=summary_grid dataset=oulad"
"${PYTHON}" run_experiment.py \
  --dataset oulad \
  --download --process \
  --oulad_weeks 8 \
  --summary_levels S1 S2 S3 S4 \
  --methods "${ATTRIBUTION_SUMMARY_METHODS[@]}" \
  --models "${MODELS[@]}" \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --save_synthetic \
  --llm_root "${LLM_ROOT}" \
  --card_reference_dir "${ROOT_OUT}/oulad_summary_grid/cards" \
  --output_dir "${ROOT_OUT}/oulad_summary_grid"

echo "[INFO] phase=summary_grid dataset=mooc"
"${PYTHON}" run_experiment.py \
  --dataset mooc \
  --download --process \
  --mooc_sample_n 50000 \
  --mooc_seed 42 \
  --summary_levels S1 S2 S3 S4 \
  --methods "${ATTRIBUTION_SUMMARY_METHODS[@]}" \
  --models "${MODELS[@]}" \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --save_synthetic \
  --llm_root "${LLM_ROOT}" \
  --card_reference_dir "${ROOT_OUT}/mooc_summary_grid/cards" \
  --output_dir "${ROOT_OUT}/mooc_summary_grid"

echo "[INFO] phase=s4_privacy dataset=uci"
"${PYTHON}" run_experiment.py \
  --dataset uci \
  --uci_subject both \
  --uci_task early \
  --summary_levels S4 \
  --methods "${S4_PRIVACY_METHODS[@]}" \
  --include_oracles \
  --oracle_epochs "${ORACLE_EPOCHS}" \
  --models "${MODELS[@]}" \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --save_synthetic \
  --llm_root "${LLM_ROOT}" \
  --compute_privacy \
  --privacy_batch_size "${PRIVACY_BATCH_SIZE}" \
  --card_reference_dir "${ROOT_OUT}/uci_summary_grid/cards" \
  --output_dir "${ROOT_OUT}/uci_s4_raw_references"

echo "[INFO] phase=s4_privacy dataset=oulad"
"${PYTHON}" run_experiment.py \
  --dataset oulad \
  --oulad_weeks 8 \
  --summary_levels S4 \
  --methods "${S4_PRIVACY_METHODS[@]}" \
  --include_oracles \
  --oracle_epochs "${ORACLE_EPOCHS}" \
  --models "${MODELS[@]}" \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --save_synthetic \
  --llm_root "${LLM_ROOT}" \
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
  --models "${MODELS[@]}" \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --save_synthetic \
  --llm_root "${LLM_ROOT}" \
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
  --models "${MODELS[@]}" \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --save_synthetic \
  --compute_privacy \
  --privacy_batch_size "${PRIVACY_BATCH_SIZE}" \
  --card_reference_dir "${ROOT_OUT}/uci_summary_grid/cards" \
  --output_dir "${ROOT_OUT}/uci_s4_tabddpm_reference"

echo "[INFO] phase=s4_tabddpm_reference dataset=oulad"
"${PYTHON}" run_experiment.py \
  --dataset oulad \
  --oulad_weeks 8 \
  --summary_levels S4 \
  --methods tabddpm \
  --include_oracles \
  --tabddpm_training_steps "${TABDDPM_TRAINING_STEPS}" \
  --tabddpm_batch_size "${TABDDPM_BATCH_SIZE}" \
  --tabddpm_num_timesteps "${TABDDPM_NUM_TIMESTEPS}" \
  --models "${MODELS[@]}" \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --save_synthetic \
  --compute_privacy \
  --privacy_batch_size "${PRIVACY_BATCH_SIZE}" \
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
  --models "${MODELS[@]}" \
  --min_cell 10 \
  --seeds "${SEEDS[@]}" \
  --save_synthetic \
  --compute_privacy \
  --privacy_batch_size "${PRIVACY_BATCH_SIZE}" \
  --card_reference_dir "${ROOT_OUT}/mooc_summary_grid/cards" \
  --output_dir "${ROOT_OUT}/mooc_s4_tabddpm_reference"

"${PYTHON}" scripts/build_result_outputs.py --root "${ROOT_OUT}"
"${PYTHON}" -B scripts/audit_multimodel_run.py "${ROOT_OUT}"
"${PYTHON}" scripts/manage_main_output.py publish

echo "[INFO] output_root=${CANONICAL_OUT}"
echo "[INFO] learner-disjoint three-replicate multimodel main experiment completed"
