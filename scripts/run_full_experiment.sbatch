#!/bin/bash
# LEGACY PROVENANCE ONLY: this script is not the maintained full matrix and is
# intentionally inert. Use scripts/run_main_uci_oulad_mooc.sbatch.
#SBATCH --job-name=summit_full
#SBATCH --account=nn0000k
#SBATCH --qos=nn0000k
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=outputs/slurm/%x_%j.out
#SBATCH --error=outputs/slurm/%x_%j.err

set -euo pipefail

echo "[ERROR] Legacy full runner is disabled; use scripts/run_main_uci_oulad_mooc.sbatch." >&2
exit 2

# Historical implementation retained below for provenance; it is unreachable by design.

cd "${SLURM_SUBMIT_DIR:-$PWD}"

export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
PYTHON="${PYTHON:-.venv/bin/python}"

RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
ROOT_OUT="outputs/full_${RUN_TAG}"
export ROOT_OUT
mkdir -p "${ROOT_OUT}" outputs/slurm

echo "[INFO] host=$(hostname)"
echo "[INFO] job_id=${SLURM_JOB_ID:-local}"
echo "[INFO] gpu=${CUDA_VISIBLE_DEVICES:-none}"
echo "[INFO] output_root=${ROOT_OUT}"
echo "[INFO] python=${PYTHON}"
"${PYTHON}" - <<'PY'
import importlib
mods = ["numpy", "pandas", "sklearn", "scipy", "matplotlib", "requests", "tqdm", "yaml"]
missing = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception as exc:
        missing.append(f"{m}: {exc}")
if missing:
    raise SystemExit(f"Missing required Python modules: {missing}")
print("[INFO] required Python modules are available")
PY

echo "[INFO] running toy smoke/full-shape experiment"
"${PYTHON}" run_experiment.py \
  --dataset toy \
  --processed_data_dir data/processed \
  --summary_levels S1 S2 S3 S4 \
  --methods independent outcome_conditioned ipf summit \
  --model logistic \
  --min_cell 10 \
  --seeds 0 1 2 3 4 \
  --output_dir "${ROOT_OUT}/toy_smoke" \
  --make_plots

echo "[INFO] running UCI early experiment"
"${PYTHON}" run_experiment.py \
  --dataset uci \
  --download --process \
  --uci_subject both \
  --uci_task early \
  --summary_levels S1 S2 S3 S4 \
  --methods independent outcome_conditioned ipf summit \
  --model logistic \
  --min_cell 10 \
  --seeds 0 1 2 3 4 \
  --output_dir "${ROOT_OUT}/uci_early" \
  --make_plots

echo "[INFO] running OULAD early-warning experiment"
"${PYTHON}" run_experiment.py \
  --dataset oulad \
  --download --process \
  --oulad_weeks 4 8 12 \
  --summary_levels S1 S2 S3 S4 \
  --methods independent outcome_conditioned ipf summit \
  --model logistic \
  --min_cell 10 \
  --seeds 0 1 2 3 4 \
  --output_dir "${ROOT_OUT}/oulad_main" \
  --make_plots

"${PYTHON}" - <<'PY'
from pathlib import Path
import json
import os
import pandas as pd

root = Path(os.environ.get("ROOT_OUT", ""))
if not root:
    root = sorted(Path("outputs").glob("full_*"))[-1]

summary = {}
for run in ["toy_smoke", "uci_early", "oulad_main"]:
    run_dir = root / run
    tables = run_dir / "tables"
    figures = run_dir / "figures"
    entry = {
        "run_dir": str(run_dir),
        "figures": sorted(p.name for p in figures.glob("*.png")) if figures.exists() else [],
        "tables": {},
    }
    for csv in sorted(tables.glob("*.csv")) if tables.exists() else []:
        try:
            df = pd.read_csv(csv)
            entry["tables"][csv.name] = {"rows": int(len(df)), "columns": int(len(df.columns))}
        except Exception as exc:
            entry["tables"][csv.name] = {"error": str(exc)}
    summary[run] = entry

out_path = root / "experiment_manifest.json"
out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"[INFO] wrote {out_path}")
PY

echo "[INFO] all experiments completed"
