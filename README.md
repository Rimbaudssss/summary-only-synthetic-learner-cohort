# SUMMIT-LA: Summary-Only Synthetic Learner Cohorts

This repository implements the full experimental pipeline for:

> Summary-only synthetic learner cohorts for fairness audits, early-warning prototyping, and dashboard simulation in learning analytics.

The code supports:

- automatic download and processing of OULAD and UCI Student Performance;
- Summary Card extraction at S1--S4 granularity;
- disclosure-aware suppression/coarsening with configurable minimum cell size;
- summary-only baselines: outcome-only, independent marginals, outcome-conditioned, group-outcome, IPF / maximum entropy, IPF + conditional moments, SUMMIT-LA full;
- raw-access oracle references: real-data training, CTGAN, TVAE, GaussianCopula when SDV is installed;
- summary fidelity, dashboard fidelity, TSTR/prototype-to-real utility, fairness insight fidelity, and disclosure-risk metrics;
- exact empirical privacy diagnostics: exact row reproduction, full-profile rare exposure, DCR/NNDR, and DCR-based membership inference;
- all main figures used in the paper narrative;
- one main experiment entry point controlling dataset, summary levels, baselines, model, split, seeds, and plotting.

## Installation

```bash
cd summit_la_code
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional raw-access oracle generators:

```bash
pip install -r requirements-oracles.txt
```

## Quick smoke test with toy data

```bash
python run_experiment.py \
  --dataset toy \
  --summary_levels S1 S2 S3 S4 \
  --methods outcome_only independent outcome_conditioned group_outcome ipf ipf_moments summit real \
  --model logistic \
  --seeds 0 \
  --output_dir outputs/toy_smoke \
  --make_plots
```

## UCI Student Performance experiment

```bash
python run_experiment.py \
  --dataset uci \
  --download --process \
  --uci_subject both \
  --uci_task early \
  --summary_levels S1 S2 S3 S4 \
  --methods outcome_only independent outcome_conditioned group_outcome ipf ipf_moments summit real \
  --model logistic \
  --min_cell 10 \
  --seeds 0 1 2 3 4 \
  --output_dir outputs/uci_early \
  --make_plots
```

Grade-informed UCI variant:

```bash
python run_experiment.py \
  --dataset uci \
  --download --process \
  --uci_subject both \
  --uci_task gradeinformed \
  --summary_levels S1 S2 S3 S4 \
  --methods outcome_only independent outcome_conditioned group_outcome ipf ipf_moments summit real \
  --model logistic \
  --min_cell 10 \
  --seeds 0 1 2 3 4 \
  --output_dir outputs/uci_gradeinformed \
  --make_plots
```

## OULAD early-warning experiment

OULAD is larger. Processing `studentVle.csv` can take several minutes depending on hardware.

```bash
python run_experiment.py \
  --dataset oulad \
  --download --process \
  --oulad_weeks 4 8 12 \
  --summary_levels S1 S2 S3 S4 \
  --methods outcome_only independent outcome_conditioned group_outcome ipf ipf_moments summit real \
  --model logistic \
  --min_cell 10 \
  --seeds 0 1 2 3 4 \
  --output_dir outputs/oulad_main \
  --make_plots
```

Optional raw-access oracles:

```bash
python run_experiment.py \
  --dataset uci \
  --download --process \
  --uci_subject mat \
  --uci_task early \
  --summary_levels S4 \
  --methods summit real ctgan tvae gaussiancopula \
  --include_oracles \
  --model logistic \
  --seeds 0 \
  --output_dir outputs/uci_oracles \
  --make_plots
```

## Output structure

Each run writes:

```text
outputs/<run>/
  run_config.json
  cards/*.json
  synthetic_samples/*.csv.gz
  tables/
    results_long.csv
    model_metrics.csv
    summary_fidelity.csv
    dashboard_metrics.csv
    fairness_metrics.csv
    disclosure_metrics.csv
    privacy_metrics.csv
  figures/
    fig_01_problem_setting.png
    fig_02_summary_levels.png
    fig_03_summary_fidelity_heatmap.png
    fig_04_tstr_across_weeks.png
    fig_05_fairness_scatter.png
    fig_06_utility_risk_frontier.png
    fig_07_high_risk_group_ranking.png
    fig_08_disclosure_impact.png
    fig_09_dashboard_example.png
```

## Important methodological note

The summary-only generators never access row-level training records after the Summary Card has been extracted. Row-level records are used only in this simulation study for evaluation and for raw-access oracle references.

CTGAN/TVAE/GaussianCopula are not direct baselines because they require row-level training data. They are implemented as optional raw-access oracle references only.

The exact privacy metrics are empirical attack and disclosure diagnostics, not a formal differential privacy guarantee. When `--compute_privacy` is enabled, nearest-neighbor and membership-attack distances are computed over all rows with exact batched Gower distances; batching only limits memory use and does not approximate nearest neighbors.
