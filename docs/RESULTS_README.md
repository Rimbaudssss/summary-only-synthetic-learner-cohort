# Three-seed experiment results

Paths below are relative to the repository root. Aggregate results and
reproduction metadata are stored in `outputs/main`; figures and their source
data are stored in `results`.

## Experiment contract

- `uci_both_early`: early/background student-performance task.
- `oulad_week8`: prospective day-56 cohort containing learners still enrolled
  at the landmark.
- `mooc_harvardx_day28_50k`: registration-time day-28 disengagement task.

Each family has an S1-S4 local summary-method grid, three S4 LLM baselines,
CTGAN/TVAE references, and a TabDDPM reference. Replicate seeds are 0/1/2;
each defines a learner-disjoint split and a separate named synthesis stream.
The controlled S3 numeric-evidence condition is included for OULAD and MOOC.

The retained configuration uses activation effect `0.60`, strong-effect
threshold `0.70`, minimum class support `500`, numeric evidence weight `4.0`,
weak-mode strength `0.75`, and at most three active numeric features. The
underlying auxiliary calibration experiment is not included in this repository.

## Result tables

- `outputs/main/reports/main_tables/table_01_dataset_task_summary.csv`
- `outputs/main/reports/main_tables/table_02_main_results_by_method_level.csv`
- `outputs/main/reports/main_tables/table_03_summit_release_frontier.csv`
- `outputs/main/reports/main_tables/table_04_raw_oracle_tstr.csv`
- `outputs/main/reports/main_tables/table_05_exact_privacy_metrics.csv`
- `outputs/main/reports/main_tables/table_06_downstream_model_robustness.csv`
- `outputs/main/reports/main_tables/table_07_runtime_metrics.csv`
- `outputs/main/reports/supp_tables/supp_table_01_all_analysis_rows.csv`

Saved alert-list and pipeline-selection summaries are retained in
`results/figure_data`. Their original standalone experiment directories are
not included, so these summaries do not provide a complete rerun package for
those two experiments.

## Interpretation and verification

Reported metrics cover predictive utility, ranking, calibration, categorical
and numeric fidelity with coverage, dashboard/fairness diagnostics, disclosure,
empirical privacy, validity, runtime, and development decisions. Empirical
privacy attacks do not establish differential privacy. Subgroup metrics are
exploratory diagnostics rather than fairness certification.

Run the structural and semantic audit from the repository root with:

```powershell
python -B scripts/audit_multimodel_run.py outputs/main
```

Full experiment and attack replay also require the corresponding source data
and local synthetic-cohort caches. See the repository README and protocol
documents for data preparation and known limitations.
