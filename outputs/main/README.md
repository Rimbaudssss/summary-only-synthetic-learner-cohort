# Canonical three-seed main results

This directory is published only after the complete staged experiment passes
the strict structural and semantic audit. It contains one instance per family:

- `uci_both_early`;
- `oulad_week8`, a prospective day-56 cohort containing only learners still
  enrolled at the landmark;
- `mooc_harvardx_day28_50k`, a registration-time day-28 disengagement task.

Each family has an S1--S4 local summary-only grid with three S4 LLM baselines,
an S4 CTGAN/TVAE privacy/reference phase, and an S4 TabDDPM phase. The
prespecified replicate seeds are 0/1/2; each defines a learner-disjoint split
and an independently instantiated named synthesis stream. The controlled S3
numeric-evidence attribution condition is included for OULAD and MOOC, where
the joint compiler is eligible. OULAD week 4/week 12, the former full-course
MOOC target, and seeds 3/4 are not part of this root.

Use the generated files rather than copying point estimates into prose:

- [dataset and Real reference summary](reports/main_tables/table_01_dataset_task_summary.csv)
- [summary-method results by release level](reports/main_tables/table_02_main_results_by_method_level.csv)
- [minimum-release frontier](reports/main_tables/table_03_summit_release_frontier.csv)
- [S4 Real/SUMMIT/LLM/raw-reference comparison](reports/main_tables/table_04_raw_oracle_tstr.csv)
- [exact empirical privacy metrics](reports/main_tables/table_05_exact_privacy_metrics.csv)
- [downstream-model robustness](reports/main_tables/table_06_downstream_model_robustness.csv)
- [all seed-level analysis rows](reports/supp_tables/supp_table_01_all_analysis_rows.csv)

Metric families include predictive utility and top-k ranking, calibration,
categorical/numeric fidelity with coverage, dashboard and fairness fidelity,
disclosure diagnostics, exact empirical privacy stress tests, and validity.
Empirical privacy metrics are not a differential-privacy guarantee.

Re-run the read-only audit from the repository root with:

```powershell
python -B scripts/audit_multimodel_run.py outputs/main
```
