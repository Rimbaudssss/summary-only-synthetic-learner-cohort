# LaTeX table fragments

Each `.tex` file contains one complete table float: caption, tabular content,
and label. The manuscript imports fragments with `\input{tables/<file>}` so
layout stays separate from prose without creating another analysis dataset.
All numerical values come from audited aggregate artifacts.

## Main-text tables

1. `table_01_release_contract.tex` — canonical S1--S4 learner-information
   ladder, exact incremental statistics, and `min_cell=10` suppression rule.
   Tier definitions do not contain empirical labels such as "predictive" or
   "sufficient".
2. `table_02_task_contracts.tex` — three reporting-task contracts: unit,
   eligibility, landmark, predictors, target, group-disjoint split key, size,
   and prevalence.
3. `table_03_headline_results.tex` — three-row numerical anchor for the Figure
   2 information-to-capability result: Real and S2/S3/S4 macro AUROC, S3
   Recall@10%/Real, selection regret, and compact S3-to-S4 diagnostics.
4. `table_04_access_benchmark.tex` — AUROC/AUPRC/Recall@10 anchors for
   SUMMIT-LA, three bound LLM artifacts, raw-row generators, and Real training,
   always separated by access class.
5. `table_05_runtime.tex` — synthetic-cohort construction wall time. It uses
   in-process Card compilation for SUMMIT-LA and provenance-preserved fitting
   plus synthesis for raw-row models. Provider-side LLM time is N.R.; cached
   artifact loading must never be reported as generation time.

The access table is contextual rather than a generator leaderboard. Raw-row
methods use a different access condition, and LLM conclusions apply to the
bound artifacts and prompt protocol rather than provider families generally.

## Supplementary tables

1. `supp_table_01_full_utility.tex` — full predictive and
   capacity-constrained transfer trajectories, including model-family macro
   summaries and paired Real ratios.
2. `supp_table_02_development_audit.tex` — alert-list agreement,
   pipeline-selection, group-risk, FNR-gap, and low-support protected-attribute/
   outcome-combination diagnostics.
3. `supp_table_03_privacy_diagnostics.tex` — profile-support/authenticity and
   empirical membership stress tests for retained generators.
4. `supp_table_04_operational_boundary.tex` — release burden, fidelity,
   authenticity/privacy diagnostics, and scoped component-level runtime.
5. `supp_table_05_education_calibration.tex` — auxiliary education-domain
   parameter selection, leave-one-development-dataset-out agreement, and the
   all-categorical stress check; complete candidate rows remain in CSV.

Exact modeled-profile collision is a profile-support/authenticity diagnostic,
not a direct leakage rate. Membership attacks are empirical stress tests, not a
formal privacy guarantee. Group diagnostics support audit prototyping, not
fairness certification.

## Interpretation and provenance

The results are purpose- and task-signal-dependent. The tables must not imply a
universal minimum tier. SUMMIT-LA is the executable reference compiler used to
instantiate the Summary Card contract, not the paper's primary algorithmic
claim.

Authoritative sources are `outputs/main/paper/`,
`tests/alert_list_overlap/results/`,
`tests/pipeline_selection_transfer/results/`, and
`tests/education_domain_calibration/results/reports/`. Runtime-table provenance
is preserved in `paper/lak2027/table_data/table_05_runtime.csv`. Never copy
values from prose or an earlier PDF.
