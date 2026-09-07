# LAK 2027 paper draft

This bundle contains an anonymous full Research Track draft formatted with the
official *Journal of Learning Analytics* (JLA) LaTeX template required by LAK
2027. The template was downloaded again from the JLA template library and
verified on 2026-08-29; its SHA-256 is
`5BE86A781140AAEA6FD48903B95A659ED886EA0AE82272BDA979582E542A185C`.

## Submission format checked

- LAK 2027 Research Track papers use the JLA template rather than the ACM
  proceedings template.
- Full papers are 10--14 pages including references and Notes for Practice.
- Review is double blind, so this draft contains no author identity,
  affiliation, acknowledgement, grant, repository, or identity-revealing URL.
- The Methods section includes an AI-assistance disclosure, as required by the
  2027 submission guidance.

Official guidance:

- <https://www.solaresearch.org/events/lak/lak27/submission-guidelines/>
- <https://www.solaresearch.org/events/lak/lak27/general-call/>
- <https://learning-analytics.info/index.php/JLA/libraryFiles/downloadPublic/27>

## Contents

- `JLA-Latex-template-OTH.zip`: unchanged official template archive;
- `official_template/`: extracted official sample and class files;
- `draft/manuscript.tex`: current anonymous manuscript;
- `draft/references.bib`: manuscript bibliography;
- `draft/manuscript.pdf`: current compiled 12-page review snapshot;
- `draft/supplement.tex` and `draft/supplement.pdf`: compiled anonymous
  supplementary material with Figures S1--S5 and Tables S1--S5;
- `draft/figures/`: four main figures and five supplementary figures, each in
  vector PDF and high-resolution PNG;
- `draft/tables/`: five main-text and five supplementary LaTeX table
  fragments;
- `FIGURE_TABLE_PLAN.md`: claim-to-visual map, caption rules, and JLA style specification;
- `figure_data/`: compact CSV provenance for every plotted value;
- `table_data/`: compact provenance for the scoped main-text runtime table;
- `draft/JLA_article.cls` and `draft/header.png`: local build dependencies.

## Result provenance

All reported values are drawn from the current three-replicate publication
outputs. The public replicate seeds are `0`, `1`, and `2`; each uses the
replicate itself for the learner-group split and a versioned named child stream
for synthesis, with no second hand-written synthesis-seed list:

- `outputs/main/paper/main_tables/table_01_dataset_task_summary.csv`
- `outputs/main/paper/main_tables/table_02_main_results_by_method_level.csv`
- `outputs/main/paper/main_tables/table_03_summit_release_frontier.csv`
- `outputs/main/paper/main_tables/table_04_raw_oracle_tstr.csv`
- `outputs/main/paper/main_tables/table_05_exact_privacy_metrics.csv`
- `outputs/main/paper/main_tables/table_06_downstream_model_robustness.csv`
- `outputs/main/paper/main_tables/table_07_runtime_metrics.csv`
- `outputs/main/paper/supp_tables/supp_table_01_all_analysis_rows.csv`
- `outputs/main/paper/supp_tables/raw_model_metrics.csv`
- `outputs/main/paper/supp_tables/raw_privacy_metrics.csv`
- `outputs/main/paper/supp_tables/raw_runtime_metrics.csv`
- `tests/alert_list_overlap/results/alert_overlap_macro_summary.csv`
- `tests/pipeline_selection_transfer/results/selection_summary.csv`

The manuscript has five main figures. Figure 1 defines the access
contract. Figure 2 is the S1--S4 three-capability hero: model-macro AUROC,
Recall@10% relative to paired Real training, and synthetic-only pipeline
selection regret. Figure 3 isolates the S3-to-S4 diagnostic cost-benefit
through FNR-gap error, low-support protected-attribute/outcome-combination
exposure, and released-entry burden.
Figure 4 presents the compiler mechanism check across 6 compilation routes
under an identical S4 Card, demonstrating why principled joint compilation is
required for flexible tree pipelines.
Figure 5 is the access-aware benchmark containing SUMMIT-LA S3/S4, the three
prompted LLM artifacts, CTGAN, TVAE, TabDDPM, and Real training while keeping
Summary-Card-only and learner-row access visually separate. The secondary
controlled numeric-evidence attribution is Supplementary Figure S2; empirical
privacy is Supplementary Figure S3 and equal-capacity queue overlap is
Supplementary Figure S4.

The corresponding main text contains five tables: the release tiers, task
contracts, three-row headline results, the exact access-aware benchmark, and
synthetic-cohort construction wall time. LLM provider-generation latency is
explicitly not recorded rather than being replaced by local artifact-load
time. Complete model-family results, Recall@20%, queue metrics, group-risk
ranks, calibration, privacy/authenticity diagnostics, and component-level
runtimes remain supplementary.

The exact S3 numeric-evidence mechanism check is Supplementary Figure S2.
Full SUMMIT-LA and the evidence-off condition share the Card, joint compiler,
feature skeleton, target quota, candidate count, and named streams; UCI is not
applicable because its support gate keeps that compiler inactive.

The fixed positioning is aggregate-only predictive-learning-analytics
prototyping when learner rows cannot be shared. The primary contribution is a
**purpose- and task-signal-dependent** mapping from aggregate learner
information to risk prediction, capacity-constrained prioritization,
pipeline-selection, and selected group-error/low-support-combination
diagnostics. The paper does
not seek one universally sufficient release tier. SUMMIT-LA is the executable
reference compiler, not the primary algorithmic claim. Real training is the
institutional reference. The access-aware main result includes CTGAN, TVAE,
TabDDPM, and bound LLM artifacts as contextual evidence, not as an
access-matched generator leaderboard; empirical privacy remains a
supplementary stress test.

The implemented main-figure stems are `fig_01_governed_workflow`,
`fig_02_information_capability_frontier`,
`fig_03_intersection_cost_benefit`,
`fig_04_compiler_mechanism_check`, and
`fig_05_access_class_benchmark`. The supplementary figures are
`supp_fig_01_full_capability_trajectories`,
`supp_fig_02_numeric_evidence_attribution`,
`supp_fig_03_empirical_privacy_diagnostics`, and
`supp_fig_04_alert_list_agreement`. Exact values remain in supplementary
LaTeX tables and the access-aware main table.

The experiment under `tests/education_domain_calibration/` is auxiliary
education-domain development tuning of SUMMIT-LA's global compiler parameters.
It is not neural-model or LLM fine-tuning. Its development datasets are separate
from the three reporting tasks, and CTGAN, TVAE, TabDDPM, and LLM comparators do
not enter this calibration grid. The complete run and manifest audit have
finished. They lock one shared configuration: activation/strong-effect
thresholds `.60/.70`, minimum class support `500`, base numeric weight `4.0`, weak-mode
shrinkage `.75`, and at most `3` active numeric features. The selected setting
was first-ranked in three of four leave-one-dataset-out analyses; the
all-categorical stress task matched the prior default because the tuned numeric
mechanisms were inactive. The authoritative artifacts are
`tests/education_domain_calibration/results/locked_config.json` and
`tests/education_domain_calibration/results/reports/report_manifest.json`.

The corrected privacy artifacts passed the full-run audit and the supplementary
privacy table and figure now use the refreshed group-aware results. Exact
modeled-profile collision with the training cohort is a profile-support/
authenticity diagnostic, not a direct leakage rate. The membership stress tests
are named nearest-synthetic DCR MIA and group-CV learned neighbor/card MIA; none
is a formal privacy guarantee.

The complete manuscript figure bundle is regenerated with:

```text
python scripts/build_lak2027_figures.py
```

The plotting script reads only audited aggregate publication tables, Summary
Cards for released-entry counts, and decision-transfer summaries; it does not
read learner-level source data or modify experiment outputs. The generated
bundle and compiled manuscript implement the four-main-figure system specified
in `FIGURE_TABLE_PLAN.md`.

The frozen pipeline-selection experiment uses 12 prespecified LR, MLP, and
LightGBM candidates. Selection regret is the decision-facing headline
endpoint; rank transfer, top-three agreement, and near-oracle selection remain
detailed supplementary diagnostics. The alert-list experiment uses the same
protected holdout and equal-sized queues at both review capacities. Queue
overlap is supplementary corroboration of decision agreement on eligible
prediction instances/enrolments, not causal educational benefit.

## Build

From `paper/lak2027/draft`, run:

```text
pdflatex manuscript
bibtex manuscript
pdflatex manuscript
pdflatex manuscript
```

Before submission, replace the anonymous metadata only in the non-anonymous
version and confirm that the final PDF remains within the 10--14-page limit.

The current implemented source was compiled successfully with MiKTeX pdfLaTeX
and BibTeX on 2026-09-03 and contains exactly 12 pages; the supplementary PDF
contains 11 pages. Its log has no missing
citation, undefined reference, overfull-box, or fatal error. The remaining
diagnostics are template header-height and underfull-box warnings; the
submission environment should still be checked before upload.
