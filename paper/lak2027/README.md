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
- `draft/manuscript.pdf`: compiled 14-page review draft;
- `draft/figures/`: five main figures and two supplementary figures in vector PDF and 400-dpi PNG;
- `draft/tables/`: five main method/result tables and one supplementary privacy table as standalone LaTeX fragments;
- `FIGURE_TABLE_PLAN.md`: claim-to-visual map, caption rules, and JLA style specification;
- `figure_data/`: compact CSV provenance for every plotted value;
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

Figure 3 is an exact S3 mechanism check on OULAD and MOOC. Full SUMMIT-LA and
the numeric-evidence-off condition share the Card, joint compiler, feature
skeleton, target quota, candidate count, and named random streams; the latter
zeros numeric contributions to outcome scoring and candidate-selection loss.
UCI is marked not applicable because its support gate keeps that compiler
inactive.

The paper preserves the intended positioning: aggregate-only early-warning
prototyping when learner rows cannot be shared. Real training and CTGAN, TVAE,
and TabDDPM are labelled as raw-row institutional references; prompted LLMs
receive the same S4 card and are summary-only comparators.

Regenerate the manuscript figures from the audited publication tables with:

```text
python scripts/build_lak2027_figures.py
```

The plotting script does not read learner-level source data and does not modify
experiment outputs.

An exploratory pipeline-selection-transfer experiment is kept separate at
`tests/pipeline_selection_transfer/`. It uses a frozen 12-pipeline grid and
reports synthetic-CV/real-holdout rank transfer, selection regret, top-three
agreement, and near-oracle selection. Its figures and table are supplemental
artifacts and are not included in the 14-page manuscript yet.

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

The current source was compiled successfully with MiKTeX pdfLaTeX and BibTeX on
2026-09-01. It produced exactly 14 pages with no missing citation, undefined reference,
or overfull-box warning. The remaining diagnostics are template header-height
and underfull-box warnings; the final submission environment should still be
checked before upload.
