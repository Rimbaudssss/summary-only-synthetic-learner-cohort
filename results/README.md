# Result artifacts

This directory retains image assets and supporting result data. Manuscripts,
LaTeX sources, PDF previews, and delivery archives are excluded.

| Path | Contents |
| --- | --- |
| [`figures/`](figures) | Retained PNG result figures |
| [`figure_data/`](figure_data) | Source CSVs for the retained figures |
| [`table_data/`](table_data) | Source CSVs for disclosure, utility, and runtime tables |
| [`revised/figures/`](revised/figures) | Alternative RQ-oriented PNG figures |
| [`revised/tables/`](revised/tables) | Rendered PNG tables |
| [`revised/data/`](revised/data) | Replicate rows, summaries, metric definitions, and build provenance |
| [`experimental_design.svg`](experimental_design.svg) | Editable experiment-design diagram |

Canonical aggregate tables and their Markdown versions are in
[`outputs/main/reports/main_tables`](../outputs/main/reports/main_tables).
Seed-level metric rows are in
[`outputs/main/reports/supp_tables`](../outputs/main/reports/supp_tables).
Saved synthetic cohorts and Summary Cards remain under `outputs/main`.

Standalone figure descriptions are bundled in
[`figure_captions.json`](../summit_la/visualization/figure_captions.json).
Figure scripts can create local PDF/LaTeX/text exports; these formats are
ignored by Git. Image and result CSV assets were retained byte-for-byte during
repository cleanup. Fifteen external LLM source CSVs had Windows line endings
restored to their recorded originals; all 27 now match their frozen manifest
hashes, with no changes to their values. Historical source-path strings inside
result CSVs retain their
original locations; the old `paper/lak2027/figure_data`, `table_data`, and
`rq_revised` locations correspond to this directory's `figure_data`,
`table_data`, and `revised` subdirectories.

Some retained summaries came from independent experiments whose standalone
drivers are absent. See the [main README](../README.md) and
[method protocol](../docs/METHOD_AND_EXPERIMENTS.md) for reproduction limits.
