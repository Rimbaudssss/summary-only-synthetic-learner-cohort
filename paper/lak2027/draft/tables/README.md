# LaTeX table fragments

Each `.tex` file in this directory contains one complete `table` float:
caption, tabular content, and label. The manuscript imports the fragments with
`\input{tables/<file>}` so table layout is maintained separately from the
prose while remaining governed by the manuscript preamble.

The CSV files under `outputs/main/paper/` remain the numerical source of
truth. When results change, update these fragments only from the audited
publication tables; do not treat the copied display values here as a second
analysis dataset.

Current main-text tables:

- `table_01_release_contract.tex` -- nested S1--S4 release contract;
- `table_02_task_contracts.tex` -- canonical prospective task definitions;
- `table_03_core_utility.tex` -- exact S1--S4 downstream utility across LR,
  MLP, and LightGBM;
- `table_04_access_benchmark.tex` -- exact summary-only and raw-row reference
  utility under their explicit access classes;
- `table_05_operational_boundary.tex` -- release burden, S3-to-S4 change,
  fidelity, authenticity, empirical privacy, and runtime checks.

Supplementary table fragment:

- `table_03_privacy_diagnostics.tex` -- complete main-generator privacy stress
  tests. The main Results states only the boundary-check values needed to
  qualify the paper's claim.
