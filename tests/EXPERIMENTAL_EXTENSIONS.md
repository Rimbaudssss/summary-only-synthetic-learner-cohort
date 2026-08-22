# Tests-only structured-release prototype

These files are deliberately isolated under `tests/`. They are not imported by
`run_experiment.py`, do not change the Summary Card schema, and do not write into
`outputs/` or `deliverables/`.

The prototype represents a possible aggregate-only extension in two steps:

1. The institution releases a minimum-cell-filtered global and
   target-conditional Spearman matrix. No learner rows are retained in the
   released object.
2. The existing SUMMIT/IPF sample is rank-reordered within target groups. This
   preserves every sampled univariate marginal and the complete categorical IPF
   skeleton; only the pairing among numerical values changes.

For longitudinal tests, cumulative week features are first converted to
non-negative interval increments and accumulated only after synthesis. This
guarantees zero cumulative-monotonicity violations by construction.

The tests-only bounded-IPF protocol also closes two reproducibility contracts
without changing the production IPF implementation:

- semantic reorder invariance: protected/intersection members are required;
  optional columns use a canonical course-root-first/name order; levels,
  constraints, and table rows are canonicalized before fitting;
- a hard `max_cells` ceiling: an oversized required scope fails explicitly,
  optional columns are included only when the resulting product fits, and an
  explicit empty `joint_cols` list means target-only rather than falling back to
  the full categorical schema.

## Current decision: no-go for the main experiment

The OULAD tests-only result is a negative result, not evidence for replacing the
production method. Target-conditional rank MAE improved from `.383-.395` to
`.021-.035` (91-95%), but TSTR AUROC fell:

| Horizon | Current | Rank-injected prototype |
|---|---:|---:|
| Week 4 | .709 | .569-.612 |
| Week 8 | .817 | .569-.602 |
| Week 12 | .796 | .586-.590 |

The cross-week click prototype improved trajectory rank MAE from `.969` to
`.001`, yet cumulative monotonic violations only fell from 76.46% to 26.59%; the
real data rate is 0%. Correlation fidelity is therefore not a valid surrogate
for the paper's primary TSTR outcome, and rank-reordering cumulative columns is
structurally invalid. Any future candidate must preserve current marginal and
TSTR performance and use increments so monotonicity is exact before it can pass
a main-run gate.

## Commands

```powershell
python -m pytest -q tests/test_experimental_extensions.py
python tests/run_experimental_extensions.py --seed 0
```

The runner prints a synthetic-fixture diagnostic as JSON and writes no files.
