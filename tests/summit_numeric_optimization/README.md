# SUMMIT-LA numeric optimization screen

This directory is isolated from the maintained pipeline and `outputs/main`.
It tests numeric-generation changes that consume the existing S4 Summary Card
only. Raw learner rows are used solely for the unchanged learner-disjoint TSTR
evaluation.

The screen separates development splits from the locked paper splits. Candidate
selection must use development seeds; seeds `0/1/2` are confirmation only.

Prototypes test stochastic within-quantile sampling, global support bounds,
fixed conditional-moment shrinkage, and an adaptive L2 target-signal budget.
The maintained categorical censored-IPF projection is unchanged.

Run examples:

```powershell
python -m tests.summit_numeric_optimization.run_screen `
  --phase development --seeds 11 12 `
  --models logistic mlp lightgbm

python -m tests.summit_numeric_optimization.run_screen `
  --phase paper --seeds 0 1 2 `
  --models logistic mlp lightgbm `
  --variants <locked-candidate>
```

All generated reports are written under `results/`; no cohort or report in
`outputs/main` is modified.

The completed screen and its fidelity trade-off are documented in
[`REPORT.md`](REPORT.md). After the shared-parameter sensitivity and locked
confirmation, the accepted `adaptive_sparse` rule was integrated into the
maintained SUMMIT-LA generator and the canonical results were regenerated.

The follow-up exact/fidelity-constrained coupling screen is documented in
[`MOMENT_PRESERVING_REPORT.md`](MOMENT_PRESERVING_REPORT.md). No candidate from
that screen passed the predeclared three-dataset gate.

The fixed, cross-dataset adaptive-gate parameter sensitivity analysis is in
[`GLOBAL_PARAMETER_REPORT.md`](GLOBAL_PARAMETER_REPORT.md). It uses common
random numbers and never selects different parameters by dataset.
