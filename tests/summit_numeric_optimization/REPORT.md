# SUMMIT-LA numeric optimization report

## Decision

The isolated screen selected `adaptive_sparse` as the cross-dataset utility
candidate. Its numeric-fidelity regression is material and remains explicitly
reported. After a shared-parameter sensitivity analysis and locked-seed
confirmation, the user accepted this utility--fidelity trade-off; the rule was
integrated into the maintained generator and `outputs/main` was regenerated.
The follow-up moment-preserving screen is reported separately in
`MOMENT_PRESERVING_REPORT.md`.

Candidate selection used learner-disjoint development split seeds `11/12/13`.
The rule was then locked and evaluated once on paper split seeds `0/1/2`. All
runs used the unchanged Logistic Regression, MLP, and LightGBM evaluators. No
raw-data baseline or LLM cohort was regenerated.

## Locked card-only rule

For every released numeric feature, compute the absolute standardized target
mean shift from the existing target-conditioned means and standard deviations.

- If the largest shift is below `0.50`, retain all conditional moments with
  strength `0.75`, use global support bounds, and damp exact moment correction.
- Otherwise, retain at least the strongest feature and at most three features
  whose standardized shift is at least `0.70`.
- Compile every unselected feature from its global moments.

The rule consumes no information beyond the existing S4 Summary Card. On the
paper Cards it selected `failures` for UCI; three score/activity/missingness
signals for OULAD; and diffuse `0.75` conditioning for both MOOC numeric fields.

## Development results

Mean AUROC over development seeds `11/12/13`:

| Dataset | Model | Current | Candidate | Delta |
|---|---|---:|---:|---:|
| UCI | Logistic | 0.6988 | 0.7145 | +0.0156 |
| UCI | MLP | 0.6908 | 0.7059 | +0.0151 |
| UCI | LightGBM | 0.4946 | 0.7010 | +0.2064 |
| UCI | Macro average | 0.6281 | 0.7071 | +0.0791 |
| OULAD | Logistic | 0.7559 | 0.7852 | +0.0293 |
| OULAD | MLP | 0.7073 | 0.7789 | +0.0715 |
| OULAD | LightGBM | 0.5293 | 0.7264 | +0.1971 |
| OULAD | Macro average | 0.6642 | 0.7635 | +0.0993 |
| MOOC | Logistic | 0.7448 | 0.7445 | -0.0003 |
| MOOC | MLP | 0.7282 | 0.7418 | +0.0136 |
| MOOC | LightGBM | 0.6406 | 0.6735 | +0.0329 |
| MOOC | Macro average | 0.7045 | 0.7199 | +0.0154 |

## Locked paper-seed confirmation

Mean AUROC over paper seeds `0/1/2`:

| Dataset | Model | Current | Candidate | Delta |
|---|---|---:|---:|---:|
| UCI | Logistic | 0.7276 | 0.7375 | +0.0099 |
| UCI | MLP | 0.7335 | 0.7324 | -0.0010 |
| UCI | LightGBM | 0.5663 | 0.6867 | +0.1204 |
| UCI | Macro average | 0.6758 | 0.7189 | +0.0431 |
| OULAD | Logistic | 0.7551 | 0.7843 | +0.0292 |
| OULAD | MLP | 0.7083 | 0.7751 | +0.0668 |
| OULAD | LightGBM | 0.5790 | 0.7229 | +0.1439 |
| OULAD | Macro average | 0.6808 | 0.7607 | +0.0800 |
| MOOC | Logistic | 0.7424 | 0.7409 | -0.0015 |
| MOOC | MLP | 0.7232 | 0.7425 | +0.0193 |
| MOOC | LightGBM | 0.6389 | 0.6754 | +0.0365 |
| MOOC | Macro average | 0.7015 | 0.7196 | +0.0181 |

The candidate also raised macro AUPRC from `0.3919/0.6165/0.8123` to
`0.4547/0.7191/0.8313` on UCI/OULAD/MOOC, and macro top-10% recall from
`0.2093/0.1804/0.1315` to `0.2480/0.2139/0.1345`.

## Fidelity trade-off

| Dataset | Current mean-scaled numeric error | Candidate | Delta |
|---|---:|---:|---:|
| UCI | 0.0092 | 0.0730 | +0.0638 |
| OULAD | 0.0107 | 0.1064 | +0.0956 |
| MOOC | 0.0002 | 0.1285 | +0.1283 |

This increase is expected: the candidate deliberately declines to reproduce
every conditionally released numeric moment when their joint independent
injection is not model-robust. The categorical projection, target counts, row
count, schema, and released information are unchanged. If integrated, the
paper must describe this as reliability-aware constraint selection rather than
claiming exact satisfaction of all released numeric moments.

## Rejected directions

- Uniform shrinkage improved OULAD and MOOC but caused material UCI LR/MLP
  regressions.
- Stochastic quantile smoothing alone did not remove the tree-model collapse.
- Directional latent-rank coupling preserved conditional univariate moments,
  but did not recover UCI/OULAD LightGBM utility.
- Stronger LightGBM regularization helped partially but did not address the
  generator-side cause.

## Gate status

The candidate passed the utility gate: macro AUROC improves on all datasets,
LightGBM improves on all datasets, and the only LR/MLP confirmation regressions
are at most `0.0015`. It does not pass an exact numeric-moment-fidelity gate.
The accepted main integration therefore describes it as adaptive constraint
selection rather than exact satisfaction of every released numeric moment.
SUMMIT-LA cohorts, fidelity, fairness, and exact privacy metrics were
regenerated; other generators retained their existing saved cohorts.
