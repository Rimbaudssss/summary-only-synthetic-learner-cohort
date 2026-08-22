# Frozen C versus C2 full release-level matrix (tests-only)

Status: `TESTS_ONLY_FIXED_C2_FULL_MATRIX_NOT_PRODUCTION_RESULTS`.

Completed 1 paired cells and 2 aggregate C/C2 method rows in 1.0s. Resume used: False.

C and C2 received the identical JSON-roundtripped Card, public schema, and named seed. C2 operated only on C's internal synthetic output and preserved its categorical/target skeleton and elementwise missing mask. Held-out rows were evaluator-only; no learner or synthetic rows were saved.

The C2 mechanism was frozen before this matrix. No utility result was used to choose a method or parameter. Numeric fidelity is evaluated against the same released Card; exact privacy attacks were explicitly excluded and were not computed.

C2 does not guarantee that every released overlapping moment improves: calibration targets the actual first-match assigned strata. The paired table below is therefore descriptive, not a selection record.

## Mean paired C2 minus C deltas

| instance       | level   |   delta_auroc |   delta_auprc |   delta_top10_recall |    delta_ece |   delta_numeric_moment_coverage |   delta_numeric_mean_scaled_error |   delta_numeric_std_scaled_error |   delta_numeric_quantile_scaled_error |   delta_numeric_missing_rate_abs_error |
|:---------------|:--------|--------------:|--------------:|---------------------:|-------------:|--------------------------------:|----------------------------------:|---------------------------------:|--------------------------------------:|---------------------------------------:|
| uci_both_early | S1      |    -0.0068306 |    -0.0029091 |           -0.0144928 | -0.000204388 |                               0 |                       -0.00658915 |                       0.00210976 |                            0.00328947 |                                      0 |

Positive AUROC/AUPRC/top10 deltas and negative ECE/fidelity-error deltas are favorable.

Protocol audit rows: 1. Calibration diagnostic rows: 1.
