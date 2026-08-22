# Frozen C versus C2 full release-level matrix (tests-only)

Status: `TESTS_ONLY_FIXED_C2_FULL_MATRIX_NOT_PRODUCTION_RESULTS`.

Completed 6 paired cells and 12 aggregate C/C2 method rows in 0.2s. Resume used: True.

C and C2 received the identical JSON-roundtripped Card, public schema, and named seed. C2 operated only on C's internal synthetic output and preserved its categorical/target skeleton and elementwise missing mask. Held-out rows were evaluator-only; no learner or synthetic rows were saved.

The C2 mechanism was frozen before this matrix. No utility result was used to choose a method or parameter. Numeric fidelity is evaluated against the same released Card; exact privacy attacks were explicitly excluded and were not computed.

C2 does not guarantee that every released overlapping moment improves: calibration targets the actual first-match assigned strata. The paired table below is therefore descriptive, not a selection record.

## Mean paired C2 minus C deltas

| instance          | level   |   delta_auroc |   delta_auprc |   delta_top10_recall |    delta_ece |   delta_numeric_moment_coverage |   delta_numeric_mean_scaled_error |   delta_numeric_std_scaled_error |   delta_numeric_quantile_scaled_error |   delta_numeric_missing_rate_abs_error |
|:------------------|:--------|--------------:|--------------:|---------------------:|-------------:|--------------------------------:|----------------------------------:|---------------------------------:|--------------------------------------:|---------------------------------------:|
| mooc_harvardx_50k | S1      |   0.182483    |   0.0111388   |           0.00251427 |  0.00465888  |                               0 |                       -0.133568   |                      0.245634    |                           0.00760779  |                                      0 |
| mooc_harvardx_50k | S4      |  -0.000544341 |  -9.67194e-06 |           0          |  0.00303955  |                               0 |                       -0.865561   |                     -2.05754     |                          -0.021423    |                                      0 |
| oulad_week4       | S1      |   0.0184362   |   0.0152769   |           0.00697134 | -0.000476737 |                               0 |                       -0.0168922  |                     -0.00990691  |                          -0.000861907 |                                      0 |
| oulad_week4       | S4      |  -0.00151843  |  -0.00124022  |           0          |  0.00140683  |                               0 |                       -0.0124933  |                     -0.0209554   |                          -0.000890377 |                                      0 |
| uci_both_early    | S1      |  -0.0068306   |  -0.0029091   |          -0.0144928  | -0.000204388 |                               0 |                       -0.00658915 |                      0.00210976  |                           0.00328947  |                                      0 |
| uci_both_early    | S4      |   0.00623664  |   0.0138822   |           0.0144928  | -0.000996133 |                               0 |                       -0.00529817 |                      0.000490616 |                           0.00153338  |                                      0 |

Positive AUROC/AUPRC/top10 deltas and negative ECE/fidelity-error deltas are favorable.

Protocol audit rows: 6. Calibration diagnostic rows: 6.
