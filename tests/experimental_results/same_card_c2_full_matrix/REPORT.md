# Frozen C versus C2 full release-level matrix (tests-only)

Status: `TESTS_ONLY_FIXED_C2_FULL_MATRIX_NOT_PRODUCTION_RESULTS`.

Completed 300 paired cells and 600 aggregate C/C2 method rows in 2694.5s. Resume used: False.

C and C2 received the identical JSON-roundtripped Card, public schema, and named seed. C2 operated only on C's internal synthetic output and preserved its categorical/target skeleton and elementwise missing mask. Held-out rows were evaluator-only; no learner or synthetic rows were saved.

The C2 mechanism was frozen before this matrix. No utility result was used to choose a method or parameter. Numeric fidelity is evaluated against the same released Card; exact privacy attacks were explicitly excluded and were not computed.

C2 does not guarantee that every released overlapping moment improves: calibration targets the actual first-match assigned strata. The paired table below is therefore descriptive, not a selection record.

## Mean paired C2 minus C deltas

| instance          | level   |   delta_auroc |   delta_auprc |   delta_top10_recall |    delta_ece |   delta_numeric_moment_coverage |   delta_numeric_mean_scaled_error |   delta_numeric_std_scaled_error |   delta_numeric_quantile_scaled_error |   delta_numeric_missing_rate_abs_error |
|:------------------|:--------|--------------:|--------------:|---------------------:|-------------:|--------------------------------:|----------------------------------:|---------------------------------:|--------------------------------------:|---------------------------------------:|
| mooc_harvardx_50k | S1      |  -0.0239282   |  -0.00446192  |         -0.00113716  |  0.00162056  |                               0 |                       -0.130664   |                       0.237204   |                           0.00709135  |                                      0 |
| mooc_harvardx_50k | S2      |  -0.0109964   |  -0.000369712 |         -9.06074e-06 | -0.000830949 |                               0 |                       -0.130664   |                       0.237204   |                           0.00709135  |                                      0 |
| mooc_harvardx_50k | S3      |  -0.00664645  |  -0.000370766 |         -2.71825e-05 | -0.000310644 |                               0 |                       -0.130664   |                       0.237204   |                           0.00709135  |                                      0 |
| mooc_harvardx_50k | S4      |  -0.000211777 |  -2.54614e-06 |          0           |  0.00469763  |                               0 |                       -0.532164   |                      -1.00176    |                          -0.032404    |                                      0 |
| oulad_week12      | S1      |  -0.00220353  |  -0.00183536  |         -0.000516588 |  3.82075e-05 |                               0 |                       -0.0110496  |                       0.00793338 |                           0.00194549  |                                      0 |
| oulad_week12      | S2      |  -0.000172627 |  -0.000217597 |         -0.000129161 |  0.000146052 |                               0 |                       -0.0110496  |                       0.00793338 |                           0.00194549  |                                      0 |
| oulad_week12      | S3      |   0.000299026 |   0.000326456 |          3.87372e-05 | -0.00017538  |                               0 |                       -0.0110496  |                       0.00793338 |                           0.00194549  |                                      0 |
| oulad_week12      | S4      |   0.0010147   |   0.00119589  |          0           |  0.00129633  |                               0 |                       -0.00935075 |                      -0.00439854 |                           0.00190412  |                                      0 |
| oulad_week4       | S1      |  -0.00185433  |  -0.00125435  |         -0.000310137 |  0.00172782  |                               0 |                       -0.0175233  |                      -0.009031   |                          -0.00110252  |                                      0 |
| oulad_week4       | S2      |  -0.000129416 |  -0.000166516 |         -3.87522e-05 |  0.000148139 |                               0 |                       -0.0175233  |                      -0.009031   |                          -0.00110252  |                                      0 |
| oulad_week4       | S3      |  -0.00064128  |  -0.000697316 |         -0.000206643 |  0.00059282  |                               0 |                       -0.0175233  |                      -0.009031   |                          -0.00110252  |                                      0 |
| oulad_week4       | S4      |  -0.0017747   |  -0.00145833  |         -2.58198e-05 |  0.00180903  |                               0 |                       -0.0135697  |                      -0.0220396  |                          -0.000566199 |                                      0 |
| oulad_week8       | S1      |  -0.000549778 |  -0.000363775 |         -0.000167956 |  0.00136119  |                               0 |                       -0.0102999  |                       0.00782329 |                           0.00304839  |                                      0 |
| oulad_week8       | S2      |  -0.00036867  |  -0.000397335 |         -0.000103332 |  0.000211905 |                               0 |                       -0.0102999  |                       0.00782329 |                           0.00304839  |                                      0 |
| oulad_week8       | S3      |   1.4886e-05  |   1.08325e-05 |          6.4587e-05  |  0.000178883 |                               0 |                       -0.0102999  |                       0.00782329 |                           0.00304839  |                                      0 |
| oulad_week8       | S4      |   9.50169e-05 |   0.000246959 |         -3.87497e-05 |  0.00149669  |                               0 |                       -0.00859506 |                      -0.00468833 |                           0.00276454  |                                      0 |
| uci_both_early    | S1      |  -0.00536153  |  -0.00337748  |         -0.00289855  | -6.73184e-05 |                               0 |                       -0.00761885 |                       0.00214401 |                           0.00310466  |                                      0 |
| uci_both_early    | S2      |   0.00245902  |   0.00333892  |          0.00289855  | -0.00105957  |                               0 |                       -0.00761885 |                       0.00214401 |                           0.00310466  |                                      0 |
| uci_both_early    | S3      |  -0.00181753  |  -0.00291147  |         -1.85037e-18 |  0.000902445 |                               0 |                       -0.00761885 |                       0.00214401 |                           0.00310466  |                                      0 |
| uci_both_early    | S4      |   0.00496951  |   0.0125337   |          0.00676329  |  0.0026789   |                               0 |                       -0.00548081 |                       0.00119465 |                           0.000872856 |                                      0 |

Positive AUROC/AUPRC/top10 deltas and negative ECE/fidelity-error deltas are favorable.

Protocol audit rows: 300. Calibration diagnostic rows: 300.
