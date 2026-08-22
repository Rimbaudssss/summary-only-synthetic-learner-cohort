# C versus C2 independent-unit analysis (tests-only)

Protocol: `tests-only-same-card-C2-full-matrix-v1`. All 30 summarized protocol gates passed.

The three synthesis offsets were averaged inside each instance/week and split. OULAD weeks were then averaged inside the same split before family aggregation. Means, sample SDs, and sign counts therefore use exactly five split seeds as independent units; the 45 OULAD cells per level are never treated as 45 independent observations.

Overall rows weight UCI, OULAD, and MOOC equally within each split. `ALL_LEVELS` then weights S1-S4 equally. Delta is always C2 minus C. Positive counts are literal signs; `favorable_split_count` accounts for lower-is-better error metrics.

## Family-level selected descriptive deltas

| family   | level   | metric                        |   delta_mean |    delta_sd |   positive_split_count |   favorable_split_count |
|:---------|:--------|:------------------------------|-------------:|------------:|-----------------------:|------------------------:|
| MOOC     | S1      | auroc                         | -0.0239282   | 0.0401109   |                      1 |                       1 |
| MOOC     | S1      | numeric_mean_scaled_error     | -0.130664    | 0.00173461  |                      0 |                       5 |
| MOOC     | S1      | numeric_std_scaled_error      |  0.237204    | 0.00499745  |                      5 |                       0 |
| MOOC     | S1      | numeric_quantile_scaled_error |  0.00709135  | 0.000414583 |                      5 |                       0 |
| MOOC     | S2      | auroc                         | -0.0109964   | 0.0107542   |                      1 |                       1 |
| MOOC     | S2      | numeric_mean_scaled_error     | -0.130664    | 0.00173461  |                      0 |                       5 |
| MOOC     | S2      | numeric_std_scaled_error      |  0.237204    | 0.00499745  |                      5 |                       0 |
| MOOC     | S2      | numeric_quantile_scaled_error |  0.00709135  | 0.000414583 |                      5 |                       0 |
| MOOC     | S3      | auroc                         | -0.00664645  | 0.0121657   |                      2 |                       2 |
| MOOC     | S3      | numeric_mean_scaled_error     | -0.130664    | 0.00173461  |                      0 |                       5 |
| MOOC     | S3      | numeric_std_scaled_error      |  0.237204    | 0.00499745  |                      5 |                       0 |
| MOOC     | S3      | numeric_quantile_scaled_error |  0.00709135  | 0.000414583 |                      5 |                       0 |
| MOOC     | S4      | auroc                         | -0.000211777 | 0.00051109  |                      2 |                       2 |
| MOOC     | S4      | numeric_mean_scaled_error     | -0.532164    | 0.220468    |                      0 |                       5 |
| MOOC     | S4      | numeric_std_scaled_error      | -1.00176     | 0.640561    |                      0 |                       5 |
| MOOC     | S4      | numeric_quantile_scaled_error | -0.032404    | 0.0222337   |                      0 |                       5 |
| OULAD    | S1      | auroc                         | -0.00153588  | 0.00147167  |                      1 |                       1 |
| OULAD    | S1      | numeric_mean_scaled_error     | -0.0129576   | 0.000709252 |                      0 |                       5 |
| OULAD    | S1      | numeric_std_scaled_error      |  0.00224189  | 0.00133808  |                      5 |                       0 |
| OULAD    | S1      | numeric_quantile_scaled_error |  0.00129712  | 0.000353776 |                      5 |                       0 |
| OULAD    | S2      | auroc                         | -0.000223571 | 0.000278984 |                      1 |                       1 |
| OULAD    | S2      | numeric_mean_scaled_error     | -0.0129576   | 0.000709252 |                      0 |                       5 |
| OULAD    | S2      | numeric_std_scaled_error      |  0.00224189  | 0.00133808  |                      5 |                       0 |
| OULAD    | S2      | numeric_quantile_scaled_error |  0.00129712  | 0.000353776 |                      5 |                       0 |
| OULAD    | S3      | auroc                         | -0.000109123 | 0.000435183 |                      3 |                       3 |
| OULAD    | S3      | numeric_mean_scaled_error     | -0.0129576   | 0.000709252 |                      0 |                       5 |
| OULAD    | S3      | numeric_std_scaled_error      |  0.00224189  | 0.00133808  |                      5 |                       0 |
| OULAD    | S3      | numeric_quantile_scaled_error |  0.00129712  | 0.000353776 |                      5 |                       0 |
| OULAD    | S4      | auroc                         | -0.000221658 | 0.000271463 |                      2 |                       2 |
| OULAD    | S4      | numeric_mean_scaled_error     | -0.0105052   | 0.000790039 |                      0 |                       5 |
| OULAD    | S4      | numeric_std_scaled_error      | -0.0103755   | 0.00117814  |                      0 |                       5 |
| OULAD    | S4      | numeric_quantile_scaled_error |  0.00136749  | 0.000320502 |                      5 |                       0 |
| UCI      | S1      | auroc                         | -0.00536153  | 0.00734528  |                      2 |                       2 |
| UCI      | S1      | numeric_mean_scaled_error     | -0.00761885  | 0.000916305 |                      0 |                       5 |
| UCI      | S1      | numeric_std_scaled_error      |  0.00214401  | 0.000179376 |                      5 |                       0 |
| UCI      | S1      | numeric_quantile_scaled_error |  0.00310466  | 0.000290268 |                      5 |                       0 |
| UCI      | S2      | auroc                         |  0.00245902  | 0.000719246 |                      5 |                       5 |
| UCI      | S2      | numeric_mean_scaled_error     | -0.00761885  | 0.000916305 |                      0 |                       5 |
| UCI      | S2      | numeric_std_scaled_error      |  0.00214401  | 0.000179376 |                      5 |                       0 |
| UCI      | S2      | numeric_quantile_scaled_error |  0.00310466  | 0.000290268 |                      5 |                       0 |
| UCI      | S3      | auroc                         | -0.00181753  | 0.00273258  |                      2 |                       2 |
| UCI      | S3      | numeric_mean_scaled_error     | -0.00761885  | 0.000916305 |                      0 |                       5 |
| UCI      | S3      | numeric_std_scaled_error      |  0.00214401  | 0.000179376 |                      5 |                       0 |
| UCI      | S3      | numeric_quantile_scaled_error |  0.00310466  | 0.000290268 |                      5 |                       0 |
| UCI      | S4      | auroc                         |  0.00496951  | 0.00307979  |                      5 |                       5 |
| UCI      | S4      | numeric_mean_scaled_error     | -0.00548081  | 0.000327101 |                      0 |                       5 |
| UCI      | S4      | numeric_std_scaled_error      |  0.00119465  | 0.000772112 |                      5 |                       0 |
| UCI      | S4      | numeric_quantile_scaled_error |  0.000872856 | 0.000537784 |                      5 |                       0 |

## Assigned-stratum pre/post diagnostics (overall, all levels)

| diagnostic            |   pre_mean |   post_mean |   post_minus_pre_mean |   improved_split_count |
|:----------------------|-----------:|------------:|----------------------:|-----------------------:|
| mean_scaled_error     |  0.0461483 |  0.00126393 |           -0.0448844  |                      5 |
| std_scaled_error      |  0.0638232 |  0.134461   |            0.0706373  |                      0 |
| quantile_scaled_error |  0.133176  |  0.135637   |            0.00246095 |                      0 |

C2 was frozen before this matrix. No result in these tables was used to choose a method, parameter, release level, dataset, or seed. The outputs are descriptive paired summaries only. Exact privacy was explicitly out of scope and was not computed; no learner or synthetic rows were saved.
