# Same-serialized-S4 numeric generator audit

Tests-only fixed protocol. Every method receives the identical JSON-roundtripped S4 Card, schema, and named seed. No sidecar or additional institutional statistic is released.

## Overall method metrics (45 run(s) per method)

```text
                              method  auroc_mean  auprc_mean  top10_recall_mean  ece_mean  numeric_moment_coverage_mean  numeric_mean_scaled_error_mean  numeric_std_scaled_error_mean  numeric_quantile_scaled_error_mean  numeric_missing_rate_abs_error_mean  date_registration_mean_scaled_error_mean
                    A_current_summit    0.768328    0.805157           0.179188  0.299663                           1.0                        0.182910                       0.299815                            0.285956                             0.003259                                  1.381485
E_shrinkage_stratified_no_projection    0.813202    0.861354           0.188457  0.203896                           1.0                        0.106466                       0.135809                            0.196047                             0.003150                                  0.080671
```

## Paired mean change from current SUMMIT

```text
                              method  delta_vs_current_auroc  delta_vs_current_auprc  delta_vs_current_top10_recall  delta_vs_current_ece  delta_vs_current_numeric_mean_scaled_error  delta_vs_current_numeric_std_scaled_error  delta_vs_current_numeric_quantile_scaled_error  delta_vs_current_numeric_missing_rate_abs_error  delta_vs_current_date_registration_mean_scaled_error
                    A_current_summit                0.000000                0.000000                       0.000000              0.000000                                    0.000000                                   0.000000                                        0.000000                                         0.000000                                              0.000000
E_shrinkage_stratified_no_projection                0.044874                0.056196                       0.009268             -0.095767                                   -0.076444                                  -0.164006                                       -0.089908                                        -0.000109                                             -1.300813
```

## Offset-specific variance

```text
                              method  synthesis_seed_offset  auroc_std  std_delta_vs_current_auroc  numeric_mean_scaled_error_std
                    A_current_summit                      0   0.046323                    0.000000                       0.007125
                    A_current_summit                  10000   0.043095                    0.000000                       0.006270
                    A_current_summit                  20000   0.047227                    0.000000                       0.006798
E_shrinkage_stratified_no_projection                      0   0.028596                   -0.017727                       0.004649
E_shrinkage_stratified_no_projection                  10000   0.028720                   -0.014374                       0.004819
E_shrinkage_stratified_no_projection                  20000   0.028487                   -0.018740                       0.005437
```

Lower is better for ECE and all fidelity-error metrics; higher is better for utility and coverage.
Held-out rows are used only for final downstream evaluation and never for method construction or parameter selection.

## Isolation acceptance

All 45 OULAD cells are present for both A and E (3 weeks x 5 learner-disjoint splits x 3 synthesis offsets), with 90 unique natural-key rows and no duplicates. For every cell, A and E consume the same canonical Card hash; sidecar bytes, additional Card fields, raw-train developer access, held-out protocol selection, and train/test learner overlap are all zero. The A rows reproduce the main same-Card artifact exactly (maximum metric difference 0).

E isolates fixed root-n hierarchical shrinkage plus C-style stratified quantile sampling without multi-view pooling or projection. The table below reports paired `E - comparator` changes over the same 45 natural keys; lower ECE is better.

| Comparator | Week | Delta AUROC | Delta AUPRC | Delta top-10 recall | Delta ECE |
|---|---:|---:|---:|---:|---:|
| A current | 4 | +0.031389 | +0.040755 | +0.006961 | -0.070826 |
| A current | 8 | +0.051980 | +0.063388 | +0.010964 | -0.104108 |
| A current | 12 | +0.051254 | +0.064445 | +0.009880 | -0.112367 |
| A current | overall | +0.044874 | +0.056196 | +0.009268 | -0.095767 |
| T classification fix | 4 | +0.006901 | +0.006360 | -0.000400 | -0.037116 |
| T classification fix | 8 | +0.003593 | +0.003323 | -0.000116 | -0.028478 |
| T classification fix | 12 | +0.004145 | +0.003654 | +0.000000 | -0.029711 |
| T classification fix | overall | +0.004880 | +0.004446 | -0.000172 | -0.031768 |
| C stratified quantiles | 4 | -0.000006 | +0.000005 | +0.000065 | +0.000647 |
| C stratified quantiles | 8 | -0.000187 | -0.000153 | +0.000026 | +0.000474 |
| C stratified quantiles | 12 | -0.000102 | -0.000040 | +0.000000 | +0.000427 |
| C stratified quantiles | overall | -0.000098 | -0.000063 | +0.000030 | +0.000516 |
| D projection | 4 | -0.001646 | -0.000063 | +0.001266 | +0.016070 |
| D projection | 8 | -0.004297 | -0.003600 | -0.000103 | +0.014526 |
| D projection | 12 | -0.004796 | -0.003997 | +0.000103 | +0.016534 |
| D projection | overall | -0.003580 | -0.002553 | +0.000422 | +0.015710 |

Against A, E improves AUROC, AUPRC, and ECE in 45/45 paired cells and top-10 recall in 38/45. Against C, E is effectively tied but is slightly worse overall on AUROC, AUPRC, ECE, mean fidelity, standard-deviation fidelity, and quantile fidelity. This isolates no material benefit from hierarchical shrinkage once C's deterministic quantile sampler is present. C is therefore the cleaner next combination candidate; D remains an advanced diagnostic because its post-clip/post-round projection residual is non-zero. This is a post-hoc recommendation, not preregistered model selection.
