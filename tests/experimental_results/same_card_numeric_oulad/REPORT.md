# Same-serialized-S4 numeric generator audit

Tests-only fixed protocol. Every method receives the identical JSON-roundtripped S4 Card, schema, and named seed. No sidecar or additional institutional statistic is released.

## Overall method metrics (45 run(s) per method)

```text
                           method  auroc_mean  auprc_mean  top10_recall_mean  ece_mean  numeric_moment_coverage_mean  numeric_mean_scaled_error_mean  numeric_std_scaled_error_mean  numeric_quantile_scaled_error_mean  numeric_missing_rate_abs_error_mean  date_registration_mean_scaled_error_mean
                 A_current_summit    0.768328    0.805157           0.179188  0.299663                           1.0                        0.182910                       0.299815                            0.285956                             0.003259                                  1.381485
          B_reliability_shrinkage    0.814588    0.862069           0.188452  0.205960                           1.0                        0.114256                       0.184258                            0.209751                             0.003405                                  0.082811
           C_stratified_quantiles    0.813300    0.861416           0.188427  0.203381                           1.0                        0.103018                       0.129378                            0.186790                             0.002867                                  0.070050
D_shrinkage_stratified_projection    0.816782    0.863907           0.188035  0.188186                           1.0                        0.034471                       0.134708                            0.147955                             0.003150                                  0.001178
        M_order_invariant_pooling    0.816548    0.863767           0.188461  0.204313                           1.0                        0.114119                       0.181014                            0.205954                             0.003635                                  0.094026
             T_classification_fix    0.808322    0.856908           0.188629  0.235665                           1.0                        0.110258                       0.247458                            0.229845                             0.003258                                  0.076877
```

## Paired mean change from current SUMMIT

```text
                           method  delta_vs_current_auroc  delta_vs_current_auprc  delta_vs_current_top10_recall  delta_vs_current_ece  delta_vs_current_numeric_mean_scaled_error  delta_vs_current_numeric_std_scaled_error  delta_vs_current_numeric_quantile_scaled_error  delta_vs_current_numeric_missing_rate_abs_error  delta_vs_current_date_registration_mean_scaled_error
                 A_current_summit                0.000000                0.000000                       0.000000              0.000000                                    0.000000                                   0.000000                                        0.000000                                         0.000000                                              0.000000
          B_reliability_shrinkage                0.046260                0.056912                       0.009264             -0.093703                                   -0.068653                                  -0.115558                                       -0.076205                                         0.000146                                             -1.298674
           C_stratified_quantiles                0.044972                0.056259                       0.009238             -0.096283                                   -0.079892                                  -0.170437                                       -0.099166                                        -0.000392                                             -1.311434
D_shrinkage_stratified_projection                0.048454                0.058749                       0.008846             -0.111477                                   -0.148439                                  -0.165107                                       -0.138001                                        -0.000109                                             -1.380307
        M_order_invariant_pooling                0.048220                0.058610                       0.009273             -0.095350                                   -0.068791                                  -0.118801                                       -0.080001                                         0.000376                                             -1.287459
             T_classification_fix                0.039995                0.051750                       0.009440             -0.063999                                   -0.072652                                  -0.052357                                       -0.056110                                        -0.000001                                             -1.304607
```

## Offset-specific variance

```text
                           method  synthesis_seed_offset  auroc_std  std_delta_vs_current_auroc  numeric_mean_scaled_error_std
                 A_current_summit                      0   0.046323                    0.000000                       0.007125
                 A_current_summit                  10000   0.043095                    0.000000                       0.006270
                 A_current_summit                  20000   0.047227                    0.000000                       0.006798
          B_reliability_shrinkage                      0   0.030225                   -0.016098                       0.005119
          B_reliability_shrinkage                  10000   0.030497                   -0.012598                       0.005627
          B_reliability_shrinkage                  20000   0.030175                   -0.017052                       0.005350
           C_stratified_quantiles                      0   0.028633                   -0.017690                       0.005186
           C_stratified_quantiles                  10000   0.028750                   -0.014345                       0.005887
           C_stratified_quantiles                  20000   0.028610                   -0.018617                       0.005777
D_shrinkage_stratified_projection                      0   0.029958                   -0.016366                       0.003505
D_shrinkage_stratified_projection                  10000   0.030106                   -0.012988                       0.004117
D_shrinkage_stratified_projection                  20000   0.030029                   -0.017198                       0.004330
        M_order_invariant_pooling                      0   0.030346                   -0.015977                       0.005266
        M_order_invariant_pooling                  10000   0.030564                   -0.012531                       0.005257
        M_order_invariant_pooling                  20000   0.030220                   -0.017007                       0.005235
             T_classification_fix                      0   0.029864                   -0.016460                       0.006936
             T_classification_fix                  10000   0.030053                   -0.013042                       0.006402
             T_classification_fix                  20000   0.029788                   -0.017439                       0.006832
```

Lower is better for ECE and all fidelity-error metrics; higher is better for utility and coverage.
Held-out rows are used only for final downstream evaluation and never for method construction or parameter selection.

## Audit interpretation

This is a tests-only, post-hoc engineering audit rather than a replacement for the preregistered main experiment.

- `T_classification_fix` changes only `date_registration`. The legacy substring rule finds `ratio` inside `date_registration`, labels the feature as a rate, and clips it to `[0,1]` even though the released Card mean is about -69 days. Fixing only this defect reduces its scaled mean error from 1.381485 to 0.076877 and yields paired changes of +0.039995 AUROC and +0.051750 AUPRC. The real-cell isolation audit confirms all other columns are byte-for-byte unchanged.
- `C_stratified_quantiles` is the conservative candidate for a subsequent tests-only combination gate. It directly uses the already released min/q25/q50/q75/max fields, deterministic stratified uniforms, and exact largest-remainder missing counts; it adds no statistic, fitted hyperparameter, shrinkage rule, or projection. This recommendation is post-hoc and must not be described as preregistered selection.
- `M_order_invariant_pooling` is diagnostic only. Its convex weights treat overlapping released views as approximate experts, so its apparent gain is not evidence for a formally identified multi-view estimator.
- `D_shrinkage_stratified_projection` has the highest mean utility in this audit, but its strongest possible claim is order invariance and residual reduction, not exact preservation of every released conditional mean after semantic constraints. Across 45 runs, scaled mean residual falls from 0.107719 to 0.034693, while the post-processing maximum residual averages 1.606181. The unconstrained solution violates feature bounds for 17.3293% of values and clip/count-round semantics adjust 77.9167%; the final bound-violation rate is zero. Unit and real-card reversal audits are exactly order invariant, but clipping/rounding leaves non-zero constraint residuals. D therefore remains an advanced diagnostic until a constrained simultaneous solver is validated.

## Hierarchy shadowing audit

The aggregate-only audit covers all 45 cells, 810 feature-runs, and 18,479,340 row-feature assignments. Current first-match hierarchy assignment uses the first intersection view for 99.9343% of assignments. A same-level alternative exists for 99.9949%, and 18.0095% have a same-level alternative with greater released support; when shadowed, that support is 5.4427 times larger on average. These findings motivate order-invariant work but do not alter the same-Card experiment or claim that D is exact.

The no-projection B+C isolation is reported separately in [`../same_card_numeric_e_isolation/REPORT.md`](../same_card_numeric_e_isolation/REPORT.md).
