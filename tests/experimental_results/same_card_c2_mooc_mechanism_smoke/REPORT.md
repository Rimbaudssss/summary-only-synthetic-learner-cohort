# Same-Card C2 MOOC mechanism smoke

Status: `TESTS_ONLY_C2_FIDELITY_MECHANISM_SMOKE_NOT_FORMAL_RESULT`. This run does not evaluate utility or use held-out rows.

C2 was defined before this smoke using only the already released assigned-stratum mean/std and deterministic semantic invariants. It adds no Card field, sidecar, parameter search, or RNG.

## Released-Card fidelity

```text
                        method  numeric_moment_coverage  numeric_mean_scaled_error  numeric_std_scaled_error  numeric_quantile_scaled_error  numeric_missing_rate_abs_error
              A_current_summit                      1.0                   1.883959                  3.271490                       1.101889                             0.0
C2_assigned_moment_calibration                      1.0                   0.661740                  1.838802                       0.161300                             0.0
        C_stratified_quantiles                      1.0                   1.597827                  3.909502                       0.185424                             0.0
```

## Assigned-stratum calibration diagnostics

```text
 feature_count  assigned_stratum_count  calibrated_observed_count  empty_or_all_missing_stratum_count  unidentifiable_std_stratum_count  missing_mask_preserved  rank_violation_count  bound_violation_count  noninteger_count  changed_observed_value_rate                                                                                                              accessed_moment_fields  pre_mean_scaled_error  post_mean_scaled_error  pre_std_scaled_error  post_std_scaled_error  pre_quantile_scaled_error  post_quantile_scaled_error  pre_mean_scaled_error_row_weighted  post_mean_scaled_error_row_weighted  pre_std_scaled_error_row_weighted  post_std_scaled_error_row_weighted  pre_quantile_scaled_error_row_weighted  post_quantile_scaled_error_row_weighted
             8                     592                     280000                                   0                               194                    True                     0                      0                 0                     0.308807 (age_band, at_risk, country_group, education_level, feature, gender, group_dims, max, mean, min, n, n_observed, q25, q50, q75, std)                0.05448                0.000167              0.364418               0.461811                   0.194871                    0.184845                            0.128871                             0.000001                           0.062927                            0.299789                                0.064447                                 0.070498
```

## Predeclared mechanism gates

```text
               gate_group                                                 gate operator  threshold  observed  passed
assigned_stratum_fidelity         post_minus_pre_mean_scaled_error_noninferior       <=        0.0 -0.054313    True
assigned_stratum_fidelity     post_minus_pre_quantile_scaled_error_noninferior       <=        0.0 -0.010026    True
assigned_stratum_fidelity          post_minus_pre_std_scaled_error_noninferior       <=        0.0  0.097392   False
                 protocol                                      C2_bounds_valid       ==        1.0  1.000000    True
                 protocol                              C2_count_values_integer       ==        1.0  1.000000    True
                 protocol                                    C2_rank_preserved       ==        1.0  1.000000    True
                 protocol                           C_to_C2_missing_mask_exact       ==        1.0  1.000000    True
                 protocol                             binding_hashes_unchanged       ==        1.0  1.000000    True
                 protocol                    categorical_target_skeleton_exact       ==        1.0  1.000000    True
                 protocol                                     heldout_not_used       ==        1.0  1.000000    True
                 protocol                                     learner_disjoint       ==        1.0  1.000000    True
                 protocol                              one_identical_card_hash       ==        1.0  1.000000    True
                 protocol                                utility_not_evaluated       ==        1.0  1.000000    True
                 protocol                          zero_additional_card_fields       ==        1.0  1.000000    True
                 protocol                                         zero_sidecar       ==        1.0  1.000000    True
   released_card_fidelity     C2_minus_C_numeric_mean_scaled_error_noninferior       <=        0.0 -0.936086    True
   released_card_fidelity C2_minus_C_numeric_quantile_scaled_error_noninferior       <=        0.0 -0.024124    True
   released_card_fidelity      C2_minus_C_numeric_std_scaled_error_noninferior       <=        0.0 -2.070700    True
```

Mechanism repaired: `FAIL`.

A FAIL is retained as a mechanism diagnosis and does not trigger calibration tuning or an unseen full run.

## Strict interpretation

C2 materially reduces the original all-released-moment MOOC errors relative to C: mean 1.597827 to 0.661740 (-58.6%), standard deviation 3.909502 to 1.838802 (-53.0%), and quantiles 0.185424 to 0.161300 (-13.0%). Missing-rate error remains exactly zero, and all missing-mask, rank, bound, integer, same-Card, and zero-sidecar invariants pass.

The mechanism nevertheless fails its stricter assigned-stratum standard-deviation gate. Unweighted assigned-stratum std error increases from 0.364418 to 0.461811 (+0.097392), even while assigned mean and quantile errors improve. Of 592 assigned strata, 194 have constant observed C values but a positive released target std; positive affine calibration cannot create variance in those strata while preserving rank and adding no latent randomness. Semantic clipping/count rounding also constrains attainable moments.

Therefore the smoke shows that post-C mean repair can substantially reduce the cross-view released-card error, but it does not establish that C2 successfully calibrates every actual assigned stratum. The formal unseen seeds 10-14 / offsets 60000-80000 gate was not started, and no algorithm, gate, or threshold was changed after this observation.
