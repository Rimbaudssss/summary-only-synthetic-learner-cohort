# Frozen-C cross-family fixed gate

Status: `TESTS_ONLY_CROSS_FAMILY_FIXED_CONFIRMATION_NOT_FORMAL_RESULTS`. Execution mode: `full`.

C was frozen from the completed OULAD same-serialized-S4 numeric audit before this UCI/MOOC evaluation. There is no method search, hyperparameter search, or held-out protocol selection in this runner.

Both A and N receive only the identical JSON-roundtripped S4 Card, JSON-roundtripped schema, and named seed. No sidecar or new Card field is released, and no learner or synthetic rows are saved.

## Absolute aggregate metrics

```text
family                          method  auroc_mean  auprc_mean  top10_recall_mean  ece_mean  numeric_moment_coverage_mean  numeric_mean_scaled_error_mean  numeric_std_scaled_error_mean  numeric_quantile_scaled_error_mean
  MOOC                A_current_summit    0.987980    0.999761           0.101940  0.038410                           1.0                        2.020983                       3.257199                            1.289390
  MOOC N_frozen_C_stratified_quantiles    0.988728    0.999776           0.101940  0.033358                           1.0                        1.716044                       3.964172                            0.335456
   UCI                A_current_summit    0.730592    0.474686           0.267633  0.201007                           1.0                        0.299311                       0.240426                            0.445214
   UCI N_frozen_C_stratified_quantiles    0.730949    0.473144           0.269565  0.195997                           1.0                        0.272732                       0.200634                            0.386516
```

## Paired N - A changes

```text
family  delta_auroc_mean  delta_auprc_mean  delta_top10_recall_mean  delta_ece_mean  delta_numeric_mean_scaled_error_mean  delta_numeric_std_scaled_error_mean  delta_numeric_quantile_scaled_error_mean  delta_auroc_positive_count  delta_auprc_positive_count  delta_top10_recall_positive_count  delta_ece_improved_count
  MOOC          0.000749          0.000016                 0.000000       -0.005052                             -0.304939                             0.706973                                 -0.953934                          11                          11                                  0                        15
   UCI          0.000357         -0.001542                 0.001932       -0.005010                             -0.026579                            -0.039792                                 -0.058698                           7                           8                                  4                        10
```

## Offset-specific paired changes

```text
family  synthesis_seed_offset  delta_auroc_mean  delta_auprc_mean  delta_top10_recall_mean  delta_ece_mean
  MOOC                  30000          0.000632          0.000013                 0.000000       -0.004950
  MOOC                  40000          0.001051          0.000023                 0.000000       -0.005101
  MOOC                  50000          0.000563          0.000010                 0.000000       -0.005105
   UCI                  30000         -0.000622         -0.002971                 0.005797        0.002257
   UCI                  40000          0.000078          0.001148                 0.002899       -0.009281
   UCI                  50000          0.001614         -0.002805                -0.002899       -0.008006
```

## Frozen gates

The scientific gates use the paired mean over five learner-disjoint splits and three synthesis offsets within each family. Fidelity-error deltas at or below zero are non-inferior.

```text
family gate_group                              gate operator  threshold  observed  passed
  MOOC   protocol                    card_unchanged       ==      1.000  1.000000    True
  MOOC   protocol categorical_target_skeleton_exact       ==      1.000  1.000000    True
  MOOC   protocol             expected_paired_cells       ==      1.000  1.000000    True
  MOOC   protocol        frozen_artifacts_unchanged       ==      1.000  1.000000    True
  MOOC   protocol      generator_constructor_parity       ==      1.000  1.000000    True
  MOOC   protocol      identical_card_hash_per_cell       ==      1.000  1.000000    True
  MOOC   protocol                  learner_disjoint       ==      1.000  1.000000    True
  MOOC   protocol            moment_field_allowlist       ==      1.000  1.000000    True
  MOOC   protocol               natural_keys_unique       ==      1.000  1.000000    True
  MOOC   protocol               test_evaluator_only       ==      1.000  1.000000    True
  MOOC   protocol          two_method_rows_per_cell       ==      1.000  1.000000    True
  MOOC   protocol                zero_sidecar_bytes       ==      1.000  1.000000    True
  MOOC scientific                       delta_auprc       >=     -0.005  0.000016    True
  MOOC scientific                       delta_auroc       >=     -0.005  0.000749    True
  MOOC scientific                         delta_ece       <=      0.020 -0.005052    True
  MOOC scientific                       delta_top10       >=     -0.003  0.000000    True
  MOOC scientific          numeric_mean_noninferior       <=      0.000 -0.304939    True
  MOOC scientific      numeric_quantile_noninferior       <=      0.000 -0.953934    True
  MOOC scientific           numeric_std_noninferior       <=      0.000  0.706973   False
   UCI   protocol                    card_unchanged       ==      1.000  1.000000    True
   UCI   protocol categorical_target_skeleton_exact       ==      1.000  1.000000    True
   UCI   protocol             expected_paired_cells       ==      1.000  1.000000    True
   UCI   protocol        frozen_artifacts_unchanged       ==      1.000  1.000000    True
   UCI   protocol      generator_constructor_parity       ==      1.000  1.000000    True
   UCI   protocol      identical_card_hash_per_cell       ==      1.000  1.000000    True
   UCI   protocol                  learner_disjoint       ==      1.000  1.000000    True
   UCI   protocol            moment_field_allowlist       ==      1.000  1.000000    True
   UCI   protocol               natural_keys_unique       ==      1.000  1.000000    True
   UCI   protocol               test_evaluator_only       ==      1.000  1.000000    True
   UCI   protocol          two_method_rows_per_cell       ==      1.000  1.000000    True
   UCI   protocol                zero_sidecar_bytes       ==      1.000  1.000000    True
   UCI scientific                       delta_auprc       >=     -0.005 -0.001542    True
   UCI scientific                       delta_auroc       >=     -0.005  0.000357    True
   UCI scientific                         delta_ece       <=      0.020 -0.005010    True
   UCI scientific                       delta_top10       >=     -0.003  0.001932    True
   UCI scientific          numeric_mean_noninferior       <=      0.000 -0.026579    True
   UCI scientific      numeric_quantile_noninferior       <=      0.000 -0.058698    True
   UCI scientific           numeric_std_noninferior       <=      0.000 -0.039792    True
```

Family status: MOOC=FAIL, UCI=PASS

This is a fixed tests-only cross-family confirmation. A failed scientific gate is retained and reported; it does not trigger model or parameter replacement.

## Strict interpretation and provenance

- UCI passes every predeclared protocol, utility, calibration, and numeric-fidelity gate.
- MOOC passes every protocol gate and all four downstream gates. It also improves released-moment mean and quantile error, but fails the numeric standard-deviation non-inferiority gate: the mean scaled-error change is +0.706973 and is worse in 13/15 paired cells. Therefore this experiment does not support a claim that frozen C universally improves every numeric-fidelity dimension across families.
- MOOC has 98.1% positive prevalence under the processed target definition, so its near-one AUPRC and unchanged top-10 recall must be interpreted with that extreme imbalance in view.
- No method, parameter, threshold, release field, or dataset treatment was changed after observing these results.
- A superseded pre-result runner attempt is documented in [`../same_card_numeric_cross_family_frozen_c/FAILURE_NOTE.md`](../same_card_numeric_cross_family_frozen_c/FAILURE_NOTE.md). Its only correction was schema-specific manifest bookkeeping; it wrote no result artifact and did not change the frozen algorithm or gates.
