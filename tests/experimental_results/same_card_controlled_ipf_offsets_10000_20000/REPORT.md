# Same-serialized-S4 controlled IPF (tests-only)

The main candidate receives exactly the same serialized S4 Card as current
SUMMIT. It uses no sidecar, added Card field, learner row, or selected
cross-feature statistic. Held-out test data are evaluator-only.

## Paired deltas vs current SUMMIT-S4

|   week | method                  |   delta_auroc_mean |   delta_auroc_sd_across_splits |   delta_auprc_mean |   delta_top10_recall_mean |   delta_ece_mean |   delta_summary_l1_mean_mean |   delta_fd_violation_rate_mean |
|-------:|:------------------------|-------------------:|-------------------------------:|-------------------:|--------------------------:|-----------------:|-----------------------------:|-------------------------------:|
|      4 | same_card_controlled    |          -0.003768 |                       0.032855 |          -0.004249 |                 -0.000891 |         0.007748 |                    -0.011899 |                       0.000018 |
|      4 | same_card_controlled_fd |          -0.007726 |                       0.035159 |          -0.008762 |                 -0.001879 |         0.009815 |                    -0.011899 |                      -0.949382 |
|      8 | same_card_controlled    |           0.005011 |                       0.058921 |           0.008334 |                  0.004050 |         0.003659 |                    -0.011899 |                       0.000018 |
|      8 | same_card_controlled_fd |           0.003321 |                       0.062514 |           0.007477 |                  0.003817 |         0.000115 |                    -0.011899 |                      -0.949382 |
|     12 | same_card_controlled    |           0.020815 |                       0.046685 |           0.032758 |                  0.009376 |        -0.061496 |                    -0.011899 |                       0.000018 |
|     12 | same_card_controlled_fd |           0.022689 |                       0.044071 |           0.035365 |                  0.009996 |        -0.060052 |                    -0.011899 |                      -0.949382 |

Each split is an independent unit after averaging its synthesis offsets. Positive ECE/summary-L1/FD deltas are worse.

## Input and protocol audit

| same_card_hash_within_split   | single_serialized_card_input   | extra_card_fields   |   sidecar_bytes | learner_disjoint   | hard_max_cells   | controlled_target_exact   | controlled_released_margins_exact   | fd_arm_released_margins_exact   | held_out_used_for_algorithm_selection   |
|:------------------------------|:-------------------------------|:--------------------|----------------:|:-------------------|:-----------------|:--------------------------|:------------------------------------|:--------------------------------|:----------------------------------------|
| True                          | True                           | False               |               0 | True               | True             | True                      | True                                | True                            | False                                   |

## Important FD-arm qualification

`same_card_controlled_fd` is deliberately separate from the main candidate.
It assumes the dataset-specific public OULAD rule that `course_id` can be
parsed as `MODULE_PRESENTATION`. That rule is not a new institution statistic,
but it is metadata outside the serialized Card and is not described as
Card-information-equivalent. Its margin effects are reported independently.

## Limits

Controlled projection exactly matches existing released node/intersection
margins, but the anonymous suppressed-cell complement remains underidentified.
The projection minimizes categorical edits from the full canonical joint; it
does not reconstruct unreported cross-component dependence or justify a formal
privacy guarantee.
