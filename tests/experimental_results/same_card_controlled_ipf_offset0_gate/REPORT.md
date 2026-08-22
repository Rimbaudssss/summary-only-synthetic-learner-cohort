# Same-serialized-S4 controlled IPF (tests-only)

The main candidate receives exactly the same serialized S4 Card as current
SUMMIT. It uses no sidecar, added Card field, learner row, or selected
cross-feature statistic. Held-out test data are evaluator-only.

## Paired deltas vs current SUMMIT-S4

|   week | method                  |   delta_auroc_mean |   delta_auroc_sd_across_splits |   delta_auprc_mean |   delta_top10_recall_mean |   delta_ece_mean |   delta_summary_l1_mean_mean |   delta_fd_violation_rate_mean |
|-------:|:------------------------|-------------------:|-------------------------------:|-------------------:|--------------------------:|-----------------:|-----------------------------:|-------------------------------:|
|      4 | same_card_controlled    |           0.018838 |                       0.050074 |           0.027176 |                  0.008097 |        -0.054310 |                    -0.012181 |                      -0.000649 |
|      4 | same_card_controlled_fd |           0.017209 |                       0.049642 |           0.026244 |                  0.008601 |        -0.050729 |                    -0.012181 |                      -0.949943 |
|      8 | same_card_controlled    |           0.031357 |                       0.054367 |           0.038182 |                  0.008136 |        -0.024272 |                    -0.012181 |                      -0.000649 |
|      8 | same_card_controlled_fd |           0.031310 |                       0.054580 |           0.038481 |                  0.008136 |        -0.029316 |                    -0.012181 |                      -0.949943 |
|     12 | same_card_controlled    |           0.002131 |                       0.059832 |           0.003091 |                  0.001433 |         0.024664 |                    -0.012181 |                      -0.000649 |
|     12 | same_card_controlled_fd |          -0.000318 |                       0.063070 |           0.002113 |                  0.001666 |         0.027295 |                    -0.012181 |                      -0.949943 |

This is a single-offset exploratory gate across independent splits; it does not estimate synthesis-offset stability. Positive ECE/summary-L1/FD deltas are worse.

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
