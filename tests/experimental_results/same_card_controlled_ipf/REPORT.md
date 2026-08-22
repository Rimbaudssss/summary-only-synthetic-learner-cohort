# Same-serialized-S4 controlled IPF (tests-only)

The main candidate receives exactly the same serialized S4 Card as current
SUMMIT. It uses no sidecar, added Card field, learner row, or selected
cross-feature statistic. Held-out test data are evaluator-only.

## Paired deltas vs current SUMMIT-S4

|   week | method                  |   delta_auroc_mean |   delta_auroc_sd_across_splits |   delta_auprc_mean |   delta_top10_recall_mean |   delta_ece_mean |   delta_summary_l1_mean_mean |   delta_fd_violation_rate_mean |
|-------:|:------------------------|-------------------:|-------------------------------:|-------------------:|--------------------------:|-----------------:|-----------------------------:|-------------------------------:|
|      4 | same_card_controlled    |           0.003767 |                       0.038005 |           0.006226 |                  0.002105 |        -0.012938 |                    -0.011993 |                      -0.000205 |
|      4 | same_card_controlled_fd |           0.000586 |                       0.039524 |           0.002906 |                  0.001614 |        -0.010366 |                    -0.011993 |                      -0.949569 |
|      8 | same_card_controlled    |           0.013793 |                       0.051161 |           0.018283 |                  0.005412 |        -0.005651 |                    -0.011993 |                      -0.000205 |
|      8 | same_card_controlled_fd |           0.012651 |                       0.054822 |           0.017811 |                  0.005257 |        -0.009695 |                    -0.011993 |                      -0.949569 |
|     12 | same_card_controlled    |           0.014587 |                       0.040291 |           0.022869 |                  0.006728 |        -0.032776 |                    -0.011993 |                      -0.000205 |
|     12 | same_card_controlled_fd |           0.015020 |                       0.038292 |           0.024281 |                  0.007219 |        -0.030937 |                    -0.011993 |                      -0.949569 |

Each split is an independent unit after averaging its synthesis offsets. Positive ECE/summary-L1/FD deltas are worse. This remains exploratory: the two supplemental offsets were run after the offset-0 utility gate.

## Overall paired deltas

| method                  |   n_independent_split_seeds |   delta_auroc_mean |   delta_auroc_sd_across_splits |   delta_auprc_mean |   delta_top10_recall_mean |   delta_ece_mean |
|:------------------------|----------------------------:|-------------------:|-------------------------------:|-------------------:|--------------------------:|-----------------:|
| same_card_controlled    |                           5 |           0.010716 |                       0.034649 |           0.015793 |                  0.004748 |        -0.017122 |
| same_card_controlled_fd |                           5 |           0.009419 |                       0.035222 |           0.015000 |                  0.004697 |        -0.016999 |

Overall values first average weeks and synthesis offsets within each split
seed; the five split seeds are the independent reporting units.

## Per-offset direction

|   week | method                  |   pairing_offset |   delta_auroc_mean |   delta_auprc_mean |   delta_top10_recall_mean |   delta_ece_mean |
|-------:|:------------------------|-----------------:|-------------------:|-------------------:|--------------------------:|-----------------:|
|      4 | same_card_controlled    |                0 |           0.018838 |           0.027176 |                  0.008097 |        -0.054310 |
|      4 | same_card_controlled    |            10000 |           0.011536 |           0.016526 |                  0.003293 |        -0.013773 |
|      4 | same_card_controlled    |            20000 |          -0.019071 |          -0.025025 |                 -0.005075 |         0.029270 |
|      4 | same_card_controlled_fd |                0 |           0.017209 |           0.026244 |                  0.008601 |        -0.050729 |
|      4 | same_card_controlled_fd |            10000 |           0.007393 |           0.011281 |                  0.002750 |        -0.017134 |
|      4 | same_card_controlled_fd |            20000 |          -0.022844 |          -0.028805 |                 -0.006508 |         0.036764 |
|      8 | same_card_controlled    |                0 |           0.031357 |           0.038182 |                  0.008136 |        -0.024272 |
|      8 | same_card_controlled    |            10000 |           0.005080 |           0.012912 |                  0.006472 |        -0.005407 |
|      8 | same_card_controlled    |            20000 |           0.004941 |           0.003755 |                  0.001627 |         0.012726 |
|      8 | same_card_controlled_fd |                0 |           0.031310 |           0.038481 |                  0.008136 |        -0.029316 |
|      8 | same_card_controlled_fd |            10000 |          -0.002088 |           0.006017 |                  0.005155 |         0.000127 |
|      8 | same_card_controlled_fd |            20000 |           0.008731 |           0.008936 |                  0.002480 |         0.000103 |
|     12 | same_card_controlled    |                0 |           0.002131 |           0.003091 |                  0.001433 |         0.024664 |
|     12 | same_card_controlled    |            10000 |           0.000321 |           0.001559 |                  0.001007 |        -0.022678 |
|     12 | same_card_controlled    |            20000 |           0.041308 |           0.063958 |                  0.017744 |        -0.100314 |
|     12 | same_card_controlled_fd |                0 |          -0.000318 |           0.002113 |                  0.001666 |         0.027295 |
|     12 | same_card_controlled_fd |            10000 |          -0.000562 |           0.000507 |                  0.000891 |        -0.015721 |
|     12 | same_card_controlled_fd |            20000 |           0.045941 |           0.070222 |                  0.019101 |        -0.104384 |

## Synthesis-offset variability

|   week | method                  |   auroc_offset_sd_mean |   auprc_offset_sd_mean |   top10_recall_offset_sd_mean |   ece_offset_sd_mean |
|-------:|:------------------------|-----------------------:|-----------------------:|------------------------------:|---------------------:|
|      4 | current_summit_s4       |               0.018720 |               0.026218 |                      0.006439 |             0.037105 |
|      4 | same_card_controlled    |               0.025962 |               0.034089 |                      0.006659 |             0.038320 |
|      4 | same_card_controlled_fd |               0.026509 |               0.034669 |                      0.007394 |             0.037065 |
|      8 | current_summit_s4       |               0.047668 |               0.058796 |                      0.012415 |             0.059391 |
|      8 | same_card_controlled    |               0.022070 |               0.023376 |                      0.003372 |             0.033420 |
|      8 | same_card_controlled_fd |               0.022608 |               0.023714 |                      0.003334 |             0.027712 |
|     12 | current_summit_s4       |               0.031680 |               0.046243 |                      0.012647 |             0.066216 |
|     12 | same_card_controlled    |               0.029647 |               0.034802 |                      0.004226 |             0.056182 |
|     12 | same_card_controlled_fd |               0.030337 |               0.034773 |                      0.003864 |             0.052786 |

Values are the mean within-split SD across the three synthesis offsets.

## Input and protocol audit

| same_card_hash_within_split   | single_serialized_card_input   | extra_card_fields   |   sidecar_bytes | learner_disjoint   | hard_max_cells   | controlled_target_exact   | controlled_released_margins_exact   | fd_arm_released_margins_exact   | held_out_used_for_algorithm_selection   | held_out_used_for_offset_continuation   | confirmatory_analysis   |
|:------------------------------|:-------------------------------|:--------------------|----------------:|:-------------------|:-----------------|:--------------------------|:------------------------------------|:--------------------------------|:----------------------------------------|:----------------------------------------|:------------------------|
| True                          | True                           | False               |               0 | True               | True             | True                      | True                                | True                            | False                                   | True                                    | False                   |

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
