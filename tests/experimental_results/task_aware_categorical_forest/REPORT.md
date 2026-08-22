# Task-aware categorical dependency forest (tests-only)

No learner-level or synthetic rows are saved. Edge selection uses only each
learner-disjoint training partition; held-out test labels are evaluator-only.

## Primary paired deltas vs current SUMMIT-S4

|   week | method            |   delta_auroc_mean |   delta_auroc_sd_across_splits |   delta_auprc_mean |   delta_top10_recall_mean |   delta_ece_mean |
|-------:|:------------------|-------------------:|-------------------------------:|-------------------:|--------------------------:|-----------------:|
|      4 | factor_no_cross   |          -0.023401 |                       0.023058 |          -0.024885 |                 -0.005591 |         0.037397 |
|      4 | task_aware_forest |          -0.012000 |                       0.023450 |          -0.014366 |                 -0.002504 |         0.014585 |
|      8 | factor_no_cross   |           0.021653 |                       0.031818 |           0.029118 |                  0.008291 |        -0.039987 |
|      8 | task_aware_forest |           0.036273 |                       0.040134 |           0.048208 |                  0.010164 |        -0.051143 |
|     12 | factor_no_cross   |          -0.008460 |                       0.028485 |          -0.012918 |                 -0.002790 |         0.014947 |
|     12 | task_aware_forest |           0.008961 |                       0.030522 |           0.005405 |                 -0.002881 |        -0.007570 |

The standard deviations above use the five independent split seeds after
averaging the three synthesis/pairing offsets within each split.

## Recovery relative to the no-cross factor

|      week |   delta_auroc_mean |   delta_auroc_sd_across_splits |   delta_auprc_mean |   delta_top10_recall_mean |   delta_ece_mean |
|----------:|-------------------:|-------------------------------:|-------------------:|--------------------------:|-----------------:|
|  4.000000 |           0.011401 |                       0.015753 |           0.010519 |                  0.003086 |        -0.022812 |
|  8.000000 |           0.014620 |                       0.016583 |           0.019090 |                  0.001873 |        -0.011156 |
| 12.000000 |           0.017421 |                       0.024440 |           0.018323 |                 -0.000091 |        -0.022517 |

Positive AUROC/AUPRC deltas here mean that the selected categorical
dependencies recover utility lost by the no-cross factor. Against current
SUMMIT-S4, W4 still misses the preregistered AUROC/AUPRC non-inferiority
gates; this experiment does not justify a claim of uniform dominance.

## Utility gates vs current SUMMIT-S4

|   week | auroc_delta_ge_minus_0_01   | auprc_delta_ge_minus_0_01   | top10_delta_ge_minus_0_005   | ece_delta_le_plus_0_02   |
|-------:|:----------------------------|:----------------------------|:-----------------------------|:-------------------------|
|      4 | False                       | False                       | True                         | True                     |
|      8 | True                        | True                        | True                         | True                     |
|     12 | True                        | True                        | True                         | True                     |

## Selected-edge stability

| edge                                 |   selected_split_week_count |   eligible_split_week_count |   selection_rate |   score_mean |   score_sd |   released_cells_mean |   released_mass_min |   min_released_cell_min |
|:-------------------------------------|----------------------------:|----------------------------:|-----------------:|-------------:|-----------:|----------------------:|--------------------:|------------------------:|
| xdep::course_id::gender              |                          15 |                          15 |         1.000000 |     0.000037 |   0.000008 |             88.000000 |            1.000000 |                      20 |
| xdep::course_id::prev_attempts_bin   |                          15 |                          15 |         1.000000 |     0.000005 |   0.000000 |             99.800000 |            0.997063 |                      10 |
| xdep::course_id::studied_credits_bin |                          15 |                          15 |         1.000000 |     0.000005 |   0.000001 |            121.000000 |            0.997370 |                      10 |
| xdep::region::imd_band3              |                          15 |                          15 |         1.000000 |     0.000076 |   0.000006 |             84.800000 |            0.998466 |                      11 |

## Protocol gates

|   learner_disjoint |   fd_exact |   released_edges_exact |   state_budget |   card_increment_budget |   minimum_support |   held_out_used_for_edge_selection |
|-------------------:|-----------:|-----------------------:|---------------:|------------------------:|------------------:|-----------------------------------:|
|                  1 |          1 |                      1 |              1 |                       1 |                 1 |                                  0 |

## Limits

This is an isolated OULAD ablation, not a replacement for the formal main
experiment. Selection identity itself leaks a bounded aggregate signal; no
formal differential-privacy claim is made. Anonymous suppressed-cell
completion is underidentified, and results should be interpreted across all
three synthesis offsets rather than from a single favorable run.
