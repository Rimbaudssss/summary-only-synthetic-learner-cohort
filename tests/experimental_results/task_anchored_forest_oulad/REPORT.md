# Tests-only fixed Task-Anchored Residual Dependency Forest

This is an isolated fixed-protocol performance gate. It does not modify or replace formal results.
No held-out test metric was used to select blocks, edges, thresholds, correlations, or transport parameters.

Gate status: **FAIL**

## By synthesis-seed offset (15 paired runs each)

```text
 synthesis_seed_offset  edge_rank_error_reduction_mean  base_edge_rank_mae_mean  tardf_edge_rank_mae_mean  tardf_edge_direction_agreement_mean  delta_auroc_mean  delta_auprc_mean  delta_top10_recall_mean  delta_ece_mean  positive_auroc_run_count  positive_auprc_run_count  positive_top10_run_count  improved_ece_run_count
                     0                        0.882108                 0.726814                  0.085679                                  1.0          0.019129          0.018434                 0.002299       -0.040556                         9                         9                         9                       9
                 10000                        0.882041                 0.727113                  0.085782                                  1.0          0.023824          0.023775                 0.001201       -0.045949                        11                        10                         7                       9
                 20000                        0.881956                 0.726518                  0.085756                                  1.0          0.004617          0.006081                 0.001188       -0.016801                        10                         9                         6                      11
```

## By offset and week (five paired runs each)

```text
 synthesis_seed_offset  week  edge_rank_error_reduction_mean  delta_auroc_mean  delta_auprc_mean  delta_top10_recall_mean  delta_ece_mean
                     0     4                        0.851361          0.018748          0.014127                 0.000116       -0.038315
                     0     8                        0.888146          0.017073          0.020623                 0.005076       -0.023507
                     0    12                        0.906818          0.021567          0.020553                 0.001705       -0.059846
                 10000     4                        0.851178          0.013310          0.009271                 0.000736       -0.037575
                 10000     8                        0.888706          0.026590          0.029161                 0.001899       -0.048787
                 10000    12                        0.906240          0.031572          0.032894                 0.000969       -0.051486
                 20000     4                        0.850635          0.023047          0.029340                 0.006238       -0.045312
                 20000     8                        0.888368          0.010757          0.007044                -0.000891       -0.035715
                 20000    12                        0.906865         -0.019954         -0.018140                -0.001782        0.030626
```

## AUROC variance

```text
 synthesis_seed_offset  base_auroc_std  tardf_auroc_std  std_delta_auroc
                     0        0.039047         0.039039        -0.000009
                 10000        0.035792         0.052939         0.017147
                 20000        0.049318         0.046565        -0.002753
```

## Aggregate release burden and stability

```text
 week      block  selected_edge_count_mean  direction_stable_pair_count_mean  selected_edge_sign_agreement_mean_mean  forest_sidecar_canonical_json_bytes_mean  sidecar_to_card_byte_ratio_mean
    4 assessment                       6.0                              21.0                                     1.0                                    3461.6                         0.008617
    4 engagement                       9.0                              45.0                                     1.0                                    3461.6                         0.008617
    8 assessment                       6.0                              21.0                                     1.0                                    3462.0                         0.008556
    8 engagement                       9.0                              45.0                                     1.0                                    3462.0                         0.008556
   12 assessment                       6.0                              20.0                                     1.0                                    3529.0                         0.008673
   12 engagement                       9.0                              45.0                                     1.0                                    3529.0                         0.008673
```

See `gate_results.json` for every fixed gate condition and the CSV files for complete aggregate metrics.
