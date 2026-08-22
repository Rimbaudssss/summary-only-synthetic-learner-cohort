# Tests-only OULAD S4+R shrinkage sweep

This directory is an isolated mechanism experiment. It does not replace or modify formal results.
Lambda selection uses only synthetic-vs-released training-side rank MAE. Held-out utility is never part of selection.

## Audit

- Complete fixed sweep: 360 rows; selected deployments: 60 rows.
- All categorical/target columns, missing masks, and joint protected+target numeric multisets preserved: True.
- Minimum reorderable row coverage: 99.8554%; minimum within-selected finite-value coverage: 99.8487%.
- Worst pre-projection eigenvalue: -0.135196; maximum Gaussian-matrix Frobenius projection displacement: 0.185296.
- Learner-disjoint test rows were used only after generation and never for lambda selection.

## Train-only selected lambda counts

```text
pair_scope       release_mode        shrinkage_lambda
all_supported    global              1.0                 15
                 target_conditioned  1.0                 15
semantic_blocks  global              1.0                 15
                 target_conditioned  1.0                 15
```

## Selected-lambda aggregate across 3 weeks x 5 split seeds

```text
     pair_scope       release_mode  shrinkage_lambda_mean  shrinkage_lambda_std  rank_error_reduction_mean  rank_error_reduction_std  delta_auroc_vs_base_mean  delta_auroc_vs_base_std  delta_auprc_vs_base_mean  delta_auprc_vs_base_std  delta_top10_recall_vs_base_mean  delta_top10_recall_vs_base_std  delta_ece_vs_base_mean  delta_ece_vs_base_std
  all_supported             global                    1.0                   0.0                   0.840680                  0.018067                 -0.102096                 0.097148                 -0.091586                 0.095027                        -0.015172                        0.017488                0.096042               0.139924
  all_supported target_conditioned                    1.0                   0.0                   0.906210                  0.009736                 -0.165748                 0.065659                 -0.152180                 0.068427                        -0.027776                        0.016160                0.174663               0.092771
semantic_blocks             global                    1.0                   0.0                   0.878336                  0.018232                  0.042316                 0.044869                  0.041919                 0.051740                         0.003565                        0.008744               -0.068179               0.093013
semantic_blocks target_conditioned                    1.0                   0.0                   0.928004                  0.005032                 -0.005399                 0.056060                 -0.005256                 0.052390                        -0.002557                        0.006785               -0.013581               0.075207
```

## Selected-lambda result by week (five-seed means)

```text
 week      pair_scope       release_mode  rank_error_reduction  delta_auroc_vs_base  delta_auprc_vs_base  delta_top10_recall_vs_base  delta_ece_vs_base
    4   all_supported             global              0.863083            -0.065715            -0.065728                   -0.011039           0.055652
    4   all_supported target_conditioned              0.893456            -0.145626            -0.144187                   -0.029597           0.161156
    4 semantic_blocks             global              0.900763             0.025689             0.024158                    0.003759          -0.065407
    4 semantic_blocks target_conditioned              0.923499            -0.014974            -0.021629                   -0.004959          -0.017811
    8   all_supported             global              0.831249            -0.143917            -0.128890                   -0.023902           0.148161
    8   all_supported target_conditioned              0.912065            -0.170040            -0.152058                   -0.028279           0.171586
    8 semantic_blocks             global              0.867123             0.061795             0.066695                    0.006238          -0.113580
    8 semantic_blocks target_conditioned              0.928536            -0.004744            -0.003141                   -0.002441          -0.000506
   12   all_supported             global              0.827707            -0.096656            -0.080141                   -0.010576           0.084312
   12   all_supported target_conditioned              0.913110            -0.181579            -0.160295                   -0.025453           0.191246
   12 semantic_blocks             global              0.867122             0.039462             0.034904                    0.000697          -0.025550
   12 semantic_blocks target_conditioned              0.931978             0.003522             0.009002                   -0.000271          -0.022427
```

## Interpretation boundary

The full all-numeric matrix improves released-rank fidelity but harms held-out utility, especially when target-conditioned. In this sweep, the predeclared engagement/assessment blocks avoid that failure and global blocks improve mean AUROC/AUPRC at the original synthesis-seed offset. The separately labeled post-hoc offset check shows that this utility gain is synthesis-seed-sensitive, so it is not a robust improvement claim. Top-10 recall changes remain small. These are mechanism results, not promotion into the formal method.

See `aggregate_metrics.csv` for every fixed lambda and `release_diagnostics.csv` for support and PSD details.
