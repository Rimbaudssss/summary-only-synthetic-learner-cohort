# Optimized SUMMIT full release-level matrix (tests-only)

Status: `TESTS_ONLY_FIXED_FULL_MATRIX_NOT_PRODUCTION_RESULTS`.

Completed 6 paired cells, 18 A/N/BN aggregate rows, and 3 offset-independent Real references.
Wall time: 86.6s. Resume used: False.

Generators received only one JSON-roundtripped Card, public schema metadata, and a named seed. Test rows were evaluator-only; no learner or synthetic rows were saved.

Fairness and low-cost disclosure diagnostics are included. Exact privacy attacks were explicitly out of scope and were not computed.

## Mean paired deltas versus current SUMMIT A

| instance          | level   | candidate_role   |   delta_auroc |   delta_auprc |   delta_top10_recall |   delta_ece |
|:------------------|:--------|:-----------------|--------------:|--------------:|---------------------:|------------:|
| mooc_harvardx_50k | S1      | BN               |   0.440943    |   0.0256374   |          0.00434901  | -0.018251   |
| mooc_harvardx_50k | S1      | N                |  -0.0144957   |   0.00301405  |          0.000611579 | -0.0216846  |
| mooc_harvardx_50k | S4      | BN               |   0.000498801 |   9.88072e-06 |          0           | -0.00397953 |
| mooc_harvardx_50k | S4      | N                |   0.000773713 |   1.68479e-05 |          0           | -0.00543278 |
| oulad_week4       | S1      | BN               |  -0.0811756   |  -0.0707072   |         -0.0298218   | -0.307047   |
| oulad_week4       | S1      | N                |   0.0260559   |   0.0250261   |          0.0127808   | -0.344499   |
| oulad_week4       | S4      | BN               |   0.00701871  |   0.00705665  |         -0.000968242 | -0.0489005  |
| oulad_week4       | S4      | N                |   0.00742363  |   0.00776694  |         -0.000774593 | -0.0544014  |
| uci_both_early    | S1      | BN               |   0.0507246   |   0.0462394   |          0.0869565   | -0.0238471  |
| uci_both_early    | S1      | N                |   0.0593371   |   0.0239922   |          0.0724638   | -0.0109736  |
| uci_both_early    | S4      | BN               |  -0.0389641   |  -0.0521978   |         -0.057971    |  0.0325876  |
| uci_both_early    | S4      | N                |  -0.021264    |  -0.0233858   |         -0.0289855   |  0.0220279  |

Positive AUROC/AUPRC/top10 deltas are better; negative ECE deltas are better. The fixed matrix is descriptive and did not select a method or parameter from held-out results.
