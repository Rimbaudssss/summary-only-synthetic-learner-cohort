# Optimized SUMMIT full release-level matrix (tests-only)

Status: `TESTS_ONLY_FIXED_FULL_MATRIX_NOT_PRODUCTION_RESULTS`.

Completed 1 paired cells, 3 A/N/BN aggregate rows, and 1 offset-independent Real references.
Wall time: 0.0s. Resume used: True.

Generators received only one JSON-roundtripped Card, public schema metadata, and a named seed. Test rows were evaluator-only; no learner or synthetic rows were saved.

Fairness and low-cost disclosure diagnostics are included. Exact privacy attacks were explicitly out of scope and were not computed.

## Mean paired deltas versus current SUMMIT A

| instance       | level   | candidate_role   |   delta_auroc |   delta_auprc |   delta_top10_recall |   delta_ece |
|:---------------|:--------|:-----------------|--------------:|--------------:|---------------------:|------------:|
| uci_both_early | S1      | BN               |     0.0507246 |     0.0462394 |            0.0869565 |  -0.0238471 |
| uci_both_early | S1      | N                |     0.0593371 |     0.0239922 |            0.0724638 |  -0.0109736 |

Positive AUROC/AUPRC/top10 deltas are better; negative ECE deltas are better. The fixed matrix is descriptive and did not select a method or parameter from held-out results.
