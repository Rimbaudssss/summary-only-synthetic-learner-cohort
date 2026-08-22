# Optimized SUMMIT full release-level matrix (tests-only)

Status: `TESTS_ONLY_FIXED_FULL_MATRIX_NOT_PRODUCTION_RESULTS`.

Completed 300 paired cells, 900 A/N/BN aggregate rows, and 25 offset-independent Real references.
Wall time: 3342.5s. Resume used: False.

Generators received only one JSON-roundtripped Card, public schema metadata, and a named seed. Test rows were evaluator-only; no learner or synthetic rows were saved.

Fairness and low-cost disclosure diagnostics are included. Exact privacy attacks were explicitly out of scope and were not computed.

## Mean paired deltas versus current SUMMIT A

| instance          | level   | candidate_role   |   delta_auroc |   delta_auprc |   delta_top10_recall |    delta_ece |
|:------------------|:--------|:-----------------|--------------:|--------------:|---------------------:|-------------:|
| mooc_harvardx_50k | S1      | BN               |  -0.0228293   |   0.000961925 |          0.000534706 | -0.0042816   |
| mooc_harvardx_50k | S1      | N                |   0.00519783  |   0.00141079  |          0.000516568 | -0.00366121  |
| mooc_harvardx_50k | S2      | BN               |   0.0038499   |   0.000296632 |          9.06013e-06 |  0.000453882 |
| mooc_harvardx_50k | S2      | N                |   0.00509783  |   0.000245238 |          9.06013e-06 |  0.000115592 |
| mooc_harvardx_50k | S3      | BN               |  -0.0365005   |  -0.0012238   |         -0.000131379 |  0.0149434   |
| mooc_harvardx_50k | S3      | N                |   0.0144839   |   0.000508097 |         -4.52991e-06 |  5.69793e-05 |
| mooc_harvardx_50k | S4      | BN               |   0.000620022 |   1.17349e-05 |          0           | -0.00474597  |
| mooc_harvardx_50k | S4      | N                |   0.000749198 |   1.40345e-05 |          0           | -0.00506189  |
| oulad_week12      | S1      | BN               |   0.00553061  |   0.00222395  |         -0.0039262   | -0.265495    |
| oulad_week12      | S1      | N                |  -0.0217438   |  -0.0270812   |         -0.0137409   | -0.280139    |
| oulad_week12      | S2      | BN               |   0.057468    |   0.0519908   |          0.0138823   | -0.220882    |
| oulad_week12      | S2      | N                |   0.0596672   |   0.0563172   |          0.0163747   | -0.224994    |
| oulad_week12      | S3      | BN               |   0.0584919   |   0.0446651   |          0.009066    | -0.201987    |
| oulad_week12      | S3      | N                |   0.0586288   |   0.0492721   |          0.0130949   | -0.213527    |
| oulad_week12      | S4      | BN               |   0.0508618   |   0.0637597   |          0.00984113  | -0.112292    |
| oulad_week12      | S4      | N                |   0.0513558   |   0.0644856   |          0.00987987  | -0.112794    |
| oulad_week4       | S1      | BN               |   0.00154244  |   0.00174852  |         -0.00122606  | -0.265959    |
| oulad_week4       | S1      | N                |   0.0216248   |   0.00687027  |          0.000516458 | -0.289921    |
| oulad_week4       | S2      | BN               |   0.0537504   |   0.0478742   |          0.0128752   | -0.216496    |
| oulad_week4       | S2      | N                |   0.0556357   |   0.05177     |          0.0151611   | -0.220533    |
| oulad_week4       | S3      | BN               |   0.0604308   |   0.0460012   |          0.00883336  | -0.196163    |
| oulad_week4       | S3      | N                |   0.0604087   |   0.0506301   |          0.013211    | -0.208142    |
| oulad_week4       | S4      | BN               |   0.0315534   |   0.0403441   |          0.00696069  | -0.0701996   |
| oulad_week4       | S4      | N                |   0.0313943   |   0.0407491   |          0.00689608  | -0.0714725   |
| oulad_week8       | S1      | BN               |  -0.030232    |  -0.0277879   |         -0.0123316   | -0.266096    |
| oulad_week8       | S1      | N                |  -0.00223365  |  -0.0119444   |         -0.00788963  | -0.275289    |
| oulad_week8       | S2      | BN               |   0.0586099   |   0.0532225   |          0.0147609   | -0.225906    |
| oulad_week8       | S2      | N                |   0.0568704   |   0.0530572   |          0.0156648   | -0.225807    |
| oulad_week8       | S3      | BN               |   0.0605011   |   0.0467007   |          0.00870416  | -0.20128     |
| oulad_week8       | S3      | N                |   0.0625019   |   0.053053    |          0.0133525   | -0.214163    |
| oulad_week8       | S4      | BN               |   0.0523133   |   0.0632403   |          0.0108222   | -0.103725    |
| oulad_week8       | S4      | N                |   0.0521673   |   0.0635415   |          0.0109384   | -0.104581    |
| uci_both_early    | S1      | BN               |  -0.0171933   |   0.00697009  |          0.010628    |  0.00441115  |
| uci_both_early    | S1      | N                |   0.0107785   |   0.00947561  |          0.0154589   |  0.00166612  |
| uci_both_early    | S2      | BN               |   0.0284866   |   0.0108744   |          0.00386473  |  0.0150547   |
| uci_both_early    | S2      | N                |   0.0110002   |   0.00066437  |          0.00193237  | -2.14453e-06 |
| uci_both_early    | S3      | BN               |  -0.025889    |  -0.0288435   |         -0.0144928   |  0.0244899   |
| uci_both_early    | S3      | N                |  -0.00155619  |   0.00785323  |         -0.00483092  | -0.00251793  |
| uci_both_early    | S4      | BN               |  -0.00513582  |  -0.0102826   |         -0.00289855  |  0.0163888   |
| uci_both_early    | S4      | N                |   0.00184921  |  -0.00304602  |         -0.000966184 | -0.00127155  |

Positive AUROC/AUPRC/top10 deltas are better; negative ECE deltas are better. The fixed matrix is descriptive and did not select a method or parameter from held-out results.
