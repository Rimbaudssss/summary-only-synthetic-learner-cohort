# Independent-unit analysis (tests-only)

Offsets are averaged within each split. OULAD weeks are then averaged within each split before the five split seeds are treated as independent units.

| family   | level   |   N_minus_A__auroc__mean |   N_minus_A__auroc__std |   BN_minus_A__auroc__mean |   BN_minus_A__auroc__std |   BN_minus_N__auroc__mean |   BN_minus_N__auroc__std |
|:---------|:--------|-------------------------:|------------------------:|--------------------------:|-------------------------:|--------------------------:|-------------------------:|
| MOOC     | S1      |              0.00519783  |             0.130084    |              -0.0228293   |               0.183661   |              -0.0280271   |              0.189212    |
| MOOC     | S2      |              0.00509783  |             0.0539791   |               0.0038499   |               0.0730267  |              -0.00124793  |              0.0301621   |
| MOOC     | S3      |              0.0144839   |             0.0535931   |              -0.0365005   |               0.026489   |              -0.0509844   |              0.02855     |
| MOOC     | S4      |              0.000749198 |             0.000627426 |               0.000620022 |               0.00106793 |              -0.000129176 |              0.00111811  |
| OULAD    | S1      |             -0.000784214 |             0.0228693   |              -0.00771964  |               0.0459529  |              -0.00693542  |              0.0321313   |
| OULAD    | S2      |              0.0573911   |             0.014317    |               0.0566094   |               0.0152688  |              -0.000781666 |              0.00598076  |
| OULAD    | S3      |              0.0605131   |             0.0352538   |               0.0598079   |               0.0407265  |              -0.000705242 |              0.00663322  |
| OULAD    | S4      |              0.0449725   |             0.0231112   |               0.0449095   |               0.0231536  |              -6.29583e-05 |              0.000325491 |
| UCI      | S1      |              0.0107785   |             0.0746506   |              -0.0171933   |               0.0798877  |              -0.0279718   |              0.0722511   |
| UCI      | S2      |              0.0110002   |             0.0144247   |               0.0284866   |               0.0333223  |               0.0174863   |              0.0366227   |
| UCI      | S3      |             -0.00155619  |             0.0313146   |              -0.025889    |               0.0137168  |              -0.0243328   |              0.024118    |
| UCI      | S4      |              0.00184921  |             0.00480865  |              -0.00513582  |               0.0198408  |              -0.00698503  |              0.0212211   |

No held-out result selected an algorithm or parameter. Fairness and compact disclosure diagnostics are present in method_metrics.csv; exact privacy was not computed.
