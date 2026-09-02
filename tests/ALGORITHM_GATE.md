# Summary-only algorithm gate

This historical gate established the suppression-aware categorical component.
It was later extended by the Card-only adaptive sparse numeric gate documented
under `tests/summit_numeric_optimization`; canonical results now use both.

This gate compared the maintained original categorical IPF plus
target-conditioned numeric moments (`conditional_moments`) with the
suppression-aware categorical projection plus the same numeric compiler. It
used the existing, unchanged S4 Cards and, under the retired pre-named-stream
protocol, split seeds `0/1/2` with synthesis seeds `101/202/303`, plus logistic
regression, MLP, and LightGBM. Those seed values document this historical
screen only; maintained experiments derive named synthesis streams from each
replicate. No held-out metric was used by either generator.

Mean AUROC across the three downstream learners and three split seeds:

| Dataset | Original | Suppression-aware | Delta |
|---|---:|---:|---:|
| UCI | 0.6652 | 0.6758 | +0.0106 |
| OULAD | 0.6779 | 0.6808 | +0.0029 |
| MOOC | 0.6977 | 0.7015 | +0.0038 |

Across the nine dataset-by-learner comparisons, seven improved, UCI MLP was
effectively unchanged (`+0.0002`), and MOOC LightGBM decreased by `0.0009`.
The accepted change therefore treats a non-released cell implied by
minimum-cell suppression as a censored upper bound (`count < min_cell`) rather
than as an unconstrained or structural-zero cell. Released counts remain
equality constraints. The Summary Card schema and institutional release remain
unchanged.

Rejected prototypes included target-aware feature reordering, exact target
integerization, and reliability-based row mixing. They were not retained
because at least one dataset showed a material macro-AUROC regression.
