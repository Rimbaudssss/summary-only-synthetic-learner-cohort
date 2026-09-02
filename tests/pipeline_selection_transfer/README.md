# Pipeline Selection Transfer

This supplemental experiment asks a narrower question than final predictive
utility: can a developer who sees only a SUMMIT-LA synthetic cohort make useful
pipeline choices?

The candidate grid is frozen in `protocol.json` before the complete run. It
contains 12 global candidates: four logistic-regression, four MLP, and four
LightGBM pipelines. The same grid is used for UCI, OULAD, MOOC, S1--S4, and
replicate seeds 0, 1, and 2.

For each dataset, tier, and replicate:

1. The developer ranks all candidates by three-fold stratified-group AUROC
   computed entirely within the synthetic cohort. Identical predictor profiles
   share a fold through a deterministic row hash, preventing duplicate leakage.
2. Each candidate is fitted once on the full synthetic cohort.
3. The institution evaluates those fitted candidates on the matching protected,
   learner-group-disjoint real holdout.
4. The experiment reports Spearman rank correlation, AUROC selection regret,
   top-3 pipeline agreement, near-oracle selection, family agreement, and the
   candidate performance spread.

The protected criterion remains train-synthetic/test-real. No real training row
or holdout result enters synthetic cross-validation or candidate selection. The
experiment therefore tests whether synthetic-only validation is informative
about subsequent transfer, not whether a developer can tune on the protected
holdout.

All candidate real-holdout evaluations are executed as one sealed research
batch. They permit rank and oracle-regret auditing but are not an iterative
feedback interface exposed to the external developer.

## Result summary

The complete run contains 432 candidate evaluations and 36 dataset-tier-seed
selection decisions. Entries below are three-replicate means.

| Data | Tier | Spearman $\rho$ | AUROC regret | Top-3 agreement | Within .01 of oracle |
|---|---:|---:|---:|---:|---:|
| UCI | S3 | .618 | .0141 | .333 | .667 |
| UCI | S4 | .739 | .0114 | .556 | .333 |
| OULAD | S3 | .382 | .0014 | .333 | 1.000 |
| OULAD | S4 | .625 | .0013 | .556 | 1.000 |
| MOOC | S3 | .450 | .0006 | .556 | 1.000 |
| MOOC | S4 | .198 | .0012 | .222 | 1.000 |

The decision-facing result is stronger than exact rank recovery: S3/S4
synthetic-only selection is within .01 AUROC of the real-holdout oracle in all
OULAD and MOOC replicates, while UCI remains noisier. MOOC S3/S4 and OULAD
S3/S4 have real candidate spreads of only .0077--.0088 AUROC, so a low
Spearman or top-three overlap can reflect practically tied pipelines rather
than costly selection. For that reason, any paper use must report regret and
candidate spread alongside rank correlation.

The static summary table and figures are written to
`results/table_pipeline_selection_summary.tex` and `results/figures/`.

Run the complete frozen grid from the repository root:

```powershell
python -B tests/pipeline_selection_transfer/run_pipeline_selection.py
```

Generated CSV, LaTeX, manifest, and figure files are written only under
`tests/pipeline_selection_transfer/results`; the canonical `outputs/main`
directory is read-only for this experiment.
