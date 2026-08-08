# SUMMIT-LA method and experiment design

## Narrative

SUMMIT-LA studies the aggregate-only release setting: an institution releases a disclosure-aware Summary Card, not row-level learner records. The generator consumes only that Summary Card and produces a synthetic learner cohort for early-warning prototyping, fairness audit training, and dashboard simulation.

The central research question is not whether the synthetic data fully reconstructs the raw learner distribution. The question is: how much aggregate summary is enough for selected learning analytics insights, and where does additional summary granularity create unacceptable small-cell disclosure burden?

## Summary Card levels

- S1: one-way categorical marginals, outcome prevalence, and global numerical moments.
- S2: S1 plus group × outcome tables for categorical variables.
- S3: S2 plus selected intersectional group × outcome tables.
- S4: S3 plus conditional numerical moments by protected/intersectional group and outcome.
- S5: optional correlation-enhanced extension, not used by default.

## Disclosure policy

The code implements configurable minimum-cell suppression and optional low-frequency category coarsening. These rules reduce small-cell exposure but are not a formal differential privacy guarantee.

Main configuration:

```text
min_cell = 10
coarsen_low_frequency_categories = true
suppress_small_cells = true
```

Sensitivity settings:

```text
min_cell ∈ {5, 10, 20}
```

## Generators and baselines

Summary-only methods:

1. outcome_only: matches only outcome prevalence; features are globally sampled.
2. independent: independently samples all released one-way marginals.
3. outcome_conditioned: samples P(C_i | Y) independently using group × outcome summaries.
4. group_outcome: samples one protected group jointly with outcome, then fills remaining variables conditionally on outcome.
5. ipf: reconstructs a bounded categorical joint distribution with IPF / maximum entropy from released constraints.
6. ipf_moments: IPF categorical skeleton plus numerical moment synthesis.
7. summit: IPF + conditional numerical moments + disclosure-aware repair/validation.

Raw-access references:

1. real: train directly on raw rows; upper bound.
2. ctgan: SDV CTGAN synthesizer; optional.
3. tvae: SDV TVAE synthesizer; optional.
4. gaussiancopula: SDV GaussianCopula; optional.

CTGAN, TVAE, and GaussianCopula are not direct baselines because they require row-level training data. They are included only as raw-access oracle references.

## Bounded IPF

Full high-dimensional IPF can be infeasible when a dataset has many categorical variables. The implementation prioritizes protected attributes, intersectional audit variables, and course identifiers, then adds remaining variables while keeping the Cartesian grid under a configurable cell budget. Variables outside the IPF grid are sampled from released marginal or outcome-conditioned summaries.

## Metrics

Summary fidelity:

- normalized L1 count-table error;
- cell MAE and max absolute count error;
- numerical mean/std/missingness error.

Dashboard insight fidelity:

- group risk-rate MAE;
- high-risk group Spearman correlation;
- Kendall correlation;
- top-K high-risk group overlap.

Prototype-to-real / TSTR utility:

- AUROC;
- AUPRC;
- balanced accuracy;
- macro-F1;
- top-10% recall;
- top-20% recall;
- precision@10%;
- Brier score;
- expected calibration error;
- utility ratio versus raw-data upper bound.

Fairness insight fidelity:

- FNR gap;
- TPR/equal-opportunity gap;
- FPR gap;
- worst-group recall;
- group ECE;
- FNR gap error versus real-data model;
- FNR rank Spearman correlation;
- high-FNR group overlap.

Disclosure diagnostics:

- released minimum cell size;
- raw minimum cell before suppression;
- mean suppression rate;
- max small-cell rate;
- total suppressed cells;
- rare-combination exposure rate;
- unsupported-combination rate;
- unique profile rate.

Exact empirical privacy diagnostics:

- exact synthetic-to-train row match rate;
- train-record reproduction rate;
- exact full categorical-profile rare and unsupported exposure;
- exact distance to closest record (DCR) from synthetic rows to train and test rows;
- exact nearest-neighbor distance ratio (NNDR) to train rows;
- weak DCR-score membership inference AUC and attack advantage;
- strong white-box membership inference AUC and attack advantage, using exact synthetic-neighbor distances, exact radius-neighborhood counts, exact match densities, and released Summary Card count signals in an oracle-calibrated attack classifier.

These metrics are computed without row sampling or approximate nearest-neighbor search. The strong white-box attack is intentionally stronger than a deployment attacker: for empirical stress testing, it is calibrated with train-vs-holdout membership labels using cross-validated attack predictions. These are empirical diagnostics, not a formal differential privacy guarantee.

## Figures

The plotting module creates:

1. problem setting / access-assumption diagram;
2. summary-level hierarchy;
3. summary-fidelity heatmap;
4. TSTR utility across weeks / dataset instances;
5. fairness insight fidelity scatter;
6. utility-risk frontier;
7. high-risk group ranking fidelity;
8. disclosure impact across summary levels;
9. dashboard-level group risk fidelity.
