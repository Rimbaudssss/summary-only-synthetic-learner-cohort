# Method and experiment protocol

## Scope and claim

SUMMIT-LA evaluates whether a disclosure-aware aggregate Summary Card can
support useful early-warning model prototyping when developers cannot access
learner rows, and asks for the minimum released information needed. The main
comparison is among methods with the same Card access. Real, CTGAN, TVAE, and
TabDDPM are full-row-access institutional references.

The study does not claim differential privacy, deployment readiness, a general
synthetic-data benchmark, longitudinal trajectory synthesis, or optimal tuning
of every raw-access model family.

## One task per dataset

| Family | Prediction point and target | Canonical instance |
|---|---|---|
| UCI | Early/background attributes predict `G3 < 10`; the documented 13-attribute key links the same person across Math and Portuguese | `uci_both_early` |
| OULAD | End of day 56; among learners registered and not withdrawn by that point, predict later Fail or Withdrawn from day 0--56 data | `oulad_week8` |
| HarvardX | Registration time; predict no recorded interaction after registration day 28, using only course, demographic, and registration-time attributes | `mooc_harvardx_day28_50k` |

OULAD excludes registrations after day 56, withdrawals on/before day 56, and
Withdrawn records whose withdrawal date is unknown. Outcome and withdrawal
fields never enter the feature schema.

The HarvardX person-course release has no event-level or weekly log. It
therefore cannot support a valid week-4/week-8 behavioral prefix. The day-28
task excludes internally inconsistent records and learners without 28 days of
observable follow-up. The latest internally consistent event date within each
course is a conservative recording-boundary proxy. Certification, final grade,
Viewed/Explored, last-event date, and all full-course activity totals are
excluded from predictors and Cards.

All records linked to one learner are assigned wholly to train or test. The
audit requires zero learner-group overlap and identical split fingerprints
across every method/reference phase.

The prespecified replicate seeds are `0, 1, 2`. Each replicate deterministically
defines the learner-disjoint split and a separately instantiated, named
synthesis random stream. The streams never share one mutable RNG state; there
is no second hand-written seed list. Replicates remain the three independent
units for descriptive uncertainty, and the design is paired rather than
crossed. Synthetic cohort size equals the corresponding real training-cohort
size.

## Summary release and minimum-information ablation

The Summary Card is created only from the real training cohort. It records the
schema, training size, target counts, categorical support, disclosure-filtered
count tables, numeric moments, and release metadata.

| Level | Incremental released information |
|---|---|
| S1 | target counts, one-way categorical marginals, global numeric moments |
| S2 | S1 plus each categorical feature by target count table |
| S3 | S2 plus target-conditioned numeric moments |
| S4 | S3 plus prespecified categorical intersection by target tables |

The nested ladder estimates the practical value of each released bundle. Since
the support-gated joint compiler becomes eligible at S3 on OULAD and MOOC, the
S2-to-S3 contrast alone changes both information and compilation route. A
separate controlled attribution condition therefore fixes the S3 Card, global
feature skeleton, categorical signal, exact target quota, joint compiler,
candidate count, and random streams, while disabling both uses of target-
conditioned numeric evidence: the outcome score and the candidate-selection
numeric loss. UCI is not an eligible identification task because its released
minority support triggers the prespecified fallback. S3/S4 release one global
and at most one row per target class for each numeric feature. No protected-
group-conditioned numeric moments or correlation matrix is released. Cells or
numeric groups below `min_cell=10` are suppressed rather than treated as
structural zeros.

## Generation methods

- Independent samples the released one-way information independently.
- Y-conditioned samples released feature distributions by target.
- IPF fits a bounded maximum-entropy categorical joint to released constraints.
- Conditional moments is the original bounded IPF plus the most specific
  permitted numeric moments.
- Censored entropy treats each suppressed cell as an upper-bound constraint and
  uses global numeric moments.
- SUMMIT-LA combines that suppression-aware maximum-entropy projection with an
  adaptive sparse numeric gate and support-gated additive joint-outcome
  compiler. It requires no additional Card field.
- The controlled S3 numeric-evidence-off condition uses the same joint compiler
  and feature skeleton as SUMMIT-LA but sets numeric outcome evidence and the
  numeric candidate-selection constraint to zero. It is an attribution check,
  not another release tier or proposed generator.
- CTGAN and TVAE use SDV for 300 epochs on institutional learner rows.
- TabDDPM uses Synthyverse 0.2.6 with 5,000 updates, batch 1,024, 1,000
  diffusion steps, conditional generation, median missing-value imputation,
  seeded row permutation, and GPU execution.
- Real trains the downstream model directly on real training rows.
- ChatGPT, DeepSeek, and Grok receive the three replicate S4 Cards together
  for each dataset, producing 27 supplied CSVs under the protocol in
  [`LLM/README.md`](../LLM/README.md). This shared context differs from the
  single-Card input used by each local generator.

The ablation methods retain the original deterministic numeric compiler.
SUMMIT-LA computes, for every numeric feature, the absolute target-mean shift
divided by the pooled released target-group standard deviation. Its adaptive
gate either shrinks weak target moments or selects the strongest one to three
reliable numeric signals. When target-conditioned numeric moments are present
and the minimum released target-class count is at least `500`, SUMMIT-LA uses
global numeric moments to form a feature skeleton and assigns one coherent
target from the suppression-aware categorical signal plus the selected numeric
signals. Numeric evidence is scaled by `4n_min/(n_min+3000)`; the latent
categorical assignment is retained with weight `1-n_min/(n_min+3000)`. From 16
seeded exact-target-quota draws, the compiler selects the assignment with the
lowest released categorical-count and selected numeric-mean error. Below the
support threshold, or when target numeric moments are absent, the adaptive
sparse sampler is retained. No additional institutional statistic is used, and
the same fixed parameters apply to every dataset and seed.

## Downstream evaluation

Each cohort is evaluated with balanced logistic regression, a two-layer MLP,
and LightGBM. Categorical features receive identical one-hot preprocessing and
numeric features receive identical median imputation/scaling. Each learner is
reported separately; the headline robustness summary is their unweighted
macro-average, not a fourth trained model.

Every synthetic method is evaluated TSTR on the paired real learner-disjoint
test cohort. No test metric may select a replicate, synthesis stream, LLM response,
or repair.

Primary descriptive metrics are AUROC and AUPRC. Supporting evidence covers
top-k intervention ranking, calibration, categorical and numeric fidelity with
coverage, dashboard/fairness fidelity with rank coverage, disclosure
diagnostics, validity, and empirical privacy stress tests.

## Canonical phases and outputs

For each dataset family, the main result root contains:

1. one S1--S4 local-method grid, with the three LLM methods evaluated at S4 and
   the controlled numeric-evidence-off condition evaluated at S3 for OULAD and
   MOOC;
2. one S4 phase containing SUMMIT-LA, the three LLM methods, CTGAN/TVAE, and
   exact empirical privacy;
3. one S4 TabDDPM utility/fidelity phase.

There is exactly one dataset instance per family and exactly three replicates.
The maintained run uses OULAD week 8 and replicate seeds 0/1/2. Aggregate
results and reproduction metadata are stored in `outputs/main`.

Result tables are generated from retained phase CSVs:

- [dataset/task summary](../outputs/main/reports/main_tables/table_01_dataset_task_summary.csv);
- [summary method/level results](../outputs/main/reports/main_tables/table_02_main_results_by_method_level.csv);
- [SUMMIT release frontier](../outputs/main/reports/main_tables/table_03_summit_release_frontier.csv);
- [Real and raw-access TSTR comparison](../outputs/main/reports/main_tables/table_04_raw_oracle_tstr.csv);
- [empirical privacy](../outputs/main/reports/main_tables/table_05_exact_privacy_metrics.csv).
- [downstream-model robustness](../outputs/main/reports/main_tables/table_06_downstream_model_robustness.csv).

## Privacy interpretation and limitations

Exact-match/reproduction, DCR, NNDR, DCR-based MIA, and learned neighbor/card MIA are
empirical stress tests, not formal privacy guarantees. Unsupported-profile rate
is a support/fidelity diagnostic. Minimum-cell suppression is disclosure-aware
but not differentially private.

The [privacy evaluation protocol](PRIVACY_EVALUATION.md) documents the
all-method artifact-only inference, linkage, singling-out, and low-FPR
membership extension. Full-cohort and matched-target attacks are separate
estimands. The learned neighbor/Card attack does not access neural-model
weights. Singling-out query coverage and training/control success must be
reported together; failure to construct queries is not evidence of safety.

Additional limitations are:

- three paired splits provide descriptive uncertainty and do not independently
  decompose split and synthesis variance;
- OULAD has one cumulative day-56 snapshot, so there is no cross-horizon or
  trajectory claim;
- UCI linkage inherits the limitations of its 13-attribute cross-subject key;
- HarvardX day-28 follow-up uses a recording-boundary proxy because the release
  lacks official course-end and event-level data;
- fixed CTGAN/TVAE/TabDDPM settings are references, not model-family optima;
- LLM API transfer creates another authorized recipient and no new formal
  privacy guarantee.
