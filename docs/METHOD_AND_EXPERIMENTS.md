# Method and experiment contract

## Scope

SUMMIT-LA evaluates whether a fixed, disclosure-aware aggregate artifact can support early-warning model prototyping when learner-level rows cannot be shared. The contribution is the release-design experiment and its nested information ablation, not a claim to a universally superior synthetic-data generator.

## Core questions

1. Can aggregate-only synthetic training data support useful early-warning ranking on real unseen learners?
2. What is the lowest nested Summary Card level that reaches a prespecified utility threshold, and does it vary by prediction horizon?
3. What is the utility gap to Real, CTGAN, TVAE, and TabDDPM when those references may fit learner-level training rows inside the institution?

Dashboard, fairness, disclosure, and empirical privacy results are supporting diagnostics.

## Evaluation boundary

The paper-final protocol uses person-group-disjoint train/test splits. All records for one learner stay on one side of the split, including records from another subject, course, or presentation. OULAD weeks 4, 8, and 12 reuse the same learner assignment. The held-out real test set is never used to build a card, generate data, or select generator settings.

Each method produces a training cohort with the same size as the corresponding real training cohort. The main downstream model and preprocessing are held fixed, and every model is evaluated on the same real test learners within a split.

## Summary Card levels

- **S1:** target counts, one-way categorical marginals, and global numerical moments.
- **S2:** S1 plus every categorical feature × target table.
- **S3:** S2 plus selected categorical intersection × target tables.
- **S4:** S3 plus target-conditioned numerical moments. For `p` numerical
  features and `c` target classes, S4 adds at most `p × c` records beyond the
  `p` global records already present at S1--S3; its numerical release no longer
  scales with protected-group or intersection cardinality.

The default release policy coarsens rare categories and suppresses cells or feature-group numerical summaries with fewer than 10 observations. It is not a differential-privacy mechanism.

## Methods

Summary-only methods:

1. `independent`: independent released marginals and global numerical moments.
2. `outcome_conditioned`: released categorical and, where available, numerical distributions conditional on the target.
3. `ipf`: a bounded maximum-entropy categorical joint fitted to released constraints, with global numerical moments.
4. `summit`: bounded IPF plus the most specific released conditional numerical moments.

The summary-only numerical compiler does not require a new card field. For each released group it constructs a piecewise inverse CDF from `min`, `q25`, `q50`, `q75`, and `max`, evaluates deterministic stratified quantiles, aligns them to the released mean and standard deviation subject to released bounds, and assigns the released missingness total by largest-remainder rounding. Feature typing uses whole name tokens plus released bounds, and missing/value placement uses named deterministic streams. S1--S3 fail closed to global numerical moments; SUMMIT at S4 uses the explicit `target → global` fallback. IPF constraints use a canonical arity/table/dimension order because iterative updates are order-sensitive.

Full-row-access references:

1. `real`: direct downstream training on real institution-side training rows.
2. `ctgan`: SDV CTGAN, fixed 300-epoch reference configuration.
3. `tvae`: SDV TVAE, fixed 300-epoch reference configuration with the recorded small-data batch rule.
4. `tabddpm`: Synthyverse 0.2.6, fixed 5,000-update, batch-1,024, 1,000-diffusion-step reference configuration. The adapter applies and records a seeded pre-fit row permutation because the upstream loader uses `shuffle=False`; this prevents source course-block order from defining every epoch's mini-batch sequence.

The raw generators do not consume S4 and are labeled `RAW`; a separate
`reference_summary_level=S4` field records that their fidelity/privacy
diagnostics are evaluated against the paired S4 card. Cross-access comparisons
quantify the cost of the aggregate-only restriction; they are not compute-matched
generator rankings.

`LLM-Plan` is a proposed fifth summary-only method. It sends only a pseudonymized public card to an API, validates a constrained generation plan, and samples locally. It is not implemented or evaluated yet; see [LLM_SUMMARY_GENERATOR.md](LLM_SUMMARY_GENERATOR.md).

## Primary and supporting metrics

Primary predictive evidence:

- AUROC and chance-corrected AUROC utility ratio;
- AUPRC;
- recall and precision at fixed 10% and 20% intervention budgets;
- paired differences from the Real reference and across nested levels.

Secondary predictive evidence:

- balanced accuracy, macro-F1, recall, and precision at threshold 0.5;
- Brier score and expected calibration error.

Mechanism and validity diagnostics:

- categorical released-cell L1/MAE/max error and mass coverage;
- numerical mean/std/missingness errors and moment coverage;
- target support, positive rate, invalid values, and failure status.

Supporting/appendix diagnostics:

- group-risk dashboard fidelity;
- fairness gap/ranking fidelity;
- suppression and synthetic rare/unsupported combinations;
- exact matches, DCR, NNDR, and empirical membership attacks.

Empirical attack metrics are stress tests, not formal privacy guarantees.

## Canonical artifacts and results

The current compact-S4 [`outputs/main`](../outputs/main) artifact contains six
phases: three summary grids and three S4 empirical-privacy phases for the four
summary-only methods, CTGAN, and TVAE. Across five paired split/synthesis seeds
it contains **100 canonical compact Summary Cards**, **600 physical model
rows**, **550 physical synthetic result rows**, and **150 exact-privacy rows**.
Every evaluated synthetic cohort contains both target classes, and all
train/test learner overlaps are zero. Raw phases reference 25 canonical S4
cards by verified SHA-256 rather than copying them. The strict privacy-only
audit reports **0 hard failures and 6 warnings**; the current test suite reports
**49 passed tests**.

Mean AUROC across the current learner-disjoint summary-only matrix follows.
OULAD first averages weeks 4, 8, and 12 within each seed, then averages the
five paired seeds.

| Dataset family | Real | SUMMIT-S1 | SUMMIT-S2 | SUMMIT-S3 | SUMMIT-S4 |
|---|---:|---:|---:|---:|---:|
| UCI | .772713 | .530031 | .644357 | .691304 | **.725778** |
| OULAD | .868348 | .493676 | .656042 | .656622 | **.813299** |
| MOOC | .991628 | .432289 | .746533 | .757425 | **.988778** |

S4 is the strongest observed tier on all three families, but that observation
is not by itself a prespecified minimum-sufficiency result. Compact S4 retains
the S3 categorical structure and only global plus target-conditioned numerical
moments: 39 numerical records per UCI card, 54 per OULAD card, and 24 per MOOC
card. It does not publish the retired protected-by-target or
intersection-by-target numerical hierarchy.

Mean S4 utility and numerical-moment coverage follow. OULAD first averages its
three horizons within each seed. Coverage requires an observed synthetic group
and finite mean/std/missingness errors for every released compact-S4 moment.

| Dataset family | Method | AUROC | AUPRC | Numerical coverage |
|---|---|---:|---:|---:|
| UCI | SUMMIT-LA | .725778 | .441960 | 100.0% |
| UCI | CTGAN | .497660 | .262123 | 100.0% |
| UCI | TVAE | .657484 | .393212 | 100.0% |
| OULAD | SUMMIT-LA | .813299 | .861120 | 100.0% |
| OULAD | CTGAN | .833887 | .873976 | 100.0% |
| OULAD | TVAE | .830143 | .864285 | 100.0% |
| MOOC | SUMMIT-LA | .988778 | .999778 | 100.0% |
| MOOC | CTGAN | .984971 | .999672 | 100.0% |
| MOOC | TVAE | .984855 | .999674 | 100.0% |

TVAE has 100% numerical coverage on compact target-only S4; lower percentages
from the retired protected/intersection hierarchy are not applicable. Its
separate OULAD dashboard-rank coverage is 92.5%, 90.0%, and 87.5% at weeks 4,
8, and 12 and accounts for three audit warnings.

Mean empirical-privacy diagnostics follow. Lower exact-match/reproduction is
better; higher DCR/NNDR generally indicates greater separation; membership
attack AUROC has a chance baseline of .5.

| Dataset family | Method | Exact train match ↓ | Train reproduction ↓ | DCR p05 ↑ | NNDR p05 ↑ | DCR-MIA AUROC → .5 | White-box AUROC → .5 |
|---|---|---:|---:|---:|---:|---:|---:|
| UCI | SUMMIT-LA | 0.000% | 0.000% | .1348 | .7905 | .5267 | .5311 |
| UCI | CTGAN | 0.000% | 0.000% | .1322 | .7996 | .5219 | .5260 |
| UCI | TVAE | 0.000% | 0.000% | .0635 | .6119 | .5506 | .5538 |
| OULAD | SUMMIT-LA | 0.000% | 0.000% | .0750 | .7723 | .5012 | .5033 |
| OULAD | CTGAN | 0.000% | 0.000% | .0334 | .6384 | .5032 | .5037 |
| OULAD | TVAE | 0.000% | 0.000% | .0139 | .5445 | .5070 | .5054 |
| MOOC | SUMMIT-LA | 0.135% | 1.623% | .0118 | .5512 | .5028 | .5043 |
| MOOC | CTGAN | 12.126% | 23.576% | .0000 | .0000 | .5023 | .5028 |
| MOOC | TVAE | 23.079% | 23.679% | .0000 | .0000 | .5040 | .5031 |

MOOC train/test exact-match rates are 0.135%/0.108% for SUMMIT-LA,
12.126%/10.342% for CTGAN, and 23.079%/18.838% for TVAE. Corresponding
train/test record-reproduction rates are 1.623%/1.569%, 23.576%/23.428%, and
23.679%/23.347%. The similar train and held-out baselines show that repeated
population profiles contribute materially, without nullifying the high match
rates. `full_profile_unsupported_rate` is instead a support/fidelity warning:
for SUMMIT-LA it is 99.97% on UCI, 98.04% on OULAD, and 89.10% on MOOC when the
profile is target plus all categorical features. It is not a privacy benefit.

The other three audit warnings accept bounded OULAD cross-run solver variation
(maximum absolute difference `2.75e-7`). No warning is an empirical-privacy
failure. TabDDPM and the paper bundle remain absent, so this shareable
six-phase artifact must not be described as a complete nine-phase paper bundle.

## Limitations

- Only five paired seeds are reported. `split_seed` and `synthesis_seed` are distinct recorded fields but share the same value here, so split and synthesis variance are not independently decomposed.
- OULAD uses horizon-specific aggregates at weeks 4, 8, and 12. Because the unchanged card does not publish cross-feature correlations or temporal autocorrelation, the method does not claim to reproduce unreleased within-learner longitudinal dynamics.
- Pooled UCI cross-subject grouping uses the dataset's documented 13-attribute student match key because no universal person identifier is supplied; linkage quality inherits that rule's limitations.
- Minimum-cell suppression and coarsening are not differential privacy, and exact empirical privacy diagnostics are not a formal guarantee.
- CTGAN and TVAE are fixed, untuned full-row-access references rather than compute-matched or best-achievable benchmarks; TabDDPM is not included in the current artifact.
- MOOC is approximately 98.1% positive, which nearly saturates AUPRC and intervention-recall metrics. Confidence intervals are normal approximations over five paired seeds.
- The proposed LLM method remains unevaluated and contributes no result to the tables above.
