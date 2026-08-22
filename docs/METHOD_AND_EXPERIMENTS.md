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
- **S4:** S3 plus numerical moments conditional on target, protected feature × target, and selected intersection × target.

The default release policy coarsens rare categories and suppresses cells or feature-group numerical summaries with fewer than 10 observations. It is not a differential-privacy mechanism.

## Methods

Summary-only methods:

1. `independent`: independent released marginals and global numerical moments.
2. `outcome_conditioned`: released categorical and, where available, numerical distributions conditional on the target.
3. `ipf`: a bounded maximum-entropy categorical joint fitted to released constraints, with global numerical moments.
4. `summit`: bounded IPF plus the most specific released conditional numerical moments.

The summary-only numerical compiler does not require a new card field. For each released group it constructs a piecewise inverse CDF from `min`, `q25`, `q50`, `q75`, and `max`, evaluates deterministic stratified quantiles, aligns them to the released mean and standard deviation subject to released bounds, and assigns the released missingness total by largest-remainder rounding. Feature typing uses whole name tokens plus released bounds, and missing/value placement uses named deterministic streams. S1--S3 fail closed to global numerical moments; S4 follows each method's permitted hierarchy and falls back to less specific released groups. IPF constraints use a canonical arity/table/dimension order because iterative updates are order-sensitive.

Full-row-access references:

1. `real`: direct downstream training on real institution-side training rows.
2. `ctgan`: SDV CTGAN, fixed 300-epoch reference configuration.
3. `tvae`: SDV TVAE, fixed 300-epoch reference configuration with the recorded small-data batch rule.
4. `tabddpm`: Synthyverse 0.2.6, fixed 5,000-update, batch-1,024, 1,000-diffusion-step reference configuration. The adapter applies and records a seeded pre-fit row permutation because the upstream loader uses `shuffle=False`; this prevents source course-block order from defining every epoch's mini-batch sequence.

The raw generators do not consume S4. S4 is only their comparison slot in tables. Cross-access comparisons quantify the cost of the aggregate-only restriction; they are not compute-matched generator rankings.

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

[`outputs/main`](../outputs/main) is the complete five-seed learner-disjoint experiment. It contains all nine planned phases and the rebuilt [`paper`](../outputs/main/paper) bundle. Across the phase outputs, all 650 stored model rows and all 575 stored synthetic result rows have `evaluation_status=ok`; phase de-duplication leaves 475 synthetic analysis cells. The strict audit reports **0 hard failures and 28 explicit warnings**, and the test suite reports **214 passed tests**.

Mean AUROC with normal-approximation 95% confidence intervals:

| Dataset family | Real | SUMMIT-S4 | CTGAN | TVAE | TabDDPM |
|---|---:|---:|---:|---:|---:|
| UCI | .773 ± .017 | .730 ± .013 | .498 ± .101 | .657 ± .058 | .702 ± .059 |
| OULAD | .868 ± .002 | .813 ± .003 | .834 ± .005 | .830 ± .006 | .853 ± .003 |
| MOOC | .992 ± .0005 | .989 ± .001 | .985 ± .002 | .985 ± .005 | .958 ± .022 |

Mean SUMMIT-LA AUROC across nested cards:

| Dataset family | S1 | S2 | S3 | S4 |
|---|---:|---:|---:|---:|
| UCI | .530 | .644 | .691 | .730 |
| OULAD | .494 | .656 | .657 | .813 |
| MOOC | .432 | .747 | .757 | .989 |

S4 is the strongest observed tier on all three families, but that observation is not by itself a prespecified minimum-sufficiency result. SUMMIT-S4 is the strongest synthetic method by AUROC on UCI and MOOC. On OULAD it reaches .813 versus .834, .830, and .853 for CTGAN, TVAE, and TabDDPM, while its top-10% recall ratio relative to Real is 1.005.

The audit verifies zero train/test group overlap, consistent OULAD assignments across weeks and phases, complete natural keys, explicit failure rows, finite/range-valid metrics, target support diagnostics, GPU/backend provenance, coverage for mathematically undefined subgroup correlations, numerical compiler provenance, canonical IPF ordering, and the expected paper tables and figures. The 28 warnings preserve coverage limitations rather than imputing them: TVAE numerical coverage is 91.1% on UCI, 68.3--70.7% on OULAD, and 67.2% on MOOC; TVAE OULAD dashboard-rank coverage is 87.5--92.5%; summary-only numerical coverage is at least 99.899%; and one logical UCI S4 SUMMIT comparison has 97.5% fairness-rank coverage because one subgroup ranking is mathematically undefined. TabDDPM numerical coverage is 100% on UCI, 99.735--100% on OULAD, and 99.797% on MOOC.

The files under `paper/supp_tables`, including `raw_*`, are experiment-level or group-level aggregate metric rows, not raw learner records. The collaborator-facing artifact is the paper bundle; phase `run_config.json` files retain machine-local execution provenance and are not needed in a sharing package.

## Limitations

- Only five paired seeds are reported. `split_seed` and `synthesis_seed` are distinct recorded fields but share the same value here, so split and synthesis variance are not independently decomposed.
- OULAD uses horizon-specific aggregates at weeks 4, 8, and 12. Because the unchanged card does not publish cross-feature correlations or temporal autocorrelation, the method does not claim to reproduce unreleased within-learner longitudinal dynamics.
- Pooled UCI cross-subject grouping uses the dataset's documented 13-attribute student match key because no universal person identifier is supplied; linkage quality inherits that rule's limitations.
- Minimum-cell suppression and coarsening are not differential privacy, and exact empirical privacy diagnostics are not a formal guarantee.
- CTGAN, TVAE, and TabDDPM are fixed, untuned full-row-access references rather than compute-matched or best-achievable benchmarks.
- MOOC is approximately 98.1% positive, which nearly saturates AUPRC and intervention-recall metrics. Confidence intervals are normal approximations over five paired seeds.
- The proposed LLM method remains unevaluated and contributes no result to the tables above.
