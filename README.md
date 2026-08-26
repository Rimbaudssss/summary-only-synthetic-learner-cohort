# SUMMIT-LA: Aggregate-Only Early-Warning Prototyping

This project studies a data-release question, not a new general-purpose synthetic-data generator:

> When an institution cannot share learner-level records, can a disclosure-aware aggregate release support meaningful early-warning model prototyping, and what is the minimum information that must be released?

The institution converts its training cohort into a fixed **Summary Card**. Summary-only methods see that card and never see learner rows. Synthetic cohorts train a fixed downstream model, which is evaluated on real held-out learners (TSTR). Real-data training, CTGAN, TVAE, and TabDDPM are explicitly labeled **full-row-access references**.

Fairness, dashboard, disclosure, and empirical privacy metrics are supporting diagnostics rather than additional primary research questions.

## Status

| Component | Status |
|---|---|
| Learner-disjoint S1--S4 summary-only experiment | Complete: five paired seeds, 400 successful synthetic cells and 25 Real references |
| Compact S4 | Complete: target-conditioned numerical moments with `target → global` fallback |
| Six-phase compact-S4 privacy artifact | Complete: three summary grids plus S4 privacy phases for all four summary-only methods, CTGAN, and TVAE |
| TabDDPM and full paper bundle | Not included in this artifact; they must not be described as recomputed or complete |
| Current verification | Privacy-only strict audit: **0 hard failures, 6 warnings**; current test suite: **49 passed** |
| LLM summary-only generator | Protocol designed; not yet implemented or evaluated |

`Learner-disjoint` means that every record belonging to one real person is assigned wholly to training or wholly to test. The same person may not appear on both sides through another subject, course, or presentation.

The current canonical artifact contains six audited phases built from fresh
compact Summary Cards. It includes the summary-only matrix and exact empirical
privacy for CTGAN/TVAE and the four summary-only methods at S4. It is not the
complete nine-phase artifact because TabDDPM and the paper bundle are absent.

## Three research questions

1. **Feasibility:** Can a model trained on an aggregate-only synthetic cohort provide useful early-warning rankings on real held-out learners?
2. **Minimum release:** Which nested Summary Card level is the lowest level that meets a prespecified utility criterion, and does it change across early-warning horizons?
3. **Access gap:** How much utility is lost by restricting development to aggregate summaries, relative to Real, CTGAN, TVAE, and TabDDPM fitted inside the institution with full-row access?

Before making an RQ2 sufficiency claim, “sufficient” must be operationalized using a fixed primary metric and utility or non-inferiority threshold. It must not be selected after inspecting test results.

## System and model structure

```mermaid
flowchart LR
    R[Institutional training rows] --> C[Disclosure-aware Summary Card]
    C --> I[Independent]
    C --> Y[Y-conditioned]
    C --> P[Bounded IPF]
    C --> S[SUMMIT-LA]
    C -. proposed .-> L[LLM plan generator]
    R --> G[CTGAN / TVAE / TabDDPM]
    R --> RR[Real-data training]
    I --> X[Synthetic training cohort]
    Y --> X
    P --> X
    S --> X
    L --> X
    G --> X
    X --> M[Fixed downstream model]
    RR --> M
    M --> T[Evaluation on real held-out learners]
```

The main downstream learner is balanced logistic regression:

- categorical features: constant missing-value imputation and one-hot encoding;
- numerical features: median imputation and standard scaling;
- classifier: `LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs")`;
- synthetic cohort size: equal to the real training cohort;
- main release policy: `min_cell=10`;
- experiment seeds: `0, 1, 2, 3, 4`.

The same preprocessing, learner model, and real test set are used for every method within a split.

## Nested Summary Cards

| Level | Released information |
|---|---|
| **S1** | Outcome counts, one-way categorical marginals, and global numerical moments |
| **S2** | S1 plus each categorical feature × outcome count table |
| **S3** | S2 plus selected categorical intersection × outcome tables |
| **S4** | S3 plus outcome-conditioned numerical moments; every numerical feature has one global row and at most one row per outcome class |

Cells or feature-group moments with fewer than `min_cell` observations are suppressed. Rare categories can be coarsened before release. This is disclosure-aware release control, not differential privacy.

## Methods and access assumptions

| Method | Input access | Maintained role |
|---|---|---|
| Independent | Summary Card only | Samples released one-way distributions independently |
| Y-conditioned | Summary Card only | Samples released feature distributions conditional on outcome |
| IPF | Summary Card only | Fits a bounded maximum-entropy categorical joint to released constraints |
| SUMMIT-LA | Summary Card only | Bounded IPF plus the most specific released numerical moments |
| Real | Learner rows | Direct-training reference |
| CTGAN | Learner rows | SDV raw-access generator; 300 epochs, batch 500 |
| TVAE | Learner rows | SDV raw-access generator; 300 epochs; batch 128 for small UCI training sets and 500 otherwise |
| TabDDPM | Learner rows | Synthyverse 0.2.6 fixed configuration: 5,000 updates, batch 1,024, 1,000 diffusion steps; recorded seeded pre-fit row permutation |
| LLM-Plan | Summary Card only | Proposed access-matched method; not yet implemented or run |

CTGAN, TVAE, and TabDDPM are not access-matched competitors. They estimate what is attainable when a trusted institution fits a synthesizer internally on learner-level rows. Their fixed configurations are references, not compute-matched or dataset-tuned claims of algorithmic superiority.

### Summary-only numerical synthesis

All four summary-only methods use one deterministic numerical compiler while retaining their distinct categorical structure and permitted conditioning hierarchy. For every released numerical group, it:

1. forms a piecewise inverse CDF from the already released `min`, `q25`, `q50`, `q75`, and `max`;
2. evaluates it at stratified quantile positions, then aligns the generated values to the released mean and standard deviation while respecting released bounds and feature semantics;
3. allocates missing values with exact largest-remainder rounding; and
4. falls back through the conditioning hierarchy allowed by the selected Summary Card level (`outcome → global` at S4).

This changes only the local generation algorithm: the institution releases no additional statistics. Named deterministic random streams and a canonical IPF constraint order make the result independent of incidental dictionary ordering.

## Learner-disjoint main results

The current run covers pooled UCI early prediction, OULAD weeks 4/8/12, and a
fixed HarvardX MOOC 50k sample with five paired split/synthesis seeds. Across
the six physical phases, all **600 model rows**, **550 synthetic result rows**,
and **150 exact-privacy rows** are present; every evaluated synthetic cohort
preserves both target classes. The summary grids contain 100 canonical one-line
cards, while the privacy phases verify 25 S4 cards by SHA-256 without copying
them. The strict privacy-only audit reports **0 hard failures and 6 warnings**,
and the current test suite reports **49 passed tests**. OULAD first averages
weeks within each seed, so every family-level comparison has `n=5`.

### Raw-access comparison status

Exact empirical privacy has been recomputed at compact S4 for Independent,
Y-conditioned, IPF, SUMMIT-LA, CTGAN, and TVAE. CTGAN and TVAE do not consume
S4; they are labeled `summary_level=RAW`, while
`reference_summary_level=S4` records the paired comparison card used by their
fidelity and white-box diagnostics. TabDDPM and the paper bundle are not part
of the six-phase artifact.

Mean S4 downstream results follow. Numerical coverage is the fraction of
released compact-S4 moments with an observed synthetic group and finite
mean/std/missingness errors.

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

TVAE therefore has 100% numerical-moment coverage under the current compact,
target-only S4. Lower percentages from the retired protected/intersection
hierarchy are not applicable. The separate OULAD TVAE dashboard-rank coverage
is 92.5%, 90.0%, and 87.5% at weeks 4, 8, and 12; those three coverage warnings
remain visible in the audit.

Mean empirical-privacy diagnostics follow. Lower exact-match/reproduction is
better; higher DCR/NNDR generally means greater separation; membership-inference
AUROC has a chance baseline of .5.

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

MOOC's train/test exact-match baselines are 0.135%/0.108% for SUMMIT-LA,
12.126%/10.342% for CTGAN, and 23.079%/18.838% for TVAE. Train/test record
reproduction is 1.623%/1.569%, 23.576%/23.428%, and 23.679%/23.347%,
respectively. Similar train and held-out rates show that repeated population
profiles contribute materially; they do not erase the high matching rates.

`full_profile_unsupported_rate` is a support/fidelity warning, not evidence of
privacy. For SUMMIT-LA it is 99.97% on UCI, 98.04% on OULAD, and 89.10% on MOOC
when the profile is target plus every categorical feature. This combinatorial
diagnostic must be interpreted separately from record-level privacy attacks.

### Release-level evidence

Mean SUMMIT-LA AUROC across nested cards:

| Dataset family | S1 | S2 | S3 | S4 |
|---|---:|---:|---:|---:|
| UCI | .530 | .644 | .691 | .726 |
| OULAD | .494 | .656 | .657 | .813 |
| MOOC | .432 | .747 | .757 | .989 |

S1 is near chance or unstable, S2 supplies a substantial categorical signal,
S3 adds little consistently, and compact S4 supplies the largest predictive
recovery. S4 is therefore the strongest observed release tier, but a formal
claim that it is the *minimum sufficient* tier still requires a new,
prespecified confirmatory run.

The retired full S4 conditioned numerical moments on protected and
intersectional groups. Compact S4 retains only global and target-conditioned
moments: 39 rows/card on UCI, 54 on OULAD, and 24 on MOOC. The paired
development ablation reduced numerical records by 94.8%--98.5% while every
AUROC point-estimate gate passed. One auxiliary gate did not pass: UCI top-10
recall changed by -0.008696. This exception is reported rather than hidden.

Current artifacts:

- [result-root contract and summary](outputs/main/README.md);
- [UCI tables](outputs/main/uci_summary_grid/tables);
- [OULAD tables](outputs/main/oulad_summary_grid/tables);
- [MOOC tables](outputs/main/mooc_summary_grid/tables);
- [UCI S4 privacy tables](outputs/main/uci_s4_raw_references/tables);
- [OULAD S4 privacy tables](outputs/main/oulad_s4_raw_references/tables);
- [MOOC S4 privacy tables](outputs/main/mooc_s4_raw_references/tables).

These are aggregate experiment/fidelity rows and contain no raw learner
records. The current root is suitable for sharing the six-phase compact-S4
privacy artifact, but it is not a TabDDPM result or a rebuilt paper bundle.

### Limitations that constrain the claims

- Five paired seeds support an initial stability assessment, but `split_seed` and `synthesis_seed` are recorded separately while taking the same value. The experiment therefore does not independently decompose split variance from generator variance.
- OULAD is evaluated at three early-warning horizons using horizon-specific aggregate features. The unchanged Summary Card does not release cross-feature correlations or within-learner temporal autocorrelation, so the generator cannot claim to reproduce longitudinal trajectories that are absent from the card.
- The pooled UCI files do not provide one universal person identifier. Cross-subject grouping uses the dataset's documented 13-attribute match key and therefore inherits the limitations of that linkage rule.
- The minimum-cell and coarsening policy is disclosure-aware but not differential privacy; the empirical attacks are stress tests, not a formal privacy guarantee.
- CTGAN and TVAE use fixed, untuned reference configurations. Their results measure the selected full-row-access reference runs, not each model family's best attainable performance; TabDDPM is absent from this artifact.
- MOOC's approximately 98.1% positive rate saturates AUPRC and intervention-recall metrics, and the reported normal-approximation confidence intervals are based on only five paired seeds.

## Metric taxonomy

| Category | Metrics | Role |
|---|---|---|
| Predictive utility | AUROC, AUPRC, balanced accuracy, macro-F1, recall, precision | Primary TSTR evidence; AUROC is the current main candidate |
| Intervention ranking | recall and precision at top 10% and 20%, AUROC and top-10 utility ratios versus Real | Operational early-warning evidence |
| Calibration | Brier score, expected calibration error | Secondary; prototypes are not deployment-calibrated models |
| Categorical fidelity | released-cell normalized L1, MAE, maximum absolute error, released mass coverage | Mechanism diagnostic |
| Numerical fidelity | mean/std/missingness errors, scaled mean error, numerical-moment coverage | Mechanism and validity diagnostic |
| Dashboard fidelity | group-risk MAE/max error, Spearman/Kendall correlation, top-group overlap, rank coverage | Supporting diagnostic |
| Fairness fidelity | FNR/TPR/FPR gaps, worst-group recall, group ECE, rank and gap errors versus Real, fairness-rank coverage | Exploratory diagnostic, not fairness certification |
| Disclosure | released minimum cell, suppression counts/rates, rare/unsupported combinations, unique profiles | Release-policy diagnostic |
| Empirical privacy | exact matches, reproduction, DCR, NNDR, DCR-MIA, white-box MIA | Appendix stress test; not a formal privacy guarantee |
| Validity/coverage | target support/rate, invalid targets, observed group counts, numerical and ranking coverage | Mandatory context for fidelity comparisons |

Exact empirical privacy is part of the current compact-S4 artifact for the four
summary-only methods, CTGAN, and TVAE. The six audit warnings comprise three
OULAD TVAE dashboard-rank coverage warnings and three accepted bounded
cross-run solver variations (maximum absolute difference `2.75e-7`); none is
an empirical-privacy failure. These diagnostics remain stress tests rather than
a formal privacy guarantee, and no TabDDPM privacy result is implied.

## Proposed LLM summary-only generator

The collaborator-proposed LLM extension fits the access setting only if the API receives **the public Summary Card and nothing else**. Raw learner rows, IDs, split membership, held-out data, suppressed-cell details, evaluator-only diagnostics, and test metrics must never be sent.

Two architectures are possible:

1. **Direct rows:** ask the API to emit synthetic records in JSON chunks. This is simple, but output cost grows with rows × columns, cross-chunk consistency is weak, and exact schema/support constraints are hard to enforce.
2. **LLM plan + local sampling (recommended):** ask the API for a small, strictly validated generation plan that may only reference released tables and moments. A deterministic local executor then generates the full cohort.

`LLM-Plan` is the recommended main method because it is auditable, cheaper, and reproducible. The response is a non-executable JSON DSL with `additionalProperties=false`; it may select released constraints, conditioning order, fallbacks, and allowed repair rules, but may not invent empirical counts or moments. Field names and category labels should be pseudonymized so the model cannot exploit memorized UCI/OULAD semantics.

Every call must record provider/model snapshot, API version, prompt and card hashes, decoding parameters, response ID, retries, tokens, latency, and cost. Responses are cached and evaluated without another call. Invalid responses remain explicit failures rather than being manually repaired or selected using test performance.

The LLM method has no results yet. Its proposed contract and evaluation gate are documented in [docs/LLM_SUMMARY_GENERATOR.md](docs/LLM_SUMMARY_GENERATOR.md).

## Installation

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Optional GPU raw-access references:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-oracles.txt
.venv\Scripts\python.exe -m pip install --no-deps synthyverse==0.2.6
```

Synthyverse is installed with `--no-deps` because its unrelated `xgb-diffusion` dependency is unavailable in the current Windows environment. The project requirements already provide the packages required by the TabDDPM path.

## Running and auditing

Quick smoke test:

```powershell
.venv\Scripts\python.exe run_experiment.py `
  --dataset toy `
  --summary_levels S1 S2 S3 S4 `
  --methods independent outcome_conditioned ipf summit `
  --model logistic `
  --seeds 0 `
  --output_dir outputs/toy_smoke `
  --make_plots
```

Local GPU runner:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_main_local.ps1 `
  -Python ".venv\Scripts\python.exe"
```

The corresponding Slurm runner is `scripts/run_main_uci_oulad_mooc.sbatch`.
Those are the full recomputation runners: they write a fresh isolated run under
`outputs/.main.incomplete`, verify numerical-reference parity before the
expensive raw-reference phases, rebuild paper outputs, and apply the full
strict audit. Only a complete audited full run is published; failed staging is
never appended to the current result.

Audit the currently published six-phase compact-S4 privacy artifact:

```powershell
.venv\Scripts\python.exe -B scripts/audit_clean_run.py outputs/main --privacy-only --oracle-epochs 300
.venv\Scripts\python.exe -m pytest -q
```

For a fresh six-phase staging run, publish only after that audit succeeds:

```powershell
.venv\Scripts\python.exe scripts/manage_main_output.py publish --privacy-only
```

This mode requires the three summary grids and three raw-reference privacy
phases while rejecting TabDDPM or paper directories. The default publish mode
continues to require the complete full matrix.

After the separate TabDDPM phases have been recomputed, rebuild and audit a
full paper root with:

```powershell
.venv\Scripts\python.exe scripts/build_paper_outputs.py --root outputs/.main.incomplete
.venv\Scripts\python.exe -B scripts/audit_clean_run.py outputs/.main.incomplete --oracle-epochs 300
```

Summary phases store one canonical public card per dataset instance, seed, and
level. Raw-reference phases verify those cards and store hash manifests rather
than duplicate card files. The paper builder writes aggregate main tables,
figures, and supplemental analysis under `<run-root>/paper`.

## Paper-final gate

1. Person-group-disjoint splits for UCI, OULAD, and MOOC, with zero group overlap.
2. The same OULAD learner assignment at weeks 4, 8, and 12.
3. Separate recorded `split_seed` and `synthesis_seed` fields, even if the first final design pairs them one-to-one.
4. A prespecified primary utility metric and sufficiency threshold.
5. Fresh Summary Cards and results for every summary-only and raw-access method in isolated staging before canonical publication.
6. Zero hard audit failures; coverage warnings reported rather than silently discarded.
