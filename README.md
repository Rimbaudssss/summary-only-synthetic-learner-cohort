# SUMMIT-LA: Aggregate-Only Early-Warning Prototyping

This project studies a data-release question, not a new general-purpose synthetic-data generator:

> When an institution cannot share learner-level records, can a disclosure-aware aggregate release support meaningful early-warning model prototyping, and what is the minimum information that must be released?

The institution converts its training cohort into a fixed **Summary Card**. Summary-only methods see that card and never see learner rows. Synthetic cohorts train a fixed downstream model, which is evaluated on real held-out learners (TSTR). Real-data training, CTGAN, TVAE, and TabDDPM are explicitly labeled **full-row-access references**.

Fairness, dashboard, disclosure, and empirical privacy metrics are supporting diagnostics rather than additional primary research questions.

## Status

| Component | Status |
|---|---|
| Learner-disjoint main experiment | Complete: all nine planned phases and five paired seeds |
| Canonical paper bundle | [`outputs/main/paper`](outputs/main/paper) |
| Verification | Strict audit: **0 hard failures, 28 explicit warnings**; test suite: **214 passed** |
| LLM summary-only generator | Protocol designed; not yet implemented or evaluated |

`Learner-disjoint` means that every record belonging to one real person is assigned wholly to training or wholly to test. The same person may not appear on both sides through another subject, course, or presentation.

The canonical matrix was built from fresh Summary Cards. Remaining method-specific weaknesses, such as incomplete numerical or ranking coverage, are reported outcomes rather than missing experiments.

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
| **S4** | S3 plus numerical moments conditional on outcome, protected feature × outcome, and selected intersection × outcome |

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
4. falls back through the conditioning hierarchy allowed by the selected Summary Card level.

This changes only the local generation algorithm: the institution releases no additional statistics. Named deterministic random streams and a canonical IPF constraint order make the result independent of incidental dictionary ordering.

## Learner-disjoint main results

The canonical run covers pooled UCI early prediction, OULAD weeks 4/8/12, and a fixed HarvardX MOOC 50k sample with five paired split/synthesis seeds. All 650 stored model rows and all 575 stored synthetic result rows have `evaluation_status=ok`; every synthetic cohort preserves both target classes. After phase de-duplication, the paper analysis contains 475 synthetic cells. The strict audit reports **0 hard failures and 28 explicit coverage warnings**, and the test suite reports **214 passed tests**. OULAD first averages weeks within each seed, so every family-level confidence interval has `n=5`.

### Raw-access comparison and SUMMIT-S4

Because Synthyverse 0.2.6 constructs its TabDDPM loader with `shuffle=False`, the adapter applies and records a seeded pre-fit row permutation before every fit. This prevents OULAD's source course-block ordering from becoming the fixed mini-batch order while leaving the rows, configuration, and five-seed protocol unchanged.

Mean AUROC with normal-approximation 95% confidence intervals:

| Dataset family | Real | SUMMIT-S4 | CTGAN | TVAE | TabDDPM |
|---|---:|---:|---:|---:|---:|
| UCI | .773 ± .017 | .730 ± .013 | .498 ± .101 | .657 ± .058 | .702 ± .059 |
| OULAD | .868 ± .002 | .813 ± .003 | .834 ± .005 | .830 ± .006 | .853 ± .003 |
| MOOC | .992 ± .0005 | .989 ± .001 | .985 ± .002 | .985 ± .005 | .958 ± .022 |

SUMMIT-S4 is the strongest synthetic method by mean AUROC on UCI and MOOC. OULAD shows the largest remaining access gap: SUMMIT-S4 reaches .813, while the full-row-access CTGAN, TVAE, and TabDDPM references reach .834, .830, and .853. SUMMIT-S4 nevertheless reaches a top-10% recall ratio of 1.005 relative to Real on OULAD. MOOC has about 98.1% positives, so its AUPRC and top-10 recall are nearly saturated; AUROC is the more informative comparison there. These are fixed-configuration access references, not claims that one generator family is universally superior.

### Release-level evidence

Mean SUMMIT-LA AUROC across nested cards:

| Dataset family | S1 | S2 | S3 | S4 |
|---|---:|---:|---:|---:|
| UCI | .530 | .644 | .691 | .730 |
| OULAD | .494 | .656 | .657 | .813 |
| MOOC | .432 | .747 | .757 | .989 |

S1 is near chance or unstable, S2 supplies a substantial categorical signal, S3 adds little consistently, and S4 supplies the largest predictive recovery. S4 is therefore the strongest observed release tier, but a formal claim that it is the *minimum sufficient* tier still requires the utility threshold in RQ2 to be fixed independently rather than chosen from these test results.

Coverage warnings remain part of the result. Summary-only numerical coverage is at least 99.899%. TVAE numerical coverage is 91.1% on UCI, 68.3–70.7% across OULAD weeks, and 67.2% on MOOC; its OULAD dashboard-rank coverage is 87.5–92.5%. TabDDPM numerical coverage is 100% on UCI, 99.735–100% across OULAD weeks, and 99.797% on MOOC. One logical UCI S4 SUMMIT comparison has tied group FNRs in 1/40 subgroup rankings, making Spearman correlation mathematically undefined; it appears in two stored phases, has 97.5% rank coverage, and is not imputed.

Main artifacts:

- [raw-access TSTR table](outputs/main/paper/main_tables/table_04_raw_oracle_tstr.csv);
- [method × release-level table](outputs/main/paper/main_tables/table_02_main_results_by_method_level.csv);
- [all analysis rows](outputs/main/paper/supp_tables/supp_table_01_all_analysis_rows.csv);
- [main figures](outputs/main/paper/main_figures).

The CSVs under `paper/supp_tables`, including files named `raw_*`, contain experiment-level or group-level aggregate metric rows. They do **not** contain raw learner records. For collaborator sharing, use the paper bundle rather than the phase `run_config.json` files, which retain machine-local execution provenance.

### Limitations that constrain the claims

- Five paired seeds support an initial stability assessment, but `split_seed` and `synthesis_seed` are recorded separately while taking the same value. The experiment therefore does not independently decompose split variance from generator variance.
- OULAD is evaluated at three early-warning horizons using horizon-specific aggregate features. The unchanged Summary Card does not release cross-feature correlations or within-learner temporal autocorrelation, so the generator cannot claim to reproduce longitudinal trajectories that are absent from the card.
- The pooled UCI files do not provide one universal person identifier. Cross-subject grouping uses the dataset's documented 13-attribute match key and therefore inherits the limitations of that linkage rule.
- The minimum-cell and coarsening policy is disclosure-aware but not differential privacy; the empirical attacks are stress tests, not a formal privacy guarantee.
- CTGAN, TVAE, and TabDDPM use fixed, untuned reference configurations. Their results measure the selected full-row-access reference runs, not each model family's best attainable performance.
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

The summary-only methods, CTGAN, and TVAE have exact empirical privacy diagnostics. TabDDPM was utility-only, so its privacy cells are unmeasured rather than zero.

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

The corresponding Slurm runner is `scripts/run_main_uci_oulad_mooc.sbatch`. Both runners write a fresh isolated run under `outputs/.main.incomplete`, verify numerical-reference parity before starting the expensive raw-reference phases, rebuild paper outputs, and apply the final strict audit. Only a complete audited run is published as `outputs/main`; an existing canonical result is left untouched if any phase fails, and an incomplete directory is never reused or appended.

Rebuild and audit an existing result root:

```powershell
.venv\Scripts\python.exe scripts/build_paper_outputs.py --root outputs/main
.venv\Scripts\python.exe -B scripts/audit_clean_run.py outputs/main --oracle-epochs 300
.venv\Scripts\python.exe -m pytest -q
```

Each phase writes `run_config.json`, public cards, optional synthetic samples, and raw metric tables. The paper builder writes main tables/figures and supplemental analysis under `<run-root>/paper`.

## Paper-final gate

1. Person-group-disjoint splits for UCI, OULAD, and MOOC, with zero group overlap.
2. The same OULAD learner assignment at weeks 4, 8, and 12.
3. Separate recorded `split_seed` and `synthesis_seed` fields, even if the first final design pairs them one-to-one.
4. A prespecified primary utility metric and sufficiency threshold.
5. Fresh Summary Cards and results for every summary-only and raw-access method in isolated staging before canonical publication.
6. Zero hard audit failures; coverage warnings reported rather than silently discarded.
