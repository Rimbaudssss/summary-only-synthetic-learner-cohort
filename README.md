# Aggregate-Only Predictive Learning Analytics Prototyping

SUMMIT-LA studies a data-release question rather than proposing a general-purpose
synthetic-data generator:

> When an institution cannot share learner-level records, what can an external
> predictive-LA collaborator still prototype, and which aggregate learner
> information does each development activity require?

The institution converts its training cohort into a fixed Summary Card.
Summary-only methods receive that Card and never receive learner rows. Every
synthetic cohort trains the same downstream learner set and is evaluated on the
paired real, held-out, learner-disjoint test cohort (TSTR).

The paper's primary contribution is an information-to-capability frontier:
cohort/interface execution, learner-risk discrimination, capacity-constrained
prioritization, selection among prespecified pipelines, and selected
group/support diagnostics require different aggregate information. SUMMIT-LA
is the deterministic reference compiler that makes this boundary executable;
it is not positioned as a general synthetic-generator leaderboard. Protected
evaluation, recalibration, governance, and deployment decisions remain
institutional.

## Current experiment contract

- datasets: UCI Student Performance, one prospective OULAD day-56 landmark,
  and one fixed 50,000-row HarvardX day-28 disengagement task;
- prespecified replicate seeds: `0`, `1`, and `2`; each replicate creates
  separate named split and synthesis random streams, with no shared mutable RNG
  state and no second hand-written seed list;
- split rule: learner-disjoint, so one learner cannot occur in both train and
  test through another subject, course, or presentation;
- synthetic size: exactly the corresponding real training-cohort size;
- downstream learners: balanced logistic regression, a two-layer MLP, and
  LightGBM, with identical feature preprocessing within a split; results retain
  each learner and also report their unweighted macro-average;
- main release rule: `min_cell=10`;
- OULAD: week 8 only, restricted to learners registered and still enrolled at
  day 56; the target is later Fail/Withdrawn;
- MOOC: registration-time predictors only; the target is no interaction after
  registration day 28. Certification, grade, and full-course activity totals
  are excluded.

The canonical result root is [`outputs/main`](outputs/main). It is published
only after all nine phases, generated tables/figures, Card references, split
fingerprints, privacy rows, and natural keys pass the strict audit.

## Model and access structure

```mermaid
flowchart LR
    R[Institutional training rows] --> C[Disclosure-aware Summary Card]
    C --> I[Independent]
    C --> Y[Y-conditioned]
    C --> P[Bounded IPF]
    C --> S[Suppression-aware SUMMIT-LA]
    C --> L[ChatGPT / DeepSeek / Grok]
    R --> G[CTGAN / TVAE / TabDDPM]
    R --> RR[Real-data training]
    I --> X[Synthetic training cohort]
    Y --> X
    P --> X
    S --> X
    L --> X
    G --> X
    X --> M[LR / MLP / LightGBM]
    RR --> M
    M --> T[Real learner-disjoint test cohort]
```

All local compilers and the three LLM generators are access-matched
summary-only methods. Real, CTGAN, TVAE, and TabDDPM are full-row-access
references fitted inside the institution; they are not access-matched competitors.

## Nested Summary Cards

| Level | Released information |
|---|---|
| S1 | Outcome counts, one-way categorical marginals, and global numerical moments |
| S2 | S1 plus each categorical feature by outcome table |
| S3 | S2 plus outcome-conditioned numerical moments; each numeric feature has one global row and at most one row per outcome class |
| S4 | S3 plus selected categorical intersection by outcome tables |

Cells or numeric feature groups below `min_cell` are suppressed. This is a
disclosure-aware aggregate policy, not differential privacy.

The ablation generators use the original deterministic numeric compiler.
SUMMIT-LA first applies an adaptive sparse condition gate computed from the
same Card. For a Card with target-conditioned numeric moments and at least
`500` released examples in each target class, it then constructs a global-
numeric feature skeleton and assigns the target once through a regularized
additive joint-outcome compiler. Numeric evidence is restricted to the one to
three features selected by the gate, scaled by released class support, and
combined with the suppression-aware categorical signal. Sixteen seeded,
exact-quota assignments are scored only against released categorical counts
and selected numeric means. Cards without the required moments or support keep
the adaptive sparse sampler. The thresholds and weights are fixed globally;
no additional institutional statistic is required.

The production settings were selected once on four non-overlapping auxiliary
education datasets, with a fifth small categorical dataset reserved for stress
testing: numeric activation effect `0.60`, strong-effect threshold `0.70`,
minimum class support `500`, numeric evidence weight `4.0`, weak-mode strength
`0.75`, and at most three active numeric features. The 16 candidate assignments
and latent-anchor weight `1.0` remain fixed compiler settings rather than tuned
dimensions. The frozen design and locked configuration are recorded in
[`tests/education_domain_calibration`](tests/education_domain_calibration) and
[`locked_config.json`](tests/education_domain_calibration/results/locked_config.json).

## Maintained methods

| Method | Access | Role/configuration |
|---|---|---|
| Independent | Summary Card | Independent sampling from released one-way information |
| Y-conditioned | Summary Card | Released feature distributions conditional on outcome |
| IPF | Summary Card | Bounded maximum-entropy categorical joint over released constraints |
| Conditional moments | Summary Card | Original bounded IPF plus the most specific permitted numeric moments |
| Censored entropy | Summary Card | Suppression-aware categorical ablation with global numeric moments |
| SUMMIT-LA | Summary Card | Suppression-aware bounded IPF plus support-gated additive joint-outcome compilation |
| S3 joint compiler, numeric evidence off | Summary Card | Controlled attribution condition on OULAD/MOOC: identical S3 Card and compiler, with both numeric scoring and numeric candidate-selection loss disabled |
| Real | Learner rows | Direct-training reference |
| CTGAN | Learner rows | SDV reference, 300 epochs, batch 500 |
| TVAE | Learner rows | SDV reference, 300 epochs, batch 128 on UCI and 500 otherwise |
| TabDDPM | Learner rows | Synthyverse 0.2.6, 5,000 updates, batch 1,024, 1,000 diffusion steps |
| ChatGPT / DeepSeek / Grok | Summary Card | Three external S4 generators; all 27 supplied CSVs must pass validation |

The LLM prompts, exact row/label quotas, naming rules, manifests, repair policy,
and three-seed design are in [`LLM/README.md`](LLM/README.md). LLM output files
belong under [`LLM/synthetic_data`](LLM/synthetic_data).

## Results

Exact results are generated from the retained three-seed phase CSVs; the README
does not duplicate hand-copied point estimates that can become stale after a
rerun. Use these canonical tables:

- [dataset/task and Real reference summary](outputs/main/paper/main_tables/table_01_dataset_task_summary.csv);
- [all summary-method/level metrics](outputs/main/paper/main_tables/table_02_main_results_by_method_level.csv);
- [SUMMIT release frontier](outputs/main/paper/main_tables/table_03_summit_release_frontier.csv);
- [S4 Real/SUMMIT/LLM/raw-reference comparison](outputs/main/paper/main_tables/table_04_raw_oracle_tstr.csv);
- [exact empirical privacy metrics](outputs/main/paper/main_tables/table_05_exact_privacy_metrics.csv);
- [per-downstream-model robustness](outputs/main/paper/main_tables/table_06_downstream_model_robustness.csv);
- [runtime and provenance-aware timing metrics](outputs/main/paper/main_tables/table_07_runtime_metrics.csv);
- [all seed-level analysis rows](outputs/main/paper/supp_tables/supp_table_01_all_analysis_rows.csv).

Two decision-facing experiments consume the canonical SUMMIT-LA cohorts
without modifying `outputs/main`: [capacity-constrained alert-list
overlap](tests/alert_list_overlap/results/alert_overlap_macro_summary.csv) and
[synthetic-only pipeline-selection transfer](tests/pipeline_selection_transfer/results/selection_summary.csv).

Means and confidence intervals use the three learner-disjoint replicates as the
independent units. Generator rows and repeated API calls are not independent
statistical units.

## Metric taxonomy

| Category | Metrics | Interpretation |
|---|---|---|
| Predictive utility | AUROC, AUPRC, balanced accuracy, macro-F1, recall, precision | Primary TSTR evidence; AUROC is the main candidate |
| Intervention ranking | recall/precision at top 10% and 20%, utility ratios versus Real | Operational early-warning evidence |
| Calibration | Brier score, expected calibration error | Secondary prototype diagnostic |
| Categorical fidelity | released-cell normalized L1, MAE, maximum error, released-mass coverage | Released-constraint fidelity |
| Numerical fidelity | mean/std/missingness errors, scaled mean error, moment coverage | Must report error and coverage together |
| Dashboard fidelity | group-risk MAE/max error, Spearman/Kendall, top-group overlap, rank coverage | Supporting group-risk diagnostic |
| Fairness fidelity | FNR/TPR/FPR gaps, worst-group recall, group ECE, rank/gap error and coverage | Exploratory diagnostic, not fairness certification |
| Disclosure/support | released minimum cell, suppression, low-support/unsupported combinations, distinct-profile ratios | Policy/support diagnostics, not identity leakage rates |
| Empirical privacy | train/test exact match and reproduction, DCR, NNDR, learned neighbor/Card MIA; controlled inference/linkage/singling out; empirical low-FPR MIA | Appendix stress tests with controls and coverage, not a formal guarantee |
| Validity | target support/rate, invalid targets, observed group counts and coverage | Mandatory context for all comparisons |
| Development decisions | alert-list overlap/Jaccard/excess overlap; pipeline rank correlation, selection regret, top-3 agreement | Whether the sandbox transfers intervention queues and pipeline choices |
| Runtime | acquisition, serialization, fidelity, privacy, downstream, and total seconds with runtime scope | Separates locally generated, cached, and externally supplied cohorts |

Exact empirical privacy is computed at S4 for every retained synthetic method,
including SUMMIT-LA, all three LLM generators, CTGAN, TVAE, and TabDDPM.
SUMMIT-LA S3 is additionally evaluated on its own saved artifacts with the same
frozen protocols and learner pools; publication views include both tiers.

The [artifact-only privacy extension](docs/PRIVACY_EVALUATION.md) reuses all
108 saved cohorts without generator retraining. Its
[controlled attack results](outputs/main/privacy_attacks/attack_metrics.csv)
report member/control success, baselines, query coverage, and empirical 1%/5%
FPR operating points. Figure S3 includes full-data train/test controls;
Figures S5/S6 and Table S6 report the additional attacks. The term
`learned_neighbor_mia` replaces the misleading neural-white-box label.

[Figure S8](paper/lak2027/draft/figures/supp_fig_08_summary_attacks.pdf) separately
evaluates Gaussian LR (ACSAC 2020), ZK-MIA (PoPETs 2024), and linear
reconstruction (USENIX Security 2024) on all three datasets × S1–S4 × three seeds.
[Results and protocol](outputs/main/summary_attacks/README.md) include all 36
Card designs and a single consolidated Table S9. The membership attacks use
existing Cards; reconstruction uses paired randomized-secret challenges under
the same publisher. ZK creates attack-local synthetic references without real
auxiliary records; reconstruction assumes known nonsecret cohort rows. No
benchmark synthetic data or generator weights are used. Metrics and threat
models are explicitly separated; near-chance results do not certify privacy.

## Important limitations

- Three paired runs support a descriptive stability analysis, not a high-power
  confirmatory claim. Public replicate seeds are `0, 1, 2`; each deterministically
  defines a learner-disjoint split and an independent named synthesis stream.
  The design is paired, not a crossed variance-components experiment.
- OULAD is one cumulative week-8 snapshot; there is no cross-horizon trajectory
  claim and the unchanged Card publishes no cross-feature correlation matrix.
- The pooled UCI files lack a universal person ID. Cross-subject grouping uses
  the documented 13-attribute linkage key and inherits that rule's limitations.
- The HarvardX release has no event-level log. Its day-28 outcome uses the last
  interaction date and a course-wise observable-recording endpoint; this is a
  registration-time disengagement task, not a weekly behavioral prefix or a
  certificate prediction task.
- CTGAN, TVAE, and TabDDPM are fixed untuned references, not claims about each
  family's best attainable performance.
- Minimum-cell suppression and empirical privacy attacks do not provide a
  differential-privacy guarantee.

## Reproduction and verification

Run the full three-seed experiment using saved CTGAN/TVAE cohorts with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_main_local.ps1
```

If those raw-oracle cohorts were not previously saved, their downstream models
cannot be re-evaluated. Explicitly authorize their one-time regeneration with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_main_local.ps1 -RetrainRawOracles
```

Audit an already assembled canonical root with:

```powershell
python -B scripts/audit_multimodel_run.py outputs/main
```

After the canonical main audit passes, refresh and atomically publish the two
decision-facing experiments with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_development_refresh.ps1
```

This command retains the previous supplemental result directories and does not
rebuild or edit the manuscript.

Result directories contain aggregate experiment/evaluation tables, the 36
preserved compact Summary Cards, verified Card-reference manifests, saved
synthetic cohorts for reproducible downstream re-evaluation, and paper artifacts.
They do not contain raw learner records.
