# LAK 2027 paper draft

Anonymous Research Track draft using the retained official Journal of Learning
Analytics (JLA) LaTeX template. The archive was verified on 2026-08-29; SHA-256:
`5BE86A781140AAEA6FD48903B95A659ED886EA0AE82272BDA979582E542A185C`.

## Submission format and narrative

Recorded LAK 2027 guidance specifies JLA format, double-blind review and 10-14
pages including references and Notes for Practice. Confirm current guidance and
compiled page count before submission:

- <https://www.solaresearch.org/events/lak/lak27/submission-guidelines/>
- <https://www.solaresearch.org/events/lak/lak27/general-call/>
- <https://learning-analytics.info/index.php/JLA/libraryFiles/downloadPublic/27>

SUMMIT is a synthesis-method contribution with a controlled assessment of:

1. S1-S4 information for prediction and synthetic-only model selection.
2. Same-Card reconstruction choices for released-statistic fit and real utility.
3. Disclosure risk under specified Card and synthetic-artifact attacks.

Capacity ranking and group diagnostics support these questions. Neither Cards
nor SUMMIT supply a formal privacy guarantee; constraint agreement does not
establish complete joint-distribution recovery.

## Publication bundle

**Six main figures, six supplementary figures, six main tables and nine
supplementary tables.** Main Figure 6 is retained and now shows all three
direct-Card attacks. Synthetic-artifact results use tables: the separate
DOMIAS Figure S7 is retired, not its measurements or methods.

| Main figure | Stem |
|---|---|
| 1 | `fig_01_governed_workflow` |
| 2 | `fig_02_information_capability_frontier` |
| 3 | `fig_03_fidelity_utility` |
| 4 | `fig_04_numeric_evidence_attribution` |
| 5 | `fig_05_access_class_benchmark` |
| 6 | `fig_06_summary_disclosure` |

| Supplementary figure | Stem |
|---|---|
| S1 | `supp_fig_01_full_capability_trajectories` |
| S2 | `supp_fig_02_intersection_cost_benefit` |
| S3 | `supp_fig_03_alert_list_agreement` |
| S4 | `supp_fig_04_compiler_mechanism_check` |
| S5 | `supp_fig_05_capacity_prioritization` |
| S6 | `supp_fig_06_fidelity_breakdown` |

Each retained figure has vector PDF, high-resolution PNG and same-stem UTF-8
caption TXT. LaTeX captions in manuscript/supplement are authoritative. The build
resolves macros and references into caption sidecars. Artwork contains no
explanatory gray footer paragraphs; axes, legends and panel labels remain.

Main Tables 1-5 retain release/task contracts, headline and access-aware
predictive results, and scoped runtime. **Figure 6** shows all three direct-
Card attacks across all datasets and S1-S4, including visibly caveated ZK-MIA.
**Table 6** is the comprehensive main disclosure table: one eight-method block
reports DOMIAS-paired DCR, controlled learned MIA and DOMIAS AUROC, DOMIAS TPR
at empirical FPR <=1%, and outcome/protected-inference, linkage and singling-out
excess. Each endpoint first averages UCI/OULAD/MOOC equally within a seed, then
reports the mean and sample SD of the three seed macros. This is not pooled
candidate ROC, nine independent replicates or an arbitrary overall privacy score.

Supplementary Tables S3/S6/S7/S8/S9 retain records and learned MIA, full controlled
attacks, neural model-internal MIA, full DOMIAS/paired DCR, and all Card attacks.
Removing the separate DOMIAS graphic does not remove methods or attack results.

## Files and provenance

- `manuscript.tex`, `references.bib`, `manuscript.pdf`: main paper.
- `supplement.tex`, `../draft/figures/supplement.pdf`: supplement.
- `FIGURE_TABLE_PLAN.md`: current publication contract and interpretation rules.
- `../draft/figures/`, `../draft/tables/`: publication assets/fragments.
- `../figure_data/`, `../table_data/`: compact numerical provenance.

Replicates 0/1/2 pair the group-disjoint split, Card, synthetic artifact and
holdout; named streams separate random operations. This presentation revision
does not retrain generators, rerun attacks or change Cards/task definitions.
Principal sources are `outputs/main/paper/`, `outputs/main/privacy_attacks/`,
`outputs/main/privacy_s3/`, `outputs/main/domias_attacks/`,
`outputs/main/summary_attacks/`, and retained decision/fidelity exports.

When original decision-experiment folders under tests are unavailable, the
figure build validates retained aggregate CSVs. Stored regret means/SDs are not
converted into invented seed observations. Figure 3 checks matching Card
provenance and isolates outcome-conditioned errors; S6 retains separate
categorical/numeric error families, coverage, missingness and released-key mass.

LLM labels identify supplied S4 artifacts: ChatGPT (GPT-5.6 xhigh), DeepSeek
(v4 pro), and Grok (4.6 expert). Provider generation latency was not captured and
remains N.R. SUMMIT runtime excludes Card construction/review; differently scoped
model-fit timings do not establish total institutional cost savings.

## Disclosure-risk interpretation

Synthetic-artifact tables contain SUMMIT S3/S4 and six comparators (72 cohorts),
not local ablations. Learner pools are matched across methods within each
attack, not between every attack protocol. Controlled differences are signed
training-minus-control success, not formal bounds. Profile exact matching is
a support/authenticity diagnostic, not a direct leakage rate.

DOMIAS-KDE uses disjoint auxiliary real-reference learners; its paired DCR uses
the same candidates. Controlled learned MIA instead uses synthetic-neighbor and
released Card-count features with supervised five-fold learner-disjoint
membership CV. Its UCI pools have 199/class versus DOMIAS's 100/class. These
are different auxiliary-knowledge protocols, not identical-access attacks.
Empirical low-FPR points are descriptive, especially with only 100 UCI DOMIAS
controls. Singling-out success conditions on constructed queries; TVAE macro
coverage is 95.82% (minimum dataset/seed 69.2%), versus 100% for other methods.
The 27 neural internal-access refits remain distinct in Supplementary Table S7.
S6/S8 retain dataset-specific results because a macro can conceal vulnerability.

Direct-Card results include three attacks, three datasets, four tiers and three
seeds (108 blocks). Gaussian LR/ZK report membership AUROC; reconstruction
reports paired randomized-secret accuracy. Its 1,152 temporary releases do not
modify 36 primary Cards, and paired worlds for 16 targets per seed are not 1,152
independent learners.

ZK was previously excluded from the selective main figure because of methodology
limitations, not missing data. It is now restored in Figure 6 with a visible limitation note:
OUT-only variance screening has a constructed-example blind spot and fixed-
release pooled scores differ from source per-target repeated-release evaluation.
A first-shadow check with no affected coordinate in current Cards does not repair
the general path or establish attack optimality. No attack was repaired here.

See `docs/PRIVACY_EVALUATION.md`, `docs/SUMMARY_ATTACKS.md` and
`docs/SUMMARY_ATTACK_REVIEW.md`. Reproducible scores and near-chance attacks
establish neither paper-identical attack implementation nor privacy.

## Regeneration and compilation

From the repository root, regenerate the full publication bundle:

```text
python scripts/build_lak2027_figures.py
```

Refresh the synthetic-artifact privacy tables and full Card-attack table:

```text
python -B scripts/build_privacy_supplement.py
```

The privacy-only command builds main Table 6 and supplementary Tables
S3/S6/S7/S8/S9. With `--summary-only`, it builds Table S9. Main Figure 6 is
built by the complete figure command. These presentation commands do not rerun
attacks, fit generators or regenerate the retired DOMIAS figure.

Compile the main manuscript with pdflatex, bibtex, then two pdflatex passes
from this directory. Use a separate ignored build directory and a unique job
name to prevent stale auxiliary output. The supplement uses two pdflatex
passes; its final snapshot is `../draft/figures/supplement.pdf`.

The current main paper is 14 pages including references; the supplement is 21
pages with verified S1-S9 table numbering. Comprehensive Table 6 appears on
page 12 within Results, before Discussion. It uses 9-point means with 8-point
SD below, not a resizebox. Table S8 retains dataset-specific DOMIAS results on
supplement page 20. Final compilation reports no overfull boxes or unresolved
references. Recheck these properties after future changes; never meet a target
by shrinking unreadable type or deleting required attacks.
