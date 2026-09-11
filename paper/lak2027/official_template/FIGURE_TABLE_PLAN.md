# LAK 2027 figure and table contract

## Current scope

The publication bundle contains **six main figures, six supplementary figures,
six main tables and nine supplementary tables**. Main Figure 6 retains direct
Summary Card attacks and now includes all three attacks. Synthetic-artifact
disclosure results use tables; the DOMIAS supplementary figure is retired,
while its complete measurements remain in Supplementary Table S8.

This presentation revision reuses frozen results. It does not rerun or repair
attacks, refit generators, modify Cards, or change datasets and replicate seeds
0/1/2. Including ZK-MIA in the main figure does not imply that its outstanding
implementation-review limitations have been resolved.

SUMMIT is a synthesis-method contribution alongside a controlled assessment of
summary content, reconstruction choices and empirical disclosure risk:

1. RQ1: how does Card information affect prediction and model selection?
2. RQ2: with the same Card, how do reconstruction choices affect released-
   statistic agreement and protected-real-holdout utility?
3. RQ3: which empirical disclosure risks arise under specified attacks?

Risk prioritization and group diagnostics remain supporting checks. Neither
complete joint-distribution recovery nor formal privacy is established. Use
SUMMIT as the display name and preserve historical artifact/internal keys.

## Main figures

| Figure | Stem | Role |
|---|---|---|
| 1 | `fig_01_governed_workflow` | Institutional/external work allocation and SUMMIT construction |
| 2 | `fig_02_information_capability_frontier` | S1-S4 prediction and synthetic-only pipeline selection |
| 3 | `fig_03_fidelity_utility` | Same-S4-Card numeric agreement versus predictive transfer |
| 4 | `fig_04_numeric_evidence_attribution` | Fixed S3 Card and compiler, numeric evidence on/off |
| 5 | `fig_05_access_class_benchmark` | SUMMIT/LLM and contextual learner-row-trained alternatives |
| 6 | `fig_06_summary_disclosure` | All three direct-Card attacks across S1-S4 and three datasets |

Figure 1 separates institutional preparation/review/holdout from external
synthesis and development. Its compact method panel must not imply that omitted
joint statistics are supplied or Card construction has zero cost.

Figure 2 uses two rows by three datasets: macro TSTR AUROC and pipeline-selection
regret. Average LR/MLP/LightGBM within each replicate, then summarize three seeds.
Retained regret data have aggregate mean/SD but not individual points; never
invent seed observations. S2-to-S3 is an end-to-end contrast, not isolated
numerical-information causality.

Figure 3 fixes S4 and Card identity for six local methods and three LLM artifacts.
The x-axis uses outcome-conditioned numerical-mean error scaled by released SD,
excluding global rows; y is real-holdout macro AUROC. The documented symmetric-log
axis retains exact zero. Raw-row generators are not information-matched and do
not enter this plot. Better released-statistic fit does not necessarily improve
transfer: OULAD IPF + target moments has conditional mean error .0118 versus
SUMMIT .1544, yet AUROC .677 versus .783. This is not full joint-distribution
recovery or all-metric SUMMIT dominance.

Figure 4 holds the Card, compiler, skeleton, quota, candidate procedure and streams
fixed, disabling only numeric evidence. Show OULAD and MOOC across LR/MLP/LightGBM
with paired replicates and mean/sample SD. UCI's gate makes this control
inapplicable. Macro AUROC contrasts are approximately .645 to .785 and .721 to .737.

Figure 5 separates Card-only and learner-row-access lanes. Retain SUMMIT S3/S4,
the three S4 LLMs, CTGAN/TVAE/TabDDPM and Real. Only S4 Card methods are information-
matched. Full labels are ChatGPT (GPT-5.6 xhigh), DeepSeek (v4 pro), and Grok
(4.6 expert). These identify supplied artifacts, not controlled provider RNG or
complete API snapshot/retry provenance. Do not invent S1-S3 LLM curves.

### Figure 6: direct Card disclosure

Three attack rows by three dataset columns show S1-S4 on the horizontal axes,
with three-seed means and sample-SD whiskers.
Include **all three attacks**:

- Gaussian LR: membership AUROC, auxiliary real-reference knowledge.
- ZK-MIA: membership AUROC, Card-derived shadows without auxiliary real rows.
- Linear reconstruction: paired-secret accuracy, known nonsecret cohort rows
  and known target membership.

Use explicit units: .5 membership-AUROC chance and 50% paired-secret accuracy.
Attack names belong in row labels; citations and threat assumptions belong in
captions/methods. Use distinct row units rather than a shared attack-success
axis. No overall privacy score is formed.

ZK-MIA has a visible dagger: OUT-only variance screening has a constructed-example
blind spot, and pooled candidate-specific scores on one release differ from
source per-target repeated-release AUROC. No affected coordinate in the bounded
first-shadow check does not repair the general path or prove attack adequacy.
Its earlier omission was a presentation decision, not missing experimental data;
the updated figure restores it with limitations visible.

Reconstruction uses 16 learner-distinct targets per seed in both secret worlds,
not 1,152 independent learners. Temporary challenge releases leave the 36 primary
Cards unchanged. Sparse constraints and finite targets limit attack power.
Supplementary Table S9 retains all low-FPR results and protocol details.

## Main tables

| Table | Stem | Content |
|---|---|---|
| 1 | `table_01_release_contract` | Exact information increments, suppression and footprint |
| 2 | `table_02_task_contracts` | Eligibility, landmark, target, predictors, split and sample sizes |
| 3 | `table_03_headline_results` | Information-to-capability numerical anchors |
| 4 | `table_04_access_benchmark` | Predictive results including full-label LLMs |
| 5 | `table_05_runtime` | Scoped compilation or fit-plus-synthesis time |
| 6 | `table_06_synthetic_disclosure` | All eight configurations and primary artifact-attack endpoints |

### Table 6: comprehensive cross-task synthetic-artifact attacks

One eight-method block contains SUMMIT S3/S4, all three full-label LLMs and
CTGAN/TVAE/TabDDPM. Eight endpoint columns report mean with sample SD below:

1. DOMIAS-paired DCR membership AUROC.
2. Controlled learned MIA AUROC (neighbor + Card-count features, supervised
   five-fold learner-disjoint membership CV, not model weights).
3. DOMIAS-KDE membership AUROC.
4. DOMIAS TPR at empirical FPR no greater than 1%.
5. Outcome-inference training-minus-control excess (pp).
6. Protected-attribute inference excess (pp).
7. Linkage excess (pp).
8. Singling-out excess (pp), conditional on constructed queries.

For each method, endpoint and seed, average the three datasets equally; then
report the mean and sample SD of these three replicate macros. Do not weight
by cohort or attack-pool size, pool ROC candidates, treat nine dataset/seed
cells as nine independent replicates, or combine unlike endpoints into one score.

Learner pools are matched across methods **within each attack**, not across
different protocols. DOMIAS and its paired DCR use a disjoint auxiliary real
reference and 100 candidates/class in UCI; controlled learned MIA uses 199/class.
Other tasks use 1,000/class. Learned MIA additionally requires known membership
labels for its CV protocol and released Card counts; it is not artifact-only.
No displayed membership attack observes weights, and knowledge requirements
must not be described as identical between different attacks.
The low-FPR point is descriptive, not population-calibrated; UCI has only 100
DOMIAS controls. Retain signed excess and attack-specific baselines.

Singling-out rates condition on successfully constructed queries. TVAE mean
construction coverage is 95.82%, with a minimum of 69.2% in one dataset/seed;
other displayed methods have full coverage. Put this caveat visibly in the
table note, not only in an unavailable raw audit.

Supplementary Tables S3/S6/S8 retain dataset-specific records, attacks, controls,
DOMIAS and paired-DCR detail. They are essential because macro means can conceal
heterogeneity: keep the UCI TabDDPM disclosure example in Results. S7 retains
separate weight-access/refitted-target attacks, not zero-filled entries for
SUMMIT or API LLMs. No baseline/primary method is deleted or S1/S2 artifact score
invented. Local algorithm ablations do not enter privacy comparisons.

The main table uses readable 9-point means and 8-point SD on separate lines,
without shrinking a wide matrix with a resizebox. Keep it within Results when
normal float placement permits, avoiding half-empty forced pages.

### Runtime interpretation

SUMMIT timing starts after Card construction; row-model timing includes fitting
and synthesis. Neither comparison establishes total institutional cost savings.
Preparation/review is unmeasured, not free. LLM provider time is N.R., never zero
or cached-file loading.

## Supplementary figures: nonprivacy evidence

| Figure | Stem | Content |
|---|---|---|
| S1 | `supp_fig_01_full_capability_trajectories` | Full capacity/group trajectories |
| S2 | `supp_fig_02_intersection_cost_benefit` | S3-to-S4 subgroup/support gains and release footprint |
| S3 | `supp_fig_03_alert_list_agreement` | Queue overlap at fixed capacity |
| S4 | `supp_fig_04_compiler_mechanism_check` | Same-S4-Card method-by-architecture AUROC |
| S5 | `supp_fig_05_capacity_prioritization` | Recall@10%/20% relative to Real |
| S6 | `supp_fig_06_fidelity_breakdown` | Count/numeric fidelity, coverage and released-key mass |

Supplementary Tables S1-S9 retain numbering. Privacy detail is in S3
(records/learned MIA), S6 (controlled artifact attacks), S7 (model-internal MIA),
S8 (DOMIAS and paired DCR), and S9 (direct-Card attacks). The retained Card
Figure 6 is distinct from synthetic-artifact tables; no separate DOMIAS figure
is generated. All attack protocols and data remain.

## Build, style and provenance

- Generate code-native vector PDF, high-resolution PNG and same-stem caption TXT.
  No explanatory gray footer belongs inside an artwork.
- Manuscript and supplement LaTeX captions are authoritative; registry and all
  cross-references must follow supplementary renumbering.
- Tables retain readable normal type, spacing and explicit units. Do not shrink
  an over-wide matrix into unreadable type with a resizebox.
- Three seeds provide descriptive mean/sample SD, not significance, non-inferiority
  or privacy guarantees. Distinguish all attack objects and auxiliary knowledge.
- Preserve the revised three-attack Card Figure 6. Delete obsolete generated
  synthetic-artifact privacy graphics, not source scores, metrics or audits.
  Regeneration must not recreate the retired DOMIAS figure.
- Sources include `outputs/main/paper/`, `outputs/main/privacy_attacks/`,
  `outputs/main/privacy_s3/`, `outputs/main/domias_attacks/`,
  `outputs/main/summary_attacks/`, and retained figure/table CSV exports.
- `docs/SUMMARY_ATTACK_REVIEW.md` records unresolved limitations. Numerical
  replay and source-paper equivalence are separate assertions.

The earlier target is 14 total main-paper pages. Preserve readable tables,
Methods and substantive Results before trimming relevant evidence or expanding
Discussion. Page count, references and table layout must be verified in the PDF.
