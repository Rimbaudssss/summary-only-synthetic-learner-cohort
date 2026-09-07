# LAK 2027 figure and table system

## Implemented narrative hierarchy

The manuscript is organized around one question: when learner rows
cannot cross the institutional boundary, which aggregate information is useful
for which early-warning prototyping purpose? The answer is explicitly
**purpose- and task-signal-dependent**. No Summary Card tier is defined or
claimed to be universally sufficient.

Every main-text visual follows this order:

1. define the access and evaluation contract;
2. show the S1--S4 frontier for three prototyping capabilities;
3. isolate the S3-to-S4 group-error/low-support-combination diagnostic benefit
   and release-entry cost;
4. contextualize alternative Summary-Card and learner-row construction routes
   while preserving their access classes.

SUMMIT-LA is an executable reference compiler for studying the release
contract, not the paper's primary algorithmic claim and not a general-purpose
generator winner. Real-trained models remain the institutional reference.
CTGAN, TVAE, TabDDPM, and bound LLM artifacts enter one access-aware main
comparison. They qualify the boundary rather than define a generator
leaderboard; full privacy, fidelity, and mechanism detail remains
supplementary.

## Main-text figures: exactly five

| Order | File | Question answered | Required content | Audited source |
|---|---|---|---|---|
| 1 | `fig_01_governed_workflow.pdf` | What crosses the institutional boundary, and where are fitting, selection, and protected evaluation performed? | Institution/external sandbox access diagram; Summary Card only crosses the boundary; learner-disjoint Real holdout remains institutional | Study protocol; task metadata; `fig_01_workflow_contract.csv` |
| 2 | `fig_02_information_capability_frontier.pdf` | As S1--S4 information is released, what happens to prediction, capacity-constrained prioritization, and pipeline choice? | Three aligned panels: model-macro TSTR AUROC; Recall@10% divided by paired Real; AUROC selection regret | `raw_model_metrics.csv`; `table_03_summit_release_frontier.csv`; `tests/pipeline_selection_transfer/results/selection_summary.csv` |
| 3 | `fig_03_intersection_cost_benefit.pdf` | After S3 is available, what does S4 add for group-error and low-support-combination diagnostics, and what extra release burden does it impose? | Paired S3-to-S4 FNR-gap error, low-support protected-attribute/outcome-combination exposure, and released-entry burden | `raw_fairness_metrics.csv`; `raw_disclosure_metrics.csv`; the 18 audited S3/S4 Cards |
| 4 | `fig_04_compiler_mechanism_check.pdf` | Under an identical S4 Card, does compilation rule matter, and why do naive approaches collapse for flexible non-linear pipelines? | Same-S4-card local compiler matrix across LR, MLP, and LightGBM, diagnosing synthetic separability artifacts | `raw_model_metrics.csv`; `fig_04_compiler_mechanism_check.csv` |
| 5 | `fig_05_access_class_benchmark.pdf` | Can the same released Card support more than one construction route, and how does that context differ from learner-row methods? | SUMMIT-LA S3/S4, three bound LLM artifacts, CTGAN, TVAE, TabDDPM, and Real training in visually separate access lanes | `raw_model_metrics.csv`; `table_04_raw_oracle_tstr.csv`; bound LLM artifacts |

### Figure 1: access contract

The figure distinguishes institutional rows, released aggregates, external
synthetic cohorts, external development, and the protected Real holdout. It
must not visually place raw-row baselines in the same access lane as
summary-only methods. The figure defines governance and evaluation, not a
performance result.

### Figure 2: the three-capability hero

This is the primary results figure. All three panels use S1--S4 on the x-axis
and the same three dataset encodings:

- Panel A: AUROC, first macro-averaged over LR, MLP, and LightGBM within each
  replicate and then summarized over seeds 0/1/2.
- Panel B: Recall@10% relative to the paired Real-trained model, using the same
  model-within-replicate macro rule. Recall@20% is supplementary.
- Panel C: selection regret from the 12-pipeline frozen experiment; lower is
  better and the `.01` practical-loss guide remains visible.

This figure carries the main empirical claim: different information increments
support different development purposes, and the transition depends on the
task's available signal. It must not label S1--S4 themselves as "useless",
"predictive", or "sufficient". Per-model curves, rank correlations, and
top-three agreement move to the supplement.

### Figure 3: S3-to-S4 diagnostic cost-benefit

The comparison is strictly paired within dataset and replicate:

- FNR-gap error is an exploratory audit-prototyping error; lower is better.
- Low-support-combination exposure is the share of generated rows occupying
  protected-attribute/outcome combinations that were rare or unseen in raw
  training. Lower means less exposure to such combinations; it is not a
  coverage measure or privacy guarantee.
- Entry burden is the number of released count-table cells plus
  numerical-moment records represented by the Card, counted by one
  prespecified Card parser. A numerical-moment record may contain several
  scalar statistics, so this is not a JSON scalar count, line count, or file
  size. Report either paired S3/S4 counts or the S4:S3 ratio, but keep the
  underlying counts in provenance data.

The visual should show heterogeneous changes rather than imply monotonicity.
Group-risk rank correlations and complete grouping-level results remain
supplementary. The supported statement is that S4 can improve selected
group-error and low-support-combination diagnostics at a measurable release
burden; the size and value of that change are task-dependent.

### Figure 4: compiler mechanism and representation validity

The matrix presents the 6 compilers under an identical S4 Card across LR, MLP,
and LightGBM. It demonstrates that naive conditional sampling induces
synthetic separability artifacts that cause tree pipelines to collapse, whereas
SUMMIT-LA preserves multi-model transfer.

### Figure 5: access-aware construction context

The upper lane contains methods that receive Summary Cards: SUMMIT-LA S3/S4
anchors and the ChatGPT-, DeepSeek-, and Grok-labelled bound S4 artifacts. Only
the S4 summary routes are information-matched. The lower lane contains Real
training and CTGAN/TVAE/TabDDPM, all of which require institutional learner
rows. Points are model-macro AUROC; bands are LR/MLP/LightGBM ranges and
whiskers are descriptive mean $\pm 1.96\,SE$ intervals across three
learner-disjoint replicates. Provider/model provenance is incomplete, so LLM
statements apply only to evaluated artifacts.

## Supplementary figures: exactly four

| Order | File | Purpose |
|---|---|---|
| S1 | `supp_fig_01_full_capability_trajectories.pdf` | Full S1--S4 trajectories omitted from the hero, including Recall@20%, model-specific results, and group-risk rank where readable |
| S2 | `supp_fig_02_numeric_evidence_attribution.pdf` | Same-S3-card, same-compiler numeric-evidence-off attribution for OULAD and MOOC; UCI is N.A. under the support gate |
| S3 | `supp_fig_03_empirical_privacy_diagnostics.pdf` | Corrected generated-cohort authenticity/privacy stress tests across retained methods and access classes |
| S4 | `supp_fig_04_alert_list_agreement.pdf` | Equal-sized synthetic-trained versus Real-trained alert-list overlap at 10% and 20% capacity, with exact chance guides |

Queue overlap is useful corroborating evidence but is not one of the three
headline panels. Its complete model-by-capacity values and Jaccard/normalized
excess measures remain in supplementary data and tables.

The education-domain calibration figure stays in
`tests/education_domain_calibration/results/reports/`. Calibration is
development-set tuning of shared SUMMIT-LA constants, not a main benchmark or
LLM/neural fine-tuning experiment.

## Main-text tables: five

| Order | File | Purpose |
|---|---|---|
| 1 | `table_01_release_contract.tex` | S1--S4 learner-information names, exact released statistics, suppression rule, and incremental entry type; no empirical capability labels |
| 2 | `table_02_task_contracts.tex` | Three task definitions: prediction unit, eligibility, landmark, predictors, later outcome, split key, cohort size, and prevalence |
| 3 | `table_03_headline_results.tex` | Exactly three data rows, one per reporting task, giving the compact numerical anchors for Figure 2 |
| 4 | `table_04_access_benchmark.tex` | Exact AUROC/AUPRC/Recall@10 anchors for Summary-Card routes, learner-row generators, and Real training, grouped by access class |
| 5 | `table_05_runtime.tex` | Synthetic-cohort construction wall time with scope made explicit and LLM provider generation marked N.R. |

The headline-results table remains narrow: it reports Real and S2--S4
model-macro AUROC, S3 Recall@10%/Real, S3 selection regret, and compact S3-to-S4
group-error/low-support-combination diagnostics for each of the three tasks. Values are three-seed
means; uncertainty and all architecture-specific values remain supplementary.
The access table is deliberately separate because it answers a different
question and must preserve access class. The runtime table reports operational
scope rather than a hardware-normalized speed ranking; cached artifact load is
never substituted for fitting, synthesis, or provider generation.

## Supplementary tables

Everything beyond the five main tables is supplementary. The supplement must
retain complete, auditable values for:

1. LR, MLP, and LightGBM utility rather than only their macro-average;
2. AUPRC, calibration, Recall@20%, and complete top-k precision/recall;
3. queue overlap at both capacities, including Jaccard and normalized excess;
4. group-risk ranks, grouping coverage, FNR-gap error, and other audit rows;
5. education-domain calibration selection, leave-one-dataset-out, and stress
   evidence;
6. complete local compiler-ablation detail;
7. authenticity and empirical privacy stress tests, without formal privacy
   language;
8. runtime components and runtime scope, including cached/external provenance.

These categories may be split across several compact supplementary tables, but
none should re-enter the main text as another broad leaderboard.

## Reproducible provenance products

The plotting build enforces four main and five supplementary figure stems in
PDF and PNG and writes one compact provenance CSV per visual. Figure 2 and
Figure 3 provenance preserve the replicate before aggregation. Figure 3 also
stores the raw Card entry counts used to derive burden. The current plotting
script, generated assets, table fragments, and manuscript implement this
system. `table_data/table_05_runtime.csv` separately records each measured
runtime source field and marks unavailable provider-generation latency as
`not_recorded`.

## Visual and statistical conventions

- Full-width JLA figure: 6.90 inches; vector PDF plus 400-dpi PNG.
- S1 gray, S2 blue, S3 teal, S4 purple; color is redundant with markers.
- Summary-only access is teal, raw-row access charcoal, and Real black.
- Light grids, natural metric scales, direct annotations, and no decorative
  gradients or 3-D effects.
- Utility summaries first macro-average the three prespecified learner families
  within replicate. Uncertainty uses the three learner-disjoint replicates and
  is descriptive, not a significance or non-inferiority test.
- Lower-is-better panels must say so directly. Ratio panels must mark `1.0`;
  selection regret must mark `.01`; queue panels must mark exact chance.
- Captions state the encoding, evaluation unit, supported inference, and
  access/governance qualification.

## Canonical release ladder

The manuscript, repository documentation, Summary Card publisher, and results
use one definition:

- S1 — Learner Cohort Profile: target counts, categorical marginals, global
  numeric summaries.
- S2 — Outcome-Linked Categorical Profile: S1 plus categorical
  feature-by-outcome counts.
- S3 — Outcome-Linked Quantitative Profile: S2 plus numeric summaries
  conditioned on outcome.
- S4 — Intersection-Enriched Profile: S3 plus selected categorical
  intersections by outcome.

Methods define only these released statistics. Capability labels appear only
as empirical findings in Results and result-level visuals.
