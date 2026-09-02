# LAK 2027 figure and table system

## Narrative rule

The main text uses the smallest visual set that directly supports the paper's
problem-setting and empirical claim:

1. define the institutional access boundary;
2. test whether aggregate-only cohorts support useful early-warning
   prototyping and identify the smallest robust release tier;
3. isolate the target-conditioned numeric evidence needed to interpret the
   S2-to-S3 increment;
4. test whether the compilation rule, rather than the card alone, determines
   cross-model transfer;
5. contextualize utility across access classes without treating raw-row
   generators as access-matched competitors;
6. place exact utility and boundary-check values in tables so the figures can
   carry comparisons rather than act as numerical lookup devices.

The main paper therefore uses five figures and five tables. Detailed
replicate, calibration, and all-method privacy rows remain supplementary. The
separate pipeline-selection-transfer experiment remains outside the current
manuscript until its prototyping claim and reporting space are finalized.

## Main-text figures

| Order | File | Question answered | Visual encoding | Audited source |
|---|---|---|---|---|
| 1 | `fig_01_governed_workflow.pdf` | What crosses the institutional boundary, and where is protected evaluation performed? | Institution/external zones; aggregate-only outward path; candidate-pipeline return; learner-disjoint holdout and aggregate results | Study protocol; export: `fig_01_workflow_contract.csv` |
| 2 | `fig_02_minimum_release_frontier.pdf` | Can aggregate-only cohorts support early-warning prototyping, and which release tier is the smallest robust one? | Panels A--C: S1--S4 AUROC for LR/MLP/LightGBM, model mean, chance and Real reference. Panel D: compact S3 top-decile recall relative to Real for all tasks | `table_06_downstream_model_robustness.csv`, `table_04_raw_oracle_tstr.csv`, `table_03_summit_release_frontier.csv` |
| 3 | `fig_03_numeric_evidence_attribution.pdf` | Is the eligible-route S2-to-S3 gain attributable to numeric target evidence rather than only switching compiler routes? | Paired evidence-off to full-SUMMIT trajectories for LR/MLP/LightGBM and macro on OULAD/MOOC; UCI explicitly N.A. under the support gate | Audited S3 `summit` and `summit_numeric_ablation` rows from `raw_model_metrics.csv` |
| 4 | `fig_04_same_card_generator_comparison.pdf` | Does the compilation rule matter when every local method receives the identical S4 card? | Dataset-faceted heatmap; six local compilation rules by LR/MLP/LightGBM mean AUROC | Audited S4 rows in `table_06_downstream_model_robustness.csv` |
| 5 | `fig_05_access_class_benchmark.pdf` | How do S3/S4 SUMMIT-LA results compare with access-matched LLM compilers and institutional raw-row references? | Dataset-faceted forest plot; macro AUROC, downstream-model range, replicate interval, and separate summary-only/raw-row bands | `table_04_raw_oracle_tstr.csv`, `table_06_downstream_model_robustness.csv`, replicate-level model rows |

Figure 2 is the central results figure. Its top-decile strip contains only the
S3 decision point, with audited recall/Real means of .854 (UCI), .956 (OULAD),
and .960 (MOOC). The full S1--S4 operational trajectories are retained in the
supplement rather than repeated in the main text.

Figure 3 is a controlled mechanism check, not a fifth release tier. It holds
the S3 card, joint compiler, categorical skeleton, quota, candidates, split,
and named streams fixed; only numeric outcome-score and candidate-loss terms
are disabled. It applies only where the prespecified support gate activates
the compiler.

Figure 4 holds information fixed at S4 and varies only the local compiler. It
retains all three downstream families so target-conditioned methods that look
adequate under LR/MLP but collapse under LightGBM remain visible.

Figure 5 keeps access classes visible. SUMMIT-LA rows are explicitly labeled
S3 and S4. Prompted LLMs received S4 cards and are summary-only comparisons;
Real, CTGAN, TVAE, and TabDDPM require institutional learner-row access and are
context references.

## Supplementary figures

| Order | File | Purpose | Scope |
|---|---|---|---|
| S1 | `supp_fig_01_operational_release_diagnostics.pdf` | Qualify the S3 predictive minimum and the S4 audit/support extension | Full S1--S4 top-decile recall/Real, group-risk rank, FNR-gap error, and rare-profile exposure trajectories |
| S2 | `supp_fig_02_empirical_privacy_diagnostics.pdf` | Report the complete empirical privacy stress test | All 12 evaluated generators/ablations; exact train-row match, DCR-MIA, and white-box MIA across all datasets and access bands |

Rare/unsupported profiles remain support/authenticity diagnostics and must not
be relabeled as membership privacy. Empirical privacy results are stress tests,
not a formal privacy guarantee.

## Main-text tables

The LaTeX fragments live in `paper/lak2027/draft/tables/`; audited CSV files
under `outputs/main/paper/` remain the numerical source of truth.

| Order | LaTeX fragment | Purpose |
|---|---|---|
| 1 | `table_01_release_contract.tex` | Exact S1--S4 information increments and release burden; this replaces the redundant ladder formerly embedded in Figure 1 |
| 2 | `table_02_task_contracts.tex` | Prediction point, eligibility, learner-disjoint split unit, cohort size, and prevalence |
| 3 | `table_03_core_utility.tex` | Exact S1--S4 LR/MLP/LightGBM AUROC, macro AUPRC, and top-decile recall relative to Real |
| 4 | `table_04_access_benchmark.tex` | Exact AUROC/AUPRC/top-decile results for summary-only methods and raw-row institutional references |
| 5 | `table_05_operational_boundary.tex` | S3-to-S4 release cost and utility change, plus S4 fidelity, authenticity, empirical privacy, and runtime checks |

`table_03_privacy_diagnostics.tex` is retained as supplementary material. In
the main Results, only the values needed to qualify the claim should be stated:
SUMMIT-LA exact-match behavior, its membership-attack range, and the UCI
TabDDPM positive control showing that the attack protocol can detect signal.

## Reproducible artifact manifest

Run from the repository root:

```powershell
python scripts/build_lak2027_figures.py
```

The script validates all expected experimental rows, writes PDF and 400-dpi
PNG versions, removes only superseded figure-system names, and enforces the
following exact manifest:

- 5 main figure stems, each as PDF and PNG;
- 2 supplementary figure stems, each as PDF and PNG;
- 8 figure-data CSVs: one for Figure 1, two for Figure 2, and one for each
  remaining main or supplementary figure.

Figure-data files are written to `paper/lak2027/figure_data/`:

- `fig_01_workflow_contract.csv`
- `fig_02_minimum_release_frontier.csv`
- `fig_02_s3_top10_recall_ratio.csv`
- `fig_03_numeric_evidence_attribution.csv`
- `fig_04_same_card_generator_comparison.csv`
- `fig_05_access_class_benchmark.csv`
- `supp_fig_01_operational_release_diagnostics.csv`
- `supp_fig_02_empirical_privacy_diagnostics.csv`

## Visual and statistical specification

- Full-width JLA figure: 6.90 inches; base text 8.2--8.8 pt.
- Export vector PDF and 400-dpi PNG; LaTeX should use PDF.
- Use a color-blind-safe palette with redundant marker/shape encoding.
- S1 is neutral gray, S2 blue, S3 teal, and S4 purple throughout.
- Summary-only access is teal, raw-row access is charcoal, and Real is black.
- Use direct annotations, light grids, natural metric scales, no 3-D effects,
  and no decorative gradients.
- Uncertainty is the nominal `1.96 * s / sqrt(3)` interval over the three
  prespecified learner-disjoint replicates. It is descriptive, not a
  significance or non-inferiority interval.
- Figure 3 requires exactly 18 full-SUMMIT and 18 evidence-off seed/model rows
  across OULAD and MOOC, verifies identical split fingerprints, and verifies
  active joint compilation in both conditions. Each plotted estimate uses
  three paired replicate differences.
- UCI receives no fabricated controlled contrast: its support gate routes S3
  through the fallback path, so the compiler-level evidence switch is not
  defined there.

## Caption logic

Each caption should state, in order: what is encoded; the evaluation unit and
uncertainty definition; the inference supported; and the relevant access,
scope, or privacy qualification. Captions should remain interpretable without
the Results prose but should not list every visible value.

Suggested inference sentence by figure:

- Figure 1: only a versioned aggregate contract crosses outward; real-holdout
  evaluation remains institutional.
- Figure 2: S3 is the smallest evaluated tier with strong cross-task,
  cross-model transfer and high top-decile recall relative to Real; S4 adds no
  systematic AUROC gain.
- Figure 3: in eligible tasks, using numeric target evidence---not merely
  entering the joint compiler route---accounts for the paired gain.
- Figure 4: under the same card, coherent outcome allocation removes the
  flexible-model collapse produced by independently conditioned features.
- Figure 5: useful summary-only transfer is possible under a stricter access
  boundary; raw-row results are contextual references, not evidence of
  access-matched superiority or inferiority.

## Exploratory pipeline-selection transfer

The frozen supplemental experiment in
`tests/pipeline_selection_transfer/` asks whether synthetic-only
cross-validation can select among 12 prespecified LR, MLP, and LightGBM
pipelines. Its outputs include rank correlation, AUROC selection regret,
top-three agreement, near-oracle selection, a LaTeX summary table, and two
figures. It is intentionally not numbered as a manuscript figure in the
current draft. Selection regret is the primary decision metric; rank and
top-three agreement must be interpreted together with the real-AUROC spread,
because exact ordering is unstable when all candidates are practically tied.
