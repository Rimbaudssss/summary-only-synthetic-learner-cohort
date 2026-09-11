# Empirical privacy evaluation

The artifact-only tests and the additional model-white-box refits are separate
empirical stress tests, not privacy guarantees. Original Summary Cards,
benchmark cohorts, reporting splits, and downstream results are unchanged.
The white-box stage refits only CTGAN, TVAE, and TabDDPM under the original
configuration and saves their internal state. The paper's positioning is unchanged.

## Scope and provenance

All 12 retained methods are evaluated on UCI, OULAD, and MOOC at replicate
seeds 0/1/2: 108 saved cohorts. The six local summary methods and three LLM
artifacts use S4; CTGAN, TVAE, and TabDDPM use RAW. All synthetic rows are
available to the artifact attacker. No learner rows are sent to any service.

Publication views select **eight configurations**, excluding the five local
ablation/reference variants: SUMMIT-LA (S3), SUMMIT-LA (S4), ChatGPT (GPT-5.6 xhigh), DeepSeek
(v4 pro), Grok (4.6 expert), CTGAN, TVAE, and TabDDPM. Labels share the main
access-class figure's source. The publication tables display 72 cohorts; the original
108-cohort audit archive is retained without deleting existing measurements.

Main Figure 6 retains all three direct-Card attacks across S1-S4, including
visibly caveated ZK-MIA. Synthetic-artifact results use tables; the separate
DOMIAS supplementary figure is retired. Main Table 6 consolidates
DOMIAS-paired DCR, controlled learned MIA and DOMIAS AUROC, DOMIAS TPR at
empirical FPR <=1%, and outcome/protected-inference, linkage and singling-out
excess for all eight synthetic configurations. Supplementary Table
S3 retains record matching, full-cohort DCR and learned neighbor/Card MIA;
Table S8 reports separate DOMIAS and paired-DCR results. The learned MIA does
not use generator weights. Neural model-internal attacks remain in Table S7.

Main Table 6 reports one method block, averaging UCI/OULAD/MOOC equally within
each seed for each endpoint, then mean and sample SD across the three seed
macros. It does not pool ROC candidates or treat the nine dataset/seed cells
as independent replicates. Dataset-specific S6/S8 detail remains important:
cross-task averages may hide a vulnerable dataset. The controlled learned MIA
uses synthetic-neighbor plus released Card-count features and known membership
labels in five-fold learner-disjoint CV. It is not artifact-only, untrained,
or a generator-weight attack. Its UCI pool has 199/class; DOMIAS and paired DCR
use 100/class with a disjoint auxiliary real reference.

The main singling-out excess is conditional on constructed queries; TVAE macro
construction coverage is 95.82% and the minimum dataset/seed coverage is 69.2%,
while the other displayed methods have full coverage. These denominators are
visible in the table note. The same macro operation is applied to each endpoint,
not used to combine different metrics into a privacy score.

`outputs/main/privacy_attacks/protocol.json` fixes the protocol and implementation
hashes. `manifest.json` records input hashes, split/attack-pool fingerprints,
completion, and evaluation time. Each of the 108 cohort JSON files contains
aggregate results only. `attack_metrics.csv` contains 648 rows (six attacks
per cohort). Publication requires complete coverage and matching protocol hashes.

## Existing full-cohort diagnostics

### SUMMIT-LA S3 coverage

The S3 extension evaluates the nine existing S3 artifacts (three datasets by
seeds 0/1/2), using their own S3 Cards. It does not regenerate any data. Results
live in `outputs/main/privacy_s3/`: `full/` contains all full-cohort metrics,
`controlled/` contains 54 attack rows, and `domias/` contains 18 paired attack
rows. Each stage has a protocol, input hashes, checkpoints, manifest and audit.
The unchanged S4 implementation and original environment versions are checked
before execution. Audits verify identical S3/S4 attack pools, independently
recount exact matches/reproduction, and recompute DOMIAS ROC metrics from saved
scores. The original 108-cohort controlled and 63-cohort DOMIAS archives remain
unchanged; combined publication views contain 72 cohorts.

The full combined per-seed metric export is
`paper/lak2027/figure_data/supp_table_03_privacy_diagnostics.csv`; controlled
attack details are in `supp_table_06_controlled_privacy_attacks.csv` alongside
it. `outputs/main/privacy_s3/privacy_summary.csv` reports all numeric full-data
endpoints by dataset, method/tier and replicate mean/SD/count. Publication labels use
`SUMMIT (S3)` and `SUMMIT (S4)` as separate rows; other models keep their
original information access and model designations. S3 in a method label is a
release tier, not the supplementary table number.

The retained `outputs/main/paper/main_tables/table_05_exact_privacy_metrics`
CSV/Markdown includes SUMMIT-LA S3 for its original 19 endpoints. Historical
raw exports remain provenance; the publication build neither overwrites them
nor recreates the retired `fig_08_exact_empirical_privacy` graphic. Raw S4 audit
inputs remain immutable; combined tables do not substitute measurements.

```powershell
python -B scripts/run_s3_privacy.py --stage full --resume
.venv/privacy/Scripts/python.exe -B scripts/run_s3_privacy.py --stage controlled --resume
python -B scripts/run_s3_privacy.py --stage domias --resume
python -B scripts/audit_s3_privacy.py
python -B scripts/build_privacy_supplement.py
```

Table S7 remains the neural model-internal experiment. SUMMIT-LA has no fitted
neural weights at either tier, so its applicable Card/artifact MIA and DOMIAS
are reported in Tables S3/S6/S8 instead of inventing model-internal scores.

The original full-data numeric results are retained. Only misleading labels
are migrated, without changing their numeric bytes:

| Canonical field | Interpretation |
|---|---|
| `exact_train_match_rate` / `exact_test_match_rate` | Fraction of synthetic rows whose complete modeled profile occurs in train/test |
| `train_record_reproduction_rate` / `test_record_reproduction_rate` | Fraction of the corresponding real rows represented in the synthetic artifact |
| `categorical_*` | The same comparisons restricted to target and categorical fields |
| `dcr_*`, `nndr_*` | Missing-aware Gower proximity diagnostics; numeric ranges come from train only |
| `train_closer_rate` / `test_closer_rate` | Nearest-pool comparison using deterministic equal-size reference pools |
| `mia_dcr_*` | Prespecified nearest-synthetic membership attack |
| `learned_neighbor_mia_*` | Group-CV learned synthetic-neighbor/Card-count attack, not neural white-box access |
| `full_profile_low_support_rate` | All-categorical-plus-target combinations rare **or unseen** in training |
| `full_profile_unsupported_rate` | Combinations absent from training; a support/fidelity diagnostic |
| `full_profile_distinct_ratio` / `protected_profile_distinct_ratio` | Distinct combination count divided by synthetic row count, **not** singleton-record fraction |

The learned attack's exploratory best-feature field is selected and oriented
post hoc. It is neither an independently validated attack nor an upper bound
on all possible attacks. The headline learned attack does not use posthoc
score inversion. Cards contribute count-table summaries, not all potential
numeric-moment, differencing, or reconstruction signals.

Table S3 contains training/test profile matching, record reproduction,
full-cohort DCR membership AUROC and learned neighbor/Card membership AUROC
for both SUMMIT tiers and all six comparators. Means and sample SD retain
below-chance values rather than reversing attack scores. Exact equality includes
the outcome and modeled predictors, not learner identifiers; schema and
reference-pool dependence must not be mistaken for identity disclosure.

## Additional controlled attacks

The evaluator first selects one random row per learner in each existing
partition. A second named shuffle gives equally sized member/control
populations, shared by every method within a dataset/seed. Neighbor attacks
use the first `min(1000, available learners)` targets in each population;
singling-out queries are evaluated on the full equally sized populations.
The training/control learner sets are disjoint. No target is selected using
observed attack performance. All original synthetic rows remain available.

1. **Outcome inference:** one-nearest-synthetic-neighbor prediction of the
   outcome, with all other modeled fields as auxiliary knowledge.
2. **Protected-attribute inference:** the same attack on the first protected
   field in the existing task contract (UCI `sex`, OULAD/MOOC `gender`). The
   outcome is auxiliary information for this attack. Missing-secret rates are
   reported; missingness is treated as a modeled category, not proof of
   disclosure of an observed personal attribute.
3. **Two-view linkability:** sort predictor names and alternate them between
   disjoint views, excluding the outcome. A target is linked when its nearest
   synthetic row is the same in both views. Independent seeded reference
   permutations avoid shared row-order tie breaking. The random reference
   baseline is analytically `1 / n_synthetic`.
4. **Multivariate singling out:** Anonymeter 1.1.0 supplies query construction
   and counting primitives. The final protocol tries 3, then 5, then 7 fields,
   each capped at the schema width and 10,000 construction attempts, stopping
   at 500 constructed queries in total. Escalation uses only query availability
   on the synthetic artifact, never success against real data. The common
   escalation rule was fixed after a three-field query-availability pilot.
   The same queries are tested on equal-size real member/control populations.
   Different learners with identical profiles are retained. We do not apply
   the library evaluator's real-row deduplication or fitted size correction.
   The random-query baseline matches the achieved query-arity mixture.
   Its support ordering is fixed explicitly and its RNG is independent of
   query construction, avoiding Polars' unordered-unique baseline drift.
5. **Sampled DCR membership:** the original Gower/negative-distance attack on
   the matched learner targets.
6. **Sampled learned neighbor/Card membership:** the existing 300-tree attack
   with five-fold learner-group-disjoint out-of-fold predictions on those
   matched targets. This is separately labeled from the full-cohort result.

Inference baselines are analytic random-synthetic-label guessing and prediction
of the most common synthetic label. Prediction comparisons are positional;
they do not align independently sampled pandas indices. Main/control
comparisons use the same attack and auxiliary knowledge. Gower numeric ranges
are fixed by the original institutional training cohort, with explicit missing
values and constant-range handling, for all neighbor attacks.

For the first four attacks, report **both success rates** and the signed
`train − control` difference. Negative differences are retained, not clipped
to a favorable zero-risk estimate. High success on both populations can reflect
population-level predictive utility rather than member-specific leakage.
An attack that fails to beat its baseline is a weak diagnostic, not a safety
certificate. Per-pool Wilson intervals describe marginal success rates; tables
show means and sample SD, with individual replicates retained in source CSVs.
These summaries do not imply independence of pooled attack trials.

Singling-out rates condition on queries actually constructed. Budget-based
yields, generated-query counts, and coverage are reported separately. Zero
constructed queries means **not estimable**, never 0% risk. Incomplete query
budgets are flagged in the full table. The result is a specified
multivariate-query attack, not a claim about all possible singling-out attacks.

Membership operating points report TPR at empirical FPR no greater than 1%
and 5%, without interpolation or score reversal, alongside achieved FPR and
member/nonmember counts. These are descriptive ROC points, not thresholds
calibrated to guarantee population FPR. Small UCI pools have especially coarse
tail resolution; 0.1% FPR is deliberately not claimed.

## Reproduce

Use an isolated environment for Anonymeter's NumPy requirement; do not
downgrade the main experiment environment:

```powershell
python -m venv --system-site-packages .venv/privacy
.venv/privacy/Scripts/python.exe -m pip install -r requirements-privacy.txt
.venv/privacy/Scripts/python.exe -B -m pytest tests/test_privacy_attacks.py -q
.venv/privacy/Scripts/python.exe -B scripts/run_privacy_attacks.py --resume
python -B scripts/build_privacy_supplement.py
python -B scripts/audit_privacy_attacks.py
```

The runner never calls a generator, fits a downstream model, or changes a
Card. It refuses stale checkpoints after any protocol/input/code change;
omit `--resume` to explicitly replace the artifact-attack evaluation. Source
cohorts and Cards remain immutable. Unit controls cover copies, near-copies,
independent data, missing/constant features, RNG determinism, group separation,
query shortfalls, and unflipped ROC orientation.

## Publication assets and remaining boundaries

- Main Figure 6: all three direct-Card attacks across S1-S4, with visible ZK limitations.
- Main Table 6: one eight-method block of equal-dataset macro membership and inference/linkage/singling-out endpoints.
- Table S3: every method's full-data train/test overlaps and membership AUROC.
- Table S6: every method's additional train/control success and query coverage.
- Table S7: paired attacks on refitted neural targets; published only after audit.
- Table S8: DOMIAS mean/SD, paired DCR, low-FPR performance and independent-reference counts.
- Table S9: full direct-Card results, including low-FPR membership endpoints.

The complete rate/baseline/coverage data accompany these tables; neither matched
control success nor a failed attack establishes anonymity. Shadow-generator retraining, unrestricted auxiliary
knowledge, overlapping-card reconstruction, adaptive multi-release attacks,
and formal differential-privacy accounting remain outside this evaluation.

The attack/control distinction follows
[Giomi et al. (PETS 2023)](https://petsymposium.org/popets/2023/popets-2023-0055.pdf).
Query construction uses the pinned
[Anonymeter implementation](https://github.com/statice/anonymeter).
Our controlled wrappers are not the package's unmodified risk-score API.

## Model-white-box refit experiment

The requested change is an actual attack using generator internals, not a
renaming of the saved neighbor/Card scores. A workspace inventory found no
persisted CTGAN, TVAE, or TabDDPM model checkpoints. The fitting functions in
`summit_la/generation/raw_oracles.py` return sampled frames and aggregate
diagnostics but do not serialize trained models. Provenance JSON files contain
training settings and hashes, not weights. Therefore, the current CSVs cannot
support model-white-box evaluation of those original fitted instances.

| Method class | Internal access needed | Current status |
|---|---|---|
| CTGAN | Trained discriminator, fitted transforms, input gradients | Refit and persist discriminator/generator |
| TVAE | Fitted transforms, encoder/decoder and distribution parameters | Refit and persist encoder/decoder |
| TabDDPM | Fitted encoding/normalization, denoiser and diffusion configuration | Refit and persist network |
| Local aggregate compilers | Released Card, compiler code and compiled distribution/constraints | A separate aggregate-mechanism-aware threat model; not neural-weight access |
| API LLM artifacts | Provider model weights and internal computation | Not available from the supplied CSVs; not a zero-risk result |

True model-white-box attacks have different input requirements, as illustrated
by [LOGAN](https://petsymposium.org/popets/2019/popets-2019-0008.pdf) and
[white-box diffusion membership inference](https://arxiv.org/abs/2308.06405).
The authorized experiment refits three models on three datasets and seeds
0/1/2: **27 targets**. CTGAN/TVAE retain the original 300 epochs and batch sizes;
TabDDPM retains 5,000 training steps, batch 1,024, and 1,000 diffusion steps.
The unchanged main fitting function supplies every refit; constructor/fit
observers retain modules without changing upstream training or RNG calls.

The frozen internal-access protocol uses:

- CTGAN: mean critic score across 32 synthetic-background packs, randomly
  positioned candidates, and valid conditions from each row's own category.
  Internal features also include score variation and candidate-input gradients.
- TVAE: negative Monte Carlo ELBO with 32 latent draws, exactly matching the
  upstream reconstruction weighting and KL term; additional internal features
  capture reconstruction variation and latent statistics.
- TabDDPM: categorical/numerical diffusion losses at fixed time fractions
  `{0,.001,.005,.01,.025,.05,.1,.2,.4,.6,.8,.999}`, four noise draws per time.
  The fixed score is negative mean mixed loss; the feature attack sees each
  time-specific component. This is an internal-loss attack, not an exact
  implementation of the cited diffusion paper's gradient attack.
- All three: a secondary 300-tree, minimum-leaf-5 ExtraTrees attack with
  five-fold learner-disjoint out-of-fold predictions on internal features.
  Fixed model scores and CV results are both retained, without selecting the
  best attack or reversing directions using final performance.

Candidate learners match the controlled artifact audit, capped at 1,000 per
member/control pool and shuffled before stochastic encoding. Non-scorable
TabDDPM categories are excluded with explicit member/control coverage, never
clipped to known classes. A paired DCR attack uses each **refit's own** synthetic
cohort and exactly the same valid candidates. Table S7 includes direct scores,
internal-feature CV scores, paired refit DCR, and low-FPR
performance. These are separately refitted targets, not claims about recovered
original weights. The attacker CV assumes labeled auxiliary members/nonmembers
while excluding each scored learner from attack fitting.

SUMMIT has no learner-row-trained neural target, and API LLM weights remain
unavailable. Their neural model-white-box cells are N.A., not zero leakage.
Aggregate-mechanism-aware reconstruction remains a separate threat model.

Checkpoints and candidate scores stay in Git-ignored `.venv/whitebox_models/`.
The checkpoints exclude training-row samplers and data loaders. Aggregate
results, refit synthetic cohorts, hashes, runtimes, and run status are in
`outputs/main/whitebox_attacks/`; original main results and Cards are unchanged.

```powershell
python -B -m pytest tests/test_whitebox_attacks.py tests/test_privacy_tables.py -q
powershell -NoProfile -File scripts/run_whitebox_local.ps1
```

The script resumes compatible completed targets, audits all 27 refits and 81
attack rows, refreshes the privacy tables including Table S7, and compiles
the supplement. It stops on
errors without publishing partial white-box values. `manifest.json` records
status and `audit.json` binds the verified result CSV after completion.

## Uniform DOMIAS-KDE evaluation

SUMMIT-LA at S3/S4 and the six comparators are additionally evaluated with the density-ratio score
in Eq. (2) of [DOMIAS, AISTATS 2023](https://proceedings.mlr.press/v206/breugel23a.html):
`log p_synthetic(x) - log p_reference(x)`. We implement the Gaussian-KDE variant
included in that paper, **not its BNAF experiment**, and explicitly adapt it to
mixed tables. Larger scores predict membership; no test-derived inversion is used.

The attacker is assumed to possess a separate sample of real learners from the
same population. This auxiliary-data threat model does not change what the
institution releases to developers. For every original dataset/seed split:

1. Select one deterministic random row per learner; reserve half the holdout
   learners for reference. Reference learners are never scored as nonmembers.
2. Select equal member/nonmember pools from training and the remaining holdout,
   capped at 1,000 per class. All eight configurations share identical learners.
3. Fit full one-hot categories using reference plus released synthetic support;
   fit numeric median/scales on reference only, adding missingness indicators.
   Remove coordinates constant on both density-fit sources; unseen nominal
   values map to the all-zero known-category representation. Candidates and
   membership labels cannot affect encoder fitting or bandwidth selection.
4. Fit separate Gaussian KDEs to the full original synthetic table and reference.
   Both use Scott bandwidth `n**(-1/(d+4))` and kernel covariance
   `h**2 * (sample_covariance + 0.001 * I)`. The fixed ridge handles singular
   one-hot/discrete supports and is identical across all methods/datasets.
5. Evaluate the log-density ratio without probability floors or exponentiation
   underflow. The CUDA implementation and CPU implementation use float64 and
   implement the same Gaussian sum. No generator weights are needed.

UCI has 99 reference learners and 100 members/nonmembers per seed; larger tasks
retain 1,000 targets per class. This limits UCI's reference density quality and
low-FPR resolution. KDE in high dimensions, limited auxiliary data and average
learner sampling also limit attack power; low AUROC is not a privacy certificate.

`outputs/main/domias_attacks/` contains **63 cohort results / 126 metric rows**:
DOMIAS and a paired DCR attack using the identical original synthetic files and
candidate learners. Paired Gower ranges come only from the auxiliary reference;
these values are not the earlier full-pool DCR or neural-refit DCR results.
Per-seed AUROC, empirical TPR at 1%/5% FPR, achieved FPR, reference/target sizes,
and 500-resample stratified target-bootstrap intervals are included. The
intervals condition on the densities; they do not quantify refit/reference-fit
uncertainty. Table S8 reports three-seed means and sample standard deviations.

The S3 extension adds **9 cohorts / 18 rows** in
`outputs/main/privacy_s3/domias/`; the combined Table S8 source contains
**72 cohorts / 144 rows**. S3/S4 have identical reference and target learners.

Private per-learner scores/group checks stay in ignored `.venv/domias_scores/`.
The audit reconstructs the original splits and the three disjoint learner pools,
verifies all original input hashes, checks the density-ratio formula and
recomputes all 126 ROC rows. Tests independently compare KDE against SciPy,
check CPU/GPU equivalence and encoding invariance, and run copied-record positive
and independent-data null controls. No Cards, main synthetic files, original
model weights, or downstream utility results are modified.

```powershell
python -B -m pytest tests/test_domias.py tests/test_privacy_tables.py -q
powershell -NoProfile -File scripts/run_domias_local.ps1
```

Publication requires complete, audited results for all methods; partial or
missing cells stop the build rather than producing N.A./zero replacements.

## Direct attacks on statistical summaries

Main Figure 6 and Supplementary Table S9 consolidate three attacks across three datasets,
S1–S4, and seeds 0–2: 108 attack/tier/seed results.

- Gaussian LR (ACSAC 2020): unchanged membership attack with an independent
  real auxiliary reference.
- ZK-MIA (PoPETs 2024): membership inference using an attack-local reference
  generated from the Card, without real auxiliary records.
- Linear reconstruction (USENIX Security 2024): bounded-L1 recovery of a hidden
  binary outcome, assuming all cohort nonsecret rows are known.

The latter two are explicitly documented mixed-table/direct-Card adaptations,
not replications of the source papers' location or synthetic-data benchmarks.
Membership AUROC and paired-secret accuracy are different endpoints and are
labeled separately. Reconstruction uses 16 learner-distinct targets per seed,
each evaluated in both secret-bit worlds: 1,152 temporary releases overall,
with a 50% population-only baseline. The 36 primary Cards are never overwritten.
No benchmark synthetic data, trained generators, or downstream results change.

The [complete protocol](SUMMARY_ATTACKS.md) describes primary sources, attacker
knowledge, query handling, fixed budgets, uncertainty, numerical validation,
and limitations. The reference-free ZK experiment must not be described as
using no synthetic data: it constructs its own synthetic reference internally.

Outputs and immutable-input audits are in `outputs/main/summary_attacks/`.
Main Figure 6 has vector PDF, PNG, caption sidecar and source CSV; Table S9
retains all three attacks and membership low-FPR results. Weak or
below-chance results do not establish anonymity or differential privacy.

```powershell
python -B scripts/run_recent_summary_attacks.py --resume
python -B scripts/audit_recent_summary_attacks.py
python -B scripts/build_privacy_supplement.py --summary-only
```

The build command is presentation-only: by default it writes Main Table 6
and Supplementary Tables S3/S6/S7/S8/S9; `--summary-only` writes Table S9.
Main Figure 6 is generated by the complete figure builder, not by this command.
No separate DOMIAS figure is recreated and no attack is rerun or repaired.
The ZK screening/protocol limitations remain explicit in the figure, table
and `SUMMARY_ATTACK_REVIEW.md`.
