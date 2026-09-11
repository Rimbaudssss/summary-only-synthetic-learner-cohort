# Summary attack implementation review

This review distinguishes **arithmetic reproducibility**, **attack coverage**,
and **faithfulness to a source paper**. Passing the first does not establish the
other two. The saved scores are reproducible, but none of the three methods is
an exact paper replication. A concrete ZK feature-screening defect is recorded
below. No generator, primary Card, attack implementation, or published attack
score was changed during this review.

## Source-to-implementation comparison

| Method | What matches | Material differences |
|---|---|---|
| Gaussian LR | Gaussian IN/OUT likelihood ratio and the CDF plausibility filter in Section 4.4, Eq. (2) | Exact moments of an empirical i.i.d. bootstrap replace finite Monte Carlo estimation; only released additive queries are used. Same-task holdout reference rather than the source's cross-year/dataset reference experiments. |
| ZK-MIA | Aggregate-derived synthetic reference, paired IN/OUT construction, 400 training shadows, 100 validation shadows, L1 logistic classification | Educational IPF/moment reference replaces spatial trace synthesis. OUT-only scaling and feature pruning are added. Validation only logs accuracy rather than calibrating the decision boundary. Current AUROC pools different targets on one fixed Card; the source reports mean per-target AUROC across 100 balanced test aggregates per target. |
| Linear reconstruction | Bounded L1 error minimization, unknown secret column, known nonsecret X, threshold .5, randomized-secret rationale | Direct exact Card answers replace synthetic-estimated three-way query answers; extra numeric equations and per-query scaling are added. HiGHS replaces Gurobi. Current evaluation uses 16 paired targets per seed on the full cohort, rather than 500 sampled-cohort games with n=1,000. |

Primary sources: [Bauer and Bindschaedler, Section 4.4](https://doi.org/10.1145/3427228.3427282),
[Guan et al., Sections 4.4 and 5.2–5.3](https://doi.org/10.56553/popets-2024-0108),
[Annamalai et al., Sections 4.1–4.2 and 6](https://www.usenix.org/system/files/usenixsecurity24-annamalai-linear.pdf).
The reconstruction comparison also checks the authors'
[solver](https://github.com/synthetic-society/recon-synth/blob/main/attacks/solvers/l1_solve.py)
and [attack runner](https://github.com/synthetic-society/recon-synth/blob/main/priv_game/run_attack.py).

The reconstruction paper improves synthetic query answers using conditional
probabilities and the known X counts. For an already exact released count and
matching X, that correction algebraically returns the same count; omitting a
synthetic-data correction here is not itself a formula error. But the available
query family is much sparser and the original benchmark is not replicated.

## Confirmed ZK feature-screening defect

`ZeroKnowledgeAggregateAttack.__init__` retains a coordinate only when its
OUT-shadow standard deviation exceeds a tolerance. An OUT-constant coordinate
can nevertheless change when the candidate is inserted, and can therefore be
informative. Such a coordinate is discarded before logistic fitting.

A deterministic artificial test uses a rare-cell count that is 0 in every OUT
shadow and 1 in every IN shadow. The code drops it. The rare candidate and a
common candidate then both receive score 0.49887130519471873. The test is marked
strict expected-failure in `tests/test_summary_attack_methodology_review.py`,
not reported as a passing correctness test.

`scripts/review_summary_attack_methodology.py` additionally checks the current
36 Cards and candidate pools using the first prespecified shadow as a witness.
It writes `feature_pruning_review.csv` and `methodology_review.json`, without
altering scores. This diagnostic is not a corrected AUROC and cannot quantify
the impact on final rankings. Fixing the gate requires evaluating both classes'
variation/mean shift, with an explicit scale for OUT-constant coordinates, then
rerunning ZK results. Merely changing plot labels does not repair the attack.

For the 36 current Cards, the prespecified first-shadow diagnostic found
**zero blocks with a removed candidate effect**. Thus the artificial example
establishes a code-path blind spot, not that this blind spot caused the current
low AUROCs. This bounded check does not prove every possible shadow is safe.

## Evaluation and inference limits

Raw probabilities from independently fitted target-specific classifiers do not
automatically share a calibration scale. A pooled fixed-release ROC is a
different experiment from averaging repeated-release ROC curves per target.
The source uses validation for its decision boundary; the current code does not.
Changing an operating threshold alone would not change one classifier's AUROC,
so it must not be offered as a general fix for this evaluation mismatch.

The reconstruction query system is sparse relative to its unknowns. At S3,
three-seed mean equation counts are about 193 / 731 unknowns for UCI, 242 /
18,489 for OULAD, and 106 / 35,000 for MOOC. These are equation counts, not
matrix ranks; dependencies can reduce rank further. The bounded feasible set
can be highly nonunique. This does not prove that every target is protected,
but explains why low aggregate recovery is not evidence of privacy safety.

## What the numerical audit establishes

The independent replay again verified 108 result blocks, 100,800 membership
scores, 1,152 secret trials, 72 refitted ZK classifiers (zero score difference),
and 72 re-solved LPs. Those checks validate the saved pipeline's calculations,
not equivalence to original papers, adequate attack power, or absence of bugs.

Next work, if requested, is to repair the ZK gate and rerun its 36 blocks, and
separately implement the source-aligned per-target release evaluation. Keep
these questions separate from main synthetic-data utility and generator training.
