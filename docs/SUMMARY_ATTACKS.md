# Attacks on statistical releases

The [implementation limitations](SUMMARY_ATTACK_REVIEW.md) include a ZK
OUT-only feature-screening blind spot and a different ROC evaluation unit from
the source. Saved scores have not been corrected for these limitations;
numerical replay does not establish correctness or exact replication.

Main Figure 6 and Supplementary Table S9 cover three datasets, S1–S4, and replicate seeds
0–2. All attacks are explicit adaptations to the current Summary Card contract;
they do not reproduce the source papers' original datasets or all settings.

| Attack and primary source | Attacker knowledge | Evaluation endpoint |
|---|---|---|
| Gaussian LR — [ACSAC 2020](https://doi.org/10.1145/3427228.3427282) | Card, candidate's full modeled record, independent real auxiliary reference | Membership AUROC; TPR at empirical 1%/5% FPR |
| ZK-MIA — [PoPETs 2024](https://doi.org/10.56553/popets-2024-0108) | Card and candidate record; no real auxiliary reference | Membership AUROC; TPR at empirical 1%/5% FPR |
| Linear reconstruction — [USENIX Security 2024](https://www.usenix.org/conference/usenixsecurity24/presentation/annamalai-linear) | All cohort nonsecret rows X; target's membership is already known; entire outcome column withheld | Paired-secret recovery accuracy, fixed decision threshold .5 |

These are different threat models, not three interchangeable MIA scores.
The raw learner data used by the evaluator are never silently treated as
attacker knowledge beyond the inputs stated above. The reported methods use the threat models listed in the table.

## What is adapted

Gaussian LR uses the released additive queries. Public counts are indicator queries; numeric
observed counts, sums, and squared sums are recovered from n, mean, and sample
standard deviation. Unreleased queries are ignored, not assigned zero. Its
independent real reference and learner-disjoint candidates match the earlier
DOMIAS pools, but no synthetic-data density is used.

ZK-MIA retains the 2024 approach's central construction: generate an auxiliary
population from the aggregate itself, construct paired IN/OUT aggregates, and
fit a candidate-specific L1-logistic membership classifier. Its geographic
trace generator is replaced by the public bounded-IPF/conditional-moment
sampler for mixed educational records. Each Card creates a fresh attack-local
reference of 5,000 rows, not a saved benchmark synthetic cohort. The reference
is not a new institutional release and contains no imported learner records.

Each of 200 training pairs shares N−1 bootstrap rows; IN adds the candidate and
OUT adds a sampled synthetic row. N is the actual public Card size, not 1,000
or a downsampled private cohort. Bootstrap sampling permits N > 5,000. Another
50 independent shadows per class provide validation diagnostics, never final
test-label tuning. Mixed query units are scaled on OUT shadows. Released-query
coordinates follow the public suppression threshold; unavailable shadow
answers have explicit availability flags. The classifier is L1 logistic,
C=1, liblinear, tolerance 1e-4, maximum 2,000 iterations. Nonconvergence fails
the evaluation. Candidate classifiers are fitted sequentially for deterministic replication.
True member/nonmember pools match Gaussian LR. Metadata may
retain the reserved-reference pool fingerprint for evaluator provenance, but
ZK receives none of those reference rows; its reported real-reference size is 0.

Linear reconstruction retains the bounded L1 program from the 2024 study.
Unknown outcome values t are constrained to [0,1]. Published outcome-related
queries become At=b; positive and negative slack variables minimize absolute
query error. The source estimates query answers from synthetic data, whereas
this experiment reads direct Card answers. Numeric outcome-conditioned sums
and squared sums are added as linear equations. This numeric extension is
explicit, not claimed as part of the source's categorical benchmark.

The source's randomized-secret evaluation is adapted to **paired worlds**.
For each dataset/seed, 16 unique-X targets from distinct learners are selected
before evaluation, shared across tiers. Each target is evaluated once with its
secret bit set to 0 and once with it set to 1, keeping everyone else's outcomes
fixed. The evaluator generates the temporary release with the unchanged
publisher and disclosure policy. The attacker gets only that one release and
X, not the original Card, the paired release, or any true outcomes. There are
32 trials per tier/seed and 1,152 temporary worlds overall. Original saved
Cards are never overwritten or augmented.

Correctness is measured at a fixed t>=.5 threshold and averaged within target
pairs. Any ordinary population-level prediction unchanged across the two
worlds scores exactly 50%. We deliberately do not present cross-world AUROC
as the main metric: even tiny prevalence shifts in a reused cohort could
otherwise create misleading rankings. The 16-target budget limits power and
must accompany interpretation. Variable order is preshuffled independently of
outcomes. The solver uses common query-unit scaling and 1e-9 primal/dual
tolerances, rejects failure, and checks residual <=1e-6. Dividing constraints
by N was removed because it could hide single-record contributions below the
solver's absolute tolerance; all reconstruction results use the corrected rule.

## Outputs, uncertainty, and checks

`outputs/main/summary_attacks/attack_metrics.csv` has 108 attack/tier/seed rows.
`primary_metric` distinguishes membership AUROC from paired-secret accuracy.
Membership rows retain empirical achieved FPR and low-FPR TPR, while
reconstruction rows retain paired trials, baseline .5, and LP residuals.
`summary.csv` contains mean, sample SD, and replicate count. `protocol.json`
and `audit.json` record sources, budgets, dependencies, immutable inputs, and
coverage. Checkpoints allow resuming without retraining completed attacks.

Main Figure 6 has three attack rows and three dataset columns, with S1-S4
along each horizontal axis. Points and whiskers show three-seed mean and sample
SD. Gaussian LR and ZK-MIA report AUROC; reconstruction reports accuracy (%).
ZK-MIA has a visible screening/protocol limitation marker, not a claim of repair.
Table S9 includes all attacks and the additional low-FPR membership results. No missing attack result is filled with zero or replaced by a score of a
different type. Candidate scores, fitted coefficients, and randomized-secret
game logs are local evaluation caches excluded from version control.

Conditional membership intervals use 500 candidate bootstraps; secret-recovery
intervals resample complete target pairs. They do not quantify all cohort or
reference-estimation uncertainty. Empirical FPR operating points are not
independently calibrated population guarantees. Weak results do not establish
anonymity, absence of reconstruction, or differential privacy.

The membership shadows model one-row replacement, not replacement of a
learner's entire multi-row history. Candidate learners and real reference
learners are disjoint, but repeated cohort rows can still violate the attack's
i.i.d. approximation. The fixed released-query namespace excludes attacks on
extrema, quantiles, or every possible suppression pattern. Sparse equations
can leave reconstruction underdetermined, especially in larger cohorts; the
16-target budget does not rule out rare vulnerable learners. These limitations
are reasons for cautious interpretation, not evidence of privacy protection.

Tests cover released-query reconstruction, forbidden secret inputs, suppression,
the linear constraints, an exactly reconstructible positive control, paired
shadow construction, candidate-batch invariance, and metric-label separation.
The audit recalculates all metrics, checks saved ZK probabilities against the
fitted logistic coefficients, refits two prespecified ZK classifiers per Card,
and re-solves both secret worlds for the first prespecified target in each block.

```powershell
python -B scripts/run_recent_summary_attacks.py --resume
python -B scripts/audit_recent_summary_attacks.py
python -B scripts/build_privacy_supplement.py --summary-only
```

The final command only rebuilds Table S9 from frozen measurements. Main Figure 6
is generated by `scripts/build_result_figures.py`. Neither build reruns attacks.
Without `--summary-only`, the privacy builder also regenerates the
synthetic-artifact result tables.

Figure/table loading verifies the public protocol, metric CSV, preserved
aggregate-result hashes, and result schema. Complete replay audits additionally
check the original learner-data and implementation hashes through
`load_summary_attacks(..., verify_replay_inputs=True)`. Historical digests are
retained; comment and path cleanup does not replace them with new hashes.

`run_summary_attacks.py` and `summary_attacks_extended.py` implement separate
classical-attack experiments. The three-method protocol above uses
`run_recent_summary_attacks.py`.
