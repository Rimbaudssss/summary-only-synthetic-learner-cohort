# Direct Summary Card attacks

Implementation review: see [the findings](../../../docs/SUMMARY_ATTACK_REVIEW.md).
Arithmetic replay passed, but a ZK feature-screening blind spot is known and
the published ROC protocol is not the source's per-target repeated-release
protocol. `methodology_review.json` is separate from `independent_audit.json`;
the latter must not be interpreted as a paper-faithfulness certificate.

The publication bundle covers three datasets, S1–S4, and seeds 0–2:
36 tier/seed configurations and three attacks, for **108 result rows**.

| Attack | Source venue | Primary metric |
|---|---|---|
| Gaussian LR | ACSAC 2020 | Membership AUROC |
| ZK-MIA | PoPETs 2024 | Membership AUROC |
| Linear reconstruction | USENIX Security 2024 | Paired-secret recovery accuracy |

The two 2024 methods are mixed-table/direct-Card adaptations. Their threat
models differ: Gaussian LR has an independent real reference; ZK constructs
its own reference from the release; reconstruction knows all nonsecret cohort
rows but no actual outcome column. Reconstruction tests 16 distinct-learner
targets in both secret-bit worlds per seed/tier (1,152 temporary releases).
Original Cards and all generator, synthetic-data, and benchmark results remain
unchanged. See the [complete protocol](../../../docs/SUMMARY_ATTACKS.md) for
primary-source links, attack inputs, fixed budgets, and limitations.

- `attack_metrics.csv`: 108 per-configuration rows. `primary_metric`
  distinguishes membership AUROC from paired-secret accuracy.
- `summary.csv`: three-seed means, sample SDs, and replicate counts.
- `protocol.json`: sources, settings, and implementation hashes.
- `audit.json`: full coverage and unchanged-input checks.
- `independent_audit.json`: 100,800 membership score checks, 1,152 secret-trial
  checks, 72 refitted ZK classifiers, and 72 re-solved reconstruction programs.
- `cohorts/`: resumable per-configuration checkpoints.
- Private candidate scores and secret-game logs: ignored
  `.venv/summary_attack_scores/`, never paper figure data.

Reproduce from the repository root:

```powershell
python -B scripts/run_recent_summary_attacks.py --resume
python -B scripts/audit_recent_summary_attacks.py
python -B scripts/build_privacy_supplement.py --summary-only
```

The retained summary figure is `results/figures/fig_06_summary_disclosure.png`;
its source CSV is in `results/figure_data`, and its standalone description is
in `summit_la/visualization/figure_captions.json`. Table S9 consolidates all
three attacks and membership TPR at empirical 1% FPR. Near-chance scores are
not privacy guarantees; reconstruction's limited target budget bounds power.
