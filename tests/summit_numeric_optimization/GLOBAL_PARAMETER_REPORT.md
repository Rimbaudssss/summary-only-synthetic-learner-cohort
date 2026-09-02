# Global adaptive-gate parameter sensitivity

## Decision

Retain the original global rule: activation effect `0.50`, strong effect
`0.70`, at most three active features, and weak-mode strength `0.75`.

No dataset-specific parameter was fitted or selected. Every candidate below was
one fixed configuration applied unchanged to UCI, OULAD, and MOOC. Development
seeds `11/12/13` were used for screening. Only the single development winner
under the AUROC/fidelity gate (`weak_mode_strength=1.00`) was evaluated on
paper seeds `0/1/2`; the paper confirmation did not justify replacing the more
balanced original rule.

## Experimental controls

All parameter configurations use common named random streams. Consequently,
differences between grid rows come from the parameter change rather than from
different random draws. Categorical projection, row counts, target counts,
released Summary Cards, splits, synthesis seeds, and the Logistic Regression,
MLP, and LightGBM evaluators are unchanged.

The same development gate was applied to every candidate:

- macro AUROC must improve by at least `0.01` on each dataset;
- LightGBM AUROC must improve by at least `0.02` on each dataset;
- no Logistic Regression or MLP AUROC may regress by more than `0.005`.

Among gate-passing candidates, mean released numeric-moment error was used to
identify the single paper-confirmation candidate. This selection rule is global
and contains no dataset-specific weights or exceptions.

## Development sensitivity

Selected representative rows from the full grid:

| Global change | Mean macro AUROC | Mean AUROC delta | Mean numeric error | Gate |
|---|---:|---:|---:|---|
| Weak strength `0.60` | 0.7305 | +0.0649 | 0.1079 | pass |
| Weak strength `0.75` (original) | 0.7302 | +0.0646 | 0.1042 | pass |
| Weak strength `0.90` | 0.7301 | +0.0645 | 0.1023 | pass |
| Weak strength `0.95` | 0.7300 | +0.0644 | 0.1017 | pass |
| Weak strength `1.00` | 0.7302 | +0.0646 | 0.1011 | pass |
| Activation effect `0.45` | 0.7245 | +0.0590 | 0.0616 | **fail** |
| At most two active features | 0.7225 | +0.0569 | 0.1088 | pass |
| At most one active feature | 0.7095 | +0.0439 | 0.1135 | **fail** |
| Strong effect `0.75` | 0.7095 | +0.0439 | 0.1135 | **fail** |
| Correction strength `0.75` | 0.7260 | +0.0604 | 0.3352 | pass |
| Correction `0.50` plus global bounds | 0.7233 | +0.0577 | 0.5852 | pass |

The grid exposes three stable conclusions:

1. Weak-mode strength from `0.75` through `1.00` lies on a flat utility region;
   the original result is not a knife-edge parameter artifact.
2. Reducing the activation effect to `0.45` nearly restores MOOC numeric
   fidelity, but fails the common utility gate. Thresholds near the observed
   MOOC effect were intentionally not tuned because that would be an unstable,
   implicitly dataset-specific choice.
3. OULAD needs more than one or two active strong signals. Raising the strong
   threshold or forcing one active feature creates a material LR/MLP loss.

## Paper-seed confirmation

Only weak-mode strength `1.00`, the development AUROC/fidelity winner, was
confirmed against the original `0.75` rule. UCI and OULAD are identical because
their Cards enter strong-signal mode; only MOOC changes.

| MOOC macro metric | Original `0.75` | Candidate `1.00` | Delta |
|---|---:|---:|---:|
| AUROC | 0.7196 | 0.7202 | +0.0007 |
| AUPRC | 0.8313 | 0.8308 | -0.0005 |
| Balanced accuracy | 0.6568 | 0.6612 | +0.0044 |
| Macro-F1 | 0.6408 | 0.6442 | +0.0034 |
| Top-10% recall | 0.1345 | 0.1327 | -0.0018 |
| Precision at 10% | 0.8967 | 0.8848 | -0.0119 |
| Brier (lower is better) | 0.2129 | 0.2136 | +0.0007 |
| ECE (lower is better) | 0.1372 | 0.1389 | +0.0016 |
| Numeric mean-scaled error | 0.1285 | 0.1196 | -0.0090 |

Strength `1.00` offers a small fidelity improvement and essentially unchanged
AUROC, but it worsens the top-budget early-warning metrics and calibration. It
therefore does not Pareto-dominate the original rule. Because early-warning
ranking is central to the study, the original `0.75` rule remains the most
balanced fixed global configuration.

## Artifacts

- `results/global_parameter_development_ranking.csv`: complete shared-parameter
  ranking and gate outcome.
- `results/global_parameter_paper_comparison.csv`: full paper-seed utility and
  numeric-fidelity comparison.
- `results/global_grid_development*.csv`: development run details.
- `results/global_grid_paper_confirmation*.csv`: locked confirmation details.

The sensitivity screen itself was isolated. Its retained `0.75` global rule was
subsequently integrated into the maintained generator, after which all
SUMMIT-LA cohorts and derived canonical metrics were regenerated from the
unchanged Cards.
