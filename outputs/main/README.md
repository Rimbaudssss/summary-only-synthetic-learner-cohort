# Current compact-S4 summary and privacy results

This root contains the complete learner-disjoint S1--S4 summary-only matrix
and the freshly recomputed S4 empirical-privacy phases for Independent,
Y-conditioned, IPF, SUMMIT-LA, CTGAN, and TVAE. The raw-access generators are
reported at `summary_level=RAW` with `reference_summary_level=S4`; their phases
reference the canonical compact cards by verified SHA-256 rather than copying
card files.

The privacy-only publication is accepted only after the six phases pass the
strict card, split, result, exact-privacy, cross-phase consistency, and
post-publication audits. TabDDPM and the full paper bundle remain outside this
privacy-only artifact and must not be described as recomputed here.

The published audit reports **0 hard failures and 6 warnings**, and the current
test suite reports **49 passed tests**. The six phases contain 100 canonical
cards, 600 physical model rows, 550 physical synthetic result rows, and 150
exact-privacy rows.

## Downstream tasks

- UCI: `at_risk = (G3 < 10)` using early-available features.
- OULAD: `at_risk = Fail or Withdrawn` at weeks 4, 8, and 12. Family results
  first average horizons within each seed and then average the five seeds.
- MOOC: `at_risk = not certified`.

Every TSTR model is the same balanced logistic-regression pipeline, trained on
one synthetic cohort and evaluated on its paired learner-disjoint real test
cohort.

## SUMMIT downstream results

| Dataset family | Level | AUROC | AUPRC | Top-10% recall | ECE |
|---|---:|---:|---:|---:|---:|
| UCI | S1 | 0.530031 | 0.272428 | 0.144928 | 0.266396 |
| UCI | S2 | 0.644357 | 0.330762 | 0.185507 | 0.221789 |
| UCI | S3 | 0.691304 | 0.383336 | 0.191304 | 0.212036 |
| UCI | S4 | 0.725778 | 0.441960 | 0.234783 | 0.221448 |
| OULAD | S1 | 0.493676 | 0.525427 | 0.096932 | 0.050615 |
| OULAD | S2 | 0.656042 | 0.670034 | 0.145049 | 0.053444 |
| OULAD | S3 | 0.656622 | 0.671372 | 0.145733 | 0.049814 |
| OULAD | S4 | 0.813299 | 0.861120 | 0.188556 | 0.204976 |
| MOOC | S1 | 0.432289 | 0.969787 | 0.096393 | 0.470454 |
| MOOC | S2 | 0.746533 | 0.993113 | 0.101965 | 0.339848 |
| MOOC | S3 | 0.757425 | 0.993554 | 0.101952 | 0.340063 |
| MOOC | S4 | 0.988778 | 0.999778 | 0.101965 | 0.030274 |

MOOC has an approximately 98.1% positive target rate, so AUROC is more
diagnostic than its near-saturated AUPRC.

## S4 comparison with raw-access references

The following means use five paired seeds; OULAD first averages weeks 4, 8,
and 12 inside each seed. Numerical coverage requires an observed synthetic
group and finite mean/std/missingness errors for every released compact-S4
moment.

| Dataset family | Method | AUROC | AUPRC | Numerical coverage |
|---|---|---:|---:|---:|
| UCI | SUMMIT-LA | .725778 | .441960 | 100.0% |
| UCI | CTGAN | .497660 | .262123 | 100.0% |
| UCI | TVAE | .657484 | .393212 | 100.0% |
| OULAD | SUMMIT-LA | .813299 | .861120 | 100.0% |
| OULAD | CTGAN | .833887 | .873976 | 100.0% |
| OULAD | TVAE | .830143 | .864285 | 100.0% |
| MOOC | SUMMIT-LA | .988778 | .999778 | 100.0% |
| MOOC | CTGAN | .984971 | .999672 | 100.0% |
| MOOC | TVAE | .984855 | .999674 | 100.0% |

TVAE has 100% numerical-moment coverage on the current target-only S4. Results
from the retired protected/intersection hierarchy are not comparable. Its
separate OULAD dashboard-rank coverage is 92.5%, 90.0%, and 87.5% at weeks 4,
8, and 12; these are coverage warnings, not missing numerical moments.

## Empirical privacy

Lower exact-match/reproduction is better; higher DCR/NNDR generally indicates
greater separation; membership-inference AUROC has a chance baseline of .5.

| Dataset family | Method | Exact train match ↓ | Train reproduction ↓ | DCR p05 ↑ | NNDR p05 ↑ | DCR-MIA AUROC → .5 | White-box AUROC → .5 |
|---|---|---:|---:|---:|---:|---:|---:|
| UCI | SUMMIT-LA | 0.000% | 0.000% | .1348 | .7905 | .5267 | .5311 |
| UCI | CTGAN | 0.000% | 0.000% | .1322 | .7996 | .5219 | .5260 |
| UCI | TVAE | 0.000% | 0.000% | .0635 | .6119 | .5506 | .5538 |
| OULAD | SUMMIT-LA | 0.000% | 0.000% | .0750 | .7723 | .5012 | .5033 |
| OULAD | CTGAN | 0.000% | 0.000% | .0334 | .6384 | .5032 | .5037 |
| OULAD | TVAE | 0.000% | 0.000% | .0139 | .5445 | .5070 | .5054 |
| MOOC | SUMMIT-LA | 0.135% | 1.623% | .0118 | .5512 | .5028 | .5043 |
| MOOC | CTGAN | 12.126% | 23.576% | .0000 | .0000 | .5023 | .5028 |
| MOOC | TVAE | 23.079% | 23.679% | .0000 | .0000 | .5040 | .5031 |

MOOC train/test exact-match rates are 0.135%/0.108% for SUMMIT-LA,
12.126%/10.342% for CTGAN, and 23.079%/18.838% for TVAE. Train/test record
reproduction is 1.623%/1.569%, 23.576%/23.428%, and 23.679%/23.347%,
respectively. Similar train and held-out rates indicate substantial repeated
population profiles; they do not erase the high match rates.

`full_profile_unsupported_rate` is a support/fidelity warning, not a privacy
advantage. For SUMMIT-LA it is 99.97% on UCI, 98.04% on OULAD, and 89.10% on
MOOC when the profile is target plus every categorical feature. All privacy
metrics are empirical stress tests, not a differential-privacy guarantee.

## Compact S4 contract

S4 is S3 plus global and target-conditioned numerical moments. It does not
publish protected-by-target or intersection-by-target numerical cells. For a
binary target and `p` numerical features, the numerical surface is bounded by
`3p` rows.

| Family | S4 numerical rows/card | Canonical card size | Physical lines |
|---|---:|---:|---:|
| UCI | 39 | 46.4--46.5 KB | 1 |
| OULAD | 54 | 43.0--43.2 KB | 1 |
| MOOC | 24 | 39.2--39.6 KB | 1 |

Against the retired full hierarchy, the paired development ablation reduced
numerical records by 94.8%--98.5%. All AUROC point-estimate gates passed. The
only failed auxiliary gate was UCI top-10 recall (`delta = -0.008696`); this is
retained explicitly rather than relabeled as a full omnibus pass.

## Verification

```powershell
python -B scripts/audit_clean_run.py outputs/main --privacy-only --oracle-epochs 300
python -m pytest -q
```

Expected result: `AUDIT PASSED: 0 hard failures, 6 warning(s)`.

Three warnings report OULAD TVAE dashboard-rank coverage, and three accept
bounded cross-run solver variation with maximum absolute difference
`2.75e-7`. None is an empirical-privacy failure.

The current five-run design pairs split seed and synthesis seed one-to-one.
Before a formal confirmatory non-inferiority claim, freeze new split seeds and
cross each split with multiple independent synthesis seeds.
