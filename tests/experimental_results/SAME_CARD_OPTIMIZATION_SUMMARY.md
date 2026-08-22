# Same-Card SUMMIT optimization summary

Status: `TESTS_ONLY_NOT_PRODUCTION_OR_PAPER_RESULTS`.

This summary combines two frozen full-matrix experiments completed on
2026-08-21. Every generator received the same JSON-roundtripped Summary Card
and public schema. No sidecar, new Card field, raw training row, or held-out
row was supplied to the generator. Splits remained learner-disjoint.

## Matrix

- Instances: UCI, OULAD week 4/8/12, and MOOC (5 instances).
- Release levels: S1-S4.
- Repetitions: 5 split seeds x 3 synthesis offsets.
- Per experiment: 300 paired cells.
- `A`: current SUMMIT generator.
- `C`: type-safe, quantile-stratified numeric generation using only existing
  Card moments, with exact missing-count allocation.
- `C2`: deterministic assigned-stratum mean/std calibration applied to C while
  preserving C's categorical/target rows and elementwise missing mask.

The C rows in both experiments were exactly identical for all 300 cells and
all reported metrics (maximum absolute difference 0).

## S4 AUROC

OULAD first averages weeks 4/8/12 within each split. Values are means over five
learner-disjoint split seeds after averaging the three synthesis offsets.

| Family | Real | Current A | Optimized C | C2 |
|---|---:|---:|---:|---:|
| UCI | 0.7727 | 0.7263 | 0.7282 | 0.7332 |
| OULAD | 0.8683 | 0.7683 | 0.8133 | 0.8131 |
| MOOC | 0.9916 | 0.9877 | 0.9884 | 0.9882 |

## AUROC change from current SUMMIT A

| Family | S1 | S2 | S3 | S4 |
|---|---:|---:|---:|---:|
| UCI, C - A | +0.0108 | +0.0110 | -0.0016 | +0.0018 |
| OULAD, C - A | -0.0008 | +0.0574 | +0.0605 | +0.0450 |
| MOOC, C - A | +0.0052 | +0.0051 | +0.0145 | +0.0007 |

The strongest result is OULAD: C improves S2/S3/S4 without requesting any
additional institutional statistic. At S4, AUROC rises from 0.7683 to 0.8133,
AUPRC from 0.8052 to 0.8614, top-10 recall from 0.1792 to 0.1884, and ECE falls
from 0.2997 to 0.2034. UCI and MOOC S4 utility is essentially retained.

## C2 change from C

| Family | S1 | S2 | S3 | S4 |
|---|---:|---:|---:|---:|
| UCI, C2 - C | -0.0054 | +0.0025 | -0.0018 | +0.0050 |
| OULAD, C2 - C | -0.0015 | -0.0002 | -0.0001 | -0.0002 |
| MOOC, C2 - C | -0.0239 | -0.0110 | -0.0066 | -0.0002 |

C2 is therefore not a suitable default replacement for C. It improves UCI S2
and S4, is effectively neutral on OULAD, and harms MOOC S1-S3. C2 reduces
released mean error at every family/level aggregate, but std and quantile
fidelity remain mixed; better marginal-moment matching does not reliably yield
better held-out early-warning utility.

## Methodological decision

1. Promote the type-classification correction as a correctness fix. The old
   substring rule misclassified `date_registration` as a ratio and clipped it
   to [0,1], discarding information already present in the Card.
2. Treat C as the leading same-information algorithmic candidate for a future
   formal rerun. It materially improves OULAD and preserves UCI/MOOC S4 utility.
3. Do not make C2 the default. Keep it as a tests-only calibration ablation.
4. Exact categorical integerization can reduce every released count residual to
   zero, but its utility was mixed; retain it as an optional fidelity/audit mode,
   not as the source of the performance claim.
5. Do not change the paper's information-release claim: all gains above use the
   original S1-S4 Card fields. Exact privacy attacks were not recomputed in these
   tests-only matrices.

## Verification

- Optimized-C matrix: 300/300 cells, 900/900 A/N/BN rows, independent audit
  passed.
- C2 matrix: 300/300 cells, 600/600 C/C2 rows, 100 canonical Cards and 5 public
  schemas; independent audit passed 40/40 checks.
- Full repository test suite: 196 passed (14 pre-existing warnings).
- `git diff --check`: passed.
- No active experiment process remains.

Primary artifacts:

- `optimized_summit_full_matrix/REPORT.md`
- `optimized_summit_full_matrix/ANALYSIS.md`
- `same_card_c2_full_matrix/REPORT.md`
- `same_card_c2_full_matrix/paired_c2_minus_c.csv`

