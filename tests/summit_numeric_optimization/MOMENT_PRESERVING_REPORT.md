# Moment-preserving SUMMIT-LA screen

## Outcome

No candidate passed the joint utility-and-fidelity gate on learner-disjoint
development seeds `11/12/13`. Consequently, none of these candidates was
evaluated on the locked paper seeds `0/1/2`, and no maintained code or result
was changed.

The gate required all of the following:

- mean-scaled numeric error no greater than current error plus `0.005`;
- LightGBM AUROC improvement on UCI, OULAD, and MOOC;
- LR/MLP regression no larger than `0.01`;
- macro AUROC improvement on all three datasets.

## Macro-AUROC screen

Values are deltas relative to the current SUMMIT-LA generator.

| Candidate | UCI | OULAD | MOOC | Fidelity delta | Gate |
|---|---:|---:|---:|---|---|
| Balanced orthogonal coupling | -0.0007 | +0.0002 | +0.0050 | effectively zero | Fail |
| Multi-coupling block mixture | -0.0112 | +0.0021 | -0.0023 | effectively zero | Fail |
| Card-only min-max selection | -0.0035 | +0.0021 | +0.0053 | effectively zero | Fail |
| Fidelity-constrained shrinkage | 0.0000 | +0.0130 | +0.0047 | at most +0.005 | Fail |
| Fixed 0.95 conditional strength | +0.0036 | +0.0097 | +0.0047 | +0.0046 to +0.0086 | Fail |
| Fixed 0.975 conditional strength | -0.0079 | +0.0137 | +0.0067 | +0.0023 to +0.0063 | Fail |
| Fixed 0.99 conditional strength | -0.0040 | +0.0130 | +0.0041 | +0.0009 to +0.0057 | Fail |

## Best fidelity-constrained candidate

The selector chose `current` for UCI, `shrink_099` for OULAD, and
`shrink_095` for MOOC. Mean AUROC over development seeds:

| Dataset | Model | Current | Constrained | Delta |
|---|---|---:|---:|---:|
| UCI | Logistic | 0.6988 | 0.6988 | 0.0000 |
| UCI | MLP | 0.6908 | 0.6908 | 0.0000 |
| UCI | LightGBM | 0.4946 | 0.4946 | 0.0000 |
| OULAD | Logistic | 0.7559 | 0.7560 | +0.0002 |
| OULAD | MLP | 0.7073 | 0.7130 | +0.0057 |
| OULAD | LightGBM | 0.5293 | 0.5626 | +0.0333 |
| MOOC | Logistic | 0.7448 | 0.7452 | +0.0004 |
| MOOC | MLP | 0.7282 | 0.7356 | +0.0074 |
| MOOC | LightGBM | 0.6406 | 0.6468 | +0.0062 |

Numeric fidelity:

| Dataset | Current error | Constrained error | Delta |
|---|---:|---:|---:|
| UCI | 0.00968 | 0.00968 | 0.00000 |
| OULAD | 0.01238 | 0.01604 | +0.00366 |
| MOOC | 0.00007 | 0.00467 | +0.00460 |

This is a valid low-cost refinement for OULAD/MOOC, but it does not solve the
three-dataset problem because the fidelity constraint forces UCI back to the
current compiler.

## Interpretation

The exact couplers freeze every target-conditioned numeric pool and alter only
row permutations. Their fidelity is identical to current SUMMIT-LA down to
floating-point precision. Their failure therefore shows that arbitrary
numeric-numeric/categorical-numeric pairing is not the only source of the tree
collapse. The shape information omitted between the five released quantiles,
and dependence information not present in the Card, remain unidentified.

The earlier `adaptive_sparse` candidate demonstrates a utility upper bound:
LightGBM and macro utility can improve materially when unreliable conditional
moments are relaxed. This second screen shows that the same gain cannot be
recovered by the tested moment-invariant permutations or by a `+0.005`
fidelity budget.

The evidence does not support integrating any new candidate into the main
generator. The scientifically defensible choices are to retain the current
exact-moment compiler and report its tree-model limitation, or explicitly
adopt reliability-aware constraint relaxation and report the utility-fidelity
trade-off. Recovering both without relaxing moments may require additional
cross-feature release information; that option is outside the present
same-Card requirement.

