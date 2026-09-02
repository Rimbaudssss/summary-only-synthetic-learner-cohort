# Joint-outcome compiler experiment

## Decision

The isolated experiment passed its locked development and paper-confirmation
gates. The selected candidate is a **support-gated additive joint-outcome
compiler**. It uses the unchanged S4 Summary Card and one global parameter set
for UCI, OULAD, and MOOC. No maintained generator or canonical result has been
changed.

The candidate does not claim to reconstruct unreported feature-feature
dependence. It suppresses label rules that arise from independently injecting
target-conditioned moments and replaces them with one coherent additive risk
surface.

## Locked Card-only rule

1. Read the minimum released target-class count.
2. If it is below `1,000`, retain the maintained adaptive sparse compiler.
3. Otherwise, generate a suppression-aware categorical/global-numeric feature
   skeleton and distill its categorical outcome signal into a regularized
   additive risk model.
4. Add only numeric effects selected by the maintained adaptive gate.
5. Scale numeric evidence by `3 * n_min / (n_min + 3000)`.
6. Preserve part of the original categorical maximum-entropy assignment with
   an inverse-reliability anchor `1 - n_min / (n_min + 3000)`.
7. Draw 16 exact-target-quota assignments and choose the one with the lowest
   released categorical-count plus active numeric-mean constraint error.

The rule never branches on a dataset name and never reads a learner-level
record or held-out outcome. The `1,000` support gate and all other parameters
were locked after development seeds `11/12/13` and before paper seeds `0/1/2`.

## Development result

Mean AUROC over learner-disjoint development seeds `11/12/13`:

| Dataset | Model | Current | Locked candidate | Delta |
|---|---|---:|---:|---:|
| UCI | Logistic | 0.7145 | 0.7145 | 0.0000 |
| UCI | MLP | 0.7059 | 0.7059 | 0.0000 |
| UCI | LightGBM | 0.7010 | 0.7010 | 0.0000 |
| OULAD | Logistic | 0.7852 | 0.7876 | +0.0023 |
| OULAD | MLP | 0.7789 | 0.7838 | +0.0049 |
| OULAD | LightGBM | 0.7264 | 0.7836 | +0.0572 |
| MOOC | Logistic | 0.7445 | 0.7436 | -0.0008 |
| MOOC | MLP | 0.7418 | 0.7407 | -0.0011 |
| MOOC | LightGBM | 0.6735 | 0.7370 | +0.0635 |

## Locked paper-seed confirmation

Mean AUROC over paper seeds `0/1/2`:

| Dataset | Model | Current | Locked candidate | Delta |
|---|---|---:|---:|---:|
| UCI | Logistic | 0.7374 | 0.7374 | 0.0000 |
| UCI | MLP | 0.7324 | 0.7324 | 0.0000 |
| UCI | LightGBM | 0.6867 | 0.6867 | 0.0000 |
| UCI | Macro | 0.7188 | 0.7188 | 0.0000 |
| OULAD | Logistic | 0.7843 | 0.7848 | +0.0006 |
| OULAD | MLP | 0.7751 | 0.7814 | +0.0063 |
| OULAD | LightGBM | 0.7229 | 0.7799 | +0.0570 |
| OULAD | Macro | 0.7607 | 0.7820 | +0.0213 |
| MOOC | Logistic | 0.7409 | 0.7413 | +0.0004 |
| MOOC | MLP | 0.7425 | 0.7396 | -0.0029 |
| MOOC | LightGBM | 0.6754 | 0.7333 | +0.0579 |
| MOOC | Macro | 0.7196 | 0.7381 | +0.0185 |

An independent XGBoost check produced the same tree-family conclusion:

| Dataset | Current | Locked candidate | Delta |
|---|---:|---:|---:|
| UCI | 0.6801 | 0.6801 | 0.0000 |
| OULAD | 0.7295 | 0.7808 | +0.0513 |
| MOOC | 0.6781 | 0.7316 | +0.0535 |

## Fidelity and mechanism check

| Dataset | Current numeric error | Candidate | Current categorical L1 | Candidate |
|---|---:|---:|---:|---:|
| UCI | 0.0730 | 0.0730 | 0.0437 | 0.0437 |
| OULAD | 0.1064 | 0.1103 | 0.0132 | 0.0162 |
| MOOC | 0.1285 | 0.0036 | 0.0144 | 0.0158 |

The LightGBM synthetic-holdout-to-real-test gap fell from `0.1727` to
`0.0443` on OULAD and from `0.1037` to `0.0375` on MOOC. This is the intended
mechanism: the compiler removes synthetic-only label separability rather than
claiming to recover an unavailable correlation matrix.

## Artifacts

- `locked_development_{metrics,fidelity,summary}.csv`
- `locked_paper_confirmation_{metrics,fidelity,summary}.csv`
- `locked_paper_xgboost_{metrics,fidelity,summary}.csv`
- `locked_paper_dependency.csv`
- `locked_paper_transfer.csv`

Earlier `*_seed11` and `full_development_round1_*` files retain the rejected
iterations and make parameter locking auditable.
