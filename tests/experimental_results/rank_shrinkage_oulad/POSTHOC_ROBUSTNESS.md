# Post-hoc robustness: not preregistered

This check was requested after the original shrinkage sweep showed a positive result for `semantic_blocks / global / lambda=1`. It is exploratory and cannot be presented as preregistered or confirmatory evidence.

The configuration was held fixed and evaluated at three synthesis-seed offsets, always paired against the S4 base generated from the same card and seed.

```text
 offset   runs   rank-error reduction   delta AUROC (positive)   delta AUPRC (positive)   delta top-10 (positive)
      0     15                 0.87843        +0.00557 (8/15)          +0.00459 (8/15)          +0.00003 (8/15)
  10000     15                 0.87834        +0.04232 (13/15)         +0.04192 (12/15)         +0.00356 (11/15)
  20000     15                 0.87715        -0.01755 (6/15)          -0.01769 (5/15)          -0.00232 (5/15)
```

Across all 45 paired runs, mean deltas were AUROC `+0.01011`, AUPRC `+0.00961`, and top-10 recall `+0.00042`; positive-run counts were 27/45, 25/45, and 24/45. Rank fidelity repair is stable, but downstream utility is synthesis-seed-sensitive and should be treated as neutral rather than improved.

The semantic/global sidecar contains 66 unique pair coefficients (43.14% of the 153 possible numeric pairs). Its canonical JSON averaged 5,211 bytes, or 1.289% of the current S4 Card size. The all/global sidecar averaged 9,998 bytes, or 2.472%.
