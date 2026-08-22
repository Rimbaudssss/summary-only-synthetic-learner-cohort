# SUMMIT-LA collaborator package

This package contains the audited learner-disjoint main experiment and the production code used to reproduce it.

## Validation status

- Numeric reference parity: passed for 100 SUMMIT cells and 25 Real references.
- Strict clean-run audit: 0 hard failures, 28 coverage warnings.
- Full workspace test suite: 214 passed.
- Model evaluations: 650/650 successful.
- Synthetic evaluations: 575/575 successful, with complete target support.
- Train/test learner overlap: 0 for every dataset instance and seed.

## Main S4 result

Mean AUROC with normal-approximation 95% confidence intervals:

| Dataset family | Real | SUMMIT | CTGAN | TVAE | TabDDPM |
|---|---:|---:|---:|---:|---:|
| UCI | .7727 +/- .0173 | .7298 +/- .0132 | .4977 +/- .1011 | .6575 +/- .0584 | .7021 +/- .0591 |
| OULAD | .8683 +/- .0021 | .8129 +/- .0031 | .8342 +/- .0048 | .8301 +/- .0059 | .8532 +/- .0031 |
| MOOC | .9916 +/- .0005 | .9886 +/- .0007 | .9850 +/- .0017 | .9849 +/- .0049 | .9576 +/- .0219 |

SUMMIT uses only the released Summary Card. CTGAN, TVAE, and TabDDPM are raw-row-access references and are not access-matched competitors.

The optimized same-card numeric generator improved OULAD SUMMIT AUROC by approximately .048 relative to the previous learner-disjoint implementation while leaving UCI and MOOC essentially stable. It did not require institutions to release any additional statistics.

## Files

- `summit_la_code.zip`: production source, documentation, runners, audits, core tests, and the minimal frozen aggregate reference needed by the parity audit.
- `summit_la_results.zip`: paper tables and figures only.
- `SHA256SUMS.txt`: SHA-256 checksums for both archives.

Neither archive contains raw learner data, processed learner rows, saved synthetic learner rows, credentials, or API keys. The result archive contains aggregate metrics and figures only.

## Interpretation limits

- The 28 warnings are coverage or mathematically undefined rank-correlation diagnostics, not failed model runs.
- TVAE numeric-moment coverage is about 91% on UCI, 68%-71% on OULAD, and 67% on MOOC; fidelity comparisons must report coverage.
- MOOC has approximately 98.1% positive labels, so AUPRC and top-10 recall are saturated; AUROC is more informative.
- OULAD SUMMIT performs strongly for ranking and dashboard fidelity but remains less well calibrated than Real and several raw-access references.
- TabDDPM exact privacy metrics were not computed; missing values are not zero.
- The empirical privacy diagnostics do not constitute a formal differential-privacy guarantee.
- The current design pairs split and synthesis seeds; it is not a crossed seed-factorial experiment.

The proposed LLM/API generator is not implemented or evaluated in these results, and no Summary Card was sent to an external API.
