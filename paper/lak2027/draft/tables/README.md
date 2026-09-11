# LaTeX table fragments

Each fragment contains a complete table with caption and label. The manuscript
imports `tables/<file>` so layout remains separate from analysis. Synthetic-
artifact disclosure results use tables; Main Figure 6 separately retains all
three direct-Card attacks. This presentation revision reruns no attack, refits
no generator and preserves Cards and source metrics.

## Main tables

| Number | Fragment | Content |
|---|---|---|
| 1 | `table_01_release_contract.tex` | S1-S4 information increments, suppression and footprint |
| 2 | `table_02_task_contracts.tex` | Eligibility, landmark, predictors, outcome, split and size |
| 3 | `table_03_headline_results.tex` | Information-to-capability numerical anchors |
| 4 | `table_04_access_benchmark.tex` | Predictive results for SUMMIT, full-label LLMs, row generators and Real |
| 5 | `table_05_runtime.tex` | Scoped cohort construction; missing provider latency remains N.R. |
| 6 | `table_06_synthetic_disclosure.tex` | Eight methods, eight disclosure endpoints, equal-dataset macro mean/SD |

Main Figure 6 and Table S9 include Gaussian LR, ZK-MIA and linear reconstruction.
Membership AUROC and paired-secret accuracy remain distinct, with a visible
ZK implementation/protocol caveat. Main Table 6 includes DOMIAS-paired DCR,
controlled learned MIA and DOMIAS AUROC, DOMIAS TPR at empirical FPR <=1%, and
outcome inference, protected-attribute inference, linkage and singling-out excess.
It averages the three datasets equally within each seed, then reports mean and
sample SD across the three seed macros; no candidate-level ROC pooling or
nine-independent-replicate assumption is made. Membership and inference metrics
remain separate endpoints rather than a composite privacy score.

Pools are matched across methods within each attack, not across protocols.
Learned MIA uses neighbor and released Card-count features with supervised
five-fold learner-disjoint membership CV; it is not artifact-only or white-box.
DOMIAS uses a disjoint real auxiliary reference. Singling-out success conditions
on constructed queries; TVAE macro coverage 95.82% and minimum 69.2% are disclosed.
White-box refits stay in S7, with no artificial zero entries for SUMMIT/LLMs.

## Supplementary tables

| Number | Fragment | Content |
|---|---|---|
| S1 | `supp_table_01_full_utility.tex` | Model-family and capacity-constrained predictive results |
| S2 | `supp_table_02_development_audit.tex` | Selection, alert overlap, group-risk/FNR-gap and rare-profile checks |
| S3 | `supp_table_03_privacy_diagnostics.tex` | Records/profile support, full-cohort DCR and learned neighbor/Card MIA |
| S4 | `supp_table_04_operational_boundary.tex` | Release footprint, fidelity and scoped component runtime |
| S5 | `supp_table_05_education_calibration.tex` | Auxiliary education calibration and stability |
| S6 | `supp_table_06_controlled_privacy_attacks.tex` | Outcome/protected inference, linkage, singling-out, controls and query coverage |
| S7 | `supp_table_07_whitebox_attacks.tex` | Actual model-internal neural MIA, matched refit DCR and coverage |
| S8 | `supp_table_08_domias.tex` | DOMIAS-KDE, paired DCR, low-FPR points and reference/target counts |
| S9 | `supp_table_09_summary_attacks.tex` | All direct-Card attack/tier results, including low-FPR metrics |

S3/S6 use multipage long tables. Artifact publication tables show SUMMIT S3/S4
and six comparators, not local ablations. Full LLM labels are ChatGPT (GPT-5.6
xhigh), DeepSeek (v4 pro), and Grok (4.6 expert). LLMs use S4; S3 scores come
from their own saved artifacts and Cards, never from S4 substitutions.

The internal-model experiment uses 27 separate CTGAN/TVAE/TabDDPM refits. SUMMIT
has no learner-row-trained neural model, and LLM weights are unavailable. Those
access differences are not zero leakage. DOMIAS uses a disjoint auxiliary real
reference and is distinct from learned MIA and DCR.

## Interpretation and provenance

Direct-Card attacks cover 108 attack/dataset/tier/seed blocks. Reconstruction
uses 16 learner-distinct targets per seed in both secret worlds; its 1,152
temporary releases are not independent learners. ZK OUT-only screening and
fixed-release pooled-evaluation limitations are documented in
`docs/SUMMARY_ATTACK_REVIEW.md`. Numerical replay establishes neither exact
paper replication nor formal privacy.

Profile matching is an authenticity/support diagnostic, not leakage probability.
Positive training-minus-control success need not beat task-specific baselines.
Near-chance AUROC and small query budgets cannot certify privacy. Empirical
low-FPR operating points do not guarantee population FPR.

Sources are `outputs/main/paper/`, `outputs/main/privacy_attacks/`,
`outputs/main/privacy_s3/`, `outputs/main/domias_attacks/`,
`outputs/main/summary_attacks/`, and retained decision/calibration exports.
Compact CSV provenance is under `paper/lak2027/figure_data/` and
`paper/lak2027/table_data/`. Never transcribe values from an earlier PDF.

SUMMIT is a synthesis-method contribution; results do not establish a universal
minimum release. Compilation runtime excludes Card construction/review; missing
LLM generation time is N.R., never cached-file latency or zero.
