# LAK Project Brief: Summary-Only Synthetic Learner Cohorts for Fairness Audits and Early-Warning Prototyping

> **用途说明**：这份 Markdown 是给另一个 AI、合作者、导师或未来的自己快速理解当前 LAK 项目 idea 的“项目说明书”。它不是论文全文，而是一个完整的 research design brief，覆盖定位、贡献、方法、实验、指标、图表、baseline、风险和写作边界。

---

## 0. One-Sentence Summary

本项目研究：**当学校不愿意共享学生级原始数据，只愿意发布 aggregate statistical summaries 时，是否可以从这些摘要生成 synthetic learner-level cohort，用于 learning analytics 中的 early-warning 原型开发、fairness audit 和 dashboard simulation？**

核心不是提出一个“比 CTGAN/TVAE 更强的合成数据模型”，而是研究一个 LAK 场景下的数据治理问题：

> **How much aggregate summary is enough for useful and safe learning analytics?**

---

## 1. Final Positioning

### 1.1 Recommended Title

**Summary-Only Synthetic Learner Cohorts for Fairness Audits and Early-Warning Prototyping in Learning Analytics**

也可以用更问题导向的标题：

**How Much Summary Is Enough? Generating Synthetic Learner Cohorts for Privacy-Aware Learning Analytics**

### 1.2 Core Framing

Learning analytics often depends on learner-level records, such as demographics, LMS/VLE activity, assessment submission, and course outcomes. However, many institutions cannot or will not share raw student records because of privacy, governance, ethics, legal risk, reputational risk, or institutional policy.

This project asks whether institutions could instead release a carefully designed **Summary Card**—a set of aggregate statistics—and allow external researchers, teachers, or dashboard developers to generate a **synthetic learner-level table** from those summaries.

The generated synthetic cohort is intended for:

1. **Early-warning prototype development**
2. **Fairness audit training and exploratory analysis**
3. **Dashboard simulation and stakeholder communication**
4. **Privacy-aware LA data-sharing workflows**
5. **Public benchmark-like sandbox data without releasing raw learner records**

The generated data is **not** intended to replace real learner records for final model deployment.

---

## 2. Why This Is a LAK Project

This is a learning analytics project because it connects directly to learner data governance, stakeholder-facing analytics, educational decision support, and fairness. It is not merely a generic synthetic tabular data project.

The LAK relevance comes from the following pain point:

> Raw learner data is difficult to share across institutions, research teams, teaching teams, and public benchmark settings. This makes early-warning systems, dashboards, reproducibility studies, and fairness audits hard to prototype and compare.

The project proposes a practical intermediate layer:

```text
Institutional raw learner data
        ↓ internal only
Aggregate Summary Card
        ↓ released / shared
Summary-only generator
        ↓
Synthetic learner cohort
        ↓
Early-warning prototype / fairness audit / dashboard simulation
```

This fits LAK because it focuses on how learner data can be analyzed, interpreted, communicated, and used for actionable teaching/learning insight while respecting institutional constraints.

---

## 3. What This Project Is NOT

This project should avoid the following claims:

1. **Not** claiming synthetic data can replace real learner data.
2. **Not** claiming generated synthetic students are realistic at the individual level.
3. **Not** claiming the method outperforms CTGAN/TVAE in a general synthetic data benchmark.
4. **Not** claiming summary-only generation can recover the full high-dimensional joint distribution.
5. **Not** claiming disclosure-aware suppression equals formal differential privacy.
6. **Not** treating TSTR as the only success criterion.

The correct claim is narrower and more defensible:

> Summary-only synthetic learner cohorts can preserve selected learning analytics insights, especially group-level risk patterns, fairness audit signals, and dashboard-level trends, but they should not be treated as full-fidelity replacements for raw learner records.

---

## 4. Key Insight

The central insight is:

> For many learning analytics workflows, institutions may not need to share row-level learner records. Carefully designed aggregate summaries may be sufficient to generate synthetic learner cohorts that preserve selected analytic insights while exposing substantially less individual-level information.

The phrase **selected analytic insights** is crucial. The project does not claim to reconstruct everything. It asks which insights can survive under different summary release designs.

Examples of selected LA insights:

- subgroup risk rates;
- high-risk group ranking;
- early-warning dashboard trends;
- assessment missingness patterns;
- fairness gap direction and magnitude;
- worst-group recall patterns;
- approximate prototype model behavior.

---

## 5. Main Research Questions

### RQ1: Summary Fidelity

**Can summary-only generators reproduce the released aggregate summaries?**

This evaluates whether the generated synthetic cohort accurately matches the released Summary Card.

Expected metrics:

- marginal total variation distance;
- pairwise/intersectional table error;
- group-outcome rate error;
- numerical moment error;
- missingness error;
- constraint violation rate.

---

### RQ2: Dashboard / Analytic Insight Fidelity

**Which summary granularity is sufficient to preserve dashboard-level and group-level learning analytics insights?**

This asks whether synthetic data can support stakeholder-facing summaries such as:

- risk rate by student group;
- weekly engagement trend;
- assessment missingness by group;
- high-risk group ranking;
- simulated advisor dashboard patterns.

---

### RQ3: Early-Warning Prototype Utility

**Can models prototyped on summary-only synthetic cohorts transfer to held-out real learner records?**

This is the TSTR-style evaluation:

```text
Train on synthetic cohort → Test on held-out real cohort
```

But it should be framed as **prototype-to-real transfer utility**, not as the sole measure of synthetic data quality.

Expected metrics:

- AUROC;
- AUPRC;
- balanced accuracy;
- macro-F1;
- top-10% recall;
- top-20% recall;
- precision@top-k%;
- Brier score;
- expected calibration error;
- utility ratio relative to raw-data upper bound.

---

### RQ4: Fairness Insight Fidelity

**Can summary-only synthetic cohorts preserve the fairness conclusions one would draw from raw learner data?**

The point is not merely whether the synthetic-trained model is fair. The point is whether the synthetic pipeline preserves fairness audit conclusions, such as:

- which groups are most at risk;
- which groups have high false negative rates;
- which intersectional groups are hardest to detect;
- whether equal opportunity gaps are visible;
- whether worst-group recall patterns are preserved.

Expected metrics:

- FNR gap error;
- TPR/equal opportunity gap error;
- worst-group recall error;
- worst-group agreement;
- high-FNR group overlap@K;
- Spearman/Kendall correlation of group fairness rankings;
- group calibration error.

---

### RQ5: Disclosure-Utility Trade-off

**How does increasing summary granularity affect analytic usefulness and small-cell disclosure risk?**

This is probably the most LAK-relevant research question.

The expected finding is:

> More detailed summaries improve analytic usefulness, but increase disclosure and governance burden.

Expected metrics:

- minimum released cell size;
- proportion of cells below k;
- suppression rate;
- rare-combination exposure;
- outcome homogeneity risk;
- unique synthetic combination rate;
- fallback rate from fine-grained to coarse-grained numerical summaries;
- utility-risk frontier.

---

## 6. Contributions

The paper should present four main contributions.

### Contribution 1: Summary Card for Learning Analytics

Define a standardized representation of aggregate summaries that institutions can release instead of raw learner records.

A Summary Card may include:

1. task metadata;
2. cohort metadata;
3. categorical marginal counts;
4. group × outcome counts;
5. selected pairwise/intersectional counts;
6. numerical feature means/std/quantiles;
7. missingness rates;
8. disclosure constraints such as minimum cell size;
9. intended LA use case.

This contribution answers:

> If an institution only releases summaries, which summaries are useful and safe enough for LA work?

---

### Contribution 2: Summary-Only Synthetic Learner Cohort Generator

Develop a generator that never accesses raw rows. It only consumes the Summary Card.

Core components:

1. disclosure-aware summary validation;
2. categorical joint reconstruction using IPF / maximum entropy;
3. categorical learner skeleton sampling;
4. numerical learning behavior synthesis using conditional moments;
5. missingness synthesis;
6. temporal and logical constraint repair;
7. final validation against released summaries.

---

### Contribution 3: Analytic Validity Evaluation Across Summary Granularity

Systematically compare summary levels:

- S1: one-way marginals;
- S2: group × outcome;
- S3: selected intersectional tables;
- S4: conditional numerical moments.

Evaluate which summary levels preserve:

- dashboard insight;
- early-warning prototype utility;
- fairness audit conclusions;
- subgroup risk patterns.

---

### Contribution 4: Disclosure-Aware Release Rules

Show that summary-only generation is not automatically safe.

Even aggregate summaries can leak sensitive group structure if they include very small cells such as:

```text
disability = yes × low education × region = X × outcome = withdrawn, count = 1
```

Therefore, the framework includes:

- k-minimum cell size;
- suppression;
- category merging;
- category coarsening;
- fallback to coarser summaries;
- do-not-generate-separately rules for rare groups.

---

## 7. Method Name

Recommended method name:

> **SUMMIT-LA: Summary-to-Microdata Synthesis for Learning Analytics**

Alternative:

> **SAGE-LA: Summary-based Aggregate Generation for Learning Analytics**

Recommendation: use **SUMMIT-LA**, because it directly communicates the core task: summary-to-microdata.

---

## 8. Method Overview

### 8.1 Full Pipeline

```text
Raw institutional learner data
        ↓
Aggregate Summary Card extraction
        ↓
Disclosure-aware summary validation
        ↓
Categorical joint reconstruction
        ↓
Categorical synthetic learner sampling
        ↓
Conditional numerical feature synthesis
        ↓
Missingness synthesis
        ↓
Constraint repair and validation
        ↓
Synthetic learner cohort
        ↓
Learning analytics evaluation
```

In experiments, researchers have raw data only for evaluation. The generator is restricted to Summary Card access.

---

## 9. Summary Card Design

### 9.1 Summary Card Components

| Component | Description | LA Purpose |
|---|---|---|
| Task metadata | task type, prediction week, target outcome, intended use | prevents misuse |
| Cohort metadata | course/module, term, sample size, inclusion rules | defines population |
| Categorical marginals | counts of gender, disability, education, age, deprivation, etc. | population structure |
| Group × outcome tables | count(group × outcome) | subgroup risk |
| Selected intersections | count(group1 × group2 × outcome) | fairness-relevant interaction |
| Numerical summaries | mean/std/quantiles of clicks, scores, delays | early-warning features |
| Missingness summaries | assessment missingness, inactivity, late submission | LA process signals |
| Release policy | k threshold, suppression, coarsening | governance and safety |

---

### 9.2 Summary Granularity Levels

| Level | Name | Released Summaries | Expected Usefulness | Expected Risk |
|---|---|---|---|---|
| S0 | outcome-only | count(outcome), N | very low | very low |
| S1 | one-way marginals | count(Cᵢ), count(Y) | low | low |
| S2 | group-outcome | S1 + count(Cᵢ × Y) | medium for dashboards | medium |
| S3 | selected intersections | S2 + count(Cᵢ × Cⱼ × Y) | high for fairness audits | high |
| S4 | conditional moments | S3 + numerical moments by group/outcome/week | high for early-warning prototypes | highest |
| S5 optional | correlation-enhanced | S4 + selected numeric correlations | possible utility gain | high disclosure burden |

Main paper should focus on S1–S4.

---

## 10. Disclosure-Aware Summary Validation

### 10.1 Minimum Cell Rule

Use a minimum cell-size threshold:

```text
k_min = 10
```

Sensitivity analysis:

```text
k_min ∈ {5, 10, 20}
```

If any released table contains:

```text
cell count < k_min
```

then apply one of:

1. suppress the cell;
2. merge categories;
3. coarsen variables;
4. fallback to lower summary level;
5. do not generate that rare group separately.

---

### 10.2 Example Coarsening Rules

| Variable | Fine Categories | Coarse Categories |
|---|---|---|
| age_band | 0-35, 35-55, 55+ | young/mid/older or merge rare group |
| highest_education | multiple levels | low/medium/high |
| IMD_band | many deprivation bands | low/middle/high |
| region | many geographic regions | optional removal or large regions |
| previous attempts | integer | 0 / 1 / 2+ |
| studied credits | numeric | low / normal / high |

---

## 11. Categorical Joint Reconstruction

Let categorical variables be:

```text
C = (C1, C2, ..., Cm)
Y = outcome
```

Goal:

```text
Estimate P(C1, C2, ..., Cm, Y)
```

using only released marginal/intersectional constraints.

### 11.1 Maximum Entropy Formulation

```text
maximize      H(P)
subject to    A_j P = b_j, for all released summaries j
              P(c, y) ≥ 0
              Σ_{c,y} P(c,y) = 1
```

Alternative formulation:

```text
minimize KL(P || P0)
subject to released summary constraints
```

where `P0` is a simple prior such as independent marginals or uniform.

### 11.2 Practical Algorithm

Use:

- Iterative Proportional Fitting (IPF);
- raking;
- generalized IPF;
- relaxed maximum entropy if constraints are inconsistent.

### 11.3 Handling Inconsistent Summaries

Real summaries may be inconsistent due to rounding, suppression, or noise.

Use relaxed objective:

```text
minimize KL(P || P0) + Σ_j λ_j ||A_jP - b_j||²
```

High-trust summaries, such as total N and outcome counts, receive larger weights.

---

## 12. Sampling Categorical Synthetic Learners

After estimating the joint distribution, sample synthetic categorical learner profiles:

```text
n(c, y) ~ Multinomial(N, P(c, y))
```

or use deterministic rounding:

```text
n(c, y) = round(N × P(c, y))
```

Synthetic categorical skeleton:

```text
synthetic_id
gender
disability
highest_education
age_band
IMD_band
previous_attempts_bin
studied_credits_bin
outcome
```

---

## 13. Numerical Learning Feature Synthesis

For each prediction week, generate numerical features conditional on group and outcome.

Example weeks:

```text
week 4
week 8
week 12
```

Example features:

```text
cumulative_clicks_week_t
active_days_week_t
resource_diversity_week_t
assessment_score_mean_week_t
assessment_submitted_count_week_t
assessment_missing_week_t
assessment_delay_week_t
```

### 13.1 Recommended Distributions

| Feature Type | Distribution | Rationale |
|---|---|---|
| cumulative clicks | zero-inflated negative binomial or log-normal | skewed and many low-activity learners |
| active days | binomial or beta-binomial | bounded count |
| assessment score | beta scaled to [0,100] or truncated normal | bounded continuous score |
| submission delay | hurdle log-normal or negative binomial | skewed delay distribution |
| missingness | Bernoulli | binary missing/not missing |
| resource diversity | bounded count distribution | finite number of resource types |

### 13.2 Conditional Generation

Use conditional summaries such as:

```text
mean/std/quantiles(feature | group, outcome, week)
missingness_rate(feature | group, outcome, week)
```

When a fine group violates k-min threshold, fallback to coarser summaries:

```text
group × outcome × week
        ↓ if cell < k
group × week
        ↓ if cell < k
outcome × week
        ↓ if cell < k
global × week
```

---

## 14. Temporal and Logical Constraints

For early-warning settings, avoid time leakage.

For week 4 models, use only features observed by week 4.
For week 8 models, use only features observed by week 8.
For week 12 models, use only features observed by week 12.

Cumulative features must be monotonic:

```text
clicks_week4 ≤ clicks_week8 ≤ clicks_week12
active_days_week4 ≤ active_days_week8 ≤ active_days_week12
submitted_count_week4 ≤ submitted_count_week8 ≤ submitted_count_week12
```

Better strategy:

```text
generate increments → accumulate
```

Example:

```text
clicks_0_4
clicks_5_8
clicks_9_12
```

then:

```text
clicks_week4 = clicks_0_4
clicks_week8 = clicks_0_4 + clicks_5_8
clicks_week12 = clicks_0_4 + clicks_5_8 + clicks_9_12
```

---

## 15. Repair and Validation

After generation, validate:

```text
summary error ≤ tolerance
outcome rate error ≤ tolerance
group count error ≤ tolerance
numerical moment error ≤ tolerance
small-cell violation = 0
temporal violation = 0
logical violation = 0
```

Repair options:

1. categorical weight repair;
2. outcome reassignment under constraints;
3. resampling numerical features;
4. moment matching adjustment;
5. monotonic projection for temporal features;
6. category coarsening if rare profiles appear.

---

## 16. Datasets

## 16.1 Main Dataset: OULAD

**Role:** main learning analytics dataset.

OULAD is suitable because it includes:

- course/module information;
- student demographic/background data;
- registration information;
- assessment data;
- VLE/LMS clickstream summaries;
- final outcomes.

### Main Task

```text
Early-warning prediction:
week 4 / week 8 / week 12 → final fail-or-withdraw risk
```

### Label

Binary label:

```text
at-risk = Fail + Withdrawn
not-at-risk = Pass + Distinction
```

Optional appendix:

```text
Withdrawn / Fail / Pass-or-Distinction
```

### Feature Groups

| Type | Example Features |
|---|---|
| demographics | gender, age_band, highest_education, IMD_band, disability, region |
| enrollment | previous attempts, studied credits, module, presentation |
| VLE engagement | cumulative clicks, active days, resource type clicks, resource diversity |
| assessment | submitted count, average score, missing assessment, late submission |
| temporal windows | week 4, week 8, week 12 |

### Split

Main split:

```text
70% raw train → extract Summary Card
30% raw test → held-out real evaluation
```

Important:

```text
The generator only sees the Summary Card extracted from raw train.
The generator never sees raw train rows.
Raw test is used only for evaluation.
```

Optional robustness split:

```text
leave-one-module-presentation-out
```

---

## 16.2 Stress-Test Dataset: UCI Student Performance

**Role:** small educational dataset stress test.

Why useful:

- small N;
- many categorical features;
- sparse intersectional cells;
- good for exposing small-cell disclosure risk.

### Task

```text
Predict low final performance:
G3 < 10 vs G3 ≥ 10
```

Two versions:

1. early version: exclude G1/G2;
2. grade-informed version: include G1/G2 to predict final risk.

Expected use:

> Show that fine-grained summaries become risky and unstable in small educational datasets.

---

## 17. Baselines

Baselines must be separated by data access assumption.

---

### 17.1 Summary-Only Baselines

These are the fair baselines because they do not access raw rows.

| ID | Method | Raw Row Access? | Description |
|---|---|---:|---|
| B0 | outcome-only sampler | No | only matches outcome prevalence |
| B1 | independent marginal sampler | No | matches one-way marginals, assumes independence |
| B2 | outcome-conditioned independent sampler | No | matches P(Cᵢ  Y), weak task-aware baseline |
| B3 | group-outcome stratified sampler | No | matches protected group × outcome counts |
| B4 | IPF / max-entropy categorical sampler | No | matches multiple marginal/intersectional constraints |
| B5 | IPF + conditional numerical moments | No | main generator without disclosure repair |
| B6 | SUMMIT-LA full | No | IPF + moments + disclosure-aware suppression/coarsening/repair |

B6 is the full proposed method.

---

### 17.2 Raw-Access Oracle References

These are **not** direct baselines. They access raw rows.

| ID | Method | Raw Row Access? | Role |
|---|---|---:|---|
| R1 | real-data training | Yes | upper bound |
| R2 | CTGAN | Yes | raw-access oracle reference |
| R3 | TVAE | Yes | raw-access oracle reference |
| R4 optional | GaussianCopula / Bayesian network | Yes | classical raw-access reference |

### How to Explain CTGAN/TVAE

Do not say:

> We do not need CTGAN/TVAE because our method is better.

Say:

> CTGAN and TVAE solve a different problem. They require row-level training data. Our setting assumes institutions only release aggregate summaries. Therefore CTGAN/TVAE are raw-access oracle references, not direct baselines.

This distinction is critical.

---

## 18. Metrics

## 18.1 Summary Fidelity Metrics

### Marginal Total Variation Distance

```text
TVD(C) = 0.5 × Σ_c |P_syn(c) - P_summary(c)|
```

Report:

```text
mean TVD across variables
max TVD across variables
```

### Pairwise / Intersectional Table Error

```text
Normalized L1 Error = Σ_i |n_syn,i - n_summary,i| / N
```

Alternative:

```text
Jensen-Shannon divergence
```

### Group-Outcome Risk-Rate Error

```text
RiskRateError(g) = |P_syn(Y=1 | g) - P_real_or_summary(Y=1 | g)|
```

Report:

```text
mean group risk error
max group risk error
worst-decile group risk error
```

### Numerical Moment Error

```text
Mean Error = |μ_syn - μ_summary| / σ_summary
Std Error = |σ_syn - σ_summary| / σ_summary
Quantile Error = mean_q |Q_syn(q) - Q_summary(q)|
```

### Missingness Error

```text
MAE of missingness rates by group × outcome × week
```

### Constraint Violation Rate

Examples:

```text
score outside [0,100]
week8 clicks < week4 clicks
generated unsupported category
```

---

## 18.2 Dashboard Insight Fidelity Metrics

### Group Risk MAE

```text
MAE_group_risk = mean_g |risk_syn(g) - risk_real(g)|
```

### High-Risk Group Ranking Correlation

```text
Spearman ρ
Kendall τ
NDCG@K
```

### Top-K High-Risk Group Overlap

```text
Overlap@K = |TopK_real ∩ TopK_syn| / K
```

### Weekly Engagement Trend Fidelity

```text
Trend RMSE
Trend correlation
```

For example:

```text
mean cumulative clicks by group × week
assessment missingness by group × week
```

### Dashboard Conclusion Agreement

Examples of dashboard conclusions:

```text
highest-risk demographic group
largest missingness gap group
lowest engagement group
largest week4-to-week8 recovery group
```

Evaluate whether the synthetic dashboard leads to the same conclusion as the real dashboard.

---

## 18.3 Prototype-to-Real Utility / TSTR Metrics

Setting:

```text
Train model on synthetic cohort
Test model on held-out real learner test set
```

Main model:

```text
Logistic Regression
```

Stress-test model:

```text
LightGBM or Random Forest
```

Metrics:

| Metric | Purpose |
|---|---|
| AUROC | ranking quality |
| AUPRC | imbalanced outcome sensitivity |
| balanced accuracy | class imbalance robustness |
| macro-F1 | minority class performance |
| top-10% recall | advisor limited-intervention scenario |
| top-20% recall | robustness |
| precision@top-10% | intervention list quality |
| Brier score | calibration |
| Expected Calibration Error | probability calibration |
| utility ratio | relative to raw-data upper bound |

### Utility Ratio

For AUROC:

```text
UtilityRatio = (AUROC_syn - 0.5) / (AUROC_real - 0.5)
```

For top-10% recall:

```text
UtilityRatio = Recall@10_syn / Recall@10_real
```

---

## 18.4 Fairness Insight Fidelity Metrics

Protected groups:

```text
gender
disability
age_band
highest_education
IMD_band
```

Intersectional groups:

```text
disability × education
gender × age_band
IMD × education
gender × disability
```

Prediction fairness metrics:

| Metric | Meaning |
|---|---|
| FNR gap | max_g FNR_g - min_g FNR_g |
| TPR gap / equal opportunity gap | max_g TPR_g - min_g TPR_g |
| worst-group recall | min_g Recall_g |
| FPR gap | max_g FPR_g - min_g FPR_g |
| group ECE | calibration by group |
| group Brier score | probability quality by group |

Fairness insight fidelity metrics:

```text
FairnessGapError = |Gap_syn - Gap_real|
WorstGroupAgreement = 1[worst_group_syn = worst_group_real]
HighFNRGroupOverlap@K
Spearman correlation of group FNR rankings
```

---

## 18.5 Disclosure Risk Metrics

### Released Summary Risk

| Metric | Definition |
|---|---|
| min cell size | smallest released cell |
| small-cell proportion | cells with count < k |
| suppression rate | fraction of cells suppressed/coarsened |
| high-dimensional sparsity | nonzero small cells in S3/S4 tables |
| outcome homogeneity risk | small cells with high P(Y=y | cell) |

### Synthetic Exposure Risk

| Metric | Definition |
|---|---|
| rare-combination exposure | synthetic records supported by small released cells |
| unique synthetic combination rate | unique categorical profiles / N |
| unsupported combination rate | records unsupported by released constraints |
| fallback rate | frequency of fallback from fine to coarse numerical summaries |

### Empirical Diagnostic Only

Optional:

```text
nearest-neighbor distance to raw training records
```

But explain:

> This is an empirical diagnostic, not evidence of memorization, because the generator never accesses raw rows.

---

## 19. Experimental Design

## Experiment 1: Summary Richness Ablation

Compare:

```text
S1 → S2 → S3 → S4
```

For each level, run:

```text
B1, B2, B4, B5, B6
```

Main questions:

- Is one-way summary enough?
- Does group × outcome improve dashboard fidelity?
- Do selected intersections improve fairness audit fidelity?
- Do conditional numerical moments improve TSTR?
- How does disclosure risk change from S1 to S4?

Expected outcome:

| Level | Expected Finding |
|---|---|
| S1 | good one-way fidelity, poor fairness/TSTR |
| S2 | better subgroup risk and dashboard fidelity |
| S3 | better intersectional fairness, higher small-cell risk |
| S4 | better early-warning prototype utility, highest disclosure burden |

---

## Experiment 2: Generator Component Ablation

Compare:

```text
Independent marginal sampler
Outcome-conditioned sampler
IPF categorical only
IPF + numerical moments
SUMMIT-LA full
```

Purpose:

1. isolate value of IPF;
2. isolate value of conditional numerical moments;
3. isolate value/cost of disclosure-aware repair.

---

## Experiment 3: Early-Warning Temporal Evaluation

Dataset:

```text
OULAD
```

Prediction weeks:

```text
week 4
week 8
week 12
```

Report:

```text
AUROC
AUPRC
top-10% recall
calibration
utility ratio
```

Expected:

- week 4 is hardest;
- week 8 improves;
- week 12 performs best;
- S4 helps most because it contains conditional learning-behavior moments.

---

## Experiment 4: Fairness Audit Fidelity

Evaluate whether synthetic data preserves fairness conclusions.

Compare:

```text
real-data model fairness conclusions
synthetic-trained model fairness conclusions
synthetic cohort group risk conclusions
```

Main metrics:

```text
FNR gap error
worst-group agreement
high-FNR group overlap@K
Spearman correlation of group FNR rankings
```

---

## Experiment 5: Disclosure-Utility Frontier

Plot:

```text
x-axis: disclosure risk
y-axis: analytic utility
```

Possible utility measures:

```text
dashboard fidelity
fairness ranking correlation
TSTR utility ratio
```

Possible risk measures:

```text
small-cell proportion
rare-combination exposure
outcome homogeneity risk
```

Points:

```text
S1, S2, S3, S4
```

Markers:

```text
k = 5, 10, 20
```

This is likely the most important figure.

---

## Experiment 6: Raw-Access Oracle Comparison

Include CTGAN/TVAE only as contextual references.

Setting:

```text
CTGAN/TVAE train on raw training rows
generate synthetic train set
train early-warning model on generated set
test on held-out real test
```

Important label in table:

```text
Requires row-level training data: Yes
```

Interpretation:

- If CTGAN/TVAE outperform SUMMIT-LA, that is expected.
- They have stronger access assumptions.
- SUMMIT-LA is useful when raw rows cannot be shared.

---

## Experiment 7: Small-Data Stress Test

Dataset:

```text
UCI Student Performance
```

Task:

```text
G3 < 10 vs G3 ≥ 10
```

Run:

```text
S1-S4
k = 5, 10, 20
```

Expected:

- S3/S4 produce many small cells;
- suppression/coarsening becomes necessary;
- utility may drop;
- demonstrates realistic limitation of summary-only release.

---

## 20. Figure Plan

### Figure 1: Problem Setting and Access Assumption

Show:

```text
Institution raw data → Summary Card → External generator → Synthetic cohort → LA use cases
```

Must highlight:

```text
Generator does not access raw rows.
Raw rows are used only for evaluation.
```

---

### Figure 2: Summary Card Hierarchy

Show S1–S4 as layered blocks:

```text
S1 one-way marginals
S2 + group × outcome
S3 + selected intersections
S4 + conditional numerical moments
```

---

### Figure 3: Method Pipeline

Show:

```text
summary validation
IPF/max-ent categorical reconstruction
synthetic skeleton sampling
conditional numerical synthesis
constraint repair
synthetic cohort validation
```

---

### Figure 4: Summary Fidelity Heatmap

Rows:

```text
summary constraints
```

Columns:

```text
methods / summary levels
```

Color:

```text
error
```

---

### Figure 5: Early-Warning Utility Across Weeks

x-axis:

```text
week 4 / week 8 / week 12
```

y-axis:

```text
AUROC utility ratio or top-10% recall
```

Lines:

```text
S1, S2, S3, S4, raw upper bound
```

---

### Figure 6: Fairness Insight Fidelity Scatter

x-axis:

```text
real-data group FNR or risk rate
```

y-axis:

```text
synthetic-derived group FNR or risk rate
```

Each point:

```text
a group or intersectional group
```

Add identity line.

---

### Figure 7: Utility-Risk Frontier

x-axis:

```text
small-cell disclosure risk
```

y-axis:

```text
analytic utility
```

Points:

```text
S1-S4 under different k thresholds
```

---

### Figure 8: High-Risk Group Ranking Comparison

Show top-risk groups in real vs synthetic.

Possible visual:

```text
slope chart
bar comparison
rank correlation plot
```

---

### Figure 9: Disclosure Impact of Suppression/Coarsening

Show:

```text
suppression rate
small-cell proportion
utility loss
```

across S1-S4 and k thresholds.

---

### Figure 10: Example Dashboard Simulation

Side-by-side comparison:

```text
real dashboard vs synthetic dashboard
```

Include:

- risk by group;
- weekly clicks by group;
- assessment missingness by group.

This figure is useful for LAK reviewers because it connects the method to stakeholder-facing analytics.

---

## 21. Table Plan

### Table 1: Dataset and Task Summary

| Dataset | N | Task | Features | Time Points | Role |
|---|---:|---|---|---|---|
| OULAD | large LA dataset | fail/withdraw prediction | demographics, VLE, assessment | week 4/8/12 | main |
| UCI Student Performance | small education dataset | low final grade prediction | demographic, school, grade | static/early grade | stress test |

---

### Table 2: Summary Levels

| Level | Released Info | Expected Utility | Expected Risk |
|---|---|---|---|
| S1 | one-way marginals | low | low |
| S2 | group × outcome | medium | medium |
| S3 | selected intersections | high fairness utility | high |
| S4 | conditional numerical moments | high early-warning utility | highest |

---

### Table 3: Baselines and Access Assumptions

| Method | Summary-Only? | Raw Rows? | Main Comparison? |
|---|---:|---:|---:|
| independent marginal | yes | no | yes |
| outcome-conditioned | yes | no | yes |
| IPF categorical | yes | no | yes |
| IPF + moments | yes | no | yes |
| SUMMIT-LA full | yes | no | yes |
| real-data training | no | yes | upper bound |
| CTGAN | no | yes | oracle only |
| TVAE | no | yes | oracle only |

---

### Table 4: Main Results

Rows:

```text
method × summary level
```

Columns:

```text
summary fidelity
dashboard fidelity
AUROC
AUPRC
top-10% recall
fairness ranking correlation
FNR gap error
small-cell exposure rate
```

---

### Table 5: Robustness / Sensitivity

| Factor | Values |
|---|---|
| k threshold | 5, 10, 20 |
| synthetic sample size | 1×N, 2×N, 5×N |
| downstream model | Logistic Regression, LightGBM |
| split strategy | random split, module-presentation split |
| numerical generator | simple moments, optional copula |

---

## 22. Statistical Reporting

Recommended repeated runs:

```text
5 random splits × 5 synthetic seeds
```

Minimum acceptable version:

```text
3 random splits × 5 synthetic seeds
```

Report:

```text
mean ± 95% bootstrap confidence interval
```

Avoid overemphasizing p-values. LAK reviewers will care more about:

- effect size;
- practical difference;
- stakeholder usefulness;
- governance trade-off;
- failure cases.

---

## 23. Expected Findings

The ideal result narrative does not require the method to win every metric.

### Finding 1

**One-way summaries are insufficient.**

S1 can reproduce marginal distributions but fails to preserve group risk, fairness patterns, and TSTR utility.

### Finding 2

**Group × outcome summaries are the minimum useful layer for LA dashboards.**

S2 improves subgroup risk fidelity and high-risk dashboard conclusions.

### Finding 3

**Selected intersectional summaries are necessary for fairness audit fidelity.**

S3 improves high-risk group ranking, worst-group agreement, and FNR-gap fidelity.

### Finding 4

**Conditional numerical moments are necessary for early-warning prototype utility.**

S4 improves TSTR metrics, especially AUROC, AUPRC, and top-10% recall.

### Finding 5

**Analytic gains come with disclosure costs.**

S3/S4 introduce more small cells, rare profiles, and outcome-homogeneous cells.

### Finding 6

**Disclosure-aware coarsening improves safety at measurable utility cost.**

The full SUMMIT-LA method may lose some utility compared with non-suppressed IPF+moments, but substantially reduces disclosure exposure.

---

## 24. Handling TSTR Risk

TSTR may fail or be weak. This should not kill the paper if framed correctly.

### Do Not Frame TSTR As

```text
The main proof that synthetic data is high quality.
```

### Frame TSTR As

```text
The strictest stress test for whether summary-only cohorts support transferable early-warning prototype models.
```

### If TSTR Is Weak

Interpret it as:

> Coarse aggregate summaries are insufficient for training transferable predictive models, although they may still support dashboard simulation and fairness audit training.

### If S4 Improves TSTR But Does Not Match Raw Upper Bound

Interpret it as:

> Conditional behavioral moments improve prototype utility, but summary-only cohorts should not replace raw-data model training.

### If Logistic Regression Works But LightGBM Fails

Interpret it as:

> Summary-only cohorts are better suited for low-complexity interpretable prototypes than for high-capacity predictive modeling.

---

## 25. How to Discuss CTGAN/TVAE

This paragraph can be reused directly in the paper:

> Deep tabular generators such as CTGAN and TVAE are designed for a raw-row-access setting: they learn from row-level tabular records and generate synthetic rows. In contrast, our setting assumes that institutions do not release row-level learner records and only approve aggregate summaries. We therefore compare SUMMIT-LA primarily against summary-only baselines and include CTGAN/TVAE only as raw-access oracle references.

This prevents reviewers from treating CTGAN/TVAE as direct baselines.

---

## 26. Minimum Viable Paper Version

If time is limited, do this:

### Datasets

```text
OULAD main
UCI Student Performance stress test
```

### Summary Levels

```text
S1, S2, S3, S4
```

### Methods

```text
Independent marginal sampler
Outcome-conditioned sampler
IPF categorical
IPF + conditional moments
SUMMIT-LA full with k-suppression
```

### Downstream Models

```text
Logistic Regression main
LightGBM appendix or stress test
```

### Core Metrics

```text
1. marginal TVD
2. group-outcome risk MAE
3. numerical moment error
4. high-risk group Spearman correlation
5. AUROC
6. AUPRC
7. top-10% recall
8. FNR gap error
9. worst-group agreement
10. small-cell exposure rate
```

### Core Figures

```text
Figure 1: problem setting
Figure 2: summary levels
Figure 3: summary fidelity heatmap
Figure 4: TSTR across weeks
Figure 5: fairness ranking scatter
Figure 6: utility-risk frontier
```

This is enough for a strong LAK short paper and possibly a full paper if results are robust.

---

## 27. Recommended Paper Structure

### 1. Introduction

- raw learner data sharing is difficult;
- existing LA tools need learner-level tables;
- aggregate summaries are easier to release but less directly usable;
- propose summary-only synthetic learner cohorts;
- focus on early-warning, fairness audit, dashboard simulation;
- introduce utility-risk trade-off.

### 2. Related Work

Organize into:

1. learning analytics data sharing and privacy;
2. synthetic educational / tabular data;
3. early-warning systems;
4. fairness in learning analytics;
5. aggregate-to-microdata reconstruction.

### 3. Problem Formulation

Define:

- raw learner dataset;
- Summary Card;
- summary-only access setting;
- synthetic cohort;
- LA task utility;
- disclosure risk.

### 4. Method: SUMMIT-LA

Explain:

- Summary Card design;
- disclosure-aware validation;
- IPF / max-entropy categorical reconstruction;
- conditional numerical feature synthesis;
- repair and validation.

### 5. Experiments

Explain:

- datasets;
- tasks;
- summary levels;
- baselines;
- downstream models;
- metrics;
- repeated runs.

### 6. Results

Organize by RQ, not by metric dump.

### 7. Discussion

Discuss:

- which summaries are enough;
- which LA uses are supported;
- which uses are not supported;
- implications for institutional data governance;
- disclosure-utility frontier.

### 8. Limitations

Must include:

- no full joint distribution recovery;
- no individual-level realism guarantee;
- no formal DP guarantee unless explicitly added;
- TSTR not guaranteed;
- summary design is task-dependent;
- small data requires aggressive coarsening.

### 9. Conclusion

Reiterate:

> Summary-only synthetic cohorts are best understood as a privacy-aware prototyping and audit layer for learning analytics, not as a replacement for raw learner data.

---

## 28. Reviewer Concern → Response

### Concern 1: “Isn’t this just IPF?”

Response:

> IPF is one component. The contribution is a learning-analytics release framework: defining useful Summary Cards, studying summary granularity, evaluating early-warning/fairness/dashboard validity, and quantifying disclosure-utility trade-offs.

### Concern 2: “TSTR is not strong.”

Response:

> The project does not claim raw-data replacement. TSTR is a stress test. The broader question is which LA workflows remain viable under aggregate-only release.

### Concern 3: “Why not use CTGAN/TVAE?”

Response:

> CTGAN/TVAE require row-level training data, which violates the summary-only release setting. They are raw-access oracle references, not direct baselines.

### Concern 4: “Why generate synthetic rows instead of just publishing dashboards?”

Response:

> Many LA tools, fairness pipelines, teaching workshops, and prototype systems expect learner-level tables. Summary-to-cohort synthesis provides an interoperability layer between aggregate release and existing LA workflows.

### Concern 5: “Aggregate summaries can still leak information.”

Response:

> Exactly. This is why disclosure-aware validation, small-cell suppression, coarsening, and utility-risk analysis are central contributions.

---

## 29. Implementation Checklist

A complete codebase should include:

```text
run_experiment.py
```

as a main experiment controller.

Expected modules:

```text
data/
  download_oulad.py
  process_oulad.py
  download_uci_student.py
  process_uci_student.py

summit_la/
  summary_card.py
  disclosure.py
  ipf.py
  generators.py
  baselines.py
  metrics_summary.py
  metrics_utility.py
  metrics_fairness.py
  metrics_disclosure.py
  plots.py
  models.py
  config.py

experiments/
  run_oulad.py
  run_uci.py
  configs/

tests/
  test_summary_card.py
  test_generators.py
  test_metrics.py

results/
  tables/
  figures/
```

The main runner should allow controlling:

```text
--dataset oulad|uci|toy
--summary_levels S1,S2,S3,S4
--methods independent,outcome_conditioned,ipf,ipf_moments,summit_full
--model logistic|lightgbm
--min_cell 10
--seeds 1 2 3 4 5
--download
--process
--make_plots
--include_oracles
```

---

## 30. Final Project Essence

The project should be remembered as:

> A LAK data-sharing and governance paper that studies whether aggregate summaries can be transformed into useful synthetic learner-level cohorts for early-warning prototyping, fairness audit, and dashboard simulation. The core contribution is not a SOTA generator, but a framework for deciding what aggregate information is sufficient, useful, and safe to release.

The most important sentence:

> **More summary improves analytic usefulness, but increases disclosure and governance burden.**

The second most important sentence:

> **Summary-only synthetic cohorts can support selected LA workflows, but they should not replace raw learner records for final model training or deployment.**

