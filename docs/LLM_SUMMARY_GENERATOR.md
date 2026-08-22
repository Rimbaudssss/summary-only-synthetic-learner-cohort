# LLM-Plan: summary-only LLM generation protocol

## Status

This is a design contract. The repository does not yet contain an LLM API adapter, has made no LLM API calls, and has no LLM results.

## Recommended architecture

```text
public Summary Card
  -> pseudonymized allowlist projection
  -> API model
  -> constrained JSON generation plan
  -> local schema/privacy validation
  -> deterministic local executor
  -> synthetic cohort
```

The LLM returns a plan, not executable code and not the full cohort. Direct API row generation may be tested only as a capped feasibility study because its cost grows with rows × columns and cross-chunk consistency is difficult to guarantee.

## Outbound boundary

The request may contain only:

- schema version, requested cohort size, and Summary Card level;
- pseudonymized field identifiers, field roles, and public category levels;
- released table identifiers, dimensions, and counts;
- released numerical moments;
- public release policy and aggregate release diagnostics;
- protected/intersection definitions using pseudonymous identifiers.

It must never contain learner rows or IDs, split indices, held-out records or labels, test metrics, suppressed-cell identities or values, evaluator-only raw minima, privacy-attack outputs, file paths, institution names, API keys, or another method's synthetic rows.

The exporter must use an allowlist, reject unknown keys and non-finite JSON values, and hash the canonical payload. Dataset names, field names, and category labels are pseudonymized locally and restored only after response validation; the release tier (S1–S4) remains explicit. This limits the opportunity to exploit memorized UCI/OULAD semantics rather than the supplied summaries.

## Constrained plan

The response is a strict, non-executable JSON DSL. It may specify:

- categorical joint columns and references to released constraints;
- priorities and released-table fallbacks;
- a fixed allocation rule such as largest remainder;
- numerical distribution families and references to released moment hierarchies;
- a small enum of local repair rules.

All objects use `additionalProperties: false`. Every reference must resolve to the input card. Free-form code, expressions, URLs, paths, tool calls, unknown categories, and empirical numeric literals are forbidden. The model may choose structure and fallbacks but may not invent counts, means, or standard deviations.

## Validation and failure policy

1. Strict JSON parse.
2. JSON Schema validation.
3. Card hash, field-role, reference, support, and joint-grid checks.
4. Inbound/outbound denylist and numeric-literal checks.
5. Small local dry run.
6. Full-cohort validation of exact row count, columns, types, finite numerics, released support, and allowed ranges.

The initial protocol permits at most one schema-repair retry using only the same public payload and validator errors. A second invalid response is `failed_generation`. Manual editing, best-of-N selection using held-out performance, silent row copying, and post hoc prompt tuning on the test set are prohibited.

## Reproducibility, cost, and governance

Cache the exact response and record provider, model snapshot, API version, region, timestamp, prompt/schema/card hashes, decoding parameters, response ID, retry count, token counts, latency, price-sheet date, measured cost, plan hash, `split_seed`, `plan_seed`, and local `synthesis_seed`.

An API seed is only best-effort reproducibility. A cached valid plan plus a fixed local seed must reproduce the local cohort exactly.

Use an institution-approved provider configuration covering retention, training use, region, and data-processing terms. The Summary Card is a disclosure-controlled artifact but is not differentially private. Sending it to an API creates a new authorized recipient and provides no new formal privacy guarantee.

## Experiment gate

Access-matched methods are Independent, Y-conditioned, IPF, SUMMIT-LA, LLM-Plan, and a heuristic plan using the same local executor. Real, CTGAN, TVAE, and TabDDPM remain full-row-access references.

Before the full matrix, run an UCI S4 gate with five learner-disjoint split seeds, three independent plan calls per card, and three local synthesis seeds per plan. Prespecify validity, target-support, cost, and failure-rate criteria before inspecting held-out utility. If the gate passes, extend LLM-Plan to S1-S4 and all learner-disjoint task instances.

Inference treats data splits—not API calls or generated rows—as independent units. Plan and sampling variability are reported separately, and invalid calls remain in the success-rate denominator.
