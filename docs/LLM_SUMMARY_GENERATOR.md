# LLM summary-only generator

## Status and role

The repository defines an external LLM direct-generation baseline but does not
make API calls automatically. For each dataset, a user supplies all three
released S4 Summary Cards in one request. The model returns three seed-matched
CSVs in that same response. Accepted artifacts are placed under
`LLM/synthetic_data`. The maintained experiment has three providers, three
datasets, and three seeds; until all 27 files pass validation, no LLM result may
be reported.

The LLM baseline uses released Summary Cards rather than learner rows. Each
request includes three replicate Cards, whereas each local generator receives
one Card at a time. This shared context limits a strict single-Card
access-matched interpretation. Learner rows, IDs, split membership, held-out
records, test metrics, privacy-attack outputs, and other generators' samples
are excluded from the outbound payload. CTGAN, TVAE, and TabDDPM use raw rows.

## Fixed experiment

Only the richest S4 release is used for the LLM comparison. The S1--S4 minimum-
information question is answered by the local generators, avoiding a large and
costly LLM tier-by-replicate matrix. The three paired runs use the prespecified
replicate seeds `0`, `1`, and `2`. Each accepted LLM artifact is bound to the
corresponding replicate Card. A provider's optional sampling seed is retained
only as artifact provenance; it is not a second experimental seed axis.

There is one UCI task, one prospective OULAD day-56 task, and one prospective
HarvardX day-28 disengagement task. For each provider, this produces three
dataset-level requests and nine CSVs; across ChatGPT, DeepSeek, and Grok there
are 27 accepted CSVs. Each request receives the three Cards together and returns
three separate CSVs; the files are never merged. Split seeds, not API calls or
generated rows, are the independent units for reported uncertainty.

## Boundary and validation

Each outbound payload contains the three canonical S4 Cards for one dataset plus
the three requested sizes, exact target quotas, output schemas, and replicate
identifiers. A valid response must have:

- exactly the real training-cohort row count and target counts;
- exactly `target + categorical_cols + numeric_cols`, with no IDs or extra fields;
- only released categorical levels;
- finite non-missing numerics inside released bounds;
- no forbidden post-landmark or full-course variables;
- validation metadata recording the Card and output hashes, replicate,
  schema, exact target counts, and validation status.

At most two complete retries are permitted for schema or constraint failures.
Repairs may enforce only information already present in the Card. Manual row
editing, best-of-N selection by held-out utility, test-set prompt tuning, and
silent removal of failed calls are prohibited.

An API seed does not guarantee reproducibility across model versions. The
retained validator manifest records accepted CSVs and validation; it does not
establish that complete request logs, model snapshots, or retry histories are
available. Sending a disclosure-controlled Card to an API also creates a new
authorized recipient; it does not create differential privacy or another formal
privacy guarantee.

The executable batch prompts, exact per-split quotas, filenames, validation
rules, and manifest schema are specified in
[`LLM/README.md`](../LLM/README.md).
