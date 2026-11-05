# SUMMIT-LA

Summary-only synthetic learner cohorts for predictive learning analytics.
SUMMIT-LA compiles disclosure-filtered aggregate Summary Cards into synthetic
training cohorts and evaluates downstream models on learner-disjoint real test
data. Local summary methods share the same Card access; real-data training,
CTGAN, TVAE, and TabDDPM provide institutional full-row-access references.

## Repository contents

| Path | Contents |
| --- | --- |
| `summit_la/` | Data preparation, Summary Cards, generators, evaluation, and plotting |
| `run_experiment.py` | Experiment entry point |
| `configs/` | Dataset configurations |
| `scripts/` | Experiment runners, result builders, and artifact audits |
| `tests/` | Unit tests and checks against retained results |
| [`results/`](results/README.md) | Result figures, rendered tables, and supporting data |
| [`outputs/main/`](outputs/main/README.md) | Saved synthetic cohorts, Summary Cards, metrics, and provenance |
| [`LLM/`](LLM/README.md) | External-generation protocol and 27 supplied synthetic CSVs |
| `docs/` | Method, evaluation protocols, and research limitations |

Manuscripts, submission templates, LaTeX sources, PDFs, archives, local logs,
and internal editorial reviews are excluded. Original learner data and local
Python environments are ignored by Git.

## Installation

Use Python 3.10 or newer. Run commands from the repository root with the
environment activated:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The full benchmark also uses LightGBM and optional raw-access generators:

```powershell
python -m pip install lightgbm
python -m pip install -r requirements-oracles.txt
python -m pip install --no-deps synthyverse==0.2.6
```

Additional artifact-only privacy attacks use `requirements-privacy.txt`.
Generator and GPU dependencies are unnecessary for the local toy example.

## Quick start

This example uses generated toy data and logistic regression:

```powershell
python run_experiment.py --dataset toy --process --summary_levels S1 S2 --methods independent summit --models logistic --seeds 0 --output_dir outputs/toy --save_synthetic
python scripts/build_result_outputs.py --root outputs/toy
```

The second command writes figures and CSV/Markdown tables to
`outputs/toy/reports/`. Plotting tools can export PDF, LaTeX, and caption
sidecars for local use; those generated formats are ignored by Git.

## Benchmark reproduction

The retained design uses UCI Student Performance, prospective OULAD week 8
(day 56), and a fixed 50,000-row HarvardX day-28 disengagement task. Replicate
seeds are `0, 1, 2`; splits are learner-disjoint and synthesis uses separate
named random streams. Synthetic size equals the real training-cohort size.
Downstream models are logistic regression, MLP, and LightGBM. The minimum
released cell count is `10`.

Download and prepare UCI/OULAD with the provided runners. HarvardX requires
the source file `data/raw/mooc_harvardx/HXPC13_DI_v3_11-13-2019.csv`;
see [`process_mooc.py`](summit_la/data/process_mooc.py) and the
[method protocol](docs/METHOD_AND_EXPERIMENTS.md). Original and processed
learner records are not distributed in this repository.

On Windows, run the complete staged benchmark using saved oracle cohorts:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_main_local.ps1
```

Use `-RetrainRawOracles` when intentionally regenerating the raw-access
references. SLURM entry point: `scripts/run_main_uci_oulad_mooc.sbatch`.
Existing result structure and semantics can be audited with:

```powershell
python -B scripts/audit_multimodel_run.py outputs/main
```

Rebuild aggregate reports with `scripts/build_result_outputs.py --root
outputs/main`. Figure builders are `scripts/build_result_figures.py` and
`scripts/render_main_rq1.py`, `render_main_rq2.py`, `render_main_rq3.py`.
Some frozen attack/fidelity checks also require locally prepared source data
with the recorded fingerprints; retained artifacts alone do not satisfy
those replay checks.

Historical audit records retain their original source hashes. Comment and
path cleanup changes implementation bytes, so exact historical replay needs
the matching source revision or a newly executed, independently audited run.
Public figure/table builders validate the retained result artifacts without
requiring private replay inputs.

## Results and limitations

Start with the [result index](results/README.md) and
[aggregate tables](outputs/main/reports/main_tables). CSVs preserve the
retained estimates rather than duplicating point estimates in this README.
Uncertainty uses three learner-disjoint replicates as the independent units.

Minimum-cell suppression and empirical privacy tests do not establish
differential privacy. Subgroup diagnostics do not certify fairness or support
deployment decisions. The LLM protocol sends three replicate Cards together
per request, and complete historical model/request metadata was not captured;
see [the protocol](docs/LLM_SUMMARY_GENERATOR.md). The adapted ZK-MIA analysis
has a documented feature-selection limitation and a strict expected-failure
test; see [attack limitations](docs/SUMMARY_ATTACK_REVIEW.md).

Alert-list and pipeline-selection summaries are retained, but their original
standalone experiment directories and auxiliary calibration experiment are
not included. Full reproduction of those independent studies therefore
requires additional materials.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Unit tests use toy data and retained result artifacts. PyTorch is required by
the white-box and CPU/GPU comparison tests; CUDA-specific checks also require
a compatible GPU environment. Full historical attack replay is a separate
audit requiring fingerprint-matched learner data and historical source files.

## License

Project code is released under the [MIT License](LICENSE). Upstream datasets
and third-party packages retain their own terms.
