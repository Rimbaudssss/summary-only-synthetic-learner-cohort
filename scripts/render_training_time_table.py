"""Render recorded S4 training/cohort-generation times without fitting models."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_rq1_utility import DATASETS, MAIN_METHODS, canonical_rows
from summit_la.generation.cache_provenance import load_oracle_cache_provenance

OUT = ROOT / "results/revised"
MEASURED = ["summit", "ctgan", "tvae", "tabddpm"]
LLMS = ["llm_chatgpt", "llm_deepseek", "llm_grok"]
KEYS = ["dataset_family", "method", "seed"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def build_data() -> tuple[pd.DataFrame, dict]:
    source = ROOT / "outputs/main/reports/supp_tables/raw_runtime_metrics.csv"
    rows = canonical_rows("raw_runtime_metrics.csv")
    if len(rows) != 63 or rows.duplicated(KEYS).any() or set(rows.method) != set(MAIN_METHODS):
        raise ValueError("Expected seven S4 generators, three datasets and three seeds")
    if not rows.runtime_status.eq("ok").all() or not rows.group_overlap_count.eq(0).all():
        raise ValueError("Timing rows must refer to valid learner-disjoint evaluations")
    if not rows.groupby(["dataset_family", "method"]).seed.apply(lambda s: set(s) == {0, 1, 2}).all():
        raise ValueError("Each method/dataset must include seeds 0, 1 and 2")
    if rows.groupby(["dataset_family", "seed"])[["train_group_fingerprint", "test_group_fingerprint"]].nunique().ne(1).any().any():
        raise ValueError("Runtime methods must share paired learner splits")

    records = []
    for row in rows.itertuples(index=False):
        phase = ROOT / "outputs/main" / row.run
        runtime_path = phase / "tables/runtime_metrics.csv"
        phase_runtime = pd.read_csv(runtime_path, low_memory=False)
        native = phase_runtime[
            phase_runtime.dataset_instance.eq(row.dataset_instance)
            & phase_runtime.seed.eq(row.seed)
            & phase_runtime.method.eq(row.method)
            & phase_runtime.reference_summary_level.eq("S4")
        ]
        if len(native) != 1:
            raise ValueError("Expected a unique canonical native runtime row")
        native_row = native.iloc[0]
        np.testing.assert_allclose(native_row.synthetic_acquisition_seconds, row.synthetic_acquisition_seconds, rtol=1e-12)
        for field in ["runtime_scope", "train_group_fingerprint", "test_group_fingerprint"]:
            if native_row[field] != getattr(row, field):
                raise ValueError("Runtime export and native phase metadata differ")

        record = {
            "dataset_family": row.dataset_family,
            "dataset_instance": row.dataset_instance,
            "method": row.method,
            "seed": int(row.seed),
            "run": row.run,
            "reference_summary_level": "S4",
            "access": row.access,
            "n_synthetic": int(row.n_synthetic),
            "train_group_fingerprint": row.train_group_fingerprint,
            "test_group_fingerprint": row.test_group_fingerprint,
            "exported_runtime_scope": row.runtime_scope,
            "exported_acquisition_seconds": float(row.synthetic_acquisition_seconds),
            "native_runtime_file": runtime_path.relative_to(ROOT).as_posix(),
            "native_runtime_sha256": sha256(runtime_path),
            "seconds": np.nan,
            "status": "not_recorded",
            "source_field": "",
            "cohort_file": "",
            "cohort_sha256": "",
            "provenance_file": "",
            "provenance_sha256": "",
            "original_runtime_source_sha256": "",
        }
        if row.method == "summit":
            if row.runtime_scope != "in_process_summary_synthesis":
                raise ValueError("SUMMIT must use an actual in-process generation timer")
            cohort = phase / "synthetic_samples" / f"{row.dataset_instance}_seed{row.seed}_S4_summit.csv.gz"
            record.update(
                measured_stage="compile_and_generate", seconds=float(row.synthetic_acquisition_seconds),
                status="measured", source_field="synthetic_acquisition_seconds",
                cohort_file=cohort.relative_to(ROOT).as_posix(), cohort_sha256=sha256(cohort),
            )
        elif row.method in MEASURED:
            cohort = phase / "synthetic_samples" / str(row.synthetic_input_file)
            sidecar = cohort.with_name(cohort.name.removesuffix(".csv.gz") + ".oracle_provenance.json")
            verified = load_oracle_cache_provenance(cohort, row.dataset_instance, row.method, int(row.seed), "S4")
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
            field = "oracle_cache_original_synthetic_acquisition_seconds"
            np.testing.assert_allclose(verified[field], getattr(row, field), rtol=1e-12)
            np.testing.assert_allclose(native_row[field], getattr(row, field), rtol=1e-12)
            if verified["oracle_cache_original_runtime_scope"] != "in_process_raw_training_and_synthesis":
                raise ValueError("Neural timing must be original fitting and synthesis, not cache loading")
            for field_name in ["train_group_fingerprint", "test_group_fingerprint"]:
                if payload["split_and_synthesis_metadata"][field_name] != getattr(row, field_name):
                    raise ValueError("Neural provenance must bind the canonical paired learner split")
            record.update(
                measured_stage="fit_and_generate", seconds=float(verified[field]),
                status="measured", source_field=field,
                cohort_file=cohort.relative_to(ROOT).as_posix(),
                cohort_sha256=verified["oracle_cache_source_file_sha256"],
                provenance_file=sidecar.relative_to(ROOT).as_posix(), provenance_sha256=sha256(sidecar),
                original_runtime_source_sha256=payload["source_artifacts"]["runtime_metrics"]["sha256"],
                device=verified["oracle_device"],
            )
        else:
            if row.method not in LLMS or row.runtime_scope != "external_artifact_load":
                raise ValueError("Unexpected LLM timing scope")
            record["measured_stage"] = "provider_generation_not_recorded"
        records.append(record)

    replicates = pd.DataFrame(records).sort_values(KEYS)
    measured = replicates[replicates.status.eq("measured")]
    if len(measured) != 36 or not np.isfinite(measured.seconds).all() or not measured.seconds.gt(0).all():
        raise ValueError("Expected 36 positive original generation times")
    summary = measured.groupby(["dataset_family", "method", "measured_stage"]).seconds.agg(
        mean_seconds="mean", sample_sd_seconds="std", n="count"
    ).reset_index()
    if len(summary) != 12 or not summary.n.eq(3).all():
        raise ValueError("Expected 12 three-seed means and sample SDs")
    previous_path = ROOT / "results/table_data/table_05_runtime.csv"
    previous = pd.read_csv(previous_path)
    old = previous[previous.method.isin(MEASURED)].set_index(["dataset", "method"])
    current = summary.set_index(["dataset_family", "method"])
    np.testing.assert_allclose(current.loc[old.index, "mean_seconds"], old.mean_seconds, rtol=1e-12, atol=1e-12)
    if not previous[previous.method.isin(LLMS)].status.eq("not_recorded").all():
        raise ValueError("Unexpected recorded provider-generation timing")

    replicates.to_csv(OUT / "data/main_training_time_replicates.csv", index=False, lineterminator="\n")
    summary.to_csv(OUT / "data/main_training_time_summary.csv", index=False, lineterminator="\n")
    audit = {
        "source": source.relative_to(ROOT).as_posix(), "source_sha256": sha256(source),
        "previous_summary": previous_path.relative_to(ROOT).as_posix(), "previous_summary_sha256": sha256(previous_path),
        "canonical_rows": 63, "measured_seed_rows": 36, "provider_time_not_recorded_rows": 27,
        "table_rows": 5, "measured_table_cells": 12,
        "aggregation": "Mean and sample SD (ddof=1) over seeds 0, 1 and 2, separately by dataset and method.",
        "timer_implementation": "run_experiment.py: acquisition_start immediately precedes make_generator+generate / generate_raw_oracle; acquisition timer ends immediately after cohort construction.",
        "fit_only_timing_available": False,
        "summit_stage": "Compile Summary Card and generate cohort; timing starts after Card creation.",
        "neural_stage": "Original learner-row preprocessing/fitting and synthetic cohort generation; excludes later cached-file load timing.",
        "neural_provenance_validation": "Verified 27 cohort content hashes and sidecar payload bindings with load_oracle_cache_provenance; matched original times and paired learner-split fingerprints to canonical native and aggregated runtime exports.",
        "llm_stage": "Provider generation latency was not recorded; existing external-artifact loading timers are not substituted for generation latency.",
        "excluded_stages": ["Summary Card creation", "cohort serialization", "fidelity evaluation", "privacy attacks", "downstream fitting/evaluation"],
        "scope": "Recorded stage-specific wall-clock times, not hardware-normalised speed comparisons.",
        "previous_means_match": True,
        "reran_training_or_generation": False,
    }
    return summary, audit


def render_table(summary: pd.DataFrame) -> None:
    caption = (
        "Training and cohort-generation time for the S4 benchmark (seconds; mean $\\pm$ sample SD over three seeds). "
        "SUMMIT is timed from the prepared Card; neural generators report original fitting plus generation, "
        "recovered from verified cohort provenance. The measured stages exclude Card construction and downstream "
        "evaluation. N.R. means provider-generation latency was not recorded. Timings describe the recorded "
        "execution conditions and are not hardware-normalised."
    )
    lines = [
        "% Requires colortbl; xcolor is already loaded by JLA_article.",
        r"\begin{table}[!ht]", r"\caption{" + caption + "}",
        r"\label{tab:training-time}", r"\begingroup", r"\centering\small",
        r"\definecolor{TimeSD}{HTML}{596A78}",
        r"\definecolor{TimeSummit}{HTML}{17796F}", r"\definecolor{TimeSummitBg}{HTML}{E8F4F1}",
        r"\definecolor{TimeLLM}{HTML}{426D9A}", r"\definecolor{TimeLLMBg}{HTML}{EDF3F9}",
        r"\definecolor{TimeNeural}{HTML}{AA683F}", r"\definecolor{TimeNeuralBg}{HTML}{FBF1EA}",
        r"\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.18}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llccc@{}}", r"\toprule",
        r"\textbf{Generator} & \textbf{Measured stage} & \textbf{UCI} & \textbf{OULAD} & \textbf{HarvardX} \\",
        r"\midrule",
    ]
    index = summary.set_index(["dataset_family", "method"])
    methods = [
        ("summit", r"\textbf{SUMMIT}", "Compile + generate", "Summit"),
        ("llms", "LLMs (3 providers)", "Provider generation", "LLM"),
        ("ctgan", "CTGAN", "Fit + generate", "Neural"),
        ("tvae", "TVAE", "Fit + generate", "Neural"),
        ("tabddpm", "TabDDPM", "Fit + generate", "Neural"),
    ]
    for method, label, stage, family in methods:
        values = []
        for dataset in DATASETS:
            if method == "llms":
                values.append(r"\textcolor{TimeSD}{N.R.}")
            else:
                row = index.loc[(dataset, method)]
                values.append(f"${row.mean_seconds:.2f}" + r"$\,{\scriptsize\color{TimeSD}$\pm" + f"{row.sample_sd_seconds:.2f}" + "$}")
        label = r"\textcolor{Time" + family + r"}{\rule{1.5pt}{6.5pt}}\hspace{4pt}" + label
        lines += [r"\rowcolor{Time" + family + "Bg}", " & ".join([label, stage] + values) + r" \\"]
    lines += [r"\bottomrule", r"\end{tabular*}", r"\endgroup", r"\end{table}", ""]
    write(OUT / "tables/table_02_training_time.tex", "\n".join(lines))


def main() -> None:
    summary, audit = build_data()
    render_table(summary)
    write(OUT / "data/main_training_time_audit.json", json.dumps(audit, indent=2) + "\n")
    print("Rendered compact training/cohort-generation time table from 36 measured seed timings and 27 unrecorded LLM provider timings.")


if __name__ == "__main__":
    main()
