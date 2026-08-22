"""Create independent-unit summaries for the completed tests-only matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


METRICS = (
    "auroc",
    "auprc",
    "top10_recall",
    "ece",
    "summary_l1_mean",
    "numeric_mean_scaled_error",
    "numeric_std_scaled_error",
    "numeric_quantile_scaled_error",
    "dashboard_risk_mae_mean",
    "released_count_residual_max",
)
CONTRASTS = {"N_minus_A": ("N", "A"), "BN_minus_A": ("BN", "A"), "BN_minus_N": ("BN", "N")}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _paired_split_units(methods: pd.DataFrame) -> pd.DataFrame:
    keys = ["instance", "level", "split_seed", "synthesis_seed_offset"]
    indexed = methods.set_index([*keys, "method_role"])
    rows: list[dict[str, Any]] = []
    for natural_key in indexed.index.droplevel("method_role").unique():
        group = indexed.loc[natural_key]
        row = dict(zip(keys, natural_key))
        for contrast, (left, right) in CONTRASTS.items():
            for metric in METRICS:
                row[f"{contrast}__{metric}"] = float(
                    group.loc[left, metric] - group.loc[right, metric]
                )
        rows.append(row)
    per_offset = pd.DataFrame(rows)
    delta_columns = [column for column in per_offset if "__" in column]
    return (
        per_offset.groupby(["instance", "level", "split_seed"], sort=True)[
            delta_columns
        ]
        .mean()
        .reset_index()
    )


def _aggregate_units(units: pd.DataFrame, grouping: list[str]) -> pd.DataFrame:
    delta_columns = [column for column in units if "__" in column]
    result = units.groupby(grouping, sort=True)[delta_columns].agg(
        ["mean", "std", "min", "max", "count"]
    )
    result.columns = [f"{metric}__{stat}" for metric, stat in result.columns]
    return result.reset_index()


def summarize(output_dir: Path) -> None:
    output_dir = output_dir.resolve()
    methods_path = output_dir / "method_metrics.csv"
    audit_path = output_dir / "input_audit.csv"
    real_path = output_dir / "real_reference.csv"
    methods = pd.read_csv(methods_path)
    audits = pd.read_csv(audit_path)
    real = pd.read_csv(real_path)
    if len(methods) != 900 or len(audits) != 300 or len(real) != 25:
        raise RuntimeError("summary requires the complete 900/300/25 fixed matrix")

    split_units = _paired_split_units(methods)
    instance_summary = _aggregate_units(split_units, ["instance", "level"])
    split_units["family"] = split_units["instance"].map(
        lambda value: "OULAD"
        if str(value).startswith("oulad_")
        else ("UCI" if str(value).startswith("uci_") else "MOOC")
    )
    family_units = (
        split_units.groupby(["family", "level", "split_seed"], sort=True)[
            [column for column in split_units if "__" in column]
        ]
        .mean()
        .reset_index()
    )
    family_summary = _aggregate_units(family_units, ["family", "level"])

    method_split = (
        methods.groupby(
            ["instance", "level", "method_role", "split_seed"], sort=True
        )[["auroc", "auprc", "top10_recall", "ece"]]
        .mean()
        .reset_index()
    )
    method_summary = method_split.groupby(
        ["instance", "level", "method_role"], sort=True
    )[["auroc", "auprc", "top10_recall", "ece"]].agg(
        ["mean", "std", "min", "max", "count"]
    )
    method_summary.columns = [
        f"{metric}__{stat}" for metric, stat in method_summary.columns
    ]
    method_summary = method_summary.reset_index()

    cards = audits.drop_duplicates(["instance", "level", "split_seed"]).copy()
    cards["released_table_count"] = cards["released_table_names_json"].map(
        lambda value: len(json.loads(value))
    )
    release = cards.groupby(["instance", "level"], sort=True).agg(
        card_bytes_mean=("card_bytes", "mean"),
        card_bytes_std=("card_bytes", "std"),
        released_table_count=("released_table_count", "mean"),
        numeric_non_global_moment_count_mean=(
            "numeric_non_global_moment_count",
            "mean",
        ),
        controlled_fit_state_count_mean=("controlled_fit_state_count", "mean"),
        independent_split_count=("split_seed", "nunique"),
    ).reset_index()

    files = {
        "paired_split_units.csv": split_units.drop(columns="family"),
        "paired_by_instance_level.csv": instance_summary,
        "paired_by_family_level.csv": family_summary,
        "method_utility_by_instance_level.csv": method_summary,
        "release_burden_by_instance_level.csv": release,
    }
    for name, frame in files.items():
        _atomic_csv(output_dir / name, frame)

    selected = family_summary[
        [
            "family",
            "level",
            "N_minus_A__auroc__mean",
            "N_minus_A__auroc__std",
            "BN_minus_A__auroc__mean",
            "BN_minus_A__auroc__std",
            "BN_minus_N__auroc__mean",
            "BN_minus_N__auroc__std",
        ]
    ]
    lines = [
        "# Independent-unit analysis (tests-only)",
        "",
        "Offsets are averaged within each split. OULAD weeks are then averaged within each split before the five split seeds are treated as independent units.",
        "",
        selected.to_markdown(index=False),
        "",
        "No held-out result selected an algorithm or parameter. Fairness and compact disclosure diagnostics are present in method_metrics.csv; exact privacy was not computed.",
    ]
    analysis_path = output_dir / "ANALYSIS.md"
    analysis_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {
        "status": "COMPLETE_AGGREGATE_ONLY_POST_RUN_SUMMARY",
        "source_sha256": {
            methods_path.name: _sha256(methods_path),
            audit_path.name: _sha256(audit_path),
            real_path.name: _sha256(real_path),
            "final_manifest.json": _sha256(output_dir / "final_manifest.json"),
        },
        "independent_unit_protocol": {
            "offsets_averaged_within_split": True,
            "oulad_weeks_averaged_within_split": True,
            "independent_split_seed_count": 5,
        },
        "learner_or_synthetic_rows_saved": False,
        "exact_privacy_computed": False,
        "output_sha256": {
            **{name: _sha256(output_dir / name) for name in files},
            analysis_path.name: _sha256(analysis_path),
        },
    }
    temporary = output_dir / "analysis_manifest.json.tmp"
    temporary.write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    temporary.replace(output_dir / "analysis_manifest.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    summarize(args.output_dir)


if __name__ == "__main__":
    main()

