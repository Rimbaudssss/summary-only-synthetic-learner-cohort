"""Run the fixed same-serialized-S4 numeric experiment on OULAD.

This tests-only runner writes aggregate experiment metrics only.  It never
writes learner rows, synthetic rows, a modified Card, or a sidecar.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
for path in (ROOT, TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experimental_same_card_numeric import (  # noqa: E402
    GENERATOR_CLASSES,
    GENERATOR_BY_METHOD,
    MOMENT_FIELD_ALLOWLIST,
    PROJECTION_MOMENT_FIELDS,
    PROTOCOL_NAME,
    CurrentSummitCardOnlyGenerator,
    canonical_sha256,
    classification_mismatches,
    generator_constructor_has_only_parity_inputs,
    json_roundtrip_card,
    json_roundtrip_schema,
    safe_feature_type,
)
from run_rank_shrinkage_experiment import _coerce  # noqa: E402
from summit_la.config import DisclosurePolicy  # noqa: E402
from summit_la.data.loaders import load_processed  # noqa: E402
from summit_la.data.splitting import binary_group_train_test_split  # noqa: E402
from summit_la.evaluation.modeling import train_and_evaluate  # noqa: E402
from summit_la.generation.numeric import (  # noqa: E402
    ConditionalMomentSampler,
    _feature_type as legacy_feature_type,
    _sample_values as legacy_sample_values,
)
from summit_la.summary.card import build_summary_card  # noqa: E402


STATUS = "TESTS_ONLY_FIXED_PROTOCOL_NOT_FORMAL_RESULTS"
UTILITY_METRICS = ("auroc", "auprc", "top10_recall", "ece")
FIDELITY_METRICS = (
    "numeric_moment_coverage",
    "numeric_mean_scaled_error",
    "numeric_std_scaled_error",
    "numeric_quantile_scaled_error",
    "numeric_missing_rate_abs_error",
    "date_registration_mean_scaled_error",
    "date_registration_std_scaled_error",
    "date_registration_quantile_scaled_error",
    "date_registration_missing_rate_abs_error",
)
DEFAULT_OFFSETS = (0, 10_000, 20_000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weeks", nargs="+", type=int, default=[4, 8, 12])
    parser.add_argument("--split-seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--synthesis-seed-offsets", nargs="+", type=int, default=list(DEFAULT_OFFSETS)
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=sorted(GENERATOR_BY_METHOD),
        default=[generator_class.method_name for generator_class in GENERATOR_CLASSES],
    )
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TESTS / "experimental_results" / "same_card_numeric_oulad",
    )
    return parser.parse_args()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_group_value(value: Any) -> tuple[str, str]:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if np.isfinite(number):
            return ("number", str(int(number)) if number.is_integer() else format(number, ".17g"))
    return ("string", str(value))


def _filter_moment_group(
    frame: pd.DataFrame, moment: Mapping[str, Any], target_col: str
) -> pd.DataFrame:
    dims_text = str(moment.get("group_dims", ""))
    dims = tuple(dims_text.split("|")) if dims_text else tuple()
    subset = frame
    for dim in dims:
        if dim not in subset.columns or dim not in moment:
            return frame.iloc[0:0]
        reference = _canonical_group_value(moment[dim])
        subset = subset.loc[
            subset[dim].map(_canonical_group_value).map(lambda value: value == reference)
        ]
    return subset


def released_card_numeric_fidelity(
    synthetic: pd.DataFrame, card
) -> dict[str, float | int]:
    """Evaluate generated numbers against only the same released Card moments."""

    released = [
        moment
        for moment in card.numeric_moments
        if str(moment.get("group_dims", "")) != "GLOBAL_CORRELATION"
    ]
    dims_sets = sorted(
        {str(moment.get("group_dims", "")) for moment in released},
        key=lambda value: (len(value.split("|")) if value else 0, value),
    )
    group_positions: dict[
        tuple[str, tuple[tuple[str, str], ...]], np.ndarray
    ] = {}
    for dims_text in dims_sets:
        dims = tuple(dims_text.split("|")) if dims_text else tuple()
        if not dims:
            group_positions[(dims_text, tuple())] = np.arange(len(synthetic), dtype=int)
            continue
        subset = synthetic[list(dims)].copy()
        subset["__position__"] = np.arange(len(synthetic), dtype=int)
        for key, group in subset.groupby(list(dims), dropna=False, sort=True):
            key_values = key if isinstance(key, tuple) else (key,)
            canonical_key = tuple(_canonical_group_value(value) for value in key_values)
            group_positions[(dims_text, canonical_key)] = group[
                "__position__"
            ].to_numpy(dtype=int)
    records: list[dict[str, float | str]] = []
    for moment in released:
        feature = str(moment.get("feature", ""))
        if feature not in synthetic.columns:
            continue
        dims_text = str(moment.get("group_dims", ""))
        dims = tuple(dims_text.split("|")) if dims_text else tuple()
        canonical_key = tuple(_canonical_group_value(moment[dim]) for dim in dims)
        positions = group_positions.get((dims_text, canonical_key))
        if positions is None or not len(positions):
            continue
        values = pd.to_numeric(
            synthetic.iloc[positions][feature], errors="coerce"
        )
        observed = values.dropna()
        if not len(observed):
            continue
        reference_std = float(moment.get("std", 0.0) or 0.0)
        scale = reference_std if np.isfinite(reference_std) and reference_std > 1e-9 else 1.0
        observed_std = float(observed.std(ddof=1)) if len(observed) > 1 else 0.0
        quantiles = observed.quantile([0.25, 0.50, 0.75]).to_numpy(dtype=float)
        references = np.asarray(
            [moment.get("q25"), moment.get("q50"), moment.get("q75")], dtype=float
        )
        reference_missing = 1.0 - float(moment.get("n_observed", 0)) / max(
            float(moment.get("n", 0)), 1.0
        )
        records.append(
            {
                "feature": feature,
                "mean_scaled_error": abs(float(observed.mean()) - float(moment["mean"])) / scale,
                "std_scaled_error": abs(observed_std - reference_std) / scale,
                "quantile_scaled_error": float(np.mean(np.abs(quantiles - references)) / scale),
                "missing_rate_abs_error": abs(float(values.isna().mean()) - reference_missing),
            }
        )

    def average(field: str, feature: str | None = None) -> float:
        values = [
            float(record[field])
            for record in records
            if feature is None or record["feature"] == feature
        ]
        return float(np.mean(values)) if values else np.nan

    total = len(released)
    return {
        "numeric_released_moment_count": int(total),
        "numeric_evaluated_moment_count": int(len(records)),
        "numeric_moment_coverage": len(records) / total if total else np.nan,
        "numeric_mean_scaled_error": average("mean_scaled_error"),
        "numeric_std_scaled_error": average("std_scaled_error"),
        "numeric_quantile_scaled_error": average("quantile_scaled_error"),
        "numeric_missing_rate_abs_error": average("missing_rate_abs_error"),
        "date_registration_mean_scaled_error": average(
            "mean_scaled_error", "date_registration"
        ),
        "date_registration_std_scaled_error": average(
            "std_scaled_error", "date_registration"
        ),
        "date_registration_quantile_scaled_error": average(
            "quantile_scaled_error", "date_registration"
        ),
        "date_registration_missing_rate_abs_error": average(
            "missing_rate_abs_error", "date_registration"
        ),
    }


def _aggregate(frame: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    metrics = [*UTILITY_METRICS, *FIDELITY_METRICS]
    grouped = frame.groupby(list(group_cols), dropna=False, sort=True)
    aggregate = grouped[metrics].agg(["mean", "std", "min", "max", "count"])
    aggregate.columns = [f"{metric}_{stat}" for metric, stat in aggregate.columns]
    return aggregate.reset_index()


def _paired_vs_current(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["week", "split_seed", "synthesis_seed_offset", "synthesis_seed"]
    metrics = [*UTILITY_METRICS, *FIDELITY_METRICS]
    current = frame.loc[frame["method"].eq(CurrentSummitCardOnlyGenerator.method_name), keys + metrics]
    current = current.rename(columns={metric: f"current_{metric}" for metric in metrics})
    merged = frame.merge(current, on=keys, how="left", validate="many_to_one")
    for metric in metrics:
        merged[f"delta_vs_current_{metric}"] = (
            merged[metric] - merged[f"current_{metric}"]
        )
    return merged


def _variance(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, offset), group in frame.groupby(
        ["method", "synthesis_seed_offset"], sort=True
    ):
        row: dict[str, Any] = {
            "method": method,
            "synthesis_seed_offset": int(offset),
            "run_count": len(group),
        }
        for metric in (*UTILITY_METRICS, *FIDELITY_METRICS):
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_std"] = float(values.std(ddof=1))
            row[f"{metric}_variance"] = float(values.var(ddof=1))
        rows.append(row)
    variance = pd.DataFrame(rows)
    current = variance.loc[
        variance["method"].eq(CurrentSummitCardOnlyGenerator.method_name)
    ].drop(columns="method")
    current = current.rename(
        columns={
            column: f"current_{column}"
            for column in current.columns
            if column != "synthesis_seed_offset"
        }
    )
    out = variance.merge(
        current, on="synthesis_seed_offset", how="left", validate="many_to_one"
    )
    for metric in (*UTILITY_METRICS, *FIDELITY_METRICS):
        out[f"std_delta_vs_current_{metric}"] = (
            out[f"{metric}_std"] - out[f"current_{metric}_std"]
        )
    return out


def _write_report(
    output_dir: Path,
    overall: pd.DataFrame,
    paired: pd.DataFrame,
    variance: pd.DataFrame,
) -> None:
    run_counts = paired.groupby("method", sort=True).size()
    count_text = (
        str(int(run_counts.iloc[0]))
        if len(run_counts) and run_counts.nunique() == 1
        else ", ".join(f"{method}={count}" for method, count in run_counts.items())
    )
    delta_metrics = [
        "delta_vs_current_auroc",
        "delta_vs_current_auprc",
        "delta_vs_current_top10_recall",
        "delta_vs_current_ece",
        "delta_vs_current_numeric_mean_scaled_error",
        "delta_vs_current_numeric_std_scaled_error",
        "delta_vs_current_numeric_quantile_scaled_error",
        "delta_vs_current_numeric_missing_rate_abs_error",
        "delta_vs_current_date_registration_mean_scaled_error",
    ]
    delta_summary = (
        paired.groupby("method", sort=True)[delta_metrics]
        .mean()
        .reset_index()
    )
    overall_cols = [
        "method",
        "auroc_mean",
        "auprc_mean",
        "top10_recall_mean",
        "ece_mean",
        "numeric_moment_coverage_mean",
        "numeric_mean_scaled_error_mean",
        "numeric_std_scaled_error_mean",
        "numeric_quantile_scaled_error_mean",
        "numeric_missing_rate_abs_error_mean",
        "date_registration_mean_scaled_error_mean",
    ]
    variance_cols = [
        "method",
        "synthesis_seed_offset",
        "auroc_std",
        "std_delta_vs_current_auroc",
        "numeric_mean_scaled_error_std",
    ]
    lines = [
        "# Same-serialized-S4 numeric generator audit",
        "",
        "Tests-only fixed protocol. Every method receives the identical JSON-roundtripped S4 Card, schema, and named seed. No sidecar or additional institutional statistic is released.",
        "",
        f"## Overall method metrics ({count_text} run(s) per method)",
        "",
        "```text",
        overall[overall_cols].round(6).to_string(index=False),
        "```",
        "",
        "## Paired mean change from current SUMMIT",
        "",
        "```text",
        delta_summary.round(6).to_string(index=False),
        "```",
        "",
        "## Offset-specific variance",
        "",
        "```text",
        variance[variance_cols].round(6).to_string(index=False),
        "```",
        "",
        "Lower is better for ECE and all fidelity-error metrics; higher is better for utility and coverage.",
        "Held-out rows are used only for final downstream evaluation and never for method construction or parameter selection.",
        "",
    ]
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_classes = tuple(GENERATOR_BY_METHOD[method] for method in args.methods)
    if CurrentSummitCardOnlyGenerator not in selected_classes:
        raise ValueError("selected methods must include A_current_summit for paired metrics")
    rows: list[dict[str, Any]] = []
    parity_rows: list[dict[str, Any]] = []
    manifests: dict[str, dict[str, Any]] = {}
    accessed_fields: dict[str, set[str]] = {
        generator_class.method_name: set() for generator_class in selected_classes
    }
    input_files: list[dict[str, str]] = []

    for week in args.weeks:
        csv_path = ROOT / "data" / "processed" / f"oulad_week{week}.csv"
        meta_path = ROOT / "data" / "processed" / f"oulad_week{week}.meta.json"
        input_files.extend(
            {
                "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "sha256": _file_sha256(path),
            }
            for path in (csv_path, meta_path)
        )
        full, schema = load_processed(csv_path, meta_path)
        for split_seed in args.split_seeds:
            print(f"[same-card] week={week} split={split_seed}: split/card", flush=True)
            train, test = binary_group_train_test_split(
                full,
                target_col=schema.target_col,
                group_col=schema.split_group_col,
                test_size=args.test_size,
                seed=split_seed,
                positive_label=schema.positive_label,
            )
            train = _coerce(train, schema)
            test = _coerce(test, schema)
            overlap = set(train[schema.split_group_col].astype(str)).intersection(
                test[schema.split_group_col].astype(str)
            )
            if overlap:
                raise RuntimeError("outer learner-disjoint invariant failed")
            institution_card, _ = build_summary_card(
                train,
                schema,
                level="S4",
                policy=DisclosurePolicy(
                    min_cell=10,
                    suppress_small_cells=True,
                    coarsen_low_frequency_categories=True,
                ),
            )
            public_card = json_roundtrip_card(institution_card)
            public_schema = json_roundtrip_schema(schema)
            card_hash = canonical_sha256(public_card.to_dict())
            schema_hash = canonical_sha256(public_schema.to_dict())
            mismatch_features = classification_mismatches(public_card, public_schema)
            if "date_registration" not in mismatch_features:
                raise RuntimeError("expected OULAD date_registration classification bug not found")

            for offset in args.synthesis_seed_offsets:
                synthesis_seed = int(offset) + int(split_seed)
                print(
                    f"[same-card] week={week} split={split_seed} offset={offset}",
                    flush=True,
                )
                cell_hashes: set[str] = set()
                for generator_class in selected_classes:
                    method_started = time.perf_counter()
                    print(
                        f"[same-card]   method={generator_class.method_name}: start",
                        flush=True,
                    )
                    if not generator_constructor_has_only_parity_inputs(generator_class):
                        raise RuntimeError(f"constructor parity failed: {generator_class.__name__}")
                    generator = generator_class(
                        json_roundtrip_card(public_card),
                        json_roundtrip_schema(public_schema),
                        synthesis_seed,
                    )
                    if generator.card_hash != card_hash or generator.schema_hash != schema_hash:
                        raise RuntimeError("generator input hash parity failed")
                    before_hash = canonical_sha256(generator.card.to_dict())
                    synthetic = _coerce(generator.generate(n=len(train)), schema)
                    after_hash = canonical_sha256(generator.card.to_dict())
                    if before_hash != after_hash:
                        raise RuntimeError("generator mutated serialized Card input")
                    cell_hashes.add(generator.card_hash)
                    _, utility, _ = train_and_evaluate(
                        synthetic, test, schema, "logistic", random_state=split_seed
                    )
                    fidelity = released_card_numeric_fidelity(synthetic, public_card)
                    numeric_diagnostics = (
                        generator.numeric_diagnostics.to_dict()
                        if generator.numeric_diagnostics is not None
                        else {}
                    )
                    actual_fields = set(
                        numeric_diagnostics.get("accessed_moment_fields", tuple())
                    )
                    allowed = MOMENT_FIELD_ALLOWLIST.union(
                        set(schema.categorical_cols + [schema.target_col])
                    )
                    if not actual_fields.issubset(allowed):
                        raise RuntimeError(
                            f"forbidden moment field access: {sorted(actual_fields - allowed)}"
                        )
                    accessed_fields[generator.method_name].update(actual_fields)
                    manifests.setdefault(
                        generator.method_name, generator.component_manifest()
                    )
                    rows.append(
                        {
                            "analysis_status": STATUS,
                            "protocol": PROTOCOL_NAME,
                            "dataset": "OULAD",
                            "week": int(week),
                            "split_seed": int(split_seed),
                            "synthesis_seed_offset": int(offset),
                            "synthesis_seed": synthesis_seed,
                            "method": generator.method_name,
                            "n_train": len(train),
                            "n_test": len(test),
                            "outer_learner_overlap_count": 0,
                            "heldout_used_for_protocol_selection": False,
                            "card_sha256": card_hash,
                            "schema_sha256": schema_hash,
                            "sidecar_bytes": 0,
                            "card_unchanged_after_generation": before_hash == after_hash,
                            "moment_field_allowlist_respected": actual_fields.issubset(allowed),
                            "numeric_assignment_coverage": numeric_diagnostics.get(
                                "assignment_coverage", np.nan
                            ),
                            "shrinkage_reliability_mean": numeric_diagnostics.get(
                                "reliability_mean", np.nan
                            ),
                            "exact_missing_allocation": numeric_diagnostics.get(
                                "exact_missing_allocation", False
                            ),
                            "multi_view_pooling": numeric_diagnostics.get(
                                "multi_view_pooling", False
                            ),
                            "mean_applicable_view_count": numeric_diagnostics.get(
                                "mean_applicable_view_count", np.nan
                            ),
                            "multi_view_row_fraction": numeric_diagnostics.get(
                                "multi_view_row_fraction", np.nan
                            ),
                            "projection_constraint_count": generator.projection_diagnostics.get(
                                "projection_constraint_count", np.nan
                            ),
                            "projection_before_scaled_mean_abs_residual": generator.projection_diagnostics.get(
                                "projection_before_scaled_mean_abs_residual", np.nan
                            ),
                            "projection_after_scaled_mean_abs_residual": generator.projection_diagnostics.get(
                                "projection_after_scaled_mean_abs_residual", np.nan
                            ),
                            "projection_after_scaled_max_abs_residual": generator.projection_diagnostics.get(
                                "projection_after_scaled_max_abs_residual", np.nan
                            ),
                            "projection_bound_violation_rate": generator.projection_diagnostics.get(
                                "projection_bound_violation_rate", np.nan
                            ),
                            "projection_unconstrained_bound_violation_rate": generator.projection_diagnostics.get(
                                "projection_unconstrained_bound_violation_rate", np.nan
                            ),
                            "projection_semantic_adjustment_rate": generator.projection_diagnostics.get(
                                "projection_semantic_adjustment_rate", np.nan
                            ),
                            **{metric: float(utility[metric]) for metric in UTILITY_METRICS},
                            **fidelity,
                        }
                    )
                    print(
                        f"[same-card]   method={generator.method_name}: done "
                        f"seconds={time.perf_counter() - method_started:.2f}",
                        flush=True,
                    )
                if cell_hashes != {card_hash}:
                    raise RuntimeError("methods did not consume one identical Card hash")
                parity_rows.append(
                    {
                        "week": int(week),
                        "split_seed": int(split_seed),
                        "synthesis_seed_offset": int(offset),
                        "card_sha256": card_hash,
                        "schema_sha256": schema_hash,
                        "method_count": len(selected_classes),
                        "unique_card_hash_count": len(cell_hashes),
                        "all_sidecar_bytes": 0,
                        "outer_learner_overlap_count": 0,
                        "corrected_feature_count": len(mismatch_features),
                        "corrected_features": "|".join(mismatch_features),
                    }
                )

    metrics = pd.DataFrame(rows).sort_values(
        ["method", "synthesis_seed_offset", "week", "split_seed"], kind="mergesort"
    )
    natural_key = ["method", "synthesis_seed_offset", "week", "split_seed"]
    expected = (
        len(selected_classes)
        * len(args.synthesis_seed_offsets)
        * len(args.weeks)
        * len(args.split_seeds)
    )
    if len(metrics) != expected or metrics.duplicated(natural_key).any():
        raise RuntimeError("method metric natural-key completeness failed")
    if not np.isfinite(metrics[[*UTILITY_METRICS, *FIDELITY_METRICS]].to_numpy(float)).all():
        raise RuntimeError("non-finite final metric")
    if not metrics["card_unchanged_after_generation"].all():
        raise RuntimeError("Card mutation audit failed")
    if not metrics["moment_field_allowlist_respected"].all():
        raise RuntimeError("field allowlist audit failed")
    if not metrics["sidecar_bytes"].eq(0).all():
        raise RuntimeError("sidecar parity audit failed")

    paired = _paired_vs_current(metrics)
    by_offset = _aggregate(metrics, ["method", "synthesis_seed_offset"])
    by_offset_week = _aggregate(
        metrics, ["method", "synthesis_seed_offset", "week"]
    )
    overall = _aggregate(metrics, ["method"])
    variance = _variance(metrics)
    projection_rows = metrics.loc[
        metrics["projection_constraint_count"].notna()
    ]
    projection_metrics = [
        "projection_constraint_count",
        "projection_before_scaled_mean_abs_residual",
        "projection_after_scaled_mean_abs_residual",
        "projection_after_scaled_max_abs_residual",
        "projection_bound_violation_rate",
        "projection_unconstrained_bound_violation_rate",
        "projection_semantic_adjustment_rate",
    ]
    if projection_rows.empty:
        projection_aggregate = pd.DataFrame(
            columns=["method", "synthesis_seed_offset", "week"]
        )
    else:
        projection_aggregate = (
            projection_rows.groupby(
                ["method", "synthesis_seed_offset", "week"], sort=True
            )[projection_metrics]
            .agg(["mean", "std", "min", "max"])
        )
        projection_aggregate.columns = [
            f"{metric}_{stat}" for metric, stat in projection_aggregate.columns
        ]
        projection_aggregate = projection_aggregate.reset_index()
    parity = pd.DataFrame(parity_rows).sort_values(
        ["synthesis_seed_offset", "week", "split_seed"], kind="mergesort"
    )

    metrics.to_csv(output_dir / "method_metrics.csv", index=False)
    paired.to_csv(output_dir / "paired_vs_current.csv", index=False)
    by_offset.to_csv(output_dir / "metrics_by_method_offset.csv", index=False)
    by_offset_week.to_csv(
        output_dir / "metrics_by_method_offset_week.csv", index=False
    )
    overall.to_csv(output_dir / "metrics_overall.csv", index=False)
    variance.to_csv(output_dir / "variance_by_method_offset.csv", index=False)
    projection_aggregate.to_csv(
        output_dir / "projection_diagnostics_aggregate.csv", index=False
    )
    parity.to_csv(output_dir / "information_parity.csv", index=False)

    legacy_source = inspect.getsource(ConditionalMomentSampler) + inspect.getsource(
        legacy_sample_values
    )
    selected_method_names = set(args.methods)
    multi_view_included = bool(
        selected_method_names.intersection(
            {"M_order_invariant_pooling", "D_shrinkage_stratified_projection"}
        )
    )
    multi_view_manifest: dict[str, Any] = {
        "included_in_this_run": multi_view_included,
    }
    if multi_view_included:
        multi_view_manifest.update(
            {
                "diagnostic_arm": "M_order_invariant_pooling",
                "diagnostic_arm_status": "convex-pooling approximation; overlapping views are not treated as formal independent evidence",
                "combined_arm": "D_shrinkage_stratified_projection",
                "combined_arm_projection": "simultaneous minimum-information projection over every released target/protected/intersection mean",
                "linear_solver": "canonical Moore-Penrose pseudoinverse, rcond=1e-12, no lambda",
                "projection_moment_fields": sorted(PROJECTION_MOMENT_FIELDS),
                "projection_fields_covered_by_reported_D_access_union": bool(
                    PROJECTION_MOMENT_FIELDS.issubset(
                        accessed_fields.get(
                            "D_shrinkage_stratified_projection", set()
                        )
                    )
                )
                if "D_shrinkage_stratified_projection" in accessed_fields
                else None,
            }
        )

    protocol_manifest = {
        "analysis_status": STATUS,
        "protocol": PROTOCOL_NAME,
        "fixed_before_heldout_evaluation": True,
        "no_hyperparameter_sweep": True,
        "weeks": list(args.weeks),
        "split_seeds": list(args.split_seeds),
        "synthesis_seed_offsets": list(args.synthesis_seed_offsets),
        "methods": list(args.methods),
        "outer_split": "learner-disjoint",
        "generator_constructor_inputs": ["JSON-roundtripped SummaryCard", "JSON-roundtripped DatasetSpec", "named seed"],
        "additional_card_fields": [],
        "sidecar": None,
        "raw_train_developer_access": False,
        "heldout_protocol_selection": False,
        "result_completeness": {
            "cell_count": int(len(parity)),
            "metric_row_count": int(len(metrics)),
            "rows_by_method": {
                str(method): int(count)
                for method, count in metrics.groupby("method", sort=True).size().items()
            },
            "natural_key_duplicate_count": int(metrics.duplicated(natural_key).sum()),
        },
        "information_parity_audit": {
            "unique_card_hash_count_one_in_every_cell": bool(
                parity["unique_card_hash_count"].eq(1).all()
            ),
            "zero_sidecar_bytes_in_every_cell": bool(
                parity["all_sidecar_bytes"].eq(0).all()
            ),
            "zero_outer_learner_overlap_in_every_cell": bool(
                parity["outer_learner_overlap_count"].eq(0).all()
            ),
            "card_unchanged_after_every_generation": bool(
                metrics["card_unchanged_after_generation"].all()
            ),
        },
        "shrinkage": {
            "formula": "r=n_child/(n_child+sqrt(n_parent)); recursive single most-supported parent",
            "parent_tie_break": "lexical",
            "parameters_selected_on_test": False,
        },
        "stratified_quantiles": {
            "probabilities": [0.0, 0.25, 0.50, 0.75, 1.0],
            "existing_fields": ["min", "q25", "q50", "q75", "max", "mean", "std"],
            "uniforms": "(i+0.5)/n",
            "missing_count": "largest remainder across assigned strata per feature",
            "seed_role": "row and value permutation only",
        },
        "multi_view": multi_view_manifest,
        "classification_fix": {
            "legacy_substring_bug_date_registration": True,
            "safe_rule": "rate token/suffix AND released min/max within [0,1]",
            "diagnostic_arm": "T_classification_fix",
        },
        "legacy_sampler_audit": {
            "uses_q25_q50_q75": any(field in legacy_source for field in ("q25", "q50", "q75")),
            "count_overdispersion_uses_std_gt_mean": "std > mean" in legacy_source,
            "independent_bernoulli_missingness": "self.rng.random" in legacy_source,
        },
        "moment_field_allowlist": sorted(MOMENT_FIELD_ALLOWLIST),
        "actual_accessed_fields_by_method": {
            method: sorted(fields) for method, fields in accessed_fields.items()
        },
        "component_manifests": manifests,
        "input_files": input_files,
    }
    (output_dir / "protocol_manifest.json").write_text(
        json.dumps(protocol_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_report(output_dir, overall, paired, variance)
    print(f"[same-card] complete: {output_dir}", flush=True)


if __name__ == "__main__":
    run(parse_args())
