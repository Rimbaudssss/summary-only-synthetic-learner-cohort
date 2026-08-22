"""Independent, aggregate-only audit for the frozen C versus C2 full matrix.

The auditor repeats the frozen axes and method contract rather than importing
the experiment runner.  It reads result artifacts only and never loads raw,
learner-level, or synthetic-row data.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


PROTOCOL = "tests-only-same-card-C2-full-matrix-v1"
INFORMATION_BOUNDARY = "same_serialized_card_schema_seed_only"
INSTANCES = (
    "uci_both_early",
    "oulad_week4",
    "oulad_week8",
    "oulad_week12",
    "mooc_harvardx_50k",
)
LEVELS = ("S1", "S2", "S3", "S4")
SPLIT_SEEDS = (0, 1, 2, 3, 4)
SYNTHESIS_SEED_OFFSETS = (0, 10_000, 20_000)
METHOD_BY_ROLE = {
    "C": "C_stratified_quantiles",
    "C2": "C2_assigned_moment_calibration",
}
METHOD_ROLES = tuple(METHOD_BY_ROLE)

CELL_KEY = ("instance", "level", "split_seed", "synthesis_seed_offset")
ROLE_KEY = (*CELL_KEY, "method_role")
EXPECTED_CELL_COUNT = 300
EXPECTED_METHOD_ROW_COUNT = 600
EXPECTED_CARD_ARTIFACT_COUNT = 100
EXPECTED_SCHEMA_ARTIFACT_COUNT = 5
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_TRUE = {"true", "1", "yes"}
_FALSE = {"false", "0", "no"}

SUMMARY_CARD_FIELDS = frozenset(
    {
        "dataset_name",
        "level",
        "n",
        "target_col",
        "positive_label",
        "categorical_cols",
        "numeric_cols",
        "protected_cols",
        "intersectional_pairs",
        "policy",
        "categorical_levels",
        "tables",
        "numeric_moments",
        "coarsening_report",
        "release_report",
    }
)
DATASET_SCHEMA_FIELDS = frozenset(
    {
        "name",
        "target_col",
        "id_col",
        "categorical_cols",
        "numeric_cols",
        "protected_cols",
        "intersectional_pairs",
        "course_col",
        "split_group_col",
        "week",
        "positive_label",
    }
)
NUMERIC_MOMENT_FIELDS = frozenset(
    {
        "feature",
        "group_dims",
        "n",
        "n_observed",
        "missing_rate",
        "mean",
        "std",
        "q25",
        "q50",
        "q75",
        "min",
        "max",
    }
)
CANONICAL_CSV_FILES = frozenset(
    {
        "method_metrics.csv",
        "input_audit.csv",
        "calibration_diagnostics.csv",
        "paired_c2_minus_c.csv",
        "metrics_by_instance_level_role.csv",
    }
)
REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FROZEN_ARTIFACT_PATHS = {
    "runner": "tests/run_same_card_c2_full_matrix.py",
    "frozen_C_implementation": "tests/experimental_same_card_numeric.py",
    "frozen_C2_implementation": "tests/experimental_same_card_c2.py",
    "released_numeric_evaluator": "tests/run_same_card_numeric_experiment.py",
    "utility_evaluator": "summit_la/evaluation/modeling.py",
    "card_builder": "summit_la/summary/card.py",
    "group_split": "summit_la/data/splitting.py",
    "C_OULAD_selection_report": (
        "tests/experimental_results/same_card_numeric_oulad/REPORT.md"
    ),
    "C_cross_family_report": (
        "tests/experimental_results/same_card_numeric_cross_family_frozen_c_v2/REPORT.md"
    ),
    "C2_mechanism_smoke_report": (
        "tests/experimental_results/same_card_c2_mooc_mechanism_smoke/REPORT.md"
    ),
    "C2_mechanism_smoke_manifest": (
        "tests/experimental_results/same_card_c2_mooc_mechanism_smoke/protocol_manifest.json"
    ),
}

UTILITY_METRICS = ("auroc", "auprc", "top10_recall", "ece")
FIDELITY_METRICS = (
    "numeric_moment_coverage",
    "numeric_mean_scaled_error",
    "numeric_std_scaled_error",
    "numeric_quantile_scaled_error",
    "numeric_missing_rate_abs_error",
)
RUNTIME_METRICS = (
    "base_C_generation_seconds",
    "C2_calibration_seconds",
    "evaluation_seconds",
    "cell_wall_seconds",
)
FINITE_METHOD_METRICS = (*UTILITY_METRICS, *FIDELITY_METRICS, *RUNTIME_METRICS)

METHOD_REQUIRED_COLUMNS = {
    *ROLE_KEY,
    "offset",
    "synthesis_seed",
    "method",
    "card_sha256",
    "card_bytes",
    "schema_sha256",
    "schema_bytes",
    "categorical_signature",
    "categorical_y_ordered_digest",
    "numeric_missing_mask_signature",
    "numeric_missing_mask_bitpacked_digest",
    "card_artifact_relpath",
    "schema_artifact_relpath",
    "n_rows",
    "nonfinite_nonmissing_numeric_count",
    "protocol",
    "information_boundary",
    "exact_privacy_computed",
    "learner_or_synthetic_rows_saved",
    "test_evaluator_only",
    *FINITE_METHOD_METRICS,
}

INPUT_AUDIT_REQUIRED_COLUMNS = {
    *CELL_KEY,
    "offset",
    "synthesis_seed",
    "card_sha256",
    "card_bytes",
    "schema_sha256",
    "schema_bytes",
    "card_artifact_relpath",
    "schema_artifact_relpath",
    "card_artifact_sha256",
    "schema_artifact_sha256",
    "unique_arm_card_hash_count",
    "extra_card_field_count",
    "sidecar_bytes",
    "card_bytes_unchanged",
    "raw_train_received",
    "heldout_received",
    "learner_group_overlap",
    "C_equals_C2_categorical_signature",
    "C_equals_C2_missing_mask_signature",
    "C_categorical_y_ordered_digest",
    "C2_categorical_y_ordered_digest",
    "C_missing_mask_bitpacked_digest",
    "C2_missing_mask_bitpacked_digest",
    "C_nonfinite_nonmissing_numeric_count",
    "C2_nonfinite_nonmissing_numeric_count",
    "released_table_names_json",
    "numeric_group_dims_json",
    "numeric_non_global_moment_count",
    "C_accessed_numeric_group_dims_json",
    "C2_accessed_numeric_group_dims_json",
    "protocol",
    "information_boundary",
    "exact_privacy_computed",
    "learner_or_synthetic_rows_saved",
    "test_evaluator_only",
}

CALIBRATION_REQUIRED_COLUMNS = {
    *CELL_KEY,
    "feature_count",
    "assigned_stratum_count",
    "calibrated_observed_count",
    "empty_or_all_missing_stratum_count",
    "unidentifiable_std_stratum_count",
    "missing_mask_preserved",
    "rank_violation_count",
    "bound_violation_count",
    "noninteger_count",
    "changed_observed_value_rate",
    "pre_mean_scaled_error",
    "post_mean_scaled_error",
    "pre_std_scaled_error",
    "post_std_scaled_error",
    "pre_quantile_scaled_error",
    "post_quantile_scaled_error",
}

CALIBRATION_FINITE_COLUMNS = (
    "assigned_stratum_count",
    "calibrated_observed_count",
    "empty_or_all_missing_stratum_count",
    "unidentifiable_std_stratum_count",
    "changed_observed_value_rate",
    "pre_mean_scaled_error",
    "post_mean_scaled_error",
    "pre_std_scaled_error",
    "post_std_scaled_error",
    "pre_quantile_scaled_error",
    "post_quantile_scaled_error",
)


@dataclass(frozen=True)
class AuditCheck:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class C2FullMatrixAuditReport:
    passed: bool
    expected_cells: int
    expected_method_rows: int
    checks: tuple[AuditCheck, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "expected_cells": self.expected_cells,
            "expected_method_rows": self.expected_method_rows,
            "checks": [asdict(check) for check in self.checks],
        }


def expected_cell_keys() -> frozenset[tuple[str, str, int, int]]:
    return frozenset(
        (instance, level, split_seed, offset)
        for instance in INSTANCES
        for level in LEVELS
        for split_seed in SPLIT_SEEDS
        for offset in SYNTHESIS_SEED_OFFSETS
    )


def expected_role_keys() -> frozenset[tuple[str, str, int, int, str]]:
    return frozenset(
        (*cell, role) for cell in expected_cell_keys() for role in METHOD_ROLES
    )


def expected_card_artifact_relpaths() -> frozenset[str]:
    return frozenset(
        f"public_cards/{instance}__{level}__s{split_seed}.json"
        for instance in INSTANCES
        for level in LEVELS
        for split_seed in SPLIT_SEEDS
    )


def expected_schema_artifact_relpaths() -> frozenset[str]:
    return frozenset(f"public_schemas/{instance}.json" for instance in INSTANCES)


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant: {value}")


def _strict_json_load(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_strict_object,
        parse_constant=_reject_json_constant,
    )


def _require_unique_string_list(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field} must be a string list")
    result = tuple(value)
    if len(result) != len(set(result)):
        raise ValueError(f"{field} contains duplicates")
    return result


def _require_pairs(value: Any, field: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list")
    result: list[tuple[str, str]] = []
    for pair in value:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(item, str) for item in pair)
        ):
            raise ValueError(f"{field} contains a malformed pair")
        result.append((pair[0], pair[1]))
    if len(result) != len(set(result)):
        raise ValueError(f"{field} contains duplicate pairs")
    return tuple(result)


def _validate_schema_payload(payload: Any, instance: str) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != DATASET_SCHEMA_FIELDS:
        actual = sorted(payload) if isinstance(payload, dict) else type(payload).__name__
        raise ValueError(f"schema fields differ from DatasetSpec: {actual}")
    if payload["name"] != instance:
        raise ValueError(f"schema name {payload['name']!r} != {instance!r}")
    categorical = _require_unique_string_list(payload["categorical_cols"], "categorical_cols")
    numeric = _require_unique_string_list(payload["numeric_cols"], "numeric_cols")
    protected = _require_unique_string_list(payload["protected_cols"], "protected_cols")
    pairs = _require_pairs(payload["intersectional_pairs"], "intersectional_pairs")
    if not set(protected).issubset(categorical):
        raise ValueError("protected columns are not categorical columns")
    if any(left not in categorical or right not in categorical for left, right in pairs):
        raise ValueError("intersection pair uses a non-categorical column")
    if set(categorical).intersection(numeric):
        raise ValueError("categorical and numeric schema columns overlap")
    for field in ("target_col", "id_col", "split_group_col"):
        if not isinstance(payload[field], str) or not payload[field]:
            raise ValueError(f"schema {field} must be a nonempty string")
    if isinstance(payload["positive_label"], bool) or not isinstance(
        payload["positive_label"], int
    ):
        raise ValueError("schema positive_label must be an integer")
    return payload


def _expected_table_dims(card: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    level = str(card["level"])
    target = str(card["target_col"])
    categorical = tuple(card["categorical_cols"])
    pairs = tuple(tuple(pair) for pair in card["intersectional_pairs"])
    result: dict[str, tuple[str, ...]] = {"target": (target,)}
    result.update({f"marginal::{column}": (column,) for column in categorical})
    if level in {"S2", "S3", "S4"}:
        result.update(
            {
                f"group_outcome::{column}": (column, target)
                for column in categorical
            }
        )
    if level in {"S3", "S4"}:
        result.update(
            {
                f"intersection::{left}::{right}": (left, right, target)
                for left, right in pairs
                if left in categorical and right in categorical
            }
        )
    return result


def _validate_card_payload(
    payload: Any,
    *,
    instance: str,
    level: str,
    schema: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != SUMMARY_CARD_FIELDS:
        actual = sorted(payload) if isinstance(payload, dict) else type(payload).__name__
        raise ValueError(f"Card fields differ from SummaryCard: {actual}")
    if payload["dataset_name"] != instance or payload["level"] != level:
        raise ValueError("Card dataset_name/level disagrees with artifact key")
    for field in (
        "target_col",
        "positive_label",
        "categorical_cols",
        "numeric_cols",
        "protected_cols",
        "intersectional_pairs",
    ):
        if payload[field] != schema[field]:
            raise ValueError(f"Card/schema mismatch for {field}")
    if isinstance(payload["n"], bool) or not isinstance(payload["n"], int) or payload["n"] <= 0:
        raise ValueError("Card n must be a positive integer")
    categorical = _require_unique_string_list(payload["categorical_cols"], "categorical_cols")
    numeric = _require_unique_string_list(payload["numeric_cols"], "numeric_cols")
    protected = _require_unique_string_list(payload["protected_cols"], "protected_cols")
    pairs = _require_pairs(payload["intersectional_pairs"], "intersectional_pairs")
    if not set(protected).issubset(categorical):
        raise ValueError("Card protected columns are not categorical")
    if any(left not in categorical or right not in categorical for left, right in pairs):
        raise ValueError("Card intersection pair is outside categorical columns")
    levels = payload["categorical_levels"]
    if not isinstance(levels, dict) or set(levels) != set(categorical):
        raise ValueError("categorical_levels does not match categorical columns")
    for column, values in levels.items():
        _require_unique_string_list(values, f"categorical_levels[{column}]")

    expected_tables = _expected_table_dims(payload)
    tables = payload["tables"]
    if not isinstance(tables, dict) or set(tables) != set(expected_tables):
        actual = sorted(tables) if isinstance(tables, dict) else type(tables).__name__
        raise ValueError(f"released table namespace differs from level contract: {actual}")
    for table_name, expected_dims in expected_tables.items():
        table = tables[table_name]
        if not isinstance(table, dict) or set(table) != {"name", "dims", "counts", "report"}:
            raise ValueError(f"malformed released table: {table_name}")
        if table["name"] != table_name or tuple(table["dims"]) != expected_dims:
            raise ValueError(f"released table name/dims mismatch: {table_name}")
        if not isinstance(table["counts"], list) or not isinstance(table["report"], dict):
            raise ValueError(f"released table counts/report malformed: {table_name}")
        seen: set[tuple[str, ...]] = set()
        released_total = 0
        for row in table["counts"]:
            if not isinstance(row, dict) or set(row) != {*expected_dims, "count"}:
                raise ValueError(f"released count row fields malformed: {table_name}")
            count = row["count"]
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"released count is not a nonnegative integer: {table_name}")
            key = tuple(json.dumps(row[dim], sort_keys=True) for dim in expected_dims)
            if key in seen:
                raise ValueError(f"duplicate released count cell: {table_name}")
            seen.add(key)
            released_total += count
        if table_name == "target" and released_total != int(payload["n"]):
            raise ValueError("target table is not complete or does not sum to Card.n")

    moments = payload["numeric_moments"]
    if not isinstance(moments, list):
        raise ValueError("numeric_moments must be a list")
    allowed_dims: set[str] = {""}
    if level == "S4":
        target = str(payload["target_col"])
        allowed_dims.add(target)
        allowed_dims.update(f"{column}|{target}" for column in protected)
        allowed_dims.update(f"{left}|{right}|{target}" for left, right in pairs)
    seen_moments: set[tuple[str, str, tuple[str, ...]]] = set()
    observed_dims: set[str] = set()
    non_global_count = 0
    for moment in moments:
        if not isinstance(moment, dict):
            raise ValueError("numeric moment is not an object")
        dims = moment.get("group_dims")
        if not isinstance(dims, str) or dims == "GLOBAL_CORRELATION" or dims not in allowed_dims:
            raise ValueError(f"numeric moment has illegal group_dims: {dims!r}")
        group_columns = tuple(dims.split("|")) if dims else ()
        expected_fields = set(NUMERIC_MOMENT_FIELDS).union(group_columns)
        if set(moment) != expected_fields:
            raise ValueError(f"numeric moment fields differ from release schema: {sorted(moment)}")
        if moment["feature"] not in numeric:
            raise ValueError("numeric moment feature is outside schema")
        for field in ("n", "n_observed"):
            value = moment[field]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"numeric moment {field} is not a nonnegative integer")
        if moment["n_observed"] > moment["n"] or moment["n"] > payload["n"]:
            raise ValueError("numeric moment counts are infeasible")
        values = np.asarray(
            [
                moment[field]
                for field in ("missing_rate", "mean", "std", "q25", "q50", "q75", "min", "max")
            ],
            dtype=float,
        )
        if not np.isfinite(values).all() or not 0.0 <= float(moment["missing_rate"]) <= 1.0:
            raise ValueError("numeric moment contains invalid finite values")
        if not (
            float(moment["min"])
            <= float(moment["q25"])
            <= float(moment["q50"])
            <= float(moment["q75"])
            <= float(moment["max"])
        ):
            raise ValueError("numeric moment quantiles are not ordered")
        identity = (
            str(moment["feature"]),
            dims,
            tuple(json.dumps(moment[column], sort_keys=True) for column in group_columns),
        )
        if identity in seen_moments:
            raise ValueError("duplicate numeric moment record")
        seen_moments.add(identity)
        observed_dims.add(dims)
        non_global_count += int(bool(dims))
    if numeric and "" not in observed_dims:
        raise ValueError("global numeric moment scope is absent")
    if level in {"S1", "S2", "S3"} and non_global_count:
        raise ValueError(f"{level} contains conditional numeric moments")
    return {
        "n": int(payload["n"]),
        "released_table_names": tuple(sorted(tables)),
        "numeric_group_dims": tuple(sorted(observed_dims)),
        "numeric_non_global_moment_count": int(non_global_count),
    }


def _canonical_keys(
    frame: pd.DataFrame, columns: Sequence[str]
) -> list[tuple[Any, ...]]:
    integer_columns = {"split_seed", "synthesis_seed_offset", "offset", "synthesis_seed"}
    result: list[tuple[Any, ...]] = []
    for values in frame.loc[:, list(columns)].itertuples(index=False, name=None):
        result.append(
            tuple(
                int(value) if column in integer_columns else str(value)
                for column, value in zip(columns, values)
            )
        )
    return result


def _parse_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError(f"not a canonical boolean: {value!r}")


def _all_boolean(frame: pd.DataFrame, column: str, expected: bool) -> bool:
    try:
        return all(_parse_bool(value) is expected for value in frame[column])
    except ValueError:
        return False


def _all_numeric_equal(frame: pd.DataFrame, column: str, expected: float) -> bool:
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    return bool(np.isfinite(values).all() and np.equal(values, expected).all())


def _all_finite(frame: pd.DataFrame, columns: Iterable[str]) -> bool:
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            return False
    return True


def _parse_json_string_list(value: Any) -> tuple[str, ...]:
    payload = json.loads(str(value))
    if not isinstance(payload, list) or not all(isinstance(item, str) for item in payload):
        raise ValueError("expected a JSON string list")
    if len(payload) != len(set(payload)):
        raise ValueError("duplicate JSON list entry")
    return tuple(payload)


def _released_table_scope_is_legal(level: str, names: Sequence[str]) -> bool:
    if "target" not in names or not any(name.startswith("marginal::") for name in names):
        return False
    if any(
        name != "target"
        and not name.startswith(("marginal::", "group_outcome::", "intersection::"))
        for name in names
    ):
        return False
    has_nodes = any(name.startswith("group_outcome::") for name in names)
    has_edges = any(name.startswith("intersection::") for name in names)
    if level == "S1":
        return not has_nodes and not has_edges
    if level == "S2":
        return has_nodes and not has_edges
    return has_nodes and has_edges


def _level_scope_is_legal(input_audit: pd.DataFrame) -> tuple[bool, str]:
    try:
        for row in input_audit.itertuples(index=False):
            level = str(row.level)
            tables = _parse_json_string_list(row.released_table_names_json)
            dims = _parse_json_string_list(row.numeric_group_dims_json)
            c_accessed = _parse_json_string_list(
                row.C_accessed_numeric_group_dims_json
            )
            c2_accessed = _parse_json_string_list(
                row.C2_accessed_numeric_group_dims_json
            )
            if not _released_table_scope_is_legal(level, tables):
                return False, f"illegal table scope at {row.instance}/{level}"
            non_global_dims = [value for value in dims if value]
            non_global_count = int(row.numeric_non_global_moment_count)
            if "" not in dims:
                return False, f"global moment scope missing at {row.instance}/{level}"
            if level in {"S1", "S2", "S3"}:
                if non_global_dims or non_global_count != 0:
                    return False, f"conditional numeric information appeared at {row.instance}/{level}"
                if c_accessed != ("",) or c2_accessed != ("",):
                    return False, f"C/C2 accessed conditional strata at {row.instance}/{level}"
            else:
                if not non_global_dims or non_global_count < 1:
                    return False, f"S4 conditional numeric information absent at {row.instance}"
                if any(
                    dim == "GLOBAL_CORRELATION" or dim.split("|")[-1] != "at_risk"
                    for dim in non_global_dims
                ):
                    return False, f"illegal S4 numeric dimensions at {row.instance}"
                if not set(c_accessed).issubset(dims) or not set(c2_accessed).issubset(dims):
                    return False, f"C/C2 accessed unreleased S4 strata at {row.instance}"
    except (AttributeError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return False, f"scope audit parse failure: {exc}"
    return True, "released tables and numeric conditioning obey S1-S4 scope"


def _paired_deltas_match(methods: pd.DataFrame, paired: pd.DataFrame) -> bool:
    if set(CELL_KEY).difference(paired.columns):
        return False
    try:
        paired_keys = _canonical_keys(paired, CELL_KEY)
    except (TypeError, ValueError):
        return False
    if (
        len(paired_keys) != EXPECTED_CELL_COUNT
        or len(set(paired_keys)) != EXPECTED_CELL_COUNT
        or set(paired_keys) != expected_cell_keys()
    ):
        return False
    indexed = methods.set_index(list(ROLE_KEY))
    paired_indexed = paired.set_index(list(CELL_KEY))
    for metric in (*UTILITY_METRICS, *FIDELITY_METRICS):
        delta = f"delta_{metric}"
        if delta not in paired.columns:
            return False
        for cell in expected_cell_keys():
            try:
                observed = float(paired_indexed.at[cell, delta])
                expected = float(indexed.at[(*cell, "C2"), metric]) - float(
                    indexed.at[(*cell, "C"), metric]
                )
            except (KeyError, TypeError, ValueError):
                return False
            if not np.isfinite(observed) or not np.isclose(
                observed, expected, atol=1e-12, rtol=1e-12
            ):
                return False
    return True


def audit_c2_full_matrix_frames(
    methods: pd.DataFrame,
    input_audit: pd.DataFrame,
    calibration: pd.DataFrame,
    paired: pd.DataFrame,
) -> C2FullMatrixAuditReport:
    checks: list[AuditCheck] = []

    def record(name: str, passed: bool, detail: str) -> None:
        checks.append(AuditCheck(name, bool(passed), detail))

    missing_method = sorted(METHOD_REQUIRED_COLUMNS.difference(methods.columns))
    missing_audit = sorted(INPUT_AUDIT_REQUIRED_COLUMNS.difference(input_audit.columns))
    missing_calibration = sorted(CALIBRATION_REQUIRED_COLUMNS.difference(calibration.columns))
    record("method_schema", not missing_method, f"missing={missing_method}")
    record("input_audit_schema", not missing_audit, f"missing={missing_audit}")
    record("calibration_schema", not missing_calibration, f"missing={missing_calibration}")
    if missing_method or missing_audit or missing_calibration:
        return C2FullMatrixAuditReport(False, EXPECTED_CELL_COUNT, EXPECTED_METHOD_ROW_COUNT, tuple(checks))

    try:
        role_keys = _canonical_keys(methods, ROLE_KEY)
        audit_keys = _canonical_keys(input_audit, CELL_KEY)
        calibration_keys = _canonical_keys(calibration, CELL_KEY)
    except (TypeError, ValueError) as exc:
        record("natural_key_parse", False, str(exc))
        return C2FullMatrixAuditReport(False, EXPECTED_CELL_COUNT, EXPECTED_METHOD_ROW_COUNT, tuple(checks))

    expected_cells = expected_cell_keys()
    expected_roles = expected_role_keys()
    record(
        "method_natural_keys",
        len(role_keys) == EXPECTED_METHOD_ROW_COUNT
        and len(set(role_keys)) == EXPECTED_METHOD_ROW_COUNT
        and set(role_keys) == expected_roles,
        f"rows={len(role_keys)}, unique={len(set(role_keys))}, expected={EXPECTED_METHOD_ROW_COUNT}",
    )
    record(
        "input_audit_natural_keys",
        len(audit_keys) == EXPECTED_CELL_COUNT
        and len(set(audit_keys)) == EXPECTED_CELL_COUNT
        and set(audit_keys) == expected_cells,
        f"rows={len(audit_keys)}, unique={len(set(audit_keys))}, expected={EXPECTED_CELL_COUNT}",
    )
    record(
        "calibration_natural_keys",
        len(calibration_keys) == EXPECTED_CELL_COUNT
        and len(set(calibration_keys)) == EXPECTED_CELL_COUNT
        and set(calibration_keys) == expected_cells,
        f"rows={len(calibration_keys)}, unique={len(set(calibration_keys))}, expected={EXPECTED_CELL_COUNT}",
    )

    method_names_ok = all(
        group.set_index("method_role")["method"].astype(str).to_dict() == METHOD_BY_ROLE
        for _, group in methods.groupby(list(CELL_KEY), sort=False)
    )
    record("frozen_method_roles", method_names_ok, f"expected={METHOD_BY_ROLE}")

    seed_ok = (
        pd.to_numeric(methods["offset"], errors="coerce").eq(
            pd.to_numeric(methods["synthesis_seed_offset"], errors="coerce")
        ).all()
        and pd.to_numeric(methods["synthesis_seed"], errors="coerce").eq(
            pd.to_numeric(methods["split_seed"], errors="coerce")
            + pd.to_numeric(methods["synthesis_seed_offset"], errors="coerce")
        ).all()
        and pd.to_numeric(input_audit["offset"], errors="coerce").eq(
            pd.to_numeric(input_audit["synthesis_seed_offset"], errors="coerce")
        ).all()
        and pd.to_numeric(input_audit["synthesis_seed"], errors="coerce").eq(
            pd.to_numeric(input_audit["split_seed"], errors="coerce")
            + pd.to_numeric(input_audit["synthesis_seed_offset"], errors="coerce")
        ).all()
    )
    record("seed_formula", bool(seed_ok), "offset aliases agree and synthesis_seed=split+offset")

    hash_columns = (
        "card_sha256",
        "schema_sha256",
        "categorical_signature",
        "categorical_y_ordered_digest",
        "numeric_missing_mask_signature",
        "numeric_missing_mask_bitpacked_digest",
    )
    hash_format = all(
        methods[column].astype(str).map(
            lambda value: bool(_SHA256.fullmatch(value))
        ).all()
        for column in hash_columns
    ) and all(
        input_audit[column].astype(str).map(
            lambda value: bool(_SHA256.fullmatch(value))
        ).all()
        for column in ("card_artifact_sha256", "schema_artifact_sha256")
    )
    record("hash_format", bool(hash_format), "lowercase SHA256 required")
    digest_aliases = methods["categorical_signature"].astype(str).eq(
        methods["categorical_y_ordered_digest"].astype(str)
    ).all() and methods["numeric_missing_mask_signature"].astype(str).eq(
        methods["numeric_missing_mask_bitpacked_digest"].astype(str)
    ).all()
    record(
        "ordered_commitment_aliases",
        bool(digest_aliases),
        "legacy signatures must equal the frozen ordered/bitpacked commitments",
    )
    positive_serialized_sizes = all(
        (pd.to_numeric(methods[column], errors="coerce") > 0).all()
        for column in ("card_bytes", "schema_bytes")
    )
    record(
        "serialized_input_sizes_positive",
        positive_serialized_sizes,
        "Card/schema canonical byte counts must be positive",
    )

    grouped = methods.groupby(list(CELL_KEY), sort=False)
    card_parity = all(
        len(group) == 2
        and group["card_sha256"].nunique(dropna=False) == 1
        and group["schema_sha256"].nunique(dropna=False) == 1
        and group["card_bytes"].nunique(dropna=False) == 1
        and group["schema_bytes"].nunique(dropna=False) == 1
        for _, group in grouped
    )
    record("same_card_within_cell", card_parity, "C and C2 must receive identical Card/schema bytes")
    offset_parity = all(
        group["card_sha256"].nunique(dropna=False) == 1
        and group["card_bytes"].nunique(dropna=False) == 1
        for _, group in methods.groupby(["instance", "level", "split_seed"], sort=False)
    )
    record("card_stable_across_offsets", offset_parity, "offset changes RNG only")
    schema_parity = all(
        group["schema_sha256"].nunique(dropna=False) == 1
        for _, group in methods.groupby("instance", sort=False)
    )
    distinct_levels = all(
        group.groupby("level")["card_sha256"].first().nunique(dropna=False) == 4
        for _, group in methods.groupby(["instance", "split_seed"], sort=False)
    )
    record("schema_stable_per_instance", schema_parity, "one schema per instance")
    record("level_cards_distinct", distinct_levels, "S1-S4 serialized Cards must differ")

    expected_method_paths = methods.apply(
        lambda row: (
            str(row["card_artifact_relpath"])
            == f"public_cards/{row['instance']}__{row['level']}__s{int(row['split_seed'])}.json"
            and str(row["schema_artifact_relpath"])
            == f"public_schemas/{row['instance']}.json"
        ),
        axis=1,
    ).all()
    expected_audit_paths = input_audit.apply(
        lambda row: (
            str(row["card_artifact_relpath"])
            == f"public_cards/{row['instance']}__{row['level']}__s{int(row['split_seed'])}.json"
            and str(row["schema_artifact_relpath"])
            == f"public_schemas/{row['instance']}.json"
        ),
        axis=1,
    ).all()
    record(
        "canonical_artifact_paths",
        bool(expected_method_paths and expected_audit_paths),
        "artifact paths are a deterministic function of the frozen natural key",
    )

    parity_rows = methods.loc[
        :,
        [
            *CELL_KEY,
            "card_sha256",
            "card_bytes",
            "schema_sha256",
            "schema_bytes",
            "card_artifact_relpath",
            "schema_artifact_relpath",
        ],
    ].drop_duplicates()
    merged = input_audit.merge(
        parity_rows,
        on=list(CELL_KEY),
        how="outer",
        suffixes=("_audit", "_method"),
        indicator=True,
    )
    audit_matches = bool(merged["_merge"].eq("both").all())
    for column in (
        "card_sha256",
        "card_bytes",
        "schema_sha256",
        "schema_bytes",
        "card_artifact_relpath",
        "schema_artifact_relpath",
    ):
        audit_matches &= merged[f"{column}_audit"].astype(str).eq(
            merged[f"{column}_method"].astype(str)
        ).all()
    audit_matches &= input_audit["card_artifact_sha256"].astype(str).eq(
        input_audit["card_sha256"].astype(str)
    ).all()
    audit_matches &= input_audit["schema_artifact_sha256"].astype(str).eq(
        input_audit["schema_sha256"].astype(str)
    ).all()
    record("input_audit_matches_methods", audit_matches, "cell audit binds identical Card/schema")

    protocol_rows = (
        methods["protocol"].astype(str).eq(PROTOCOL).all()
        and input_audit["protocol"].astype(str).eq(PROTOCOL).all()
        and methods["information_boundary"].astype(str).eq(INFORMATION_BOUNDARY).all()
        and input_audit["information_boundary"].astype(str).eq(INFORMATION_BOUNDARY).all()
        and _all_boolean(methods, "exact_privacy_computed", False)
        and _all_boolean(input_audit, "exact_privacy_computed", False)
        and _all_boolean(methods, "learner_or_synthetic_rows_saved", False)
        and _all_boolean(input_audit, "learner_or_synthetic_rows_saved", False)
        and _all_boolean(methods, "test_evaluator_only", True)
        and _all_boolean(input_audit, "test_evaluator_only", True)
    )
    boundary = (
        protocol_rows
        and _all_numeric_equal(input_audit, "unique_arm_card_hash_count", 1)
        and _all_numeric_equal(input_audit, "extra_card_field_count", 0)
        and _all_numeric_equal(input_audit, "sidecar_bytes", 0)
        and _all_boolean(input_audit, "card_bytes_unchanged", True)
        and _all_boolean(input_audit, "raw_train_received", False)
        and _all_boolean(input_audit, "heldout_received", False)
    )
    record("same_card_information_boundary", boundary, "0 sidecar/new fields/raw/heldout and exact privacy excluded")
    record(
        "learner_disjoint",
        _all_numeric_equal(input_audit, "learner_group_overlap", 0),
        "split-group train/test overlap must be zero",
    )

    categorical_equal = True
    missing_equal = True
    audit_commitments_match = True
    methods_by_cell = methods.set_index(list(ROLE_KEY))
    audits_by_cell = input_audit.set_index(list(CELL_KEY))
    for _, group in grouped:
        indexed = group.set_index("method_role")
        if len(indexed) != 2 or set(indexed.index.astype(str)) != set(METHOD_ROLES):
            categorical_equal = False
            missing_equal = False
            continue
        if str(indexed.at["C", "categorical_signature"]) != str(
            indexed.at["C2", "categorical_signature"]
        ):
            categorical_equal = False
        if str(indexed.at["C", "numeric_missing_mask_signature"]) != str(
            indexed.at["C2", "numeric_missing_mask_signature"]
        ):
            missing_equal = False
    for cell in expected_cells:
        try:
            audit_row = audits_by_cell.loc[cell]
            commitment_pairs = (
                (
                    "C_categorical_y_ordered_digest",
                    "C",
                    "categorical_y_ordered_digest",
                ),
                (
                    "C2_categorical_y_ordered_digest",
                    "C2",
                    "categorical_y_ordered_digest",
                ),
                (
                    "C_missing_mask_bitpacked_digest",
                    "C",
                    "numeric_missing_mask_bitpacked_digest",
                ),
                (
                    "C2_missing_mask_bitpacked_digest",
                    "C2",
                    "numeric_missing_mask_bitpacked_digest",
                ),
            )
            for audit_column, role, method_column in commitment_pairs:
                audit_commitments_match &= str(audit_row[audit_column]) == str(
                    methods_by_cell.at[(*cell, role), method_column]
                )
        except (KeyError, TypeError, ValueError):
            audit_commitments_match = False
    categorical_equal &= _all_boolean(input_audit, "C_equals_C2_categorical_signature", True)
    missing_equal &= _all_boolean(input_audit, "C_equals_C2_missing_mask_signature", True)
    record("C_C2_same_categorical_target", categorical_equal, "C2 must not reorder/change categorical or Y rows")
    record("C_C2_same_numeric_missing_mask", missing_equal, "C2 must preserve every numeric missing position")
    record(
        "input_audit_matches_ordered_commitments",
        audit_commitments_match,
        "per-cell input audit commitments must equal both method rows",
    )

    row_count_parity = True
    for _, group in grouped:
        row_counts = pd.to_numeric(group["n_rows"], errors="coerce")
        if (
            row_counts.isna().any()
            or row_counts.nunique(dropna=False) != 1
            or float(row_counts.iloc[0]) <= 0
            or not np.equal(row_counts.to_numpy(dtype=float) % 1.0, 0.0).all()
        ):
            row_count_parity = False
            break
    record("C_C2_same_positive_row_count", row_count_parity, "C/C2 row counts must match Card-sized nonempty frames")
    record(
        "nonmissing_numeric_values_finite",
        _all_numeric_equal(methods, "nonfinite_nonmissing_numeric_count", 0)
        and _all_numeric_equal(
            input_audit, "C_nonfinite_nonmissing_numeric_count", 0
        )
        and _all_numeric_equal(
            input_audit, "C2_nonfinite_nonmissing_numeric_count", 0
        ),
        "C2 may not hide retained +/-Inf behind a preserved NaN mask",
    )

    scope_ok, scope_detail = _level_scope_is_legal(input_audit)
    record("level_numeric_information_scope", scope_ok, scope_detail)
    record("method_metrics_finite", _all_finite(methods, FINITE_METHOD_METRICS), f"finite={list(FINITE_METHOD_METRICS)}")
    nonnegative_runtime = all(
        (pd.to_numeric(methods[column], errors="coerce") >= 0).all()
        for column in RUNTIME_METRICS
    )
    record("runtime_nonnegative", nonnegative_runtime, f"runtime={list(RUNTIME_METRICS)}")

    calibration_finite = _all_finite(calibration, CALIBRATION_FINITE_COLUMNS)
    calibration_invariants = (
        _all_boolean(calibration, "missing_mask_preserved", True)
        and _all_numeric_equal(calibration, "rank_violation_count", 0)
        and _all_numeric_equal(calibration, "bound_violation_count", 0)
        and _all_numeric_equal(calibration, "noninteger_count", 0)
    )
    counts_nonnegative = all(
        (pd.to_numeric(calibration[column], errors="coerce") >= 0).all()
        for column in (
            "assigned_stratum_count",
            "calibrated_observed_count",
            "empty_or_all_missing_stratum_count",
            "unidentifiable_std_stratum_count",
        )
    )
    record("calibration_diagnostics_finite", calibration_finite, "pre/post and count diagnostics finite")
    record("calibration_semantic_invariants", calibration_invariants and counts_nonnegative, "missing/rank/bounds/type invariants")
    record("paired_deltas_match", _paired_deltas_match(methods, paired), "300 paired deltas recompute exactly from method rows")

    passed = all(check.passed for check in checks)
    return C2FullMatrixAuditReport(
        passed=passed,
        expected_cells=EXPECTED_CELL_COUNT,
        expected_method_rows=EXPECTED_METHOD_ROW_COUNT,
        checks=tuple(checks),
    )


def _short_errors(errors: Sequence[str], *, limit: int = 5) -> str:
    if len(errors) <= limit:
        return repr(list(errors))
    return f"{list(errors[:limit])!r} (+{len(errors) - limit} more)"


def _audit_public_artifacts(
    output_dir: Path,
    methods: pd.DataFrame,
    input_audit: pd.DataFrame,
) -> tuple[AuditCheck, ...]:
    expected_cards = expected_card_artifact_relpaths()
    expected_schemas = expected_schema_artifact_relpaths()
    actual_cards = frozenset(
        str(path.relative_to(output_dir)).replace("\\", "/")
        for path in (output_dir / "public_cards").rglob("*")
        if path.is_file()
    ) if (output_dir / "public_cards").is_dir() else frozenset()
    actual_schemas = frozenset(
        str(path.relative_to(output_dir)).replace("\\", "/")
        for path in (output_dir / "public_schemas").rglob("*")
        if path.is_file()
    ) if (output_dir / "public_schemas").is_dir() else frozenset()
    inventory_ok = actual_cards == expected_cards and actual_schemas == expected_schemas
    inventory_detail = (
        f"cards={len(actual_cards)}/{EXPECTED_CARD_ARTIFACT_COUNT}, "
        f"schemas={len(actual_schemas)}/{EXPECTED_SCHEMA_ARTIFACT_COUNT}, "
        f"missing_cards={len(expected_cards - actual_cards)}, "
        f"extra_cards={len(actual_cards - expected_cards)}, "
        f"missing_schemas={len(expected_schemas - actual_schemas)}, "
        f"extra_schemas={len(actual_schemas - expected_schemas)}"
    )

    canonical_errors: list[str] = []
    schema_errors: list[str] = []
    card_errors: list[str] = []
    binding_errors: list[str] = []
    schema_artifacts: dict[str, dict[str, Any]] = {}
    card_artifacts: dict[str, dict[str, Any]] = {}

    for instance in INSTANCES:
        relpath = f"public_schemas/{instance}.json"
        path = output_dir / relpath
        if not path.is_file():
            continue
        try:
            raw = path.read_bytes()
            payload = _strict_json_load(path)
            if not isinstance(payload, dict):
                raise ValueError("schema artifact root is not an object")
            canonical = _canonical_json_bytes(payload)
            if raw != canonical:
                canonical_errors.append(f"{relpath}: bytes are not canonical JSON")
            schema = _validate_schema_payload(payload, instance)
            schema_artifacts[instance] = {
                "payload": schema,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
                "relpath": relpath,
            }
        except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
            schema_errors.append(f"{relpath}: {exc}")

    for instance in INSTANCES:
        schema_entry = schema_artifacts.get(instance)
        for level in LEVELS:
            for split_seed in SPLIT_SEEDS:
                relpath = f"public_cards/{instance}__{level}__s{split_seed}.json"
                path = output_dir / relpath
                if not path.is_file():
                    continue
                try:
                    raw = path.read_bytes()
                    payload = _strict_json_load(path)
                    if not isinstance(payload, dict):
                        raise ValueError("Card artifact root is not an object")
                    canonical = _canonical_json_bytes(payload)
                    if raw != canonical:
                        canonical_errors.append(f"{relpath}: bytes are not canonical JSON")
                    if schema_entry is None:
                        raise ValueError("matching validated schema artifact is absent")
                    metadata = _validate_card_payload(
                        payload,
                        instance=instance,
                        level=level,
                        schema=schema_entry["payload"],
                    )
                    card_artifacts[relpath] = {
                        "payload": payload,
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "bytes": len(raw),
                        **metadata,
                    }
                except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    card_errors.append(f"{relpath}: {exc}")

    if not canonical_errors:
        # Schema parse/validation failures do not necessarily add a canonical error.
        for relpath in sorted(actual_cards | actual_schemas):
            path = output_dir / relpath
            try:
                payload = _strict_json_load(path)
                if not isinstance(payload, dict) or path.read_bytes() != _canonical_json_bytes(payload):
                    canonical_errors.append(f"{relpath}: bytes are not canonical JSON")
            except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
                canonical_errors.append(f"{relpath}: {exc}")

    for row in input_audit.itertuples(index=False):
        cell = f"{row.instance}/{row.level}/s{int(row.split_seed)}/o{int(row.synthesis_seed_offset)}"
        try:
            card_relpath = str(row.card_artifact_relpath)
            schema_relpath = str(row.schema_artifact_relpath)
            card_entry = card_artifacts.get(card_relpath)
            schema_entry = schema_artifacts.get(str(row.instance))
            if card_entry is None:
                raise ValueError("Card artifact unavailable")
            if schema_entry is None:
                raise ValueError("schema artifact unavailable")
            expected_schema_relpath = str(schema_entry["relpath"])
            comparisons = {
                "card path": card_relpath
                == f"public_cards/{row.instance}__{row.level}__s{int(row.split_seed)}.json",
                "schema path": schema_relpath == expected_schema_relpath,
                "card hash": str(row.card_sha256) == str(card_entry["sha256"]),
                "card artifact hash": str(row.card_artifact_sha256)
                == str(card_entry["sha256"]),
                "card bytes": int(row.card_bytes) == int(card_entry["bytes"]),
                "schema hash": str(row.schema_sha256) == str(schema_entry["sha256"]),
                "schema artifact hash": str(row.schema_artifact_sha256)
                == str(schema_entry["sha256"]),
                "schema bytes": int(row.schema_bytes) == int(schema_entry["bytes"]),
                "released tables": _parse_json_string_list(row.released_table_names_json)
                == tuple(card_entry["released_table_names"]),
                "numeric dims": _parse_json_string_list(row.numeric_group_dims_json)
                == tuple(card_entry["numeric_group_dims"]),
                "non-global count": int(row.numeric_non_global_moment_count)
                == int(card_entry["numeric_non_global_moment_count"]),
            }
            failed = sorted(name for name, passed in comparisons.items() if not passed)
            if failed:
                binding_errors.append(f"{cell}: {failed}")
        except (AttributeError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            binding_errors.append(f"{cell}: {exc}")

    for row in methods.itertuples(index=False):
        cell = (
            f"{row.instance}/{row.level}/s{int(row.split_seed)}/"
            f"o{int(row.synthesis_seed_offset)}/{row.method_role}"
        )
        try:
            card_entry = card_artifacts.get(str(row.card_artifact_relpath))
            schema_entry = schema_artifacts.get(str(row.instance))
            if card_entry is None or schema_entry is None:
                raise ValueError("method artifact unavailable")
            comparisons = {
                "schema path": str(row.schema_artifact_relpath)
                == str(schema_entry["relpath"]),
                "card hash": str(row.card_sha256) == str(card_entry["sha256"]),
                "card bytes": int(row.card_bytes) == int(card_entry["bytes"]),
                "schema hash": str(row.schema_sha256) == str(schema_entry["sha256"]),
                "schema bytes": int(row.schema_bytes) == int(schema_entry["bytes"]),
                "row count": int(row.n_rows) == int(card_entry["n"]),
            }
            failed = sorted(name for name, passed in comparisons.items() if not passed)
            if failed:
                binding_errors.append(f"{cell}: {failed}")
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            binding_errors.append(f"{cell}: {exc}")

    return (
        AuditCheck("public_artifact_inventory", inventory_ok, inventory_detail),
        AuditCheck(
            "canonical_public_artifacts",
            not canonical_errors,
            f"errors={_short_errors(canonical_errors)}",
        ),
        AuditCheck(
            "public_schema_exact_fields",
            len(schema_artifacts) == EXPECTED_SCHEMA_ARTIFACT_COUNT and not schema_errors,
            f"validated={len(schema_artifacts)}, errors={_short_errors(schema_errors)}",
        ),
        AuditCheck(
            "public_card_exact_fields_and_scope",
            len(card_artifacts) == EXPECTED_CARD_ARTIFACT_COUNT and not card_errors,
            f"validated={len(card_artifacts)}, errors={_short_errors(card_errors)}",
        ),
        AuditCheck(
            "public_artifact_bindings",
            not binding_errors,
            f"errors={_short_errors(binding_errors)}",
        ),
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _audit_protocol_manifests(output_dir: Path) -> tuple[AuditCheck, ...]:
    errors: list[str] = []
    frozen_errors: list[str] = []
    final_errors: list[str] = []
    run_path = output_dir / "run_manifest.json"
    final_path = output_dir / "final_manifest.json"
    try:
        run_manifest = _strict_json_load(run_path)
        if not isinstance(run_manifest, dict):
            raise ValueError("run manifest root is not an object")
        expected_axes = {
            "instances": list(INSTANCES),
            "summary_levels": list(LEVELS),
            "split_seeds": list(SPLIT_SEEDS),
            "synthesis_seed_offsets": list(SYNTHESIS_SEED_OFFSETS),
            "method_roles": list(METHOD_ROLES),
        }
        expected_matrix = {
            "paired_cell_count": EXPECTED_CELL_COUNT,
            "method_row_count": EXPECTED_METHOD_ROW_COUNT,
            "real_reference_count": 0,
            "canonical_public_card_artifact_count": EXPECTED_CARD_ARTIFACT_COUNT,
            "canonical_public_schema_artifact_count": EXPECTED_SCHEMA_ARTIFACT_COUNT,
        }
        contract = {
            "protocol": run_manifest.get("protocol") == PROTOCOL,
            "execution_mode": run_manifest.get("execution_mode") == "full",
            "information_boundary": run_manifest.get("information_boundary")
            == INFORMATION_BOUNDARY,
            "axes": run_manifest.get("axes") == expected_axes,
            "matrix": run_manifest.get("matrix") == expected_matrix,
            "exact privacy excluded": run_manifest.get("exact_privacy_computed") is False,
            "rows not saved": run_manifest.get("learner_or_synthetic_rows_saved") is False,
            "test evaluator only": run_manifest.get("test_evaluator_only") is True,
            "method frozen": run_manifest.get("method_frozen_before_matrix") is True,
            "heldout not selected": run_manifest.get(
                "heldout_used_for_method_or_parameter_selection"
            )
            is False,
        }
        errors.extend(sorted(name for name, passed in contract.items() if not passed))

        frozen = run_manifest.get("frozen_artifacts")
        if not isinstance(frozen, dict):
            frozen_errors.append("frozen_artifacts is not an object")
        else:
            if set(frozen) != set(REQUIRED_FROZEN_ARTIFACT_PATHS):
                frozen_errors.append("frozen artifact key set differs from contract")
            for name, expected_relpath in REQUIRED_FROZEN_ARTIFACT_PATHS.items():
                entry = frozen.get(name)
                if not isinstance(entry, dict):
                    frozen_errors.append(f"{name}: missing entry")
                    continue
                if entry.get("path") != expected_relpath:
                    frozen_errors.append(f"{name}: path mismatch")
                    continue
                source = (REPO_ROOT / expected_relpath).resolve()
                try:
                    source.relative_to(REPO_ROOT.resolve())
                except ValueError:
                    frozen_errors.append(f"{name}: path escapes repository")
                    continue
                if not source.is_file():
                    frozen_errors.append(f"{name}: source is absent")
                    continue
                observed = _file_sha256(source)
                if entry.get("sha256") != observed:
                    frozen_errors.append(f"{name}: current source hash differs")
    except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        run_manifest = None
        errors.append(str(exc))

    try:
        final_manifest = _strict_json_load(final_path)
        if not isinstance(final_manifest, dict):
            raise ValueError("final manifest root is not an object")
        run_sha = _file_sha256(run_path)
        final_contract = {
            "protocol": final_manifest.get("protocol") == PROTOCOL,
            "status": final_manifest.get("status") == "COMPLETE",
            "run manifest hash": final_manifest.get("run_manifest_sha256") == run_sha,
            "cell count": final_manifest.get("completed_cell_count")
            == EXPECTED_CELL_COUNT,
            "method count": final_manifest.get("completed_method_row_count")
            == EXPECTED_METHOD_ROW_COUNT,
            "diagnostic count": final_manifest.get(
                "completed_calibration_diagnostic_count"
            )
            == EXPECTED_CELL_COUNT,
            "aggregate only": final_manifest.get("aggregate_only") is True,
            "rows not saved": final_manifest.get("learner_or_synthetic_rows_saved")
            is False,
            "exact privacy excluded": final_manifest.get("exact_privacy_computed")
            is False,
            "frozen unchanged": final_manifest.get("frozen_artifacts_unchanged")
            is True,
            "Card count": final_manifest.get("canonical_public_card_artifact_count")
            == EXPECTED_CARD_ARTIFACT_COUNT,
            "schema count": final_manifest.get(
                "canonical_public_schema_artifact_count"
            )
            == EXPECTED_SCHEMA_ARTIFACT_COUNT,
        }
        final_errors.extend(
            sorted(name for name, passed in final_contract.items() if not passed)
        )
        output_hashes = final_manifest.get("output_sha256")
        required_outputs = {
            "method_metrics.csv",
            "input_audit.csv",
            "calibration_diagnostics.csv",
            "paired_c2_minus_c.csv",
        }
        if not isinstance(output_hashes, dict) or not required_outputs.issubset(
            output_hashes
        ):
            final_errors.append("canonical output hash map is incomplete")
        else:
            for filename, expected_sha in output_hashes.items():
                path = output_dir / str(filename)
                if (
                    not path.is_file()
                    or not _SHA256.fullmatch(str(expected_sha))
                    or _file_sha256(path) != str(expected_sha)
                ):
                    final_errors.append(f"output hash mismatch: {filename}")
        public_hashes = final_manifest.get("public_artifact_sha256")
        expected_public = expected_card_artifact_relpaths().union(
            expected_schema_artifact_relpaths()
        )
        if not isinstance(public_hashes, dict) or set(public_hashes) != set(
            expected_public
        ):
            final_errors.append("public artifact hash map differs from frozen inventory")
        else:
            for relpath, expected_sha in public_hashes.items():
                path = output_dir / relpath
                if (
                    not path.is_file()
                    or not _SHA256.fullmatch(str(expected_sha))
                    or _file_sha256(path) != str(expected_sha)
                ):
                    final_errors.append(f"public artifact hash mismatch: {relpath}")
    except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        final_errors.append(str(exc))

    return (
        AuditCheck(
            "frozen_run_manifest_contract",
            not errors,
            f"errors={_short_errors(errors)}",
        ),
        AuditCheck(
            "frozen_source_hashes_current",
            not frozen_errors,
            f"errors={_short_errors(frozen_errors)}",
        ),
        AuditCheck(
            "complete_final_manifest_hashes",
            not final_errors,
            f"errors={_short_errors(final_errors)}",
        ),
    )


def audit_output_directory(output_dir: Path) -> C2FullMatrixAuditReport:
    output_dir = Path(output_dir)
    methods = pd.read_csv(output_dir / "method_metrics.csv")
    input_audit = pd.read_csv(output_dir / "input_audit.csv")
    calibration = pd.read_csv(output_dir / "calibration_diagnostics.csv")
    paired = pd.read_csv(output_dir / "paired_c2_minus_c.csv")
    report = audit_c2_full_matrix_frames(
        methods,
        input_audit,
        calibration,
        paired,
    )
    if METHOD_REQUIRED_COLUMNS.issubset(methods.columns) and INPUT_AUDIT_REQUIRED_COLUMNS.issubset(
        input_audit.columns
    ):
        artifact_checks = _audit_public_artifacts(output_dir, methods, input_audit)
    else:
        artifact_checks = (
            AuditCheck(
                "public_artifact_audit_available",
                False,
                "method/input schema is incomplete, so artifacts cannot be bound",
            ),
        )
    manifest_checks = _audit_protocol_manifests(output_dir)
    forbidden_identifiers = {"learner_id", "person_id", "synthetic_id"}
    forbidden_row_formats = {".parquet", ".feather", ".pkl", ".pickle", ".npy", ".npz"}
    offending: list[str] = []
    invalid_json: list[str] = []

    def contains_forbidden_key(value: Any) -> bool:
        if isinstance(value, dict):
            return bool(set(value).intersection(forbidden_identifiers)) or any(
                contains_forbidden_key(item) for item in value.values()
            )
        if isinstance(value, list):
            return any(contains_forbidden_key(item) for item in value)
        return False

    for path in sorted(item for item in output_dir.rglob("*") if item.is_file()):
        relative = str(path.relative_to(output_dir)).replace("\\", "/")
        suffix = path.suffix.lower()
        expected_path = (
            relative in CANONICAL_CSV_FILES
            or relative in {"run_manifest.json", "final_manifest.json", "REPORT.md"}
            or relative in expected_card_artifact_relpaths()
            or relative in expected_schema_artifact_relpaths()
            or bool(
                re.fullmatch(
                    r"checkpoints/cell__(?:uci_both_early|oulad_week4|oulad_week8|"
                    r"oulad_week12|mooc_harvardx_50k)__S[1-4]__s[0-4]__o(?:0|10000|20000)\.json",
                    relative,
                )
            )
        )
        if not expected_path or suffix in forbidden_row_formats:
            offending.append(relative)
        if suffix == ".csv":
            columns = set(pd.read_csv(path, nrows=0).columns)
            if columns.intersection(forbidden_identifiers):
                offending.append(relative)
        elif suffix == ".json":
            try:
                payload = _strict_json_load(path)
                if contains_forbidden_key(payload):
                    offending.append(relative)
            except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
                invalid_json.append(relative)
    aggregate_check = AuditCheck(
        "aggregate_artifacts_only",
        not offending,
        f"row-like artifacts or identifier-bearing payloads={offending}",
    )
    json_check = AuditCheck(
        "strict_json_artifacts",
        not invalid_json,
        f"invalid/non-finite/duplicate-key JSON files={invalid_json}",
    )
    checks = (
        *report.checks,
        *artifact_checks,
        *manifest_checks,
        aggregate_check,
        json_check,
    )
    return C2FullMatrixAuditReport(
        passed=report.passed
        and all(check.passed for check in artifact_checks)
        and all(check.passed for check in manifest_checks)
        and aggregate_check.passed
        and json_check.passed,
        expected_cells=report.expected_cells,
        expected_method_rows=report.expected_method_rows,
        checks=checks,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    try:
        report = audit_output_directory(args.output_dir)
    except (FileNotFoundError, OSError, pd.errors.ParserError) as exc:
        print(json.dumps({"passed": False, "error": str(exc)}, indent=2))
        return 1
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
