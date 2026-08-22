"""Independent, read-only audit for the tests-only full SUMMIT matrix.

This module deliberately does not import the experiment runner.  Its frozen
axes and contracts are repeated here so a runner bug cannot silently redefine
what a complete result means.  It reads aggregate CSV artifacts only and never
loads or writes learner/synthetic rows.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd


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
METHOD_ROLES = ("A", "N", "BN")
PROTOCOL = "tests-only-optimized-summit-full-matrix-v1"
INFORMATION_BOUNDARY = "same_serialized_card_schema_seed_only"

CELL_KEY = ("instance", "level", "split_seed", "synthesis_seed_offset")
ROLE_KEY = (*CELL_KEY, "method_role")
REAL_KEY = ("instance", "split_seed")
EXPECTED_CELL_COUNT = 300
EXPECTED_ROLE_ROW_COUNT = 900
EXPECTED_REAL_ROW_COUNT = 25

UTILITY_METRICS = ("auroc", "auprc", "top10_recall", "ece")
FINITE_RUN_METRICS = (
    *UTILITY_METRICS,
    "summary_l1_mean",
    "numeric_moment_coverage",
    "numeric_mean_scaled_error",
    "numeric_std_scaled_error",
    "numeric_quantile_scaled_error",
    "numeric_missing_rate_abs_error",
    "dashboard_risk_mae_mean",
    "dashboard_risk_spearman_mean",
    "released_count_residual_max",
    "logical_total_generation_seconds",
)

RUN_REQUIRED_COLUMNS = {
    *ROLE_KEY,
    "synthesis_seed",
    "card_sha256",
    "schema_sha256",
    "card_bytes",
    "input_card_artifact_count",
    "extra_card_field_count",
    "sidecar_bytes",
    "card_bytes_unchanged",
    "raw_train_received_by_generator",
    "heldout_received_by_generator",
    "learner_overlap_count",
    "categorical_signature",
    "internal_B_categorical_signature",
    "protocol",
    "information_boundary",
    "exact_privacy_computed",
    "test_evaluator_only",
    "learner_or_synthetic_rows_saved",
    *FINITE_RUN_METRICS,
}

INPUT_AUDIT_REQUIRED_COLUMNS = {
    *CELL_KEY,
    "synthesis_seed",
    "card_sha256",
    "schema_sha256",
    "card_bytes",
    "unique_arm_card_hash_count",
    "all_extra_card_field_count",
    "all_sidecar_bytes",
    "all_card_bytes_unchanged",
    "all_raw_train_received",
    "all_heldout_received",
    "A_equals_N_categorical_signature",
    "B_equals_BN_categorical_signature",
    "target_table_complete",
    "released_table_names_json",
    "numeric_group_dims_json",
    "numeric_non_global_moment_count",
    "controlled_used_table_names_json",
    "controlled_fallback_mode",
}

REAL_REQUIRED_COLUMNS = {*REAL_KEY, "learner_overlap_count", *UTILITY_METRICS}

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_TRUE = {"true", "1", "yes"}
_FALSE = {"false", "0", "no"}
_EXPECTED_CONTROLLED_MODE = {
    "S1": "S1_independent_exact_target_marginals",
    "S2": "released_level_controlled_ipf",
    "S3": "released_level_controlled_ipf",
    "S4": "released_level_controlled_ipf",
}


@dataclass(frozen=True)
class AuditCheck:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class FullMatrixAuditReport:
    passed: bool
    expected_cells: int
    expected_role_rows: int
    expected_real_rows: int
    checks: tuple[AuditCheck, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "expected_cells": self.expected_cells,
            "expected_role_rows": self.expected_role_rows,
            "expected_real_rows": self.expected_real_rows,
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


def expected_real_keys() -> frozenset[tuple[str, int]]:
    return frozenset(
        (instance, split_seed)
        for instance in INSTANCES
        for split_seed in SPLIT_SEEDS
    )


def _canonical_keys(
    frame: pd.DataFrame, columns: Sequence[str]
) -> list[tuple[Any, ...]]:
    integer_columns = {"split_seed", "synthesis_seed_offset", "synthesis_seed"}
    keys: list[tuple[Any, ...]] = []
    for values in frame.loc[:, list(columns)].itertuples(index=False, name=None):
        normalized = []
        for column, value in zip(columns, values):
            if column in integer_columns:
                normalized.append(int(value))
            else:
                normalized.append(str(value))
        keys.append(tuple(normalized))
    return keys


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
        raise ValueError("JSON string list contains duplicates")
    return tuple(payload)


def _table_scope_is_legal(level: str, names: Sequence[str]) -> bool:
    if "target" not in names or not any(name.startswith("marginal::") for name in names):
        return False
    if any(
        name != "target"
        and not name.startswith(("marginal::", "group_outcome::", "intersection::"))
        for name in names
    ):
        return False
    has_group_outcome = any(name.startswith("group_outcome::") for name in names)
    has_intersection = any(name.startswith("intersection::") for name in names)
    if level == "S1":
        return not has_group_outcome and not has_intersection
    if level == "S2":
        return has_group_outcome and not has_intersection
    return has_group_outcome and has_intersection


def _used_table_scope_is_legal(level: str, names: Sequence[str]) -> bool:
    if "target" not in names or not any(name.startswith("marginal::") for name in names):
        return False
    if any(
        name != "target"
        and not name.startswith(("marginal::", "group_outcome::", "intersection::"))
        for name in names
    ):
        return False
    has_group_outcome = any(name.startswith("group_outcome::") for name in names)
    has_intersection = any(name.startswith("intersection::") for name in names)
    if level == "S1":
        return not has_group_outcome and not has_intersection
    if level == "S2":
        return has_group_outcome and not has_intersection
    # Empty or state-budget-excluded public edges may locally degrade to S2.
    return has_group_outcome


def _scope_rows_are_legal(input_audit: pd.DataFrame) -> tuple[bool, str]:
    try:
        for row in input_audit.itertuples(index=False):
            level = str(row.level)
            released = _parse_json_string_list(row.released_table_names_json)
            used = _parse_json_string_list(row.controlled_used_table_names_json)
            numeric_dims = _parse_json_string_list(row.numeric_group_dims_json)
            if not _table_scope_is_legal(level, released):
                return False, f"illegal released table scope at {row.instance}/{level}"
            if not set(used).issubset(released):
                return False, f"controlled arm used an unreleased table at {row.instance}/{level}"
            if not _used_table_scope_is_legal(level, used):
                return False, f"controlled fallback did not use the legal level scope at {row.instance}/{level}"
            if str(row.controlled_fallback_mode) != _EXPECTED_CONTROLLED_MODE[level]:
                return False, f"wrong controlled fallback mode at {row.instance}/{level}"
            non_global_count = int(row.numeric_non_global_moment_count)
            non_global_dims = [dim for dim in numeric_dims if dim]
            if "" not in numeric_dims:
                return False, f"global numeric moments missing at {row.instance}/{level}"
            if level in {"S1", "S2", "S3"}:
                if non_global_count != 0 or non_global_dims:
                    return False, f"conditional numeric information appeared at {row.instance}/{level}"
            else:
                if non_global_count < 1 or not non_global_dims:
                    return False, f"S4 conditional numeric information unexpectedly absent at {row.instance}"
                if any(
                    dim == "GLOBAL_CORRELATION"
                    or not dim.split("|")[-1].strip()
                    or dim.split("|")[-1] != "at_risk"
                    for dim in non_global_dims
                ):
                    return False, f"illegal S4 numeric conditioning scope at {row.instance}"
    except (AttributeError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return False, f"scope audit could not be parsed: {exc}"
    return True, "level-specific categorical and numeric release scopes are legal"


def audit_full_matrix_frames(
    runs: pd.DataFrame,
    input_audit: pd.DataFrame,
    real_reference: pd.DataFrame,
) -> FullMatrixAuditReport:
    """Audit already-produced aggregate artifacts without changing them."""

    checks: list[AuditCheck] = []

    def record(name: str, passed: bool, detail: str) -> None:
        checks.append(AuditCheck(name=name, passed=bool(passed), detail=detail))

    missing_runs = sorted(RUN_REQUIRED_COLUMNS.difference(runs.columns))
    missing_input = sorted(INPUT_AUDIT_REQUIRED_COLUMNS.difference(input_audit.columns))
    missing_real = sorted(REAL_REQUIRED_COLUMNS.difference(real_reference.columns))
    record("run_schema", not missing_runs, f"missing={missing_runs}")
    record("input_audit_schema", not missing_input, f"missing={missing_input}")
    record("real_reference_schema", not missing_real, f"missing={missing_real}")
    if missing_runs or missing_input or missing_real:
        return FullMatrixAuditReport(
            passed=False,
            expected_cells=EXPECTED_CELL_COUNT,
            expected_role_rows=EXPECTED_ROLE_ROW_COUNT,
            expected_real_rows=EXPECTED_REAL_ROW_COUNT,
            checks=tuple(checks),
        )

    try:
        role_keys = _canonical_keys(runs, ROLE_KEY)
        cell_audit_keys = _canonical_keys(input_audit, CELL_KEY)
        real_keys = _canonical_keys(real_reference, REAL_KEY)
    except (TypeError, ValueError) as exc:
        record("natural_key_parse", False, str(exc))
        return FullMatrixAuditReport(
            passed=False,
            expected_cells=EXPECTED_CELL_COUNT,
            expected_role_rows=EXPECTED_ROLE_ROW_COUNT,
            expected_real_rows=EXPECTED_REAL_ROW_COUNT,
            checks=tuple(checks),
        )

    expected_roles = expected_role_keys()
    expected_cells = expected_cell_keys()
    expected_reals = expected_real_keys()
    record(
        "role_natural_keys",
        len(role_keys) == EXPECTED_ROLE_ROW_COUNT
        and len(set(role_keys)) == EXPECTED_ROLE_ROW_COUNT
        and set(role_keys) == expected_roles,
        f"rows={len(role_keys)}, unique={len(set(role_keys))}, expected={EXPECTED_ROLE_ROW_COUNT}",
    )
    record(
        "input_audit_natural_keys",
        len(cell_audit_keys) == EXPECTED_CELL_COUNT
        and len(set(cell_audit_keys)) == EXPECTED_CELL_COUNT
        and set(cell_audit_keys) == expected_cells,
        f"rows={len(cell_audit_keys)}, unique={len(set(cell_audit_keys))}, expected={EXPECTED_CELL_COUNT}",
    )
    record(
        "real_reference_natural_keys",
        len(real_keys) == EXPECTED_REAL_ROW_COUNT
        and len(set(real_keys)) == EXPECTED_REAL_ROW_COUNT
        and set(real_keys) == expected_reals,
        f"rows={len(real_keys)}, unique={len(set(real_keys))}, expected={EXPECTED_REAL_ROW_COUNT}",
    )

    expected_seed = (
        pd.to_numeric(runs["split_seed"], errors="coerce")
        + pd.to_numeric(runs["synthesis_seed_offset"], errors="coerce")
    )
    actual_seed = pd.to_numeric(runs["synthesis_seed"], errors="coerce")
    input_expected_seed = (
        pd.to_numeric(input_audit["split_seed"], errors="coerce")
        + pd.to_numeric(input_audit["synthesis_seed_offset"], errors="coerce")
    )
    input_actual_seed = pd.to_numeric(input_audit["synthesis_seed"], errors="coerce")
    record(
        "synthesis_seed_formula",
        bool(expected_seed.notna().all() and actual_seed.eq(expected_seed).all())
        and bool(input_expected_seed.notna().all() and input_actual_seed.eq(input_expected_seed).all()),
        "synthesis_seed must equal split_seed + synthesis_seed_offset",
    )

    hash_format = runs["card_sha256"].astype(str).map(lambda value: bool(_SHA256.fullmatch(value))).all()
    hash_format &= runs["schema_sha256"].astype(str).map(lambda value: bool(_SHA256.fullmatch(value))).all()
    record("hash_format", bool(hash_format), "all Card/schema hashes must be lowercase SHA256")

    grouped_cells = runs.groupby(list(CELL_KEY), sort=False, dropna=False)
    within_cell_parity = all(
        len(group) == len(METHOD_ROLES)
        and group["card_sha256"].nunique(dropna=False) == 1
        and group["schema_sha256"].nunique(dropna=False) == 1
        and group["card_bytes"].nunique(dropna=False) == 1
        for _, group in grouped_cells
    )
    record("same_card_within_cell", within_cell_parity, "A/N/BN must receive one identical Card/schema")

    offset_parity = all(
        group["card_sha256"].nunique(dropna=False) == 1
        and group["card_bytes"].nunique(dropna=False) == 1
        for _, group in runs.groupby(["instance", "level", "split_seed"], sort=False)
    )
    record("card_stable_across_offsets", offset_parity, "offset may change RNG, never the Card")

    schema_parity = all(
        group["schema_sha256"].nunique(dropna=False) == 1
        for _, group in runs.groupby("instance", sort=False)
    )
    distinct_level_cards = all(
        group.groupby("level")["card_sha256"].first().nunique(dropna=False) == len(LEVELS)
        for _, group in runs.groupby(["instance", "split_seed"], sort=False)
    )
    record("schema_stable_per_instance", schema_parity, "one schema hash per instance")
    record("level_cards_are_distinct", distinct_level_cards, "S1-S4 Card payloads must remain distinguishable")

    audit_match = input_audit.merge(
        runs.loc[:, [*CELL_KEY, "card_sha256", "schema_sha256", "card_bytes"]].drop_duplicates(),
        on=list(CELL_KEY),
        how="outer",
        suffixes=("_audit", "_run"),
        indicator=True,
    )
    input_matches_runs = bool(
        audit_match["_merge"].eq("both").all()
        and audit_match["card_sha256_audit"].eq(audit_match["card_sha256_run"]).all()
        and audit_match["schema_sha256_audit"].eq(audit_match["schema_sha256_run"]).all()
        and pd.to_numeric(audit_match["card_bytes_audit"], errors="coerce").eq(
            pd.to_numeric(audit_match["card_bytes_run"], errors="coerce")
        ).all()
    )
    record("input_audit_matches_runs", input_matches_runs, "independent cell audit must bind the same Card")

    boundary_ok = (
        _all_numeric_equal(runs, "input_card_artifact_count", 1)
        and _all_numeric_equal(runs, "extra_card_field_count", 0)
        and _all_numeric_equal(runs, "sidecar_bytes", 0)
        and _all_boolean(runs, "card_bytes_unchanged", True)
        and _all_boolean(runs, "raw_train_received_by_generator", False)
        and _all_boolean(runs, "heldout_received_by_generator", False)
        and _all_numeric_equal(input_audit, "unique_arm_card_hash_count", 1)
        and _all_numeric_equal(input_audit, "all_extra_card_field_count", 0)
        and _all_numeric_equal(input_audit, "all_sidecar_bytes", 0)
        and _all_boolean(input_audit, "all_card_bytes_unchanged", True)
        and _all_boolean(input_audit, "all_raw_train_received", False)
        and _all_boolean(input_audit, "all_heldout_received", False)
        and runs["protocol"].astype(str).eq(PROTOCOL).all()
        and runs["information_boundary"].astype(str).eq(INFORMATION_BOUNDARY).all()
        and _all_boolean(runs, "exact_privacy_computed", False)
        and _all_boolean(runs, "test_evaluator_only", True)
        and _all_boolean(runs, "learner_or_synthetic_rows_saved", False)
    )
    record("same_card_information_boundary", boundary_ok, "0 sidecar/extra fields/raw/heldout for A, internal B, N and BN")

    learner_disjoint = _all_numeric_equal(runs, "learner_overlap_count", 0) and _all_numeric_equal(
        real_reference, "learner_overlap_count", 0
    )
    record("learner_disjoint", learner_disjoint, "train/test split-group overlap must be zero")
    record("run_metrics_finite", _all_finite(runs, FINITE_RUN_METRICS), f"finite={list(FINITE_RUN_METRICS)}")
    record("real_metrics_finite", _all_finite(real_reference, UTILITY_METRICS), f"finite={list(UTILITY_METRICS)}")

    skeleton_ok = True
    for _, group in grouped_cells:
        indexed = group.set_index("method_role")
        if set(indexed.index.astype(str)) != set(METHOD_ROLES):
            skeleton_ok = False
            break
        if str(indexed.at["A", "categorical_signature"]) != str(
            indexed.at["N", "categorical_signature"]
        ):
            skeleton_ok = False
            break
    skeleton_ok &= _all_boolean(input_audit, "A_equals_N_categorical_signature", True)
    record("A_N_same_categorical_target_skeleton", skeleton_ok, "numeric C must be applied to exact A rows")
    bn = runs.loc[runs["method_role"].astype(str).eq("BN")]
    record(
        "B_BN_same_categorical_target_skeleton",
        _all_boolean(input_audit, "B_equals_BN_categorical_signature", True)
        and bn["internal_B_categorical_signature"].astype(str).eq(
            bn["categorical_signature"].astype(str)
        ).all()
        and runs.loc[~runs["method_role"].astype(str).eq("BN"), "internal_B_categorical_signature"]
        .fillna("")
        .astype(str)
        .eq("")
        .all(),
        "internal B signature must equal emitted BN signature",
    )

    record(
        "target_table_complete",
        _all_boolean(input_audit, "target_table_complete", True),
        "controlled target integerization is legal only for a complete public target table",
    )
    scope_ok, scope_detail = _scope_rows_are_legal(input_audit)
    record("level_release_scope", scope_ok, scope_detail)

    bn_all_exact = _all_numeric_equal(bn, "released_count_residual_max", 0)
    bn_s4 = bn.loc[bn["level"].astype(str).eq("S4")]
    bn_s4_exact = len(bn_s4) == 75 and _all_numeric_equal(
        bn_s4, "released_count_residual_max", 0
    )
    record("controlled_released_counts_exact_all_levels", bn_all_exact, "BN must exactly match every released categorical cell")
    record("S4_released_counts_exact", bn_s4_exact, "75 S4 BN rows must have zero released-count residual")

    passed = all(check.passed for check in checks)
    return FullMatrixAuditReport(
        passed=passed,
        expected_cells=EXPECTED_CELL_COUNT,
        expected_role_rows=EXPECTED_ROLE_ROW_COUNT,
        expected_real_rows=EXPECTED_REAL_ROW_COUNT,
        checks=tuple(checks),
    )


def audit_output_directory(output_dir: Path) -> FullMatrixAuditReport:
    output_dir = Path(output_dir)
    report = audit_full_matrix_frames(
        pd.read_csv(output_dir / "method_metrics.csv"),
        pd.read_csv(output_dir / "input_audit.csv"),
        pd.read_csv(output_dir / "real_reference.csv"),
    )
    forbidden_identifiers = {"learner_id", "person_id", "synthetic_id"}
    offending: list[str] = []
    for path in sorted(output_dir.rglob("*.csv")):
        columns = set(pd.read_csv(path, nrows=0).columns)
        if columns.intersection(forbidden_identifiers):
            offending.append(str(path.relative_to(output_dir)).replace("\\", "/"))
    row_check = AuditCheck(
        name="aggregate_artifacts_only",
        passed=not offending,
        detail=f"CSV files with row identifiers={offending}",
    )
    checks = (*report.checks, row_check)
    return FullMatrixAuditReport(
        passed=report.passed and row_check.passed,
        expected_cells=report.expected_cells,
        expected_role_rows=report.expected_role_rows,
        expected_real_rows=report.expected_real_rows,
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
