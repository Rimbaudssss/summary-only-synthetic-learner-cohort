"""Audit and summarize the frozen tests-only C versus C2 full matrix.

Importing this module is side-effect free.  ``analyze`` only reads and
validates the completed formal result.  ``summarize`` is the explicit write
entry point and creates only ``analysis_*`` files plus ``ANALYSIS.md`` in a
separate sibling analysis directory.  The formal result directory is always
read-only so its canonical-artifact audit remains reproducible.

The independent experimental unit is a split seed.  The three synthesis
offsets are averaged within instance (OULAD week), release level, and split.
OULAD weeks are then averaged within the same split before a family estimate
is formed.  Consequently neither offsets nor the 45 OULAD cells per level are
treated as independent replicates.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


TESTS = Path(__file__).resolve().parent
RESULTS_ROOT = TESTS / "experimental_results"
DEFAULT_OUTPUT_DIR = RESULTS_ROOT / "same_card_c2_full_matrix"
DEFAULT_ANALYSIS_DIR = RESULTS_ROOT / "same_card_c2_full_matrix_analysis"

PROTOCOL = "tests-only-same-card-C2-full-matrix-v1"
STATUS = "TESTS_ONLY_FIXED_C2_FULL_MATRIX_NOT_PRODUCTION_RESULTS"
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
SYNTHESIS_OFFSETS = (0, 10_000, 20_000)
METHOD_ROLES = ("C", "C2")
METHOD_NAMES = {
    "C": "C_stratified_quantiles",
    "C2": "C2_assigned_moment_calibration",
}
INSTANCE_FAMILY = {
    "uci_both_early": "UCI",
    "oulad_week4": "OULAD",
    "oulad_week8": "OULAD",
    "oulad_week12": "OULAD",
    "mooc_harvardx_50k": "MOOC",
}
FAMILY_INSTANCE_COUNT = {"UCI": 1, "OULAD": 3, "MOOC": 1}

CELL_KEY = ("instance", "level", "split_seed", "synthesis_seed_offset")
ROLE_KEY = (*CELL_KEY, "method_role")
UTILITY_METRICS = ("auroc", "auprc", "top10_recall", "ece")
NUMERIC_FIDELITY_METRICS = (
    "numeric_moment_coverage",
    "numeric_mean_scaled_error",
    "numeric_std_scaled_error",
    "numeric_quantile_scaled_error",
    "numeric_missing_rate_abs_error",
)
PAIR_METRICS = (*UTILITY_METRICS, *NUMERIC_FIDELITY_METRICS)
ERROR_METRICS = {
    "ece",
    "numeric_mean_scaled_error",
    "numeric_std_scaled_error",
    "numeric_quantile_scaled_error",
    "numeric_missing_rate_abs_error",
}
ASSIGNED_DIAGNOSTICS = (
    "mean_scaled_error",
    "std_scaled_error",
    "quantile_scaled_error",
    "mean_scaled_error_row_weighted",
    "std_scaled_error_row_weighted",
    "quantile_scaled_error_row_weighted",
)
ASSIGNED_OPERATIONAL_METRICS = (
    "assigned_stratum_count",
    "unidentifiable_std_stratum_count",
    "empty_or_all_missing_stratum_count",
    "calibrated_observed_count",
    "feature_count",
    "changed_observed_value_rate",
    "C2_calibration_seconds",
)

EXPECTED_CELL_COUNT = (
    len(INSTANCES) * len(LEVELS) * len(SPLIT_SEEDS) * len(SYNTHESIS_OFFSETS)
)
EXPECTED_METHOD_ROW_COUNT = EXPECTED_CELL_COUNT * len(METHOD_ROLES)
EXPECTED_CARD_ARTIFACT_COUNT = len(INSTANCES) * len(LEVELS) * len(SPLIT_SEEDS)
EXPECTED_SCHEMA_ARTIFACT_COUNT = len(INSTANCES)

SOURCE_FILENAMES = (
    "method_metrics.csv",
    "input_audit.csv",
    "calibration_diagnostics.csv",
    "paired_c2_minus_c.csv",
)


class MatrixValidationError(RuntimeError):
    """Raised when the formal matrix is incomplete or violates its protocol."""


@dataclass(frozen=True)
class MatrixInputs:
    output_dir: Path
    methods: pd.DataFrame
    audits: pd.DataFrame
    diagnostics: pd.DataFrame
    paired: pd.DataFrame
    run_manifest: Mapping[str, Any]
    final_manifest: Mapping[str, Any]
    source_sha256: Mapping[str, str]
    gates: pd.DataFrame


@dataclass(frozen=True)
class AnalysisBundle:
    inputs: MatrixInputs
    frames: Mapping[str, pd.DataFrame]
    markdown: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise MatrixValidationError(f"{label} is missing columns: {missing}")


def _as_bool(series: pd.Series, label: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    mapping = {
        True: True,
        False: False,
        1: True,
        0: False,
        "True": True,
        "False": False,
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    }
    converted = series.map(mapping)
    if converted.isna().any():
        bad = sorted({str(value) for value in series[converted.isna()].unique()})
        raise MatrixValidationError(f"{label} contains non-boolean values: {bad}")
    return converted.astype(bool)


def _require_all_true(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    for column in columns:
        values = _as_bool(frame[column], f"{label}.{column}")
        if not values.all():
            raise MatrixValidationError(
                f"{label}.{column} failed in {int((~values).sum())} row(s)"
            )


def _require_all_false(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    for column in columns:
        values = _as_bool(frame[column], f"{label}.{column}")
        if values.any():
            raise MatrixValidationError(
                f"{label}.{column} failed in {int(values.sum())} row(s)"
            )


def _require_finite(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    values = frame[list(columns)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(values).all():
        raise MatrixValidationError(f"{label} contains a non-finite numeric value")


def _normalise_keys(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    result = frame.copy()
    _require_columns(result, CELL_KEY, label)
    if result[list(CELL_KEY)].isna().any().any():
        raise MatrixValidationError(f"{label} has a null natural-key component")
    for column in ("split_seed", "synthesis_seed_offset"):
        numeric = pd.to_numeric(result[column], errors="coerce")
        if numeric.isna().any() or not np.equal(numeric, np.floor(numeric)).all():
            raise MatrixValidationError(f"{label}.{column} is not integral")
        result[column] = numeric.astype(int)
    result["instance"] = result["instance"].astype(str)
    result["level"] = result["level"].astype(str)
    return result


def _expected_cell_index() -> pd.MultiIndex:
    return pd.MultiIndex.from_product(
        (INSTANCES, LEVELS, SPLIT_SEEDS, SYNTHESIS_OFFSETS), names=CELL_KEY
    )


def _validate_natural_keys(
    methods: pd.DataFrame,
    audits: pd.DataFrame,
    diagnostics: pd.DataFrame,
    paired: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    methods = _normalise_keys(methods, "method_metrics")
    audits = _normalise_keys(audits, "input_audit")
    diagnostics = _normalise_keys(diagnostics, "calibration_diagnostics")
    paired = _normalise_keys(paired, "paired_c2_minus_c")
    _require_columns(methods, ("method_role",), "method_metrics")
    methods["method_role"] = methods["method_role"].astype(str)

    expected_cells = _expected_cell_index()
    expected_roles = pd.MultiIndex.from_product(
        (INSTANCES, LEVELS, SPLIT_SEEDS, SYNTHESIS_OFFSETS, METHOD_ROLES),
        names=ROLE_KEY,
    )
    observed_roles = pd.MultiIndex.from_frame(methods[list(ROLE_KEY)])
    if len(methods) != EXPECTED_METHOD_ROW_COUNT or observed_roles.has_duplicates:
        raise MatrixValidationError(
            "method_metrics must contain exactly 600 unique natural-key roles"
        )
    if set(observed_roles) != set(expected_roles):
        missing = len(set(expected_roles).difference(observed_roles))
        extra = len(set(observed_roles).difference(expected_roles))
        raise MatrixValidationError(
            f"method_metrics role grid mismatch (missing={missing}, extra={extra})"
        )

    for frame, label in (
        (audits, "input_audit"),
        (diagnostics, "calibration_diagnostics"),
        (paired, "paired_c2_minus_c"),
    ):
        index = pd.MultiIndex.from_frame(frame[list(CELL_KEY)])
        if len(frame) != EXPECTED_CELL_COUNT or index.has_duplicates:
            raise MatrixValidationError(
                f"{label} must contain exactly 300 unique natural-key cells"
            )
        if set(index) != set(expected_cells):
            missing = len(set(expected_cells).difference(index))
            extra = len(set(index).difference(expected_cells))
            raise MatrixValidationError(
                f"{label} cell grid mismatch (missing={missing}, extra={extra})"
            )
    return methods, audits, diagnostics, paired


def _validate_protocol_columns(
    methods: pd.DataFrame, audits: pd.DataFrame, diagnostics: pd.DataFrame
) -> None:
    for frame, label in (
        (methods, "method_metrics"),
        (audits, "input_audit"),
        (diagnostics, "calibration_diagnostics"),
    ):
        _require_columns(frame, ("protocol", "instance", "family", "level"), label)
        if set(frame["protocol"].astype(str)) != {PROTOCOL}:
            raise MatrixValidationError(f"{label} protocol is not frozen {PROTOCOL}")
        expected_family = frame["instance"].map(INSTANCE_FAMILY)
        if expected_family.isna().any() or not frame["family"].astype(str).eq(
            expected_family
        ).all():
            raise MatrixValidationError(f"{label} contains an invalid family mapping")
        _require_columns(frame, ("offset", "synthesis_seed"), label)
        offsets = pd.to_numeric(frame["offset"], errors="coerce")
        synthesis = pd.to_numeric(frame["synthesis_seed"], errors="coerce")
        if not offsets.eq(frame["synthesis_seed_offset"]).all():
            raise MatrixValidationError(f"{label} offset columns disagree")
        expected_seed = frame["split_seed"] + frame["synthesis_seed_offset"]
        if not synthesis.eq(expected_seed).all():
            raise MatrixValidationError(f"{label} synthesis seed namespace mismatch")


def _validate_method_rows(methods: pd.DataFrame) -> None:
    required = (
        "method",
        "analysis_status",
        "information_boundary",
        "card_sha256",
        "schema_sha256",
        "card_artifact_relpath",
        "schema_artifact_relpath",
        "categorical_signature",
        "categorical_y_ordered_digest",
        "numeric_missing_mask_signature",
        "numeric_missing_mask_bitpacked_digest",
        "input_card_artifact_count",
        "extra_card_field_count",
        "sidecar_bytes",
        "learner_group_overlap",
        "nonfinite_nonmissing_numeric_count",
        "base_C_generation_seconds",
        "C2_calibration_seconds",
        "evaluation_seconds",
        *PAIR_METRICS,
    )
    _require_columns(methods, required, "method_metrics")
    if set(methods["analysis_status"].astype(str)) != {STATUS}:
        raise MatrixValidationError("method_metrics analysis status mismatch")
    if set(methods["information_boundary"].astype(str)) != {
        INFORMATION_BOUNDARY
    }:
        raise MatrixValidationError("method_metrics information boundary mismatch")
    expected_method = methods["method_role"].map(METHOD_NAMES)
    if not methods["method"].astype(str).eq(expected_method).all():
        raise MatrixValidationError("method role/name mapping mismatch")
    _require_finite(
        methods,
        (*PAIR_METRICS, "base_C_generation_seconds", "C2_calibration_seconds", "evaluation_seconds"),
        "method_metrics",
    )
    zero_columns = (
        "extra_card_field_count",
        "sidecar_bytes",
        "learner_group_overlap",
        "nonfinite_nonmissing_numeric_count",
    )
    if methods[list(zero_columns)].apply(pd.to_numeric, errors="coerce").to_numpy(float).any():
        raise MatrixValidationError("method_metrics contains a nonzero boundary count")
    if not pd.to_numeric(methods["input_card_artifact_count"], errors="coerce").eq(1).all():
        raise MatrixValidationError("each method must receive exactly one Card artifact")
    _require_all_true(
        methods,
        ("card_bytes_unchanged", "method_frozen_before_matrix", "test_evaluator_only"),
        "method_metrics",
    )
    _require_all_false(
        methods,
        (
            "raw_train_received",
            "heldout_received",
            "heldout_used_for_method_or_parameter_selection",
            "learner_or_synthetic_rows_saved",
            "exact_privacy_computed",
        ),
        "method_metrics",
    )
    coverage = pd.to_numeric(methods["numeric_moment_coverage"], errors="coerce")
    if not coverage.between(0.0, 1.0).all():
        raise MatrixValidationError("numeric moment coverage is outside [0, 1]")

    pair_fields = (
        "card_sha256",
        "schema_sha256",
        "card_artifact_relpath",
        "schema_artifact_relpath",
        "categorical_signature",
        "categorical_y_ordered_digest",
        "numeric_missing_mask_signature",
        "numeric_missing_mask_bitpacked_digest",
        "base_C_generation_seconds",
        "n_rows",
        "n_train",
        "n_test",
        "test_positive_rate",
    )
    _require_columns(methods, pair_fields, "method_metrics")
    for field in pair_fields:
        counts = methods.groupby(list(CELL_KEY), sort=False, dropna=False)[field].nunique(
            dropna=False
        )
        if not counts.eq(1).all():
            raise MatrixValidationError(f"C/C2 pair disagrees on {field}")
    c_calibration = pd.to_numeric(
        methods.loc[methods["method_role"].eq("C"), "C2_calibration_seconds"],
        errors="coerce",
    )
    if not c_calibration.eq(0.0).all():
        raise MatrixValidationError("C rows must have zero C2 calibration time")


def _validate_audit_rows(audits: pd.DataFrame) -> None:
    required_true = (
        "card_bytes_unchanged",
        "C_equals_C2_categorical_signature",
        "C_equals_C2_missing_mask_signature",
        "target_table_complete",
        "level_numeric_scope_pass",
        "C_accessed_fields_allowlist_pass",
        "C2_accessed_fields_allowlist_pass",
        "C2_internal_input_is_C_output_only",
        "test_evaluator_only",
    )
    required_false = (
        "raw_train_received",
        "heldout_received",
        "learner_or_synthetic_rows_saved",
        "exact_privacy_computed",
    )
    required = (
        *required_true,
        *required_false,
        "analysis_status" if "analysis_status" in audits.columns else "protocol",
        "information_boundary",
        "card_sha256",
        "schema_sha256",
        "card_artifact_relpath",
        "card_artifact_sha256",
        "schema_artifact_relpath",
        "schema_artifact_sha256",
        "card_bytes",
        "schema_bytes",
        "unique_arm_card_hash_count",
        "numeric_non_global_moment_count",
        "S1_S3_no_conditional_numeric_pass",
        "C_categorical_signature",
        "C2_categorical_signature",
        "C_missing_mask_signature",
        "C2_missing_mask_signature",
        "C_nonfinite_nonmissing_numeric_count",
        "C2_nonfinite_nonmissing_numeric_count",
        "extra_card_field_count",
        "sidecar_bytes",
        "learner_group_overlap",
    )
    _require_columns(audits, required, "input_audit")
    if set(audits["information_boundary"].astype(str)) != {INFORMATION_BOUNDARY}:
        raise MatrixValidationError("input_audit information boundary mismatch")
    _require_all_true(audits, required_true, "input_audit")
    _require_all_false(audits, required_false, "input_audit")
    if not pd.to_numeric(audits["unique_arm_card_hash_count"], errors="coerce").eq(1).all():
        raise MatrixValidationError("input_audit must bind one Card hash to both arms")
    zero_columns = (
        "C_nonfinite_nonmissing_numeric_count",
        "C2_nonfinite_nonmissing_numeric_count",
        "extra_card_field_count",
        "sidecar_bytes",
        "learner_group_overlap",
    )
    if audits[list(zero_columns)].apply(pd.to_numeric, errors="coerce").to_numpy(float).any():
        raise MatrixValidationError("input_audit contains a nonzero boundary count")
    early = audits["level"].isin(("S1", "S2", "S3"))
    conditional = pd.to_numeric(
        audits.loc[early, "numeric_non_global_moment_count"], errors="coerce"
    )
    if not conditional.eq(0).all() or not _as_bool(
        audits.loc[early, "S1_S3_no_conditional_numeric_pass"],
        "input_audit.S1_S3_no_conditional_numeric_pass",
    ).all():
        raise MatrixValidationError("S1-S3 contains conditional numeric moments")
    equality_fields = (
        ("C_categorical_signature", "C2_categorical_signature"),
        ("C_missing_mask_signature", "C2_missing_mask_signature"),
    )
    for left, right in equality_fields:
        if not audits[left].astype(str).eq(audits[right].astype(str)).all():
            raise MatrixValidationError(f"input_audit {left}/{right} mismatch")


def _validate_diagnostic_rows(diagnostics: pd.DataFrame) -> None:
    required = (
        "card_sha256",
        "schema_sha256",
        "missing_mask_preserved",
        "same_categorical_signature",
        "same_missing_mask_signature",
        "rank_violation_count",
        "bound_violation_count",
        "noninteger_count",
        *ASSIGNED_OPERATIONAL_METRICS,
        *(f"pre_{name}" for name in ASSIGNED_DIAGNOSTICS),
        *(f"post_{name}" for name in ASSIGNED_DIAGNOSTICS),
    )
    _require_columns(diagnostics, required, "calibration_diagnostics")
    _require_all_true(
        diagnostics,
        ("missing_mask_preserved", "same_categorical_signature", "same_missing_mask_signature"),
        "calibration_diagnostics",
    )
    invariant_counts = ("rank_violation_count", "bound_violation_count", "noninteger_count")
    if diagnostics[list(invariant_counts)].apply(pd.to_numeric, errors="coerce").to_numpy(float).any():
        raise MatrixValidationError("C2 calibration invariant count is nonzero")
    numeric = (
        *ASSIGNED_OPERATIONAL_METRICS,
        *(f"pre_{name}" for name in ASSIGNED_DIAGNOSTICS),
        *(f"post_{name}" for name in ASSIGNED_DIAGNOSTICS),
    )
    _require_finite(diagnostics, numeric, "calibration_diagnostics")
    nonnegative = diagnostics[list(numeric)].apply(pd.to_numeric, errors="coerce")
    if (nonnegative < 0).to_numpy().any():
        raise MatrixValidationError("calibration_diagnostics contains a negative diagnostic")


def _validate_cross_table_bindings(
    methods: pd.DataFrame, audits: pd.DataFrame, diagnostics: pd.DataFrame
) -> None:
    method_pair = methods.pivot(index=list(CELL_KEY), columns="method_role")
    method_cell = method_pair.xs("C", level="method_role", axis=1).reset_index()
    joined = audits.merge(
        method_cell,
        on=list(CELL_KEY),
        how="inner",
        validate="one_to_one",
        suffixes=("_audit", "_method"),
    )
    if len(joined) != EXPECTED_CELL_COUNT:
        raise MatrixValidationError("method/audit natural-key join is incomplete")
    for field in ("card_sha256", "schema_sha256", "card_artifact_relpath", "schema_artifact_relpath"):
        if not joined[f"{field}_audit"].astype(str).eq(
            joined[f"{field}_method"].astype(str)
        ).all():
            raise MatrixValidationError(f"method/audit {field} binding mismatch")
    bindings = audits.merge(
        diagnostics,
        on=list(CELL_KEY),
        how="inner",
        validate="one_to_one",
        suffixes=("_audit", "_diag"),
    )
    for field in ("card_sha256", "schema_sha256", "synthesis_seed"):
        if not bindings[f"{field}_audit"].astype(str).eq(
            bindings[f"{field}_diag"].astype(str)
        ).all():
            raise MatrixValidationError(f"audit/diagnostic {field} binding mismatch")


def _validate_paired_rows(methods: pd.DataFrame, paired: pd.DataFrame) -> None:
    required = (
        "synthesis_seed",
        *(f"C_{metric}" for metric in PAIR_METRICS),
        *(f"C2_{metric}" for metric in PAIR_METRICS),
        *(f"delta_{metric}" for metric in PAIR_METRICS),
    )
    _require_columns(paired, required, "paired_c2_minus_c")
    _require_finite(paired, required, "paired_c2_minus_c")
    key = list(CELL_KEY)
    c = methods.loc[methods["method_role"].eq("C"), [*key, "synthesis_seed", *PAIR_METRICS]].rename(
        columns={metric: f"C_{metric}" for metric in PAIR_METRICS}
    )
    c2 = methods.loc[methods["method_role"].eq("C2"), [*key, *PAIR_METRICS]].rename(
        columns={metric: f"C2_{metric}" for metric in PAIR_METRICS}
    )
    expected = c2.merge(c, on=key, validate="one_to_one")
    for metric in PAIR_METRICS:
        expected[f"delta_{metric}"] = expected[f"C2_{metric}"] - expected[f"C_{metric}"]
    expected = expected.sort_values(key, kind="mergesort").reset_index(drop=True)
    observed = paired.sort_values(key, kind="mergesort").reset_index(drop=True)
    for column in required:
        left = pd.to_numeric(observed[column], errors="coerce").to_numpy(float)
        right = pd.to_numeric(expected[column], errors="coerce").to_numpy(float)
        if not np.allclose(left, right, rtol=1e-12, atol=1e-12):
            maximum = float(np.max(np.abs(left - right)))
            raise MatrixValidationError(
                f"paired_c2_minus_c does not reproduce method_metrics for {column} "
                f"(max_abs_diff={maximum:.3g})"
            )


def _validate_manifests_and_artifacts(
    output_dir: Path,
    methods: pd.DataFrame,
    audits: pd.DataFrame,
    diagnostics: pd.DataFrame,
    source_sha256: Mapping[str, str],
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    run_path = output_dir / "run_manifest.json"
    final_path = output_dir / "final_manifest.json"
    if not run_path.is_file() or not final_path.is_file():
        raise MatrixValidationError("completed run_manifest.json and final_manifest.json are required")
    try:
        run_manifest = json.loads(run_path.read_text(encoding="utf-8"))
        final_manifest = json.loads(final_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise MatrixValidationError(f"manifest is not canonical UTF-8 JSON: {error}") from error

    expected_axes = {
        "instances": list(INSTANCES),
        "summary_levels": list(LEVELS),
        "split_seeds": list(SPLIT_SEEDS),
        "synthesis_seed_offsets": list(SYNTHESIS_OFFSETS),
        "method_roles": list(METHOD_ROLES),
    }
    if run_manifest.get("protocol") != PROTOCOL or run_manifest.get("axes") != expected_axes:
        raise MatrixValidationError("run manifest protocol or frozen axes mismatch")
    if run_manifest.get("status") != STATUS or run_manifest.get("execution_mode") != "full":
        raise MatrixValidationError("run manifest is not the frozen full execution")
    run_false = (
        "heldout_used_for_method_or_parameter_selection",
        "learner_or_synthetic_rows_saved",
        "exact_privacy_computed",
    )
    if any(bool(run_manifest.get(field)) for field in run_false):
        raise MatrixValidationError("run manifest boundary/selection scope failed")
    if not bool(run_manifest.get("method_frozen_before_matrix")) or not bool(
        run_manifest.get("test_evaluator_only")
    ):
        raise MatrixValidationError("run manifest frozen/evaluator gate failed")
    matrix = run_manifest.get("matrix", {})
    expected_matrix = {
        "paired_cell_count": EXPECTED_CELL_COUNT,
        "method_row_count": EXPECTED_METHOD_ROW_COUNT,
        "real_reference_count": 0,
        "canonical_public_card_artifact_count": EXPECTED_CARD_ARTIFACT_COUNT,
        "canonical_public_schema_artifact_count": EXPECTED_SCHEMA_ARTIFACT_COUNT,
    }
    for field, expected in expected_matrix.items():
        if int(matrix.get(field, -1)) != expected:
            raise MatrixValidationError(f"run manifest matrix.{field} mismatch")

    if final_manifest.get("protocol") != PROTOCOL or final_manifest.get("status") != "COMPLETE":
        raise MatrixValidationError("final manifest does not mark this protocol COMPLETE")
    final_counts = {
        "completed_cell_count": EXPECTED_CELL_COUNT,
        "completed_method_row_count": EXPECTED_METHOD_ROW_COUNT,
        "completed_calibration_diagnostic_count": EXPECTED_CELL_COUNT,
        "canonical_public_card_artifact_count": EXPECTED_CARD_ARTIFACT_COUNT,
        "canonical_public_schema_artifact_count": EXPECTED_SCHEMA_ARTIFACT_COUNT,
    }
    for field, expected in final_counts.items():
        if int(final_manifest.get(field, -1)) != expected:
            raise MatrixValidationError(f"final manifest {field} mismatch")
    if not bool(final_manifest.get("aggregate_only")) or not bool(
        final_manifest.get("frozen_artifacts_unchanged")
    ):
        raise MatrixValidationError("final manifest aggregate/frozen gate failed")
    if bool(final_manifest.get("learner_or_synthetic_rows_saved")) or bool(
        final_manifest.get("exact_privacy_computed")
    ):
        raise MatrixValidationError("final manifest saved rows or claims exact privacy")
    if final_manifest.get("run_manifest_sha256") != _sha256(run_path):
        raise MatrixValidationError("final manifest does not bind run_manifest.json")
    manifest_hashes = final_manifest.get("output_sha256", {})
    for filename, actual in source_sha256.items():
        if manifest_hashes.get(filename) != actual:
            raise MatrixValidationError(f"final manifest hash mismatch for {filename}")

    card_paths = sorted((output_dir / "public_cards").glob("*.json"))
    schema_paths = sorted((output_dir / "public_schemas").glob("*.json"))
    if len(card_paths) != EXPECTED_CARD_ARTIFACT_COUNT:
        raise MatrixValidationError("canonical public Card artifact count mismatch")
    if len(schema_paths) != EXPECTED_SCHEMA_ARTIFACT_COUNT:
        raise MatrixValidationError("canonical public schema artifact count mismatch")
    artifact_hashes = {
        str(path.relative_to(output_dir)).replace("\\", "/"): _sha256(path)
        for path in (*card_paths, *schema_paths)
    }
    if final_manifest.get("public_artifact_sha256") != artifact_hashes:
        raise MatrixValidationError("final manifest public artifact map mismatch")

    cards = audits.drop_duplicates(["instance", "level", "split_seed"])
    if len(cards) != EXPECTED_CARD_ARTIFACT_COUNT:
        raise MatrixValidationError("audit does not identify exactly 100 split-level Cards")
    card_binding_counts = audits.groupby(
        ["instance", "level", "split_seed"], sort=False
    )[["card_artifact_relpath", "card_artifact_sha256", "card_sha256", "card_bytes"]].nunique(
        dropna=False
    )
    if not card_binding_counts.eq(1).to_numpy().all():
        raise MatrixValidationError("offsets are not bound to one split-level Card")
    schema_binding_counts = audits.groupby("instance", sort=False)[
        ["schema_artifact_relpath", "schema_artifact_sha256", "schema_sha256", "schema_bytes"]
    ].nunique(dropna=False)
    if not schema_binding_counts.eq(1).to_numpy().all():
        raise MatrixValidationError("instance rows are not bound to one public schema")
    for row in audits.itertuples(index=False):
        card_rel = str(row.card_artifact_relpath).replace("\\", "/")
        schema_rel = str(row.schema_artifact_relpath).replace("\\", "/")
        if artifact_hashes.get(card_rel) != str(row.card_artifact_sha256) or str(
            row.card_artifact_sha256
        ) != str(row.card_sha256):
            raise MatrixValidationError("audit public Card artifact hash binding failed")
        if artifact_hashes.get(schema_rel) != str(row.schema_artifact_sha256) or str(
            row.schema_artifact_sha256
        ) != str(row.schema_sha256):
            raise MatrixValidationError("audit public schema artifact hash binding failed")
        if (output_dir / Path(card_rel)).stat().st_size != int(row.card_bytes):
            raise MatrixValidationError("audit public Card byte count mismatch")
        if (output_dir / Path(schema_rel)).stat().st_size != int(row.schema_bytes):
            raise MatrixValidationError("audit public schema byte count mismatch")
    return run_manifest, final_manifest


def _protocol_gates(
    methods: pd.DataFrame,
    audits: pd.DataFrame,
    diagnostics: pd.DataFrame,
    paired: pd.DataFrame,
    final_manifest: Mapping[str, Any],
) -> pd.DataFrame:
    records = [
        ("completeness", "paired_cell_count", len(paired), EXPECTED_CELL_COUNT),
        ("completeness", "method_role_row_count", len(methods), EXPECTED_METHOD_ROW_COUNT),
        ("completeness", "audit_row_count", len(audits), EXPECTED_CELL_COUNT),
        ("completeness", "calibration_row_count", len(diagnostics), EXPECTED_CELL_COUNT),
        ("artifacts", "public_card_count", final_manifest.get("canonical_public_card_artifact_count"), EXPECTED_CARD_ARTIFACT_COUNT),
        ("artifacts", "public_schema_count", final_manifest.get("canonical_public_schema_artifact_count"), EXPECTED_SCHEMA_ARTIFACT_COUNT),
        ("same_card", "C_C2_categorical_equal_cells", int(_as_bool(audits["C_equals_C2_categorical_signature"], "audit categorical").sum()), EXPECTED_CELL_COUNT),
        ("same_card", "C_C2_missing_mask_equal_cells", int(_as_bool(audits["C_equals_C2_missing_mask_signature"], "audit missing").sum()), EXPECTED_CELL_COUNT),
        ("same_card", "one_card_hash_per_pair_cells", int(pd.to_numeric(audits["unique_arm_card_hash_count"], errors="coerce").eq(1).sum()), EXPECTED_CELL_COUNT),
        ("same_card", "card_bytes_unchanged_cells", int(_as_bool(audits["card_bytes_unchanged"], "audit card bytes").sum()), EXPECTED_CELL_COUNT),
        ("release_scope", "target_table_complete_cells", int(_as_bool(audits["target_table_complete"], "audit target").sum()), EXPECTED_CELL_COUNT),
        ("release_scope", "numeric_level_scope_pass_cells", int(_as_bool(audits["level_numeric_scope_pass"], "audit numeric scope").sum()), EXPECTED_CELL_COUNT),
        ("release_scope", "S1_S3_conditional_numeric_moment_total", int(pd.to_numeric(audits.loc[audits["level"].isin(("S1", "S2", "S3")), "numeric_non_global_moment_count"], errors="coerce").sum()), 0),
        ("information_boundary", "C_access_allowlist_pass_cells", int(_as_bool(audits["C_accessed_fields_allowlist_pass"], "audit C allowlist").sum()), EXPECTED_CELL_COUNT),
        ("information_boundary", "C2_access_allowlist_pass_cells", int(_as_bool(audits["C2_accessed_fields_allowlist_pass"], "audit C2 allowlist").sum()), EXPECTED_CELL_COUNT),
        ("information_boundary", "C2_internal_input_only_cells", int(_as_bool(audits["C2_internal_input_is_C_output_only"], "audit C2 input").sum()), EXPECTED_CELL_COUNT),
        ("information_boundary", "test_evaluator_only_cells", int(_as_bool(audits["test_evaluator_only"], "audit evaluator").sum()), EXPECTED_CELL_COUNT),
        ("information_boundary", "raw_train_received_cells", int(_as_bool(audits["raw_train_received"], "audit raw").sum()), 0),
        ("information_boundary", "heldout_received_cells", int(_as_bool(audits["heldout_received"], "audit heldout").sum()), 0),
        ("information_boundary", "sidecar_bytes_total", int(pd.to_numeric(audits["sidecar_bytes"], errors="coerce").sum()), 0),
        ("information_boundary", "extra_card_fields_total", int(pd.to_numeric(audits["extra_card_field_count"], errors="coerce").sum()), 0),
        ("information_boundary", "learner_overlap_total", int(pd.to_numeric(audits["learner_group_overlap"], errors="coerce").sum()), 0),
        ("C2_invariants", "rank_violations_total", int(pd.to_numeric(diagnostics["rank_violation_count"], errors="coerce").sum()), 0),
        ("C2_invariants", "bound_violations_total", int(pd.to_numeric(diagnostics["bound_violation_count"], errors="coerce").sum()), 0),
        ("C2_invariants", "noninteger_count_total", int(pd.to_numeric(diagnostics["noninteger_count"], errors="coerce").sum()), 0),
        ("C2_invariants", "missing_mask_preserved_cells", int(_as_bool(diagnostics["missing_mask_preserved"], "diagnostic missing mask").sum()), EXPECTED_CELL_COUNT),
        ("C2_invariants", "same_categorical_signature_cells", int(_as_bool(diagnostics["same_categorical_signature"], "diagnostic categorical").sum()), EXPECTED_CELL_COUNT),
        ("C2_invariants", "same_missing_mask_signature_cells", int(_as_bool(diagnostics["same_missing_mask_signature"], "diagnostic mask signature").sum()), EXPECTED_CELL_COUNT),
        ("scope", "exact_privacy_computed", bool(final_manifest.get("exact_privacy_computed")), False),
        ("scope", "learner_or_synthetic_rows_saved", bool(final_manifest.get("learner_or_synthetic_rows_saved")), False),
    ]
    return pd.DataFrame(
        [
            {
                "section": section,
                "gate": gate,
                "observed": observed,
                "expected": expected,
                "passed": bool(observed == expected),
            }
            for section, gate, observed, expected in records
        ]
    )


def load_and_validate(
    output_dir: Path = DEFAULT_OUTPUT_DIR, *, require_tests_root: bool = True
) -> MatrixInputs:
    """Load and strictly validate the complete formal matrix without writing."""

    output_dir = Path(output_dir).resolve()
    if require_tests_root:
        try:
            output_dir.relative_to(RESULTS_ROOT.resolve())
        except ValueError as error:
            raise MatrixValidationError(
                f"result directory must remain below {RESULTS_ROOT.resolve()}"
            ) from error
    missing = [name for name in SOURCE_FILENAMES if not (output_dir / name).is_file()]
    if missing:
        raise MatrixValidationError(f"formal result is incomplete; missing: {missing}")
    source_sha256 = {name: _sha256(output_dir / name) for name in SOURCE_FILENAMES}
    methods = pd.read_csv(output_dir / "method_metrics.csv")
    audits = pd.read_csv(output_dir / "input_audit.csv")
    diagnostics = pd.read_csv(output_dir / "calibration_diagnostics.csv")
    paired = pd.read_csv(output_dir / "paired_c2_minus_c.csv")
    methods, audits, diagnostics, paired = _validate_natural_keys(
        methods, audits, diagnostics, paired
    )
    _validate_protocol_columns(methods, audits, diagnostics)
    _validate_method_rows(methods)
    _validate_audit_rows(audits)
    _validate_diagnostic_rows(diagnostics)
    _validate_cross_table_bindings(methods, audits, diagnostics)
    _validate_paired_rows(methods, paired)
    run_manifest, final_manifest = _validate_manifests_and_artifacts(
        output_dir, methods, audits, diagnostics, source_sha256
    )
    source_sha256 = {
        **source_sha256,
        "run_manifest.json": _sha256(output_dir / "run_manifest.json"),
        "final_manifest.json": _sha256(output_dir / "final_manifest.json"),
    }
    gates = _protocol_gates(methods, audits, diagnostics, paired, final_manifest)
    if not gates["passed"].all():
        raise MatrixValidationError("one or more summarized protocol gates failed")
    return MatrixInputs(
        output_dir=output_dir,
        methods=methods,
        audits=audits,
        diagnostics=diagnostics,
        paired=paired,
        run_manifest=run_manifest,
        final_manifest=final_manifest,
        source_sha256=source_sha256,
        gates=gates,
    )


def _require_group_size(
    sizes: pd.Series, expected: int | Mapping[str, int], label: str
) -> None:
    if isinstance(expected, Mapping):
        expected_values = sizes.index.get_level_values("family").map(expected)
        passed = sizes.to_numpy() == np.asarray(expected_values, dtype=int)
    else:
        passed = sizes.eq(expected).to_numpy()
    if not np.asarray(passed).all():
        raise MatrixValidationError(f"aggregation cardinality failed for {label}")


def _cell_delta_frame(paired: pd.DataFrame) -> pd.DataFrame:
    frame = paired[[*CELL_KEY, *(f"delta_{metric}" for metric in PAIR_METRICS)]].copy()
    frame["family"] = frame["instance"].map(INSTANCE_FAMILY)
    return frame


def _split_units(frame: pd.DataFrame, value_columns: Sequence[str]) -> pd.DataFrame:
    grouping = ["instance", "family", "level", "split_seed"]
    sizes = frame.groupby(grouping, sort=True).size()
    _require_group_size(sizes, len(SYNTHESIS_OFFSETS), "three offsets within split")
    return frame.groupby(grouping, sort=True)[list(value_columns)].mean().reset_index()


def _family_split_units(
    instance_split_units: pd.DataFrame, value_columns: Sequence[str]
) -> pd.DataFrame:
    grouping = ["family", "level", "split_seed"]
    sizes = instance_split_units.groupby(grouping, sort=True).size()
    _require_group_size(sizes, FAMILY_INSTANCE_COUNT, "instances/weeks within family split")
    return (
        instance_split_units.groupby(grouping, sort=True)[list(value_columns)]
        .mean()
        .reset_index()
    )


def _overall_split_units(
    family_split_units: pd.DataFrame, value_columns: Sequence[str]
) -> pd.DataFrame:
    per_level_sizes = family_split_units.groupby(["level", "split_seed"], sort=True).size()
    _require_group_size(per_level_sizes, len(FAMILY_INSTANCE_COUNT), "families within level split")
    by_level = (
        family_split_units.groupby(["level", "split_seed"], sort=True)[list(value_columns)]
        .mean()
        .reset_index()
    )
    all_sizes = by_level.groupby("split_seed", sort=True).size()
    _require_group_size(all_sizes, len(LEVELS), "levels within overall split")
    all_levels = by_level.groupby("split_seed", sort=True)[list(value_columns)].mean().reset_index()
    all_levels.insert(0, "level", "ALL_LEVELS")
    return pd.concat([by_level, all_levels], ignore_index=True)


def _paired_summary(
    units: pd.DataFrame, grouping: Sequence[str], *, scope: str
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_arg: str | list[str] = grouping[0] if len(grouping) == 1 else list(grouping)
    for key, group in units.groupby(group_arg, sort=True, dropna=False):
        keys = (key,) if len(grouping) == 1 else tuple(key)
        if group["split_seed"].nunique() != len(SPLIT_SEEDS) or len(group) != len(SPLIT_SEEDS):
            raise MatrixValidationError(f"{scope} does not contain exactly five split units")
        identity = dict(zip(grouping, keys))
        for metric in PAIR_METRICS:
            values = pd.to_numeric(group[f"delta_{metric}"], errors="coerce").to_numpy(float)
            direction = "lower_is_better" if metric in ERROR_METRICS else "higher_is_better"
            favorable = values < 0 if metric in ERROR_METRICS else values > 0
            rows.append(
                {
                    "scope": scope,
                    **identity,
                    "metric_family": "utility" if metric in UTILITY_METRICS else "numeric_fidelity",
                    "metric": metric,
                    "delta_definition": "C2_minus_C",
                    "direction": direction,
                    "independent_unit": "split_seed",
                    "independent_split_count": len(values),
                    "delta_mean": float(np.mean(values)),
                    "delta_sd": float(np.std(values, ddof=1)),
                    "delta_min": float(np.min(values)),
                    "delta_max": float(np.max(values)),
                    "positive_split_count": int(np.sum(values > 0)),
                    "negative_split_count": int(np.sum(values < 0)),
                    "zero_split_count": int(np.sum(values == 0)),
                    "favorable_split_count": int(np.sum(favorable)),
                }
            )
    return pd.DataFrame(rows)


def _assigned_value_columns() -> tuple[str, ...]:
    return tuple(
        column
        for name in ASSIGNED_DIAGNOSTICS
        for column in (f"pre_{name}", f"post_{name}", f"post_minus_pre_{name}")
    )


def _prepare_assigned(diagnostics: pd.DataFrame) -> pd.DataFrame:
    frame = diagnostics[[*CELL_KEY, *ASSIGNED_OPERATIONAL_METRICS]].copy()
    frame["family"] = frame["instance"].map(INSTANCE_FAMILY)
    for name in ASSIGNED_DIAGNOSTICS:
        frame[f"pre_{name}"] = pd.to_numeric(diagnostics[f"pre_{name}"], errors="coerce")
        frame[f"post_{name}"] = pd.to_numeric(diagnostics[f"post_{name}"], errors="coerce")
        frame[f"post_minus_pre_{name}"] = frame[f"post_{name}"] - frame[f"pre_{name}"]
    return frame


def _assigned_summary(
    units: pd.DataFrame, grouping: Sequence[str], *, scope: str
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_arg: str | list[str] = grouping[0] if len(grouping) == 1 else list(grouping)
    for key, group in units.groupby(group_arg, sort=True, dropna=False):
        keys = (key,) if len(grouping) == 1 else tuple(key)
        if group["split_seed"].nunique() != len(SPLIT_SEEDS) or len(group) != len(SPLIT_SEEDS):
            raise MatrixValidationError(f"assigned {scope} lacks five split units")
        identity = dict(zip(grouping, keys))
        for name in ASSIGNED_DIAGNOSTICS:
            pre = pd.to_numeric(group[f"pre_{name}"], errors="coerce").to_numpy(float)
            post = pd.to_numeric(group[f"post_{name}"], errors="coerce").to_numpy(float)
            delta = post - pre
            rows.append(
                {
                    "scope": scope,
                    **identity,
                    "diagnostic": name,
                    "independent_unit": "split_seed",
                    "independent_split_count": len(delta),
                    "pre_mean": float(np.mean(pre)),
                    "pre_sd": float(np.std(pre, ddof=1)),
                    "post_mean": float(np.mean(post)),
                    "post_sd": float(np.std(post, ddof=1)),
                    "post_minus_pre_mean": float(np.mean(delta)),
                    "post_minus_pre_sd": float(np.std(delta, ddof=1)),
                    "improved_split_count": int(np.sum(delta < 0)),
                    "worsened_split_count": int(np.sum(delta > 0)),
                    "unchanged_split_count": int(np.sum(delta == 0)),
                }
            )
    return pd.DataFrame(rows)


def _operational_summary(
    units: pd.DataFrame, grouping: Sequence[str], *, scope: str
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_arg: str | list[str] = grouping[0] if len(grouping) == 1 else list(grouping)
    for key, group in units.groupby(group_arg, sort=True, dropna=False):
        keys = (key,) if len(grouping) == 1 else tuple(key)
        if group["split_seed"].nunique() != len(SPLIT_SEEDS) or len(group) != len(SPLIT_SEEDS):
            raise MatrixValidationError(f"operational {scope} lacks five split units")
        identity = dict(zip(grouping, keys))
        for metric in ASSIGNED_OPERATIONAL_METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").to_numpy(float)
            rows.append(
                {
                    "scope": scope,
                    **identity,
                    "diagnostic": metric,
                    "independent_unit": "split_seed",
                    "independent_split_count": len(values),
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                }
            )
    return pd.DataFrame(rows)


def _analysis_markdown(frames: Mapping[str, pd.DataFrame], gates: pd.DataFrame) -> str:
    family = frames["analysis_paired_by_family_level.csv"]
    selected = family.loc[
        family["metric"].isin(("auroc", "numeric_mean_scaled_error", "numeric_std_scaled_error", "numeric_quantile_scaled_error")),
        ["family", "level", "metric", "delta_mean", "delta_sd", "positive_split_count", "favorable_split_count"],
    ]
    assigned = frames["analysis_assigned_overall.csv"]
    assigned = assigned.loc[
        assigned["level"].eq("ALL_LEVELS")
        & assigned["diagnostic"].isin(("mean_scaled_error", "std_scaled_error", "quantile_scaled_error")),
        ["diagnostic", "pre_mean", "post_mean", "post_minus_pre_mean", "improved_split_count"],
    ]
    return "\n".join(
        [
            "# C versus C2 independent-unit analysis (tests-only)",
            "",
            f"Protocol: `{PROTOCOL}`. All {len(gates)} summarized protocol gates passed.",
            "",
            "The three synthesis offsets were averaged inside each instance/week and split. OULAD weeks were then averaged inside the same split before family aggregation. Means, sample SDs, and sign counts therefore use exactly five split seeds as independent units; the 45 OULAD cells per level are never treated as 45 independent observations.",
            "",
            "Overall rows weight UCI, OULAD, and MOOC equally within each split. `ALL_LEVELS` then weights S1-S4 equally. Delta is always C2 minus C. Positive counts are literal signs; `favorable_split_count` accounts for lower-is-better error metrics.",
            "",
            "## Family-level selected descriptive deltas",
            "",
            selected.to_markdown(index=False),
            "",
            "## Assigned-stratum pre/post diagnostics (overall, all levels)",
            "",
            assigned.to_markdown(index=False),
            "",
            "C2 was frozen before this matrix. No result in these tables was used to choose a method, parameter, release level, dataset, or seed. The outputs are descriptive paired summaries only. Exact privacy was explicitly out of scope and was not computed; no learner or synthetic rows were saved.",
            "",
        ]
    )


def build_analysis(inputs: MatrixInputs) -> AnalysisBundle:
    """Build all summaries in memory using split seeds as independent units."""

    cell_delta = _cell_delta_frame(inputs.paired)
    delta_columns = tuple(f"delta_{metric}" for metric in PAIR_METRICS)
    instance_delta = _split_units(cell_delta, delta_columns)
    family_delta = _family_split_units(instance_delta, delta_columns)
    overall_delta = _overall_split_units(family_delta, delta_columns)

    assigned_cell = _prepare_assigned(inputs.diagnostics)
    assigned_columns = (*_assigned_value_columns(), *ASSIGNED_OPERATIONAL_METRICS)
    instance_assigned = _split_units(assigned_cell, assigned_columns)
    family_assigned = _family_split_units(instance_assigned, assigned_columns)
    overall_assigned = _overall_split_units(family_assigned, assigned_columns)

    frames: dict[str, pd.DataFrame] = {
        "analysis_paired_split_units.csv": instance_delta,
        "analysis_paired_by_instance_level.csv": _paired_summary(
            instance_delta, ("instance", "family", "level"), scope="instance_level"
        ),
        "analysis_paired_by_family_level.csv": _paired_summary(
            family_delta, ("family", "level"), scope="family_level"
        ),
        "analysis_paired_overall.csv": _paired_summary(
            overall_delta, ("level",), scope="overall_equal_family_weight"
        ),
        "analysis_assigned_split_units.csv": instance_assigned,
        "analysis_assigned_by_instance_level.csv": _assigned_summary(
            instance_assigned, ("instance", "family", "level"), scope="instance_level"
        ),
        "analysis_assigned_by_family_level.csv": _assigned_summary(
            family_assigned, ("family", "level"), scope="family_level"
        ),
        "analysis_assigned_overall.csv": _assigned_summary(
            overall_assigned, ("level",), scope="overall_equal_family_weight"
        ),
        "analysis_assigned_operational_by_instance_level.csv": _operational_summary(
            instance_assigned, ("instance", "family", "level"), scope="instance_level"
        ),
        "analysis_assigned_operational_by_family_level.csv": _operational_summary(
            family_assigned, ("family", "level"), scope="family_level"
        ),
        "analysis_assigned_operational_overall.csv": _operational_summary(
            overall_assigned, ("level",), scope="overall_equal_family_weight"
        ),
        "analysis_protocol_gates.csv": inputs.gates.copy(),
    }
    markdown = _analysis_markdown(frames, inputs.gates)
    return AnalysisBundle(inputs=inputs, frames=frames, markdown=markdown)


def analyze(
    output_dir: Path = DEFAULT_OUTPUT_DIR, *, require_tests_root: bool = True
) -> AnalysisBundle:
    """Read, validate, and summarize in memory; do not write any file."""

    return build_analysis(
        load_and_validate(output_dir, require_tests_root=require_tests_root)
    )


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _atomic_text(path: Path, content: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _validate_analysis_dir(
    analysis_dir: Path,
    *,
    formal_dir: Path,
    require_tests_root: bool,
    allowed_names: Iterable[str],
) -> Path:
    analysis_dir = Path(analysis_dir).resolve()
    if analysis_dir == formal_dir.resolve():
        raise MatrixValidationError(
            "analysis directory must be separate from the read-only formal result"
        )
    if require_tests_root:
        try:
            analysis_dir.relative_to(RESULTS_ROOT.resolve())
        except ValueError as error:
            raise MatrixValidationError(
                f"analysis directory must remain below {RESULTS_ROOT.resolve()}"
            ) from error
    analysis_dir.mkdir(parents=True, exist_ok=True)
    allowed = {"ANALYSIS.md", "analysis_manifest.json", *allowed_names}
    # Refuse to mingle this aggregate-only summary with unrelated artifacts.
    unexpected = [
        path.name
        for path in analysis_dir.iterdir()
        if path.name not in allowed and not path.name.endswith(".tmp")
    ]
    if unexpected:
        raise MatrixValidationError(
            f"analysis directory contains unrelated artifacts: {sorted(unexpected)}"
        )
    return analysis_dir


def _write_bundle(
    bundle: AnalysisBundle,
    analysis_dir: Path,
    *,
    require_tests_root: bool,
) -> None:
    output_dir = _validate_analysis_dir(
        analysis_dir,
        formal_dir=bundle.inputs.output_dir,
        require_tests_root=require_tests_root,
        allowed_names=bundle.frames,
    )
    for filename, frame in bundle.frames.items():
        _atomic_csv(output_dir / filename, frame)
    _atomic_text(output_dir / "ANALYSIS.md", bundle.markdown)
    output_names = [*bundle.frames, "ANALYSIS.md"]
    manifest = {
        "protocol": PROTOCOL,
        "status": "COMPLETE_AGGREGATE_ONLY_POST_RUN_SUMMARY",
        "source_sha256": dict(bundle.inputs.source_sha256),
        "formal_result_binding": {
            "formal_final_manifest_sha256": bundle.inputs.source_sha256[
                "final_manifest.json"
            ],
            "formal_run_manifest_sha256": bundle.inputs.source_sha256[
                "run_manifest.json"
            ],
            "formal_output_sha256": dict(
                bundle.inputs.final_manifest.get("output_sha256", {})
            ),
        },
        "independent_unit_protocol": {
            "independent_unit": "split_seed",
            "independent_split_seed_count": len(SPLIT_SEEDS),
            "offsets_averaged_within_instance_week_and_split": True,
            "oulad_weeks_averaged_within_family_and_split": True,
            "overall_equal_family_weight_within_split": True,
            "all_levels_equal_weight_within_split": True,
        },
        "paired_contrast": "C2_minus_C",
        "result_used_for_method_or_parameter_selection": False,
        "learner_or_synthetic_rows_saved": False,
        "exact_privacy_computed": False,
        "output_sha256": {
            name: _sha256(output_dir / name) for name in output_names
        },
    }
    _atomic_text(
        output_dir / "analysis_manifest.json",
        _canonical_json_bytes(manifest).decode("utf-8") + "\n",
    )


def summarize(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    analysis_dir: Path = DEFAULT_ANALYSIS_DIR,
    require_tests_root: bool = True,
) -> AnalysisBundle:
    """Explicitly validate, summarize, and atomically write analysis outputs."""

    bundle = analyze(output_dir, require_tests_root=require_tests_root)
    _write_bundle(
        bundle,
        analysis_dir,
        require_tests_root=require_tests_root,
    )
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, nargs="?", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        default=DEFAULT_ANALYSIS_DIR,
        help="separate sibling directory for aggregate-only analysis outputs",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="strictly validate and build summaries in memory without writing",
    )
    args = parser.parse_args()
    if args.validate_only:
        bundle = analyze(args.output_dir)
    else:
        bundle = summarize(args.output_dir, analysis_dir=args.analysis_dir)
    print(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "validated_cells": len(bundle.inputs.paired),
                "validated_method_rows": len(bundle.inputs.methods),
                "analysis_written": not args.validate_only,
                "formal_output_dir": str(bundle.inputs.output_dir),
                "analysis_dir": None if args.validate_only else str(args.analysis_dir.resolve()),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
