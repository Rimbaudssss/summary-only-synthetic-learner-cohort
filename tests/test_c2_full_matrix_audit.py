from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from audit_c2_full_matrix import (
    EXPECTED_CELL_COUNT,
    EXPECTED_METHOD_ROW_COUNT,
    FIDELITY_METRICS,
    INFORMATION_BOUNDARY,
    INSTANCES,
    LEVELS,
    METHOD_BY_ROLE,
    METHOD_ROLES,
    PROTOCOL,
    REPO_ROOT,
    REQUIRED_FROZEN_ARTIFACT_PATHS,
    SPLIT_SEEDS,
    SYNTHESIS_SEED_OFFSETS,
    UTILITY_METRICS,
    audit_c2_full_matrix_frames,
    audit_output_directory,
)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical_bytes(payload: dict) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _schema_payload(instance: str) -> dict:
    week = int(instance.rsplit("week", 1)[1]) if "week" in instance else None
    return {
        "name": instance,
        "target_col": "at_risk",
        "id_col": "row_id",
        "categorical_cols": ["x", "z"],
        "numeric_cols": ["value"],
        "protected_cols": ["x"],
        "intersectional_pairs": [["x", "z"]],
        "course_col": "course_id" if instance.startswith("oulad_") else None,
        "split_group_col": "learner_group",
        "week": week,
        "positive_label": 1,
    }


def _released_table(name: str, dims: list[str], counts: list[dict]) -> dict:
    return {
        "name": name,
        "dims": dims,
        "counts": counts,
        "report": {"name": name, "release_type": "count_table"},
    }


def _card_payload(instance: str, level: str, split_seed: int) -> dict:
    target_zero = 700 + split_seed
    target_one = 1_000 - target_zero
    tables = {
        "target": _released_table(
            "target",
            ["at_risk"],
            [
                {"at_risk": 0, "count": target_zero},
                {"at_risk": 1, "count": target_one},
            ],
        ),
        "marginal::x": _released_table(
            "marginal::x",
            ["x"],
            [{"x": "a", "count": 600}, {"x": "b", "count": 400}],
        ),
        "marginal::z": _released_table(
            "marginal::z",
            ["z"],
            [{"z": "c", "count": 550}, {"z": "d", "count": 450}],
        ),
    }
    if level in {"S2", "S3", "S4"}:
        tables["group_outcome::x"] = _released_table(
            "group_outcome::x",
            ["x", "at_risk"],
            [{"x": "a", "at_risk": 0, "count": 400}],
        )
        tables["group_outcome::z"] = _released_table(
            "group_outcome::z",
            ["z", "at_risk"],
            [{"z": "c", "at_risk": 0, "count": 350}],
        )
    if level in {"S3", "S4"}:
        tables["intersection::x::z"] = _released_table(
            "intersection::x::z",
            ["x", "z", "at_risk"],
            [{"x": "a", "z": "c", "at_risk": 0, "count": 250}],
        )
    global_moment = {
        "feature": "value",
        "group_dims": "",
        "n": 1_000,
        "n_observed": 1_000,
        "missing_rate": 0.0,
        "mean": float(split_seed) / 10.0,
        "std": 1.0,
        "q25": -0.5,
        "q50": 0.0,
        "q75": 0.5,
        "min": -2.0,
        "max": 2.0,
    }
    moments = [global_moment]
    if level == "S4":
        moments.extend(
            [
                {
                    **global_moment,
                    "group_dims": "at_risk",
                    "at_risk": 0,
                    "n": target_zero,
                    "n_observed": target_zero,
                },
                {
                    **global_moment,
                    "group_dims": "x|at_risk",
                    "x": "a",
                    "at_risk": 0,
                    "n": 400,
                    "n_observed": 400,
                },
            ]
        )
    return {
        "dataset_name": instance,
        "level": level,
        "n": 1_000,
        "target_col": "at_risk",
        "positive_label": 1,
        "categorical_cols": ["x", "z"],
        "numeric_cols": ["value"],
        "protected_cols": ["x"],
        "intersectional_pairs": [["x", "z"]],
        "policy": {"min_cell": 10},
        "categorical_levels": {"x": ["a", "b"], "z": ["c", "d"]},
        "tables": tables,
        "numeric_moments": moments,
        "coarsening_report": {},
        "release_report": [],
    }


def _tables(level: str) -> list[str]:
    result = ["target", "marginal::x", "marginal::z"]
    if level in {"S2", "S3", "S4"}:
        result.extend(["group_outcome::x", "group_outcome::z"])
    if level in {"S3", "S4"}:
        result.append("intersection::x::z")
    return sorted(result)


def _write_public_artifacts(output_dir: Path) -> None:
    for instance in INSTANCES:
        schema_path = output_dir / "public_schemas" / f"{instance}.json"
        schema_path.parent.mkdir(parents=True, exist_ok=True)
        schema_path.write_bytes(_canonical_bytes(_schema_payload(instance)))
        for level in LEVELS:
            for split_seed in SPLIT_SEEDS:
                card_path = (
                    output_dir
                    / "public_cards"
                    / f"{instance}__{level}__s{split_seed}.json"
                )
                card_path.parent.mkdir(parents=True, exist_ok=True)
                card_path.write_bytes(
                    _canonical_bytes(_card_payload(instance, level, split_seed))
                )


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_protocol_manifests(output_dir: Path) -> None:
    frozen = {
        name: {
            "path": relpath,
            "sha256": _file_hash(REPO_ROOT / relpath),
        }
        for name, relpath in REQUIRED_FROZEN_ARTIFACT_PATHS.items()
    }
    run_manifest = {
        "protocol": PROTOCOL,
        "execution_mode": "full",
        "information_boundary": INFORMATION_BOUNDARY,
        "axes": {
            "instances": list(INSTANCES),
            "summary_levels": list(LEVELS),
            "split_seeds": list(SPLIT_SEEDS),
            "synthesis_seed_offsets": list(SYNTHESIS_SEED_OFFSETS),
            "method_roles": list(METHOD_ROLES),
        },
        "matrix": {
            "paired_cell_count": EXPECTED_CELL_COUNT,
            "method_row_count": EXPECTED_METHOD_ROW_COUNT,
            "real_reference_count": 0,
            "canonical_public_card_artifact_count": 100,
            "canonical_public_schema_artifact_count": 5,
        },
        "exact_privacy_computed": False,
        "learner_or_synthetic_rows_saved": False,
        "test_evaluator_only": True,
        "method_frozen_before_matrix": True,
        "heldout_used_for_method_or_parameter_selection": False,
        "frozen_artifacts": frozen,
    }
    run_path = output_dir / "run_manifest.json"
    run_path.write_bytes(_canonical_bytes(run_manifest))
    output_names = (
        "method_metrics.csv",
        "input_audit.csv",
        "calibration_diagnostics.csv",
        "paired_c2_minus_c.csv",
    )
    public_paths = sorted(
        [*output_dir.joinpath("public_cards").glob("*.json")]
        + [*output_dir.joinpath("public_schemas").glob("*.json")]
    )
    final_manifest = {
        "protocol": PROTOCOL,
        "status": "COMPLETE",
        "run_manifest_sha256": _file_hash(run_path),
        "completed_cell_count": EXPECTED_CELL_COUNT,
        "completed_method_row_count": EXPECTED_METHOD_ROW_COUNT,
        "completed_calibration_diagnostic_count": EXPECTED_CELL_COUNT,
        "aggregate_only": True,
        "learner_or_synthetic_rows_saved": False,
        "exact_privacy_computed": False,
        "frozen_artifacts_unchanged": True,
        "canonical_public_card_artifact_count": 100,
        "canonical_public_schema_artifact_count": 5,
        "public_artifact_sha256": {
            str(path.relative_to(output_dir)).replace("\\", "/"): _file_hash(path)
            for path in public_paths
        },
        "output_sha256": {
            filename: _file_hash(output_dir / filename) for filename in output_names
        },
    }
    (output_dir / "final_manifest.json").write_bytes(_canonical_bytes(final_manifest))


def _fixture_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    method_rows: list[dict] = []
    audit_rows: list[dict] = []
    calibration_rows: list[dict] = []
    paired_rows: list[dict] = []
    for instance in INSTANCES:
        schema_bytes_payload = _canonical_bytes(_schema_payload(instance))
        schema_hash = hashlib.sha256(schema_bytes_payload).hexdigest()
        for level in LEVELS:
            for split_seed in SPLIT_SEEDS:
                card_bytes_payload = _canonical_bytes(
                    _card_payload(instance, level, split_seed)
                )
                card_hash = hashlib.sha256(card_bytes_payload).hexdigest()
                card_bytes = len(card_bytes_payload)
                card_relpath = (
                    f"public_cards/{instance}__{level}__s{split_seed}.json"
                )
                schema_relpath = f"public_schemas/{instance}.json"
                for offset in SYNTHESIS_SEED_OFFSETS:
                    synthesis_seed = split_seed + offset
                    categorical_signature = _digest(
                        f"categorical|{instance}|{level}|{split_seed}|{offset}"
                    )
                    missing_signature = _digest(
                        f"missing|{instance}|{level}|{split_seed}|{offset}"
                    )
                    audit_rows.append(
                        {
                            "instance": instance,
                            "level": level,
                            "split_seed": split_seed,
                            "synthesis_seed_offset": offset,
                            "offset": offset,
                            "synthesis_seed": synthesis_seed,
                            "card_sha256": card_hash,
                            "card_bytes": card_bytes,
                            "schema_sha256": schema_hash,
                            "schema_bytes": len(schema_bytes_payload),
                            "card_artifact_relpath": card_relpath,
                            "schema_artifact_relpath": schema_relpath,
                            "card_artifact_sha256": card_hash,
                            "schema_artifact_sha256": schema_hash,
                            "unique_arm_card_hash_count": 1,
                            "extra_card_field_count": 0,
                            "sidecar_bytes": 0,
                            "card_bytes_unchanged": True,
                            "raw_train_received": False,
                            "heldout_received": False,
                            "learner_group_overlap": 0,
                            "C_equals_C2_categorical_signature": True,
                            "C_equals_C2_missing_mask_signature": True,
                            "C_categorical_y_ordered_digest": categorical_signature,
                            "C2_categorical_y_ordered_digest": categorical_signature,
                            "C_missing_mask_bitpacked_digest": missing_signature,
                            "C2_missing_mask_bitpacked_digest": missing_signature,
                            "C_nonfinite_nonmissing_numeric_count": 0,
                            "C2_nonfinite_nonmissing_numeric_count": 0,
                            "released_table_names_json": json.dumps(_tables(level)),
                            "numeric_group_dims_json": json.dumps(
                                [""]
                                if level != "S4"
                                else ["", "at_risk", "x|at_risk"]
                            ),
                            "numeric_non_global_moment_count": (
                                0 if level != "S4" else 2
                            ),
                            "C_accessed_numeric_group_dims_json": json.dumps(
                                [""]
                                if level != "S4"
                                else ["", "at_risk", "x|at_risk"]
                            ),
                            "C2_accessed_numeric_group_dims_json": json.dumps(
                                [""]
                                if level != "S4"
                                else ["", "at_risk", "x|at_risk"]
                            ),
                            "protocol": PROTOCOL,
                            "information_boundary": INFORMATION_BOUNDARY,
                            "exact_privacy_computed": False,
                            "learner_or_synthetic_rows_saved": False,
                            "test_evaluator_only": True,
                        }
                    )
                    metrics_by_role: dict[str, dict[str, float]] = {}
                    for role in METHOD_ROLES:
                        increment = 0.01 if role == "C2" else 0.0
                        metrics = {
                            "auroc": 0.70 + increment,
                            "auprc": 0.60 + increment,
                            "top10_recall": 0.20 + increment,
                            "ece": 0.10 - increment,
                            "numeric_moment_coverage": 1.0,
                            "numeric_mean_scaled_error": 0.20 - increment,
                            "numeric_std_scaled_error": 0.30 - increment,
                            "numeric_quantile_scaled_error": 0.25 - increment,
                            "numeric_missing_rate_abs_error": 0.01,
                        }
                        metrics_by_role[role] = metrics
                        method_rows.append(
                            {
                                "instance": instance,
                                "level": level,
                                "split_seed": split_seed,
                                "synthesis_seed_offset": offset,
                                "offset": offset,
                                "synthesis_seed": synthesis_seed,
                                "method_role": role,
                                "method": METHOD_BY_ROLE[role],
                                "card_sha256": card_hash,
                                "card_bytes": card_bytes,
                                "schema_sha256": schema_hash,
                                "schema_bytes": len(schema_bytes_payload),
                                "categorical_signature": categorical_signature,
                                "categorical_y_ordered_digest": categorical_signature,
                                "numeric_missing_mask_signature": missing_signature,
                                "numeric_missing_mask_bitpacked_digest": missing_signature,
                                "card_artifact_relpath": card_relpath,
                                "schema_artifact_relpath": schema_relpath,
                                "n_rows": 1_000,
                                "nonfinite_nonmissing_numeric_count": 0,
                                "protocol": PROTOCOL,
                                "information_boundary": INFORMATION_BOUNDARY,
                                "exact_privacy_computed": False,
                                "learner_or_synthetic_rows_saved": False,
                                "test_evaluator_only": True,
                                "base_C_generation_seconds": 1.0,
                                "C2_calibration_seconds": (
                                    0.1 if role == "C2" else 0.0
                                ),
                                "evaluation_seconds": 0.2,
                                "cell_wall_seconds": 2.0,
                                **metrics,
                            }
                        )
                    paired_rows.append(
                        {
                            "instance": instance,
                            "level": level,
                            "split_seed": split_seed,
                            "synthesis_seed_offset": offset,
                            **{
                                f"delta_{metric}": (
                                    metrics_by_role["C2"][metric]
                                    - metrics_by_role["C"][metric]
                                )
                                for metric in (*UTILITY_METRICS, *FIDELITY_METRICS)
                            },
                        }
                    )
                    calibration_rows.append(
                        {
                            "instance": instance,
                            "level": level,
                            "split_seed": split_seed,
                            "synthesis_seed_offset": offset,
                            "feature_count": 8,
                            "assigned_stratum_count": 20,
                            "calibrated_observed_count": 1_000,
                            "empty_or_all_missing_stratum_count": 0,
                            "unidentifiable_std_stratum_count": 1,
                            "missing_mask_preserved": True,
                            "rank_violation_count": 0,
                            "bound_violation_count": 0,
                            "noninteger_count": 0,
                            "changed_observed_value_rate": 0.8,
                            "pre_mean_scaled_error": 0.2,
                            "post_mean_scaled_error": 0.1,
                            "pre_std_scaled_error": 0.3,
                            "post_std_scaled_error": 0.2,
                            "pre_quantile_scaled_error": 0.25,
                            "post_quantile_scaled_error": 0.2,
                        }
                    )
    return (
        pd.DataFrame(method_rows),
        pd.DataFrame(audit_rows),
        pd.DataFrame(calibration_rows),
        pd.DataFrame(paired_rows),
    )


def _failed(report) -> set[str]:
    return {check.name for check in report.checks if not check.passed}


def test_complete_300_cell_600_method_contract_passes() -> None:
    methods, audit, calibration, paired = _fixture_frames()
    report = audit_c2_full_matrix_frames(methods, audit, calibration, paired)
    assert report.passed, report.to_dict()
    assert len(methods) == EXPECTED_METHOD_ROW_COUNT
    assert len(audit) == len(calibration) == len(paired) == EXPECTED_CELL_COUNT


def test_missing_or_duplicate_role_key_is_rejected() -> None:
    methods, audit, calibration, paired = _fixture_frames()
    methods.iloc[-1] = methods.iloc[0]
    report = audit_c2_full_matrix_frames(methods, audit, calibration, paired)
    assert "method_natural_keys" in _failed(report)


def test_card_cannot_change_with_synthesis_offset() -> None:
    methods, audit, calibration, paired = _fixture_frames()
    selector = (
        methods["instance"].eq(INSTANCES[0])
        & methods["level"].eq("S2")
        & methods["split_seed"].eq(0)
        & methods["synthesis_seed_offset"].eq(10_000)
    )
    audit_selector = (
        audit["instance"].eq(INSTANCES[0])
        & audit["level"].eq("S2")
        & audit["split_seed"].eq(0)
        & audit["synthesis_seed_offset"].eq(10_000)
    )
    changed = _digest("offset-specific-card")
    methods.loc[selector, "card_sha256"] = changed
    audit.loc[audit_selector, "card_sha256"] = changed
    report = audit_c2_full_matrix_frames(methods, audit, calibration, paired)
    assert "card_stable_across_offsets" in _failed(report)


def test_categorical_target_and_missing_mask_pairing_are_both_required() -> None:
    methods, audit, calibration, paired = _fixture_frames()
    c2 = methods.index[methods["method_role"].eq("C2")][0]
    methods.at[c2, "categorical_signature"] = _digest("changed-category")
    methods.at[c2, "numeric_missing_mask_signature"] = _digest("changed-mask")
    report = audit_c2_full_matrix_frames(methods, audit, calibration, paired)
    assert {
        "C_C2_same_categorical_target",
        "C_C2_same_numeric_missing_mask",
    }.issubset(_failed(report))


def test_ordered_commitment_aliases_and_input_audit_binding_are_required() -> None:
    methods, audit, calibration, paired = _fixture_frames()
    c2 = methods.index[methods["method_role"].eq("C2")][0]
    methods.at[c2, "categorical_y_ordered_digest"] = _digest("changed-ordered")
    audit.at[0, "C_missing_mask_bitpacked_digest"] = _digest("changed-audit-mask")
    report = audit_c2_full_matrix_frames(methods, audit, calibration, paired)
    assert {
        "ordered_commitment_aliases",
        "input_audit_matches_ordered_commitments",
    }.issubset(_failed(report))


def test_s1_s3_conditional_numeric_information_is_rejected() -> None:
    methods, audit, calibration, paired = _fixture_frames()
    row = audit.index[audit["level"].eq("S3")][0]
    audit.at[row, "numeric_group_dims_json"] = json.dumps(["", "at_risk"])
    audit.at[row, "numeric_non_global_moment_count"] = 1
    report = audit_c2_full_matrix_frames(methods, audit, calibration, paired)
    assert "level_numeric_information_scope" in _failed(report)


def test_information_boundary_and_learner_disjoint_are_hard_gates() -> None:
    methods, audit, calibration, paired = _fixture_frames()
    audit.at[0, "sidecar_bytes"] = 10
    audit.at[1, "raw_train_received"] = True
    audit.at[2, "heldout_received"] = True
    audit.at[3, "learner_group_overlap"] = 1
    methods.at[0, "exact_privacy_computed"] = True
    report = audit_c2_full_matrix_frames(methods, audit, calibration, paired)
    assert {"same_card_information_boundary", "learner_disjoint"}.issubset(
        _failed(report)
    )


def test_nonfinite_metric_or_broken_calibration_invariant_is_rejected() -> None:
    methods, audit, calibration, paired = _fixture_frames()
    methods.at[0, "auroc"] = float("nan")
    methods.at[1, "nonfinite_nonmissing_numeric_count"] = 1
    methods.at[1, "n_rows"] = 999
    calibration.at[0, "missing_mask_preserved"] = False
    calibration.at[1, "rank_violation_count"] = 1
    calibration.at[2, "bound_violation_count"] = 1
    calibration.at[3, "noninteger_count"] = 1
    report = audit_c2_full_matrix_frames(methods, audit, calibration, paired)
    assert {
        "method_metrics_finite",
        "calibration_semantic_invariants",
        "C_C2_same_positive_row_count",
        "nonmissing_numeric_values_finite",
    }.issubset(_failed(report))


def test_paired_delta_file_is_recomputed_not_trusted() -> None:
    methods, audit, calibration, paired = _fixture_frames()
    paired.at[0, "delta_auroc"] += 0.1
    report = audit_c2_full_matrix_frames(methods, audit, calibration, paired)
    assert "paired_deltas_match" in _failed(report)


def test_directory_audit_rejects_row_identifiers(tmp_path) -> None:
    methods, audit, calibration, paired = _fixture_frames()
    _write_public_artifacts(tmp_path)
    methods.to_csv(tmp_path / "method_metrics.csv", index=False)
    audit.to_csv(tmp_path / "input_audit.csv", index=False)
    calibration.to_csv(tmp_path / "calibration_diagnostics.csv", index=False)
    paired.to_csv(tmp_path / "paired_c2_minus_c.csv", index=False)
    _write_protocol_manifests(tmp_path)
    report = audit_output_directory(tmp_path)
    assert report.passed, report.to_dict()

    pd.DataFrame({"learner_id": ["L1"], "value": [1]}).to_csv(
        tmp_path / "learner_rows.csv", index=False
    )
    contaminated = audit_output_directory(tmp_path)
    assert "aggregate_artifacts_only" in _failed(contaminated)

    (tmp_path / "learner_rows.csv").unlink()
    (tmp_path / "bad.json").write_text('{"x": NaN}', encoding="utf-8")
    invalid_json = audit_output_directory(tmp_path)
    assert "strict_json_artifacts" in _failed(invalid_json)


def test_directory_audit_independently_rejects_modified_card_artifact(tmp_path) -> None:
    methods, audit, calibration, paired = _fixture_frames()
    _write_public_artifacts(tmp_path)
    methods.to_csv(tmp_path / "method_metrics.csv", index=False)
    audit.to_csv(tmp_path / "input_audit.csv", index=False)
    calibration.to_csv(tmp_path / "calibration_diagnostics.csv", index=False)
    paired.to_csv(tmp_path / "paired_c2_minus_c.csv", index=False)
    _write_protocol_manifests(tmp_path)

    path = tmp_path / "public_cards" / f"{INSTANCES[0]}__S2__s0.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["unreleased_sidecar"] = {"correlation": 0.9}
    path.write_bytes(_canonical_bytes(payload))
    report = audit_output_directory(tmp_path)
    assert {
        "public_card_exact_fields_and_scope",
        "public_artifact_bindings",
    }.issubset(_failed(report))
