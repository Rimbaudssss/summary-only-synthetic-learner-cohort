from __future__ import annotations

import hashlib
import json

import pandas as pd

from audit_optimized_summit_full_matrix import (
    EXPECTED_CELL_COUNT,
    EXPECTED_REAL_ROW_COUNT,
    EXPECTED_ROLE_ROW_COUNT,
    INFORMATION_BOUNDARY,
    INSTANCES,
    LEVELS,
    METHOD_ROLES,
    PROTOCOL,
    SPLIT_SEEDS,
    SYNTHESIS_SEED_OFFSETS,
    audit_full_matrix_frames,
    audit_output_directory,
)
from experiments.same_card_controlled_levels import (
    CONTROLLED_IPF_MODE,
    S1_FALLBACK_MODE,
)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _tables(level: str) -> list[str]:
    names = ["target", "marginal::x"]
    if level in {"S2", "S3", "S4"}:
        names.append("group_outcome::x")
    if level in {"S3", "S4"}:
        names.append("intersection::x::z")
    return names


def _fixture_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    runs: list[dict] = []
    audit: list[dict] = []
    real: list[dict] = []
    for instance in INSTANCES:
        schema_sha = _digest(f"schema|{instance}")
        for split_seed in SPLIT_SEEDS:
            real.append(
                {
                    "instance": instance,
                    "split_seed": split_seed,
                    "learner_overlap_count": 0,
                    "auroc": 0.8,
                    "auprc": 0.7,
                    "top10_recall": 0.2,
                    "ece": 0.1,
                }
            )
            for level in LEVELS:
                card_sha = _digest(f"card|{instance}|{level}|{split_seed}")
                card_bytes = 1_000 + 100 * LEVELS.index(level)
                table_names = _tables(level)
                used_names = list(table_names)
                numeric_dims = [""] if level != "S4" else ["", "at_risk", "x|at_risk"]
                fallback_mode = S1_FALLBACK_MODE if level == "S1" else CONTROLLED_IPF_MODE
                for offset in SYNTHESIS_SEED_OFFSETS:
                    synthesis_seed = split_seed + offset
                    a_signature = _digest(
                        f"A|{instance}|{level}|{split_seed}|{offset}"
                    )
                    b_signature = _digest(
                        f"B|{instance}|{level}|{split_seed}|{offset}"
                    )
                    audit.append(
                        {
                            "instance": instance,
                            "level": level,
                            "split_seed": split_seed,
                            "synthesis_seed_offset": offset,
                            "synthesis_seed": synthesis_seed,
                            "card_sha256": card_sha,
                            "schema_sha256": schema_sha,
                            "card_bytes": card_bytes,
                            "unique_arm_card_hash_count": 1,
                            "all_extra_card_field_count": 0,
                            "all_sidecar_bytes": 0,
                            "all_card_bytes_unchanged": True,
                            "all_raw_train_received": False,
                            "all_heldout_received": False,
                            "A_equals_N_categorical_signature": True,
                            "B_equals_BN_categorical_signature": True,
                            "target_table_complete": True,
                            "released_table_names_json": json.dumps(table_names),
                            "numeric_group_dims_json": json.dumps(numeric_dims),
                            "numeric_non_global_moment_count": (
                                2 if level == "S4" else 0
                            ),
                            "controlled_used_table_names_json": json.dumps(used_names),
                            "controlled_fallback_mode": fallback_mode,
                        }
                    )
                    for role in METHOD_ROLES:
                        signature = a_signature if role in {"A", "N"} else b_signature
                        runs.append(
                            {
                                "instance": instance,
                                "level": level,
                                "split_seed": split_seed,
                                "synthesis_seed_offset": offset,
                                "synthesis_seed": synthesis_seed,
                                "method_role": role,
                                "card_sha256": card_sha,
                                "schema_sha256": schema_sha,
                                "card_bytes": card_bytes,
                                "input_card_artifact_count": 1,
                                "extra_card_field_count": 0,
                                "sidecar_bytes": 0,
                                "card_bytes_unchanged": True,
                                "raw_train_received_by_generator": False,
                                "heldout_received_by_generator": False,
                                "learner_overlap_count": 0,
                                "categorical_signature": signature,
                                "internal_B_categorical_signature": (
                                    b_signature if role == "BN" else ""
                                ),
                                "protocol": PROTOCOL,
                                "information_boundary": INFORMATION_BOUNDARY,
                                "exact_privacy_computed": False,
                                "test_evaluator_only": True,
                                "learner_or_synthetic_rows_saved": False,
                                "auroc": 0.7,
                                "auprc": 0.6,
                                "top10_recall": 0.2,
                                "ece": 0.1,
                                "summary_l1_mean": 0.01,
                                "numeric_moment_coverage": 1.0,
                                "numeric_mean_scaled_error": 0.1,
                                "numeric_std_scaled_error": 0.1,
                                "numeric_quantile_scaled_error": 0.1,
                                "numeric_missing_rate_abs_error": 0.01,
                                "dashboard_risk_mae_mean": 0.02,
                                "dashboard_risk_spearman_mean": 0.8,
                                "released_count_residual_max": (
                                    0.0 if role == "BN" else 5.0
                                ),
                                "logical_total_generation_seconds": 1.0,
                            }
                        )
    return pd.DataFrame(runs), pd.DataFrame(audit), pd.DataFrame(real)


def _failed(report) -> set[str]:
    return {check.name for check in report.checks if not check.passed}


def test_complete_300_cell_900_role_contract_passes() -> None:
    runs, audit, real = _fixture_frames()
    report = audit_full_matrix_frames(runs, audit, real)
    assert report.passed, report.to_dict()
    assert len(runs) == EXPECTED_ROLE_ROW_COUNT
    assert len(audit) == EXPECTED_CELL_COUNT
    assert len(real) == EXPECTED_REAL_ROW_COUNT


def test_missing_and_duplicate_role_keys_are_rejected() -> None:
    runs, audit, real = _fixture_frames()
    runs.iloc[-1] = runs.iloc[0]
    report = audit_full_matrix_frames(runs, audit, real)
    assert "role_natural_keys" in _failed(report)


def test_card_must_be_stable_across_offsets_even_if_cell_audit_agrees() -> None:
    runs, audit, real = _fixture_frames()
    selector = (
        runs["instance"].eq(INSTANCES[0])
        & runs["level"].eq("S2")
        & runs["split_seed"].eq(0)
        & runs["synthesis_seed_offset"].eq(10_000)
    )
    audit_selector = (
        audit["instance"].eq(INSTANCES[0])
        & audit["level"].eq("S2")
        & audit["split_seed"].eq(0)
        & audit["synthesis_seed_offset"].eq(10_000)
    )
    changed = _digest("illegal offset-specific Card")
    runs.loc[selector, "card_sha256"] = changed
    audit.loc[audit_selector, "card_sha256"] = changed
    report = audit_full_matrix_frames(runs, audit, real)
    assert "card_stable_across_offsets" in _failed(report)


def test_s1_s3_conditional_numeric_information_is_rejected() -> None:
    runs, audit, real = _fixture_frames()
    row = audit.index[audit["level"].eq("S2")][0]
    audit.at[row, "numeric_group_dims_json"] = json.dumps(["", "at_risk"])
    audit.at[row, "numeric_non_global_moment_count"] = 1
    report = audit_full_matrix_frames(runs, audit, real)
    assert "level_release_scope" in _failed(report)


def test_richer_categorical_scope_and_wrong_fallback_are_rejected() -> None:
    runs, audit, real = _fixture_frames()
    row = audit.index[audit["level"].eq("S1")][0]
    audit.at[row, "released_table_names_json"] = json.dumps(
        ["target", "marginal::x", "group_outcome::x"]
    )
    audit.at[row, "controlled_used_table_names_json"] = json.dumps(
        ["target", "marginal::x", "group_outcome::x"]
    )
    audit.at[row, "controlled_fallback_mode"] = CONTROLLED_IPF_MODE
    report = audit_full_matrix_frames(runs, audit, real)
    assert "level_release_scope" in _failed(report)


def test_both_paired_skeleton_contracts_are_enforced() -> None:
    runs, audit, real = _fixture_frames()
    n_row = runs.index[runs["method_role"].eq("N")][0]
    runs.at[n_row, "categorical_signature"] = _digest("changed N")
    bn_row = runs.index[runs["method_role"].eq("BN")][0]
    runs.at[bn_row, "internal_B_categorical_signature"] = _digest("changed B")
    report = audit_full_matrix_frames(runs, audit, real)
    assert {
        "A_N_same_categorical_target_skeleton",
        "B_BN_same_categorical_target_skeleton",
    }.issubset(_failed(report))


def test_s4_controlled_residual_and_finite_metrics_are_hard_gates() -> None:
    runs, audit, real = _fixture_frames()
    row = runs.index[
        runs["level"].eq("S4") & runs["method_role"].eq("BN")
    ][0]
    runs.at[row, "released_count_residual_max"] = 1.0
    runs.at[row, "auroc"] = float("nan")
    report = audit_full_matrix_frames(runs, audit, real)
    assert {"S4_released_counts_exact", "run_metrics_finite"}.issubset(
        _failed(report)
    )


def test_directory_entrypoint_reads_only_the_three_aggregate_csvs(tmp_path) -> None:
    runs, audit, real = _fixture_frames()
    runs.to_csv(tmp_path / "method_metrics.csv", index=False)
    audit.to_csv(tmp_path / "input_audit.csv", index=False)
    real.to_csv(tmp_path / "real_reference.csv", index=False)
    report = audit_output_directory(tmp_path)
    assert report.passed, report.to_dict()

    pd.DataFrame({"synthetic_id": ["SYN_1"], "at_risk": [0]}).to_csv(
        tmp_path / "synthetic_rows.csv", index=False
    )
    contaminated = audit_output_directory(tmp_path)
    assert "aggregate_artifacts_only" in _failed(contaminated)
