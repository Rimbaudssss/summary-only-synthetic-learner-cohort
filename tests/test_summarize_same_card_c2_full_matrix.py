from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from summarize_same_card_c2_full_matrix import (
    ASSIGNED_DIAGNOSTICS,
    CELL_KEY,
    DEFAULT_ANALYSIS_DIR,
    INFORMATION_BOUNDARY,
    INSTANCES,
    INSTANCE_FAMILY,
    LEVELS,
    METHOD_NAMES,
    METHOD_ROLES,
    PAIR_METRICS,
    PROTOCOL,
    SPLIT_SEEDS,
    STATUS,
    SYNTHESIS_OFFSETS,
    MatrixValidationError,
    analyze,
    load_and_validate,
    summarize,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )


def _signal(instance: str, split_seed: int, offset: int) -> float:
    bases = {
        "uci_both_early": 20.0,
        "oulad_week4": 0.0,
        "oulad_week8": 100.0,
        "oulad_week12": 200.0,
        "mooc_harvardx_50k": 50.0,
    }
    return bases[instance] + 10.0 * split_seed + float(SYNTHESIS_OFFSETS.index(offset))


def _write_fake_formal(root: Path) -> Path:
    formal = root / "formal"
    cards = formal / "public_cards"
    schemas = formal / "public_schemas"
    cards.mkdir(parents=True)
    schemas.mkdir(parents=True)

    schema_records: dict[str, tuple[str, str, int]] = {}
    for instance in INSTANCES:
        path = schemas / f"{instance}.json"
        _write_json(path, {"instance": instance, "kind": "public-schema"})
        relpath = str(path.relative_to(formal)).replace("\\", "/")
        schema_records[instance] = (relpath, _sha256(path), path.stat().st_size)

    card_records: dict[tuple[str, str, int], tuple[str, str, int]] = {}
    for instance in INSTANCES:
        for level in LEVELS:
            for split_seed in SPLIT_SEEDS:
                path = cards / f"{instance}__{level}__s{split_seed}.json"
                _write_json(
                    path,
                    {
                        "instance": instance,
                        "level": level,
                        "split_seed": split_seed,
                        "aggregate_only": True,
                    },
                )
                relpath = str(path.relative_to(formal)).replace("\\", "/")
                card_records[(instance, level, split_seed)] = (
                    relpath,
                    _sha256(path),
                    path.stat().st_size,
                )

    method_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    diagnostic_rows: list[dict[str, object]] = []
    paired_rows: list[dict[str, object]] = []
    base_metrics = {
        "auroc": 0.55,
        "auprc": 0.35,
        "top10_recall": 0.25,
        "ece": 0.30,
        "numeric_moment_coverage": 0.75,
        "numeric_mean_scaled_error": 0.40,
        "numeric_std_scaled_error": 0.40,
        "numeric_quantile_scaled_error": 0.40,
        "numeric_missing_rate_abs_error": 0.40,
    }

    for instance in INSTANCES:
        family = INSTANCE_FAMILY[instance]
        schema_rel, schema_hash, schema_bytes = schema_records[instance]
        for level in LEVELS:
            for split_seed in SPLIT_SEEDS:
                card_rel, card_hash, card_bytes = card_records[
                    (instance, level, split_seed)
                ]
                for offset in SYNTHESIS_OFFSETS:
                    synthesis_seed = split_seed + offset
                    signal = _signal(instance, split_seed, offset)
                    metric_delta = {
                        metric: (0.0 if metric == "numeric_moment_coverage" else signal * 0.001)
                        for metric in PAIR_METRICS
                    }
                    categorical = f"categorical-{instance}-{level}-{synthesis_seed}"
                    missing = f"missing-{instance}-{level}-{synthesis_seed}"
                    common = {
                        "analysis_status": STATUS,
                        "protocol": PROTOCOL,
                        "information_boundary": INFORMATION_BOUNDARY,
                        "instance": instance,
                        "family": family,
                        "level": level,
                        "split_seed": split_seed,
                        "synthesis_seed_offset": offset,
                        "offset": offset,
                        "synthesis_seed": synthesis_seed,
                        "card_sha256": card_hash,
                        "schema_sha256": schema_hash,
                        "card_artifact_relpath": card_rel,
                        "schema_artifact_relpath": schema_rel,
                        "card_bytes": card_bytes,
                        "schema_bytes": schema_bytes,
                        "card_bytes_unchanged": True,
                        "categorical_signature": categorical,
                        "categorical_y_ordered_digest": categorical,
                        "numeric_missing_mask_signature": missing,
                        "numeric_missing_mask_bitpacked_digest": missing,
                        "input_card_artifact_count": 1,
                        "extra_card_field_count": 0,
                        "sidecar_bytes": 0,
                        "learner_group_overlap": 0,
                        "nonfinite_nonmissing_numeric_count": 0,
                        "base_C_generation_seconds": 0.1,
                        "evaluation_seconds": 0.2,
                        "n_rows": 100,
                        "n_train": 100,
                        "n_test": 40,
                        "test_positive_rate": 0.25,
                        "method_frozen_before_matrix": True,
                        "test_evaluator_only": True,
                        "raw_train_received": False,
                        "heldout_received": False,
                        "heldout_used_for_method_or_parameter_selection": False,
                        "learner_or_synthetic_rows_saved": False,
                        "exact_privacy_computed": False,
                    }
                    values_by_role: dict[str, dict[str, float]] = {}
                    for role in METHOD_ROLES:
                        values = {
                            metric: base_metrics[metric]
                            + (metric_delta[metric] if role == "C2" else 0.0)
                            for metric in PAIR_METRICS
                        }
                        values_by_role[role] = values
                        method_rows.append(
                            {
                                **common,
                                "method_role": role,
                                "method": METHOD_NAMES[role],
                                "C2_calibration_seconds": 0.0 if role == "C" else 0.05,
                                **values,
                            }
                        )
                    audit_rows.append(
                        {
                            "protocol": PROTOCOL,
                            "information_boundary": INFORMATION_BOUNDARY,
                            "instance": instance,
                            "family": family,
                            "level": level,
                            "split_seed": split_seed,
                            "synthesis_seed_offset": offset,
                            "offset": offset,
                            "synthesis_seed": synthesis_seed,
                            "card_sha256": card_hash,
                            "schema_sha256": schema_hash,
                            "card_artifact_relpath": card_rel,
                            "card_artifact_sha256": card_hash,
                            "schema_artifact_relpath": schema_rel,
                            "schema_artifact_sha256": schema_hash,
                            "card_bytes": card_bytes,
                            "schema_bytes": schema_bytes,
                            "card_bytes_unchanged": True,
                            "unique_arm_card_hash_count": 1,
                            "C_equals_C2_categorical_signature": True,
                            "C_equals_C2_missing_mask_signature": True,
                            "target_table_complete": True,
                            "level_numeric_scope_pass": True,
                            "C_accessed_fields_allowlist_pass": True,
                            "C2_accessed_fields_allowlist_pass": True,
                            "C2_internal_input_is_C_output_only": True,
                            "test_evaluator_only": True,
                            "raw_train_received": False,
                            "heldout_received": False,
                            "learner_or_synthetic_rows_saved": False,
                            "exact_privacy_computed": False,
                            "C_nonfinite_nonmissing_numeric_count": 0,
                            "C2_nonfinite_nonmissing_numeric_count": 0,
                            "extra_card_field_count": 0,
                            "sidecar_bytes": 0,
                            "learner_group_overlap": 0,
                            "numeric_non_global_moment_count": 0,
                            "S1_S3_no_conditional_numeric_pass": True,
                            "C_categorical_signature": categorical,
                            "C2_categorical_signature": categorical,
                            "C_missing_mask_signature": missing,
                            "C2_missing_mask_signature": missing,
                            "C_accessed_moment_fields_json": "[]",
                            "C2_accessed_moment_fields_json": "[]",
                            "C_accessed_numeric_group_dims_json": "[]",
                            "C2_accessed_numeric_group_dims_json": "[]",
                            "numeric_group_dims_json": "[]",
                            "released_table_names_json": "[]",
                        }
                    )
                    diagnostic = {
                        "protocol": PROTOCOL,
                        "instance": instance,
                        "family": family,
                        "level": level,
                        "split_seed": split_seed,
                        "synthesis_seed_offset": offset,
                        "offset": offset,
                        "synthesis_seed": synthesis_seed,
                        "card_sha256": card_hash,
                        "schema_sha256": schema_hash,
                        "missing_mask_preserved": True,
                        "same_categorical_signature": True,
                        "same_missing_mask_signature": True,
                        "rank_violation_count": 0,
                        "bound_violation_count": 0,
                        "noninteger_count": 0,
                        "assigned_stratum_count": 10,
                        "unidentifiable_std_stratum_count": 0,
                        "empty_or_all_missing_stratum_count": 0,
                        "calibrated_observed_count": 90,
                        "feature_count": 5,
                        "changed_observed_value_rate": 0.5,
                        "C2_calibration_seconds": 0.05,
                    }
                    for name in ASSIGNED_DIAGNOSTICS:
                        diagnostic[f"pre_{name}"] = 0.20 + signal * 0.0001
                        diagnostic[f"post_{name}"] = 0.19 + signal * 0.0001
                    diagnostic_rows.append(diagnostic)
                    paired_rows.append(
                        {
                            "instance": instance,
                            "level": level,
                            "split_seed": split_seed,
                            "synthesis_seed_offset": offset,
                            "synthesis_seed": synthesis_seed,
                            **{
                                f"C_{metric}": values_by_role["C"][metric]
                                for metric in PAIR_METRICS
                            },
                            **{
                                f"C2_{metric}": values_by_role["C2"][metric]
                                for metric in PAIR_METRICS
                            },
                            **{
                                f"delta_{metric}": values_by_role["C2"][metric]
                                - values_by_role["C"][metric]
                                for metric in PAIR_METRICS
                            },
                        }
                    )

    source_frames = {
        "method_metrics.csv": pd.DataFrame(method_rows),
        "input_audit.csv": pd.DataFrame(audit_rows),
        "calibration_diagnostics.csv": pd.DataFrame(diagnostic_rows),
        "paired_c2_minus_c.csv": pd.DataFrame(paired_rows),
    }
    for filename, frame in source_frames.items():
        frame.to_csv(formal / filename, index=False)

    run_manifest = {
        "protocol": PROTOCOL,
        "status": STATUS,
        "execution_mode": "full",
        "axes": {
            "instances": list(INSTANCES),
            "summary_levels": list(LEVELS),
            "split_seeds": list(SPLIT_SEEDS),
            "synthesis_seed_offsets": list(SYNTHESIS_OFFSETS),
            "method_roles": list(METHOD_ROLES),
        },
        "matrix": {
            "paired_cell_count": 300,
            "method_row_count": 600,
            "real_reference_count": 0,
            "canonical_public_card_artifact_count": 100,
            "canonical_public_schema_artifact_count": 5,
        },
        "heldout_used_for_method_or_parameter_selection": False,
        "learner_or_synthetic_rows_saved": False,
        "exact_privacy_computed": False,
        "method_frozen_before_matrix": True,
        "test_evaluator_only": True,
    }
    _write_json(formal / "run_manifest.json", run_manifest)
    public_hashes = {
        str(path.relative_to(formal)).replace("\\", "/"): _sha256(path)
        for path in sorted([*cards.glob("*.json"), *schemas.glob("*.json")])
    }
    final_manifest = {
        "protocol": PROTOCOL,
        "status": "COMPLETE",
        "run_manifest_sha256": _sha256(formal / "run_manifest.json"),
        "completed_cell_count": 300,
        "completed_method_row_count": 600,
        "completed_calibration_diagnostic_count": 300,
        "canonical_public_card_artifact_count": 100,
        "canonical_public_schema_artifact_count": 5,
        "aggregate_only": True,
        "frozen_artifacts_unchanged": True,
        "learner_or_synthetic_rows_saved": False,
        "exact_privacy_computed": False,
        "public_artifact_sha256": public_hashes,
        "output_sha256": {
            filename: _sha256(formal / filename) for filename in source_frames
        },
    }
    _write_json(formal / "final_manifest.json", final_manifest)
    return formal


@pytest.fixture()
def fake_formal(tmp_path: Path) -> Path:
    return _write_fake_formal(tmp_path)


def test_analyze_is_read_only_and_uses_five_split_units(fake_formal: Path):
    before = {
        str(path.relative_to(fake_formal)): _sha256(path)
        for path in fake_formal.rglob("*")
        if path.is_file()
    }
    bundle = analyze(fake_formal, require_tests_root=False)
    after = {
        str(path.relative_to(fake_formal)): _sha256(path)
        for path in fake_formal.rglob("*")
        if path.is_file()
    }
    assert before == after
    assert not list(fake_formal.glob("analysis_*"))
    assert not (fake_formal / "ANALYSIS.md").exists()

    instance = bundle.frames["analysis_paired_by_instance_level.csv"]
    week4 = instance.loc[
        instance["instance"].eq("oulad_week4")
        & instance["level"].eq("S1")
        & instance["metric"].eq("auroc")
    ].iloc[0]
    assert week4["independent_split_count"] == 5
    assert week4["delta_mean"] == pytest.approx(0.021)

    family = bundle.frames["analysis_paired_by_family_level.csv"]
    oulad = family.loc[
        family["family"].eq("OULAD")
        & family["level"].eq("S1")
        & family["metric"].eq("auroc")
    ].iloc[0]
    assert oulad["independent_split_count"] == 5
    assert oulad["delta_mean"] == pytest.approx(0.121)
    assert oulad["delta_sd"] == pytest.approx(np.std([0.101, 0.111, 0.121, 0.131, 0.141], ddof=1))
    assert oulad["positive_split_count"] == 5


def test_assigned_pre_post_and_protocol_gates_are_summarized(fake_formal: Path):
    bundle = analyze(fake_formal, require_tests_root=False)
    assigned = bundle.frames["analysis_assigned_overall.csv"]
    row = assigned.loc[
        assigned["level"].eq("ALL_LEVELS")
        & assigned["diagnostic"].eq("mean_scaled_error")
    ].iloc[0]
    assert row["independent_split_count"] == 5
    assert row["post_minus_pre_mean"] == pytest.approx(-0.01)
    assert row["improved_split_count"] == 5
    gates = bundle.frames["analysis_protocol_gates.csv"]
    assert gates["passed"].all()
    assert {"same_card", "artifacts", "C2_invariants"}.issubset(set(gates["section"]))


def test_summarize_writes_only_to_separate_analysis_dir(fake_formal: Path, tmp_path: Path):
    analysis_dir = tmp_path / "analysis"
    formal_before = {
        str(path.relative_to(fake_formal)): _sha256(path)
        for path in fake_formal.rglob("*")
        if path.is_file()
    }
    bundle = summarize(
        fake_formal,
        analysis_dir=analysis_dir,
        require_tests_root=False,
    )
    assert (analysis_dir / "ANALYSIS.md").is_file()
    assert (analysis_dir / "analysis_manifest.json").is_file()
    assert set(path.name for path in analysis_dir.iterdir()) == {
        *bundle.frames.keys(),
        "ANALYSIS.md",
        "analysis_manifest.json",
    }
    manifest = json.loads((analysis_dir / "analysis_manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_sha256"]["final_manifest.json"] == _sha256(
        fake_formal / "final_manifest.json"
    )
    assert manifest["result_used_for_method_or_parameter_selection"] is False
    formal_after = {
        str(path.relative_to(fake_formal)): _sha256(path)
        for path in fake_formal.rglob("*")
        if path.is_file()
    }
    assert formal_before == formal_after
    with pytest.raises(MatrixValidationError, match="separate"):
        summarize(
            fake_formal,
            analysis_dir=fake_formal,
            require_tests_root=False,
        )


def test_missing_or_duplicate_natural_key_is_rejected(fake_formal: Path):
    methods_path = fake_formal / "method_metrics.csv"
    methods = pd.read_csv(methods_path)
    methods = pd.concat([methods.iloc[:-1], methods.iloc[[0]]], ignore_index=True)
    methods.to_csv(methods_path, index=False)
    with pytest.raises(MatrixValidationError, match="600 unique natural-key roles"):
        load_and_validate(fake_formal, require_tests_root=False)


def test_paired_table_must_exactly_reproduce_method_rows(fake_formal: Path):
    paired_path = fake_formal / "paired_c2_minus_c.csv"
    paired = pd.read_csv(paired_path)
    paired.loc[0, "delta_auroc"] += 0.01
    paired.to_csv(paired_path, index=False)
    with pytest.raises(MatrixValidationError, match="does not reproduce"):
        load_and_validate(fake_formal, require_tests_root=False)


def test_default_analysis_directory_is_a_formal_sibling():
    assert DEFAULT_ANALYSIS_DIR.parent.name == "experimental_results"
    assert DEFAULT_ANALYSIS_DIR.name == "same_card_c2_full_matrix_analysis"

