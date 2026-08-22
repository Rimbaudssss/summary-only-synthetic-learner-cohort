from argparse import Namespace
import json

import pandas as pd
import pytest

import run_optimized_summit_matrix as runner


def _args(**updates):
    values = {
        "execution_mode": "full",
        "instances": list(runner.FULL_INSTANCES),
        "levels": list(runner.FULL_LEVELS),
        "split_seeds": list(runner.FULL_SPLIT_SEEDS),
        "synthesis_seed_offsets": list(runner.FULL_SYNTHESIS_OFFSETS),
        "test_size": 0.30,
        "min_cell": 10,
        "max_cells": 200_000,
        "output_dir": runner.RESULTS_ROOT / "unit-test-never-run",
    }
    values.update(updates)
    return Namespace(**values)


def test_full_axes_are_frozen_but_smoke_may_use_a_subset():
    runner.validate_args(_args())
    runner.validate_args(
        _args(
            execution_mode="smoke",
            instances=["uci_both_early"],
            levels=["S1"],
            split_seeds=[0],
            synthesis_seed_offsets=[0],
        )
    )
    with pytest.raises(ValueError, match="full axes are frozen"):
        runner.validate_args(_args(levels=["S4"]))


def test_manifest_declares_300_cells_900_roles_and_25_real_references():
    manifest = runner._manifest_payload(_args())
    assert manifest["matrix"] == {
        "paired_cell_count": 300,
        "method_row_count": 900,
        "real_reference_count": 25,
    }
    assert manifest["axes"]["method_roles"] == ["A", "N", "BN"]
    assert manifest["exact_privacy_computed"] is False
    assert manifest["learner_or_synthetic_rows_saved"] is False
    assert {
        "runner",
        "numeric_C_implementation",
        "level_adaptive_categorical",
        "numeric_selection_report",
        "categorical_selection_report",
        "combined_selection_report",
    }.issubset(manifest["frozen_artifacts"])


def test_nonempty_output_requires_byte_identical_manifest(tmp_path):
    manifest = {"protocol": runner.PROTOCOL, "axes": [1]}
    digest, resumed = runner._initialize_output(tmp_path, manifest)
    assert resumed is False
    assert len(digest) == 64
    same_digest, resumed = runner._initialize_output(tmp_path, manifest)
    assert resumed is True
    assert same_digest == digest
    with pytest.raises(RuntimeError, match="manifest mismatch"):
        runner._initialize_output(
            tmp_path, {"protocol": runner.PROTOCOL, "axes": [2]}
        )


def test_atomic_cell_checkpoint_is_a_complete_three_role_resume_unit(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    manifest_hash = "a" * 64
    base = {
        "instance": "uci_both_early",
        "level": "S1",
        "split_seed": 0,
        "synthesis_seed_offset": 0,
    }
    runner._atomic_json(
        checkpoint_dir / runner._cell_filename("uci_both_early", "S1", 0, 0),
        {
            "protocol": runner.PROTOCOL,
            "run_manifest_sha256": manifest_hash,
            "method_rows": [
                {**base, "method_role": role} for role in runner.METHOD_ROLES
            ],
            "input_audit_rows": [base],
        },
    )
    runner._atomic_json(
        checkpoint_dir / runner._real_filename("uci_both_early", 0),
        {
            "protocol": runner.PROTOCOL,
            "run_manifest_sha256": manifest_hash,
            "real_reference": {"instance": "uci_both_early", "split_seed": 0},
        },
    )
    methods, audits, reals = runner._load_checkpoints(
        tmp_path, manifest_sha256=manifest_hash
    )
    assert len(methods) == 3
    assert len(audits) == 1
    assert len(reals) == 1
    payload = json.loads(next(checkpoint_dir.glob("cell__*.json")).read_text())
    assert {row["method_role"] for row in payload["method_rows"]} == {
        "A",
        "N",
        "BN",
    }


def test_categorical_skeleton_coercion_does_not_require_numeric_columns():
    class Schema:
        categorical_cols = ["group"]
        target_col = "target"

    frame = pd.DataFrame({"group": [1, 2], "target": [0.0, 1.0]})
    result = runner._coerce_categorical_skeleton(frame, Schema())
    assert result["group"].tolist() == ["1", "2"]
    assert result["target"].dtype.kind in "iu"

