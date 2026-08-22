from __future__ import annotations

from argparse import Namespace

import pandas as pd
import pytest

from experimental_same_card_numeric import (
    StratifiedQuantileCardOnlyGenerator,
    generator_constructor_has_only_parity_inputs,
)
from run_cross_family_frozen_c_gate import (
    DELTA_METRICS,
    FULL_FAMILIES,
    FULL_SPLIT_SEEDS,
    FULL_SYNTHESIS_OFFSETS,
    FrozenCNumericGenerator,
    _frozen_artifact_hashes,
    _load_checkpoint,
    _write_checkpoint,
    evaluate_family_gates,
    validate_args,
)


def _args(**updates) -> Namespace:
    values = {
        "execution_mode": "full",
        "families": list(FULL_FAMILIES),
        "split_seeds": list(FULL_SPLIT_SEEDS),
        "synthesis_seed_offsets": list(FULL_SYNTHESIS_OFFSETS),
        "test_size": 0.30,
    }
    values.update(updates)
    return Namespace(**values)


def test_full_grid_is_frozen_but_smoke_can_use_a_strict_subset():
    validate_args(_args())
    with pytest.raises(ValueError, match="split seeds are frozen"):
        validate_args(_args(split_seeds=[5]))
    validate_args(
        _args(
            execution_mode="smoke",
            families=["UCI"],
            split_seeds=[5],
            synthesis_seed_offsets=[30_000],
        )
    )


def test_confirmation_alias_is_exactly_the_frozen_c_algorithm():
    assert FrozenCNumericGenerator.generate is StratifiedQuantileCardOnlyGenerator.generate
    assert generator_constructor_has_only_parity_inputs(FrozenCNumericGenerator)


def test_frozen_artifacts_bind_implementation_and_oulad_evidence():
    artifacts = _frozen_artifact_hashes()
    assert set(artifacts) == {
        "cross_family_runner",
        "numeric_implementation",
        "oulad_numeric_report",
        "oulad_numeric_manifest",
    }
    assert all(len(record["sha256"]) == 64 for record in artifacts.values())


def test_aggregate_checkpoint_roundtrip_has_complete_natural_keys(tmp_path):
    args = _args(
        execution_mode="smoke",
        families=["UCI"],
        split_seeds=[5],
        synthesis_seed_offsets=[30_000],
    )
    frozen = {"runner": {"path": "tests/runner.py", "sha256": "a" * 64}}
    rows = [
        {
            "family": "UCI",
            "method": method,
            "split_seed": 5,
            "synthesis_seed_offset": 30_000,
            "card_sha256": "b" * 64,
            "schema_sha256": "c" * 64,
        }
        for method in ("A_current_summit", "N_frozen_C_stratified_quantiles")
    ]
    parity = [
        {
            "family": "UCI",
            "split_seed": 5,
            "synthesis_seed_offset": 30_000,
            "card_sha256": "b" * 64,
            "schema_sha256": "c" * 64,
        }
    ]
    components = {"UCI/A_current_summit": {"sidecar_bytes": 0}}
    _write_checkpoint(
        tmp_path,
        args=args,
        rows=rows,
        parity_rows=parity,
        component_specs=components,
        frozen_artifacts=frozen,
        status="RUNNING",
    )
    loaded_rows, loaded_parity, loaded_components = _load_checkpoint(
        tmp_path, args=args, frozen_artifacts=frozen
    )
    assert len(loaded_rows) == 2
    assert len(loaded_parity) == 1
    assert loaded_components == components


def test_predeclared_family_gates_use_paired_means_and_protocol_invariants():
    metrics = pd.DataFrame(
        [
            {
                "family": "UCI",
                "method": method,
                "split_seed": 5,
                "synthesis_seed_offset": 30_000,
                "generator_constructor_parity": True,
                "card_unchanged_after_generation": True,
                "moment_field_allowlist_respected": True,
                "heldout_used_for_protocol_selection": False,
                "categorical_target_exact_vs_A": True,
            }
            for method in ("A_current_summit", "N_frozen_C_stratified_quantiles")
        ]
    )
    paired_row = {"family": "UCI"}
    paired_row.update({f"delta_{metric}": -0.001 for metric in DELTA_METRICS})
    paired_row["delta_ece"] = 0.010
    paired = pd.DataFrame([paired_row])
    parity = pd.DataFrame(
        [
            {
                "family": "UCI",
                "unique_card_hash_count": 1,
                "all_sidecar_bytes": 0,
                "outer_learner_overlap_count": 0,
            }
        ]
    )
    gates = evaluate_family_gates(
        metrics,
        paired,
        parity,
        expected_cells_per_family=1,
        frozen_artifacts_unchanged=True,
    )
    assert gates["passed"].all()
    assert set(gates.loc[gates["gate_group"].eq("scientific"), "gate"]) == {
        "delta_auroc",
        "delta_auprc",
        "delta_top10",
        "delta_ece",
        "numeric_mean_noninferior",
        "numeric_std_noninferior",
        "numeric_quantile_noninferior",
    }
