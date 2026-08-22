from __future__ import annotations

import pandas as pd
import pytest

from experiments.run_same_card_combined_confirmation import (
    ConfirmationMatrix,
    protocol_dry_run,
)
from experiments.same_card_combined import (
    NUMERIC_ARM_SPECS,
    apply_numeric_arm,
    build_four_arm_bundle,
    resolve_numeric_arm,
)
from experiments.same_card_controlled_ipf import released_count_errors
from summit_la.generation.baselines import SummitLAGenerator
from test_factorized_ipf_experiment import _public_card


def _matrix_payload(*, offset: int = 30_000) -> dict:
    return {
        "matrix_id": "fixture-unseen-v1",
        "numeric_arm": "C",
        "axes": {
            "weeks": [4],
            "split_seeds": [5],
            "synthesis_seed_offsets": [offset],
        },
        "seen_exploratory_axes": {
            "weeks": [4, 8, 12],
            "split_seeds": [0, 1, 2, 3, 4],
            "synthesis_seed_offsets": [0, 10_000, 20_000],
        },
        "selection_artifacts": [
            {
                "path": "tests/experimental_results/fixture/REPORT.md",
                "sha256": "a" * 64,
            }
        ],
        "implementation_artifacts": [
            {
                "path": "tests/experiments/same_card_combined.py",
                "sha256": "b" * 64,
            }
        ],
        "gates": [{"name": "protocol_all_pass", "kind": "protocol_all_pass"}],
        "selection_frozen_before_confirmation": True,
        "unseen_confirmation": True,
    }


def test_numeric_arm_registry_accepts_codes_and_canonical_names() -> None:
    assert [spec.code for spec in NUMERIC_ARM_SPECS] == ["T", "B", "C", "M", "D"]
    for spec in NUMERIC_ARM_SPECS:
        assert resolve_numeric_arm(spec.code) == spec
        assert resolve_numeric_arm(spec.method_name) == spec
    with pytest.raises(ValueError, match="unknown numeric arm"):
        resolve_numeric_arm("rank_sidecar")


def test_confirmation_manifest_requires_frozen_unseen_natural_keys() -> None:
    matrix = ConfirmationMatrix.from_mapping(_matrix_payload())
    assert matrix.numeric_arm == "C"
    assert matrix.axes.cells().isdisjoint(matrix.seen_axes.cells())
    dry_run = protocol_dry_run(matrix)
    assert dry_run["formal_results_written"] is False
    assert dry_run["strict_release_boundary"]["sidecar_bytes"] == 0
    assert dry_run["strict_release_boundary"]["rank_spearman_sidecar_allowed"] is False

    overlapping = _matrix_payload(offset=20_000)
    overlapping["axes"]["split_seeds"] = [4]
    with pytest.raises(ValueError, match="overlap seen cells"):
        ConfirmationMatrix.from_mapping(overlapping)


def test_each_numeric_arm_preserves_the_supplied_categorical_skeleton() -> None:
    card, schema = _public_card()
    base = SummitLAGenerator(card, seed=11).generate()
    invariant = list(schema.categorical_cols) + [schema.target_col]
    for spec in NUMERIC_ARM_SPECS:
        applied = apply_numeric_arm(
            base,
            card,
            schema,
            arm_name=spec.code,
            synthesis_seed=11,
        )
        pd.testing.assert_frame_equal(base[invariant], applied.frame[invariant])
        assert applied.manifest["extra_card_field_count"] == 0
        assert applied.manifest["sidecar_bytes"] == 0
        assert applied.manifest["raw_train_received"] is False
        assert applied.manifest["heldout_received"] is False
        if spec.code == "D":
            assert applied.manifest["projection_field_access_instrumented"] is True
            assert applied.manifest["projection_accessed_moment_fields"]


def test_four_arm_bundle_reuses_A_and_B_skeletons_without_sidecars() -> None:
    card, schema = _public_card()
    bundle = build_four_arm_bundle(
        card,
        schema,
        numeric_arm="C",
        synthesis_seed=17,
    )
    assert len(bundle.frames) == 4
    a = bundle.frames["A_current_summit"]
    b = bundle.frames["B_categorical_controlled"]
    n_method = next(name for name in bundle.frames if name.startswith("N_numeric_best__"))
    bn_method = next(name for name in bundle.frames if name.startswith("BN_combined__"))
    invariant = list(schema.categorical_cols) + [schema.target_col]
    pd.testing.assert_frame_equal(a[invariant], bundle.frames[n_method][invariant])
    pd.testing.assert_frame_equal(b[invariant], bundle.frames[bn_method][invariant])
    assert released_count_errors(b, card)["error"].abs().max() == 0
    assert {manifest["card_sha256"] for manifest in bundle.manifests.values()} == {
        next(iter(bundle.manifests.values()))["card_sha256"]
    }
    assert all(
        manifest["extra_card_field_count"] == 0
        and manifest["sidecar_bytes"] == 0
        for manifest in bundle.manifests.values()
    )
