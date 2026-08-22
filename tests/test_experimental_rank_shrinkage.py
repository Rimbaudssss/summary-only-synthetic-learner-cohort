"""Unit checks for the isolated S4+R shrinkage experiment."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from experimental_rank_shrinkage import (  # noqa: E402
    GLOBAL_GROUP,
    inject_rank_sidecar,
    invariant_diagnostics,
    oulad_semantic_blocks,
    release_rank_sidecar,
    select_lambda_train_only,
)
from summit_la.config import DatasetSpec  # noqa: E402


def _spec() -> DatasetSpec:
    return DatasetSpec(
        name="oulad_week4_tests_only",
        target_col="at_risk",
        id_col="learner_id",
        categorical_cols=["gender", "disability", "highest_education3"],
        numeric_cols=[
            "date_registration",
            "clicks_week4",
            "active_days_week4",
            "submitted_count_week4",
            "mean_score_week4",
        ],
        protected_cols=["gender", "disability", "highest_education3"],
        intersectional_pairs=[("disability", "highest_education3")],
        split_group_col="person_id",
        week=4,
    )


def _frame(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(44)
    target = np.arange(n) % 2
    shared = rng.normal(size=n)
    return pd.DataFrame(
        {
            "learner_id": [f"L{i}" for i in range(n)],
            "person_id": [f"P{i}" for i in range(n)],
            "at_risk": target,
            "gender": np.where(np.arange(n) % 3, "F", "M"),
            "disability": np.where(np.arange(n) % 5, "N", "Y"),
            "highest_education3": np.where(np.arange(n) % 4, "mid", "low"),
            "date_registration": rng.normal(-20, 5, size=n),
            "clicks_week4": shared * (1 + target) + rng.normal(scale=0.2, size=n),
            "active_days_week4": -shared + rng.normal(scale=0.2, size=n),
            "submitted_count_week4": np.maximum(0, np.round(shared + 2)),
            "mean_score_week4": 60 + 8 * shared + 4 * target,
        }
    )


def test_public_sidecar_is_aggregate_only_and_psd() -> None:
    spec = _spec()
    sidecar = release_rank_sidecar(
        _frame(),
        spec,
        release_mode="target_conditioned",
        pair_scope="all_supported",
        min_pair_count=30,
    )
    payload = sidecar.public_payload()
    serialized = json.dumps(payload)
    assert "learner_id" not in serialized
    assert "person_id" not in serialized
    assert set(sidecar.blocks) == {GLOBAL_GROUP, "int:0", "int:1"}
    for blocks in sidecar.blocks.values():
        for block in blocks:
            assert np.linalg.eigvalsh(block.gaussian_correlation).min() >= -1e-7


def test_joint_protected_target_partition_preserves_all_s4_marginals() -> None:
    spec = _spec()
    frame = _frame()
    sidecar = release_rank_sidecar(
        frame,
        spec,
        release_mode="target_conditioned",
        pair_scope="all_supported",
        min_pair_count=30,
    )
    no_op = inject_rank_sidecar(
        frame, sidecar, shrinkage_lambda=0.0, seed=7
    )
    assert no_op.equals(frame)

    injected = inject_rank_sidecar(
        frame, sidecar, shrinkage_lambda=0.75, seed=7
    )
    invariants = invariant_diagnostics(frame, injected, spec, sidecar)
    assert invariants["categorical_target_exact"]
    assert invariants["numeric_missing_mask_exact"]
    assert invariants["s4_stratum_numeric_multisets_exact"]
    assert not injected[spec.numeric_cols].equals(frame[spec.numeric_cols])


def test_semantic_blocks_are_schema_predeclared() -> None:
    blocks = oulad_semantic_blocks(_spec())
    assert blocks == {
        "engagement": ("clicks_week4", "active_days_week4"),
        "assessment": ("submitted_count_week4", "mean_score_week4"),
    }
    assert "date_registration" not in set(sum((list(v) for v in blocks.values()), []))


def test_lambda_selection_uses_rank_error_not_heldout_metrics() -> None:
    sweep = pd.DataFrame(
        {
            "week": [4, 4, 4],
            "split_seed": [0, 0, 0],
            "pair_scope": ["semantic_blocks"] * 3,
            "release_mode": ["global"] * 3,
            "shrinkage_lambda": [0.25, 0.5, 1.0],
            "rank_mae_to_full_release": [0.3, 0.2, 0.1],
            # Deliberately make held-out AUROC prefer the opposite endpoint.
            "auroc": [0.9, 0.7, 0.4],
        }
    )
    selected = select_lambda_train_only(
        sweep,
        group_cols=["week", "split_seed", "pair_scope", "release_mode"],
    )
    assert selected.iloc[0]["shrinkage_lambda"] == 1.0
