"""Directed tests for the tests-only task-anchored residual forest."""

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
    invariant_diagnostics,
    numeric_stratum_signature,
)
from experimental_task_anchored_forest import (  # noqa: E402
    compile_dependency_forest,
    deterministic_forest_transport,
    developer_signature_has_no_rng,
    forest_edge_fidelity,
    learner_disjoint_inner_folds,
)
from summit_la.config import DatasetSpec, DisclosurePolicy  # noqa: E402
from summit_la.summary.card import build_summary_card  # noqa: E402


def _fixture(n: int = 1_200) -> tuple[pd.DataFrame, DatasetSpec]:
    rng = np.random.default_rng(904)
    target = np.arange(n) % 2
    engagement = rng.normal(size=n)
    assessment = rng.normal(size=n)
    gender = np.where(np.arange(n) % 3, "F", "M")
    disability = np.where(np.arange(n) % 5, "N", "Y")
    frame = pd.DataFrame(
        {
            "learner_id": [f"L{i:05d}" for i in range(n)],
            "person_id": [f"P{i:05d}" for i in range(n)],
            "at_risk": target,
            "gender": gender,
            "disability": disability,
            "clicks_week4": 20 + 7 * target + 5 * engagement + rng.normal(scale=0.3, size=n),
            "active_days_week4": 4 + 2 * target + 2 * engagement + rng.normal(scale=0.3, size=n),
            "vle_events_week4": 10 + 3 * target + 3 * engagement + rng.normal(scale=0.4, size=n),
            "submitted_count_week4": 2 - target + assessment + rng.normal(scale=0.2, size=n),
            "mean_score_week4": 70 - 8 * target + 8 * assessment + rng.normal(scale=0.5, size=n),
            "avg_delay_week4": 1 + 2 * target - assessment + rng.normal(scale=0.2, size=n),
        }
    )
    frame.loc[np.arange(n) % 11 == 0, ["mean_score_week4", "avg_delay_week4"]] = np.nan
    spec = DatasetSpec(
        name="oulad_week4_task_forest_fixture",
        target_col="at_risk",
        id_col="learner_id",
        categorical_cols=["gender", "disability"],
        numeric_cols=[
            "clicks_week4",
            "active_days_week4",
            "vle_events_week4",
            "submitted_count_week4",
            "mean_score_week4",
            "avg_delay_week4",
        ],
        protected_cols=["gender", "disability"],
        intersectional_pairs=[("gender", "disability")],
        split_group_col="person_id",
        week=4,
    )
    return frame, spec


def _compile_fixture():
    frame, spec = _fixture()
    card, released = build_summary_card(
        frame,
        spec,
        level="S4",
        policy=DisclosurePolicy(min_cell=10),
    )
    institution = released.copy()
    institution[spec.split_group_col] = frame[spec.split_group_col].to_numpy()
    release = compile_dependency_forest(institution, card, spec)
    return frame, spec, card, release


def test_inner_folds_are_an_exact_learner_disjoint_partition() -> None:
    frame, spec = _fixture()
    folds = learner_disjoint_inner_folds(frame, spec)
    assert len(folds) == 5
    assert sorted(np.concatenate(folds).tolist()) == list(range(len(frame)))
    group_sets = [set(frame.iloc[index]["person_id"]) for index in folds]
    for left in range(5):
        for right in range(left + 1, 5):
            assert group_sets[left].isdisjoint(group_sets[right])


def test_compiler_is_deterministic_sparse_and_aggregate_only() -> None:
    _, spec, card, release = _compile_fixture()
    _, _, _, repeated = _compile_fixture()
    assert release.public_payload() == repeated.public_payload()
    assert release.inner_fold_count == 5
    assert release.required_sign_folds == 4
    assert release.min_pair_support == 30
    assert release.min_median_abs_correlation == 0.10
    assert release.correlation_decimals == 2
    assert release.correlation_cap == 0.95
    assert all(len(block.edges) <= len(block.features) - 1 for block in release.blocks)
    assert sum(len(block.edges) for block in release.blocks) > 0
    for block in release.blocks:
        pairs = [edge.undirected_key for edge in block.edges]
        assert len(pairs) == len(set(pairs))
        assert all(edge.fold_sign_agreement >= 0.8 for edge in block.edges)
        assert all(edge.fold_median_abs_correlation >= 0.10 for edge in block.edges)
        assert all(edge.minimum_fold_support >= 30 for edge in block.edges)
        assert all(abs(edge.correlation) <= 0.95 for edge in block.edges)
    payload = json.dumps(release.public_payload())
    assert spec.id_col not in payload
    assert spec.split_group_col not in payload
    assert "numeric_moments" not in payload
    assert card.level == "S4"


def test_transport_is_deterministic_preserves_s4_and_improves_edges() -> None:
    frame, spec, _, release = _compile_fixture()
    rng = np.random.default_rng(77)
    base = frame.drop(columns=[spec.id_col, spec.split_group_col]).copy()
    # Break within-cell dependency without changing any S4-conditioned multiset.
    for _, positions in base.groupby(
        list(release.preservation_cols), dropna=False, sort=True
    ).indices.items():
        positions = np.asarray(positions, dtype=int)
        for feature in spec.numeric_cols:
            values = base.iloc[positions][feature].to_numpy(copy=True)
            finite = np.flatnonzero(pd.notna(values))
            values[finite] = values[finite][rng.permutation(len(finite))]
            base.iloc[positions, base.columns.get_loc(feature)] = values

    before = forest_edge_fidelity(base, release)
    result = deterministic_forest_transport(base, release)
    repeated = deterministic_forest_transport(base, release)
    assert result.frame.equals(repeated.frame)
    assert developer_signature_has_no_rng()
    after = forest_edge_fidelity(result.frame, release)
    assert after["edge_rank_mae"] < before["edge_rank_mae"]
    assert after["edge_direction_agreement"] >= before["edge_direction_agreement"]
    assert result.diagnostics.edge_group_applications > 0

    signature = numeric_stratum_signature(
        base,
        preservation_cols=release.preservation_cols,
        numeric_cols=spec.numeric_cols,
    )
    invariants = invariant_diagnostics(
        base,
        result.frame,
        spec,
        release,
        base_stratum_signature=signature,
    )
    assert invariants["categorical_target_exact"]
    assert invariants["numeric_missing_mask_exact"]
    assert invariants["s4_stratum_numeric_multisets_exact"]


def test_task_signal_roots_are_maximal_with_lexical_tie_break() -> None:
    _, _, _, release = _compile_fixture()
    for block in release.blocks:
        adjacency = {feature: set() for feature in block.features}
        for edge in block.edges:
            adjacency[edge.parent].add(edge.child)
            adjacency[edge.child].add(edge.parent)
        for root in block.roots:
            component = set()
            stack = [root]
            while stack:
                current = stack.pop()
                if current in component:
                    continue
                component.add(current)
                stack.extend(adjacency[current])
            expected = sorted(
                component,
                key=lambda feature: (-release.task_signals.get(feature, 0.0), feature),
            )[0]
            assert root == expected
