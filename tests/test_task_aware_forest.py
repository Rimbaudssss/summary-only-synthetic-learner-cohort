from __future__ import annotations

import pandas as pd
import pytest

from experiments.factorized_ipf import (
    functional_dependency_violation_rate,
    public_schema_fds,
)
from experiments.task_aware_forest import (
    ForestEdgeCandidate,
    _integral_transport,
    compile_dependency_forest,
    sample_dependency_forest,
    selected_edge_count_errors,
)
from test_factorized_ipf_experiment import _fixture, _public_card


def _candidate(left: str, right: str, *, score: float = 1.0) -> ForestEdgeCandidate:
    frame, spec = _fixture()
    counts = (
        frame.groupby([left, right, spec.target_col], dropna=False)
        .size()
        .rename("count")
        .reset_index()
    )
    # One course/gender/positive cell has n=4.  Its omission explicitly tests
    # anonymous-complement transport rather than treating suppression as zero.
    released = counts.loc[counts["count"] >= 5].reset_index(drop=True)
    return ForestEdgeCandidate(left, right, released, score=score)


def test_sparse_edge_completion_exact_margins_determinism_and_fd() -> None:
    card, _ = _public_card()
    forest = compile_dependency_forest(
        card,
        [_candidate("gender", "course_id")],
        budget_cells=7,
    )
    first = sample_dependency_forest(card, forest, seed=11)
    second = sample_dependency_forest(card, forest, seed=11)
    pd.testing.assert_frame_equal(first, second)
    assert selected_edge_count_errors(first, card, forest)["error"].abs().max() == 0
    assert functional_dependency_violation_rate(first, public_schema_fds(card)) == 0.0

    for node in ("course_id", "gender"):
        expected = card.get_table(f"group_outcome::{node}").sort_values(
            [node, card.target_col]
        )
        observed = (
            first.groupby([node, card.target_col])
            .size()
            .rename("count")
            .reset_index()
            .sort_values([node, card.target_col])
        )
        pd.testing.assert_frame_equal(
            expected.reset_index(drop=True), observed.reset_index(drop=True)
        )


def test_selection_is_order_invariant_acyclic_and_budget_bounded() -> None:
    card, _ = _public_card()
    candidates = [
        _candidate("course_id", "gender", score=3.0),
        _candidate("gender", "age_band", score=2.0),
        _candidate("course_id", "age_band", score=1.0),
    ]
    first = compile_dependency_forest(card, candidates, budget_cells=30)
    second = compile_dependency_forest(card, list(reversed(candidates)), budget_cells=30)
    assert first.manifest.digest == second.manifest.digest
    assert first.manifest.selected_edge_names == second.manifest.selected_edge_names
    assert len(first.edges) == 2
    assert first.manifest.used_budget_cells <= first.manifest.budget_cells
    assert any(decision.reason == "cycle" for decision in first.manifest.decisions)


def test_hard_budget_rejects_mandatory_edge() -> None:
    card, _ = _public_card()
    candidate = _candidate("course_id", "gender")
    candidate.mandatory = True
    with pytest.raises(ValueError, match="exceed budget"):
        compile_dependency_forest(card, [candidate], budget_cells=6)


def test_sparse_integral_transport_fallback_is_exact_and_deterministic() -> None:
    rows = pd.Series([8, 7, 5]).to_numpy()
    cols = pd.Series([6, 9, 5]).to_numpy()
    allowed = pd.DataFrame(
        [[1, 1, 0], [0, 1, 1], [1, 0, 1]], dtype=bool
    ).to_numpy()
    first = _integral_transport(rows, cols, allowed)
    second = _integral_transport(rows, cols, allowed)
    assert (first == second).all()
    assert (first.sum(axis=1) == rows).all()
    assert (first.sum(axis=0) == cols).all()
    assert (first[~allowed] == 0).all()


def test_optional_edge_is_dropped_by_implicit_state_budget() -> None:
    card, _ = _public_card()
    base = _candidate("gender", "age_band", score=0.0)
    base.mandatory = True
    base.incremental_cost = 0
    empty = compile_dependency_forest(card, [base], budget_cells=100)
    forest = compile_dependency_forest(
        card,
        [base, _candidate("course_id", "gender", score=3.0)],
        budget_cells=100,
        max_states=empty.manifest.implicit_state_count,
    )
    assert len(forest.edges) == 1
    assert forest.manifest.decisions[1].reason == "state_budget"
    assert forest.manifest.implicit_state_count <= forest.manifest.max_states


def test_base_support_also_obeys_state_budget() -> None:
    card, _ = _public_card()
    unbounded = compile_dependency_forest(card, [], budget_cells=0)
    with pytest.raises(ValueError, match="base forest exceeds state budget"):
        compile_dependency_forest(
            card,
            [],
            budget_cells=0,
            max_states=unbounded.manifest.implicit_state_count - 1,
        )
