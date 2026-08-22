from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest

from experiments.factorized_ipf import public_schema_fds
from experiments.same_card_controlled_ipf import (
    SameCardControlledGenerator,
    _complete_node_target_matrix,
    canonical_joint_columns,
    canonical_target_counts,
    fit_canonical_ipf,
    functional_dependency_violation_rate,
    released_count_errors,
)
from summit_la.summary.card import SummaryCard
from test_factorized_ipf_experiment import _public_card


def _hash(card: SummaryCard) -> str:
    encoded = json.dumps(
        card.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def test_canonical_selection_is_semantic_and_hard_bounded() -> None:
    card, _ = _public_card()
    reordered = SummaryCard.from_dict(card.to_dict())
    reordered.categorical_cols = list(reversed(reordered.categorical_cols))
    reordered.protected_cols = list(reversed(reordered.protected_cols))
    reordered.intersectional_pairs = [
        tuple(reversed(pair)) for pair in reversed(reordered.intersectional_pairs)
    ]
    reordered.categorical_levels = {
        key: list(reversed(values))
        for key, values in reversed(list(reordered.categorical_levels.items()))
    }
    reordered.tables = dict(reversed(list(reordered.tables.items())))
    assert canonical_joint_columns(card) == canonical_joint_columns(reordered)
    assert canonical_joint_columns(card, max_cells=1) == ()
    with pytest.raises(ValueError, match="positive"):
        canonical_joint_columns(card, max_cells=0)


def test_fit_and_generation_are_deterministic_without_mutating_card() -> None:
    card, _ = _public_card()
    before = _hash(card)
    fit = fit_canonical_ipf(card)
    first_generator = SameCardControlledGenerator(card, fit=fit, seed=17)
    second_generator = SameCardControlledGenerator(card, fit=fit, seed=17)
    first = first_generator.generate()
    second = second_generator.generate()
    pd.testing.assert_frame_equal(first, second)
    assert _hash(card) == before
    assert fit.max_probability_residual < 1e-8
    assert len(fit.states) <= fit.max_cells


def test_controlled_arm_matches_all_released_counts_and_target() -> None:
    card, _ = _public_card()
    synthetic = SameCardControlledGenerator(card, seed=3).generate()
    assert released_count_errors(synthetic, card)["error"].abs().max() == 0
    assert synthetic[card.target_col].value_counts().sort_index().to_dict() == canonical_target_counts(card)


def test_fd_repair_is_a_separate_arm_and_keeps_released_margins() -> None:
    card, _ = _public_card()
    fit = fit_canonical_ipf(card)
    base = SameCardControlledGenerator(card, fit=fit, seed=5)
    repaired = SameCardControlledGenerator(
        card,
        fit=fit,
        seed=5,
        repair_fds=True,
        schema_name="oulad",
    )
    base_frame = base.generate()
    repaired_frame = repaired.generate()
    dependencies = public_schema_fds(card, schema_name="oulad")
    assert functional_dependency_violation_rate(base_frame, dependencies) > 0
    assert functional_dependency_violation_rate(repaired_frame, dependencies) == 0
    assert released_count_errors(repaired_frame, card)["error"].abs().max() == 0
    assert base.last_diagnostics["fd_repair_row_change_rate"] == 0
    assert repaired.last_diagnostics["fd_repair_row_change_rate"] > 0


def test_suppressed_edge_cell_remains_anonymous_complement_not_zero() -> None:
    card, _ = _public_card()
    name = "intersection::gender::age_band"
    released = card.tables[name]
    removed = released.counts.pop(0)
    # The omitted count is not passed separately.  Public node-by-target margins
    # alone identify only the anonymous complement total.
    round_tripped = SummaryCard.from_dict(json.loads(json.dumps(card.to_dict())))
    synthetic = SameCardControlledGenerator(round_tripped, seed=9).generate()
    mask = pd.Series(True, index=synthetic.index)
    for dim in released.dims:
        expected = removed[dim]
        if dim == card.target_col:
            mask &= synthetic[dim].astype(int).eq(int(expected))
        else:
            mask &= synthetic[dim].astype(str).eq(str(expected))
    assert int(mask.sum()) > 0
    assert released_count_errors(synthetic, round_tripped)["error"].abs().max() == 0


def test_node_target_complement_preserves_released_marginal_totals() -> None:
    card, _ = _public_card()
    released = card.tables["group_outcome::age_band"]
    released.counts = [
        record for record in released.counts if int(record[card.target_col]) != 0
    ]
    round_tripped = SummaryCard.from_dict(json.loads(json.dumps(card.to_dict())))

    levels, targets, completed = _complete_node_target_matrix(
        round_tripped, "age_band"
    )
    marginal = round_tripped.get_table("marginal::age_band").set_index(
        "age_band"
    )["count"]
    target = round_tripped.get_table("target").set_index(card.target_col)["count"]
    assert dict(zip(levels, completed.sum(axis=1))) == marginal.astype(int).to_dict()
    assert dict(zip(targets, completed.sum(axis=0))) == target.astype(int).to_dict()

    synthetic = SameCardControlledGenerator(round_tripped, seed=21).generate()
    assert released_count_errors(synthetic, round_tripped)["error"].abs().max() == 0
