from __future__ import annotations

import json

import pandas as pd
import pytest

from experiments.same_card_controlled_levels import (
    CONTROLLED_IPF_MODE,
    S1_FALLBACK_MODE,
    LevelBoundFit,
    generate_controlled_categorical_skeleton,
    validate_level_release_scope,
)
from experiments.same_card_controlled_ipf import released_count_errors
from summit_la.config import DisclosurePolicy
from summit_la.summary.card import SummaryCard, build_summary_card
from test_factorized_ipf_experiment import _fixture


def _card(level: str) -> SummaryCard:
    frame, spec = _fixture()
    card, _ = build_summary_card(
        frame,
        spec,
        level=level,
        policy=DisclosurePolicy(
            min_cell=5,
            coarsen_low_frequency_categories=False,
        ),
    )
    return SummaryCard.from_dict(json.loads(json.dumps(card.to_dict())))


@pytest.mark.parametrize("level", ["S1", "S2", "S3", "S4"])
def test_level_adaptive_sampler_is_deterministic_and_exact(level: str) -> None:
    card = _card(level)
    first = generate_controlled_categorical_skeleton(card, seed=17)
    second = generate_controlled_categorical_skeleton(
        card, seed=17, fit=first.fit
    )
    pd.testing.assert_frame_equal(first.frame, second.frame)
    assert released_count_errors(first.frame, card)["error"].abs().max() == 0
    assert first.diagnostics["released_count_residual_max_before_numeric"] == 0
    assert first.diagnostics["source_card_bytes_unchanged"] is True
    if level == "S1":
        assert first.fit is None
        assert first.diagnostics["controlled_fallback_mode"] == S1_FALLBACK_MODE
        assert first.diagnostics["s1_conditional_table_count"] == 0
    else:
        assert isinstance(first.fit, LevelBoundFit)
        assert first.diagnostics["controlled_fallback_mode"] == CONTROLLED_IPF_MODE


def test_level_namespace_preflight_fails_closed_on_richer_tables() -> None:
    s1 = _card("S1")
    richer = _card("S2")
    name = "group_outcome::gender"
    s1.tables[name] = richer.tables[name]
    with pytest.raises(ValueError, match="table namespace mismatch"):
        validate_level_release_scope(s1)

    s2 = _card("S2")
    richer = _card("S3")
    name = "intersection::gender::age_band"
    s2.tables[name] = richer.tables[name]
    with pytest.raises(ValueError, match="table namespace mismatch"):
        validate_level_release_scope(s2)


def test_s1_through_s3_reject_conditional_numeric_moments() -> None:
    for level in ("S1", "S2", "S3"):
        card = _card(level)
        global_record = dict(card.numeric_moments[0])
        global_record["group_dims"] = card.target_col
        global_record[card.target_col] = 0
        card.numeric_moments.append(global_record)
        with pytest.raises(ValueError, match="illegal numeric conditioning dims"):
            validate_level_release_scope(card)


def test_cached_fit_is_bound_to_exact_card_level_and_budget() -> None:
    s2 = _card("S2")
    generated = generate_controlled_categorical_skeleton(s2, seed=3)
    assert isinstance(generated.fit, LevelBoundFit)
    with pytest.raises(ValueError, match="not bound"):
        generate_controlled_categorical_skeleton(
            _card("S3"), seed=4, fit=generated.fit
        )
    with pytest.raises(TypeError, match="LevelBoundFit"):
        generate_controlled_categorical_skeleton(
            s2, seed=4, fit=generated.fit.fit  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="not bound"):
        generate_controlled_categorical_skeleton(
            s2, seed=4, max_cells=199_999, fit=generated.fit
        )
    generated.fit.fit.states.loc[0, "weight"] += 0.01
    with pytest.raises(ValueError, match="not bound"):
        generate_controlled_categorical_skeleton(
            s2, seed=4, fit=generated.fit
        )


def test_fully_suppressed_node_table_is_anonymous_not_all_zero() -> None:
    card = _card("S2")
    card.tables["marginal::age_band"].counts = []
    card.tables["group_outcome::age_band"].counts = []
    generated = generate_controlled_categorical_skeleton(card, seed=23)
    assert set(generated.frame["age_band"]) == set(card.categorical_levels["age_band"])
    assert generated.diagnostics["released_count_residual_max_before_numeric"] == 0
    assert set(generated.diagnostics["derived_anonymous_table_names"]) == {
        "marginal::age_band",
        "group_outcome::age_band",
    }


def test_fully_suppressed_intersection_locally_degrades_to_s2() -> None:
    card = _card("S3")
    name = "intersection::gender::age_band"
    card.tables[name].counts = []
    generated = generate_controlled_categorical_skeleton(card, seed=29)
    assert name in generated.diagnostics["empty_table_names"]
    assert name not in generated.diagnostics["controlled_used_table_names"]
    assert generated.diagnostics["released_count_residual_max_before_numeric"] == 0


def test_empty_or_partial_target_table_fails_closed() -> None:
    empty = _card("S1")
    empty.tables["target"].counts = []
    with pytest.raises(ValueError, match="target table is empty"):
        generate_controlled_categorical_skeleton(empty, seed=1)

    partial = _card("S2")
    partial.tables["target"].counts = partial.tables["target"].counts[:1]
    with pytest.raises(ValueError, match="complete target table"):
        generate_controlled_categorical_skeleton(partial, seed=1)


def test_malformed_records_and_cycle_are_rejected_before_fit() -> None:
    malformed = _card("S2")
    malformed.tables["marginal::gender"].counts[0]["unexpected"] = 1
    with pytest.raises(ValueError, match="record schema mismatch"):
        validate_level_release_scope(malformed)

    cyclic = _card("S3")
    cyclic.intersectional_pairs.extend(
        [("age_band", "course_id"), ("course_id", "gender")]
    )
    # Add correctly named/dimensioned placeholders so the graph check, rather
    # than namespace completeness, is the reason for rejection.
    for left, right in cyclic.intersectional_pairs[-2:]:
        name = f"intersection::{left}::{right}"
        cyclic.tables[name] = type(next(iter(cyclic.tables.values())))(
            name=name,
            dims=[left, right, cyclic.target_col],
            counts=[],
            report={},
        )
    with pytest.raises(ValueError, match="acyclic forest"):
        validate_level_release_scope(cyclic)
