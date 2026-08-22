from __future__ import annotations

import json

import pandas as pd
import pytest

from summit_la.config import DatasetSpec, DisclosurePolicy
from summit_la.summary.card import SummaryCard, build_summary_card
from experiments.factorized_ipf import (
    FactorizedSummitGenerator,
    fit_factorized_ipf,
    functional_dependency_violation_rate,
    public_schema_fds,
)


def _fixture() -> tuple[pd.DataFrame, DatasetSpec]:
    rows = []
    courses = [("AAA_2013J", "AAA", "2013J"), ("BBB_2014B", "BBB", "2014B")]
    for index in range(120):
        course, module, presentation = courses[index % 2]
        target = int((index % 5) < (3 if course.startswith("BBB") else 1))
        rows.append(
            {
                "learner_id": f"L{index}",
                "course_id": course,
                "code_module": module,
                "code_presentation": presentation,
                "gender": "F" if index % 3 else "M",
                "age_band": "young" if index % 4 else "old",
                "at_risk": target,
                "clicks_week4": float(index % 13),
            }
        )
    spec = DatasetSpec(
        name="oulad_week4",
        target_col="at_risk",
        id_col="learner_id",
        categorical_cols=[
            "course_id",
            "code_module",
            "code_presentation",
            "gender",
            "age_band",
        ],
        numeric_cols=["clicks_week4"],
        protected_cols=["gender", "age_band"],
        intersectional_pairs=[("gender", "age_band")],
        course_col="course_id",
        week=4,
        positive_label=1,
    )
    return pd.DataFrame(rows), spec


def _public_card() -> tuple[SummaryCard, DatasetSpec]:
    frame, spec = _fixture()
    card, _ = build_summary_card(
        frame,
        spec,
        level="S4",
        policy=DisclosurePolicy(min_cell=5, coarsen_low_frequency_categories=False),
    )
    # Exercise the public boundary: evaluator-only attributes cannot cross this round trip.
    return SummaryCard.from_dict(json.loads(json.dumps(card.to_dict()))), spec


def test_factorized_generator_is_deterministic_and_fd_valid() -> None:
    card, _ = _public_card()
    first = FactorizedSummitGenerator(card, seed=7).generate()
    second = FactorizedSummitGenerator(card, seed=7).generate()
    pd.testing.assert_frame_equal(first, second)
    assert functional_dependency_violation_rate(first, public_schema_fds(card)) == 0.0


def test_factorized_state_space_uses_fd_and_components() -> None:
    card, _ = _public_card()
    result = fit_factorized_ipf(card)
    # course: 2 roots x 2 targets; gender-age: 2 x 2 x 2 targets.
    assert result.total_state_count == 12
    assert result.max_probability_residual < 1e-7


def test_factorized_state_budget_is_hard() -> None:
    card, _ = _public_card()
    with pytest.raises(ValueError, match="state budget exceeded"):
        fit_factorized_ipf(card, max_states=11)


def test_factorized_protocol_is_semantically_order_invariant() -> None:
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

    expected = FactorizedSummitGenerator(card, seed=13).generate()
    observed = FactorizedSummitGenerator(reordered, seed=13).generate()
    # The isolated categorical protocol is canonical.  The unchanged production
    # numeric sampler still uses protected-column hierarchy order by design.
    comparable = sorted(set(card.categorical_cols + [card.target_col]))
    pd.testing.assert_frame_equal(expected[comparable], observed[comparable])
