from __future__ import annotations

import pandas as pd
import pytest

from summit_la.config import DatasetSpec, DisclosurePolicy
from summit_la.generation.ipf import run_censored_ipf
from summit_la.generation.numeric import ConditionalMomentSampler
from summit_la.summary.card import build_summary_card


@pytest.fixture
def summary_fixture() -> tuple[pd.DataFrame, DatasetSpec, DisclosurePolicy]:
    rows = []
    for target in (0, 1):
        for group_a in ("a0", "a1"):
            for group_b in ("b0", "b1"):
                for repetition in range(3):
                    rows.append(
                        {
                            "target": target,
                            "group_a": group_a,
                            "group_b": group_b,
                            "score": 10.0 + 80.0 * target + repetition,
                        }
                    )
    frame = pd.DataFrame(rows)
    spec = DatasetSpec(
        name="summary_ladder_fixture",
        target_col="target",
        id_col="learner_id",
        categorical_cols=["group_a", "group_b"],
        numeric_cols=["score"],
        protected_cols=["group_a"],
        intersectional_pairs=[("group_a", "group_b")],
    )
    return frame, spec, DisclosurePolicy(min_cell=2)


@pytest.mark.parametrize(
    ("level", "expected_tables", "expected_moment_dims"),
    [
        (
            "S1",
            {"target", "marginal::group_a", "marginal::group_b"},
            {""},
        ),
        (
            "S2",
            {
                "target",
                "marginal::group_a",
                "marginal::group_b",
                "group_outcome::group_a",
                "group_outcome::group_b",
            },
            {""},
        ),
        (
            "S3",
            {
                "target",
                "marginal::group_a",
                "marginal::group_b",
                "group_outcome::group_a",
                "group_outcome::group_b",
            },
            {"", "target"},
        ),
        (
            "S4",
            {
                "target",
                "marginal::group_a",
                "marginal::group_b",
                "group_outcome::group_a",
                "group_outcome::group_b",
                "intersection::group_a::group_b",
            },
            {"", "target"},
        ),
    ],
)
def test_summary_level_release_scopes(
    summary_fixture: tuple[pd.DataFrame, DatasetSpec, DisclosurePolicy],
    level: str,
    expected_tables: set[str],
    expected_moment_dims: set[str],
) -> None:
    frame, spec, policy = summary_fixture

    card, _ = build_summary_card(frame, spec, level=level, policy=policy)

    assert set(card.tables) == expected_tables
    assert {row["group_dims"] for row in card.numeric_moments} == expected_moment_dims
    numeric_report_names = {
        row["name"]
        for row in card.release_report
        if row["release_type"] == "numeric_moment"
    }
    expected_numeric_reports = {"numeric_moments::global"}
    if level in {"S3", "S4"}:
        expected_numeric_reports.add("numeric_moments::target")
    assert numeric_report_names == expected_numeric_reports


@pytest.mark.parametrize(
    ("level", "expected_hierarchy"),
    [
        ("S1", [[]]),
        ("S2", [[]]),
        ("S3", [["target"], []]),
        ("S4", [["target"], []]),
    ],
)
def test_numeric_sampler_conditioning_matches_release_level(
    summary_fixture: tuple[pd.DataFrame, DatasetSpec, DisclosurePolicy],
    level: str,
    expected_hierarchy: list[list[str]],
) -> None:
    frame, spec, policy = summary_fixture
    card, _ = build_summary_card(frame, spec, level=level, policy=policy)

    sampler = ConditionalMomentSampler(card, seed=7, hierarchy_mode="full")

    assert sampler.hierarchy == expected_hierarchy
    zero_moment = sampler._lookup(pd.Series({"target": 0}), "score")
    one_moment = sampler._lookup(pd.Series({"target": 1}), "score")
    assert zero_moment is not None
    assert one_moment is not None
    if level in {"S1", "S2"}:
        assert zero_moment["mean"] == pytest.approx(one_moment["mean"])
    else:
        assert zero_moment["mean"] < one_moment["mean"]


def test_s2_sampler_rejects_injected_conditional_moments(
    summary_fixture: tuple[pd.DataFrame, DatasetSpec, DisclosurePolicy],
) -> None:
    frame, spec, policy = summary_fixture
    s2_card, _ = build_summary_card(frame, spec, level="S2", policy=policy)
    s3_card, _ = build_summary_card(frame, spec, level="S3", policy=policy)
    s2_card.numeric_moments.extend(
        row for row in s3_card.numeric_moments if row["group_dims"] == "target"
    )

    sampler = ConditionalMomentSampler(s2_card, seed=7, hierarchy_mode="full")

    assert sampler.hierarchy == [[]]
    assert sampler._lookup(pd.Series({"target": 0}), "score")["mean"] == pytest.approx(
        sampler._lookup(pd.Series({"target": 1}), "score")["mean"]
    )


def test_censored_ipf_bounds_suppressed_cells() -> None:
    frame = pd.DataFrame(
        [
            *({"target": 0, "group": "common", "score": 1.0} for _ in range(8)),
            {"target": 0, "group": "rare", "score": 1.0},
            *({"target": 1, "group": "common", "score": 2.0} for _ in range(8)),
            *({"target": 1, "group": "rare", "score": 2.0} for _ in range(3)),
        ]
    )
    spec = DatasetSpec(
        name="censored_fixture",
        target_col="target",
        id_col="learner_id",
        categorical_cols=["group"],
        numeric_cols=["score"],
        protected_cols=[],
    )
    policy = DisclosurePolicy(
        min_cell=3,
        coarsen_low_frequency_categories=False,
    )
    card, _ = build_summary_card(frame, spec, level="S2", policy=policy)

    released = card.get_table("group_outcome::group")
    assert not (
        released["group"].eq("rare") & released["target"].eq(0)
    ).any()

    result = run_censored_ipf(card, max_iter=300)
    fitted = result.joint.groupby(["group", "target"])["weight"].sum()
    suppressed_probability = float(fitted.loc[("rare", 0)])

    assert suppressed_probability <= (policy.min_cell - 1) / len(frame) + 1e-6
