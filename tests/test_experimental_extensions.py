from __future__ import annotations

import inspect
from itertools import product

import numpy as np
import pandas as pd
import pytest

from experimental_extensions import (
    GLOBAL_BLOCK,
    cumulative_to_increments,
    demo_frame,
    demo_spec,
    generate_ipf_rank_synthetic,
    increments_to_cumulative,
    inject_released_rank_structure,
    monotonic_violation_rate,
    release_rank_structure,
    released_rank_mae,
    run_bounded_ipf_protocol,
    sample_bounded_ipf_protocol,
    select_bounded_ipf_protocol,
)
from summit_la.config import DisclosurePolicy
from summit_la.generation.baselines import SummitLAGenerator
from summit_la.summary.card import ReleasedTable, SummaryCard, build_summary_card


NUMERIC = ["feature_a", "feature_b", "feature_c"]


def _independent_within_target(frame: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = frame.copy()
    for _, indices in out.groupby("target", sort=True).groups.items():
        positions = out.index.get_indexer(indices)
        for col in NUMERIC:
            out.iloc[positions, out.columns.get_loc(col)] = rng.permutation(
                out.iloc[positions][col].to_numpy()
            )
    return out


def test_release_is_aggregate_only_and_suppresses_small_groups():
    frame = demo_frame(800, seed=4)
    frame.loc[:4, "target"] = 2
    release = release_rank_structure(
        frame, NUMERIC, group_col="target", min_pair_count=20
    )

    payload = release.public_payload()
    assert set(payload) == {
        "numeric_cols",
        "group_col",
        "min_pair_count",
        "correlations",
        "group_counts",
    }
    assert GLOBAL_BLOCK in payload["correlations"]
    assert "int:2" not in payload["correlations"]
    assert all(np.asarray(matrix).shape == (3, 3) for matrix in release.correlations.values())
    assert "training_frame" not in release.__dict__


def test_rank_injection_preserves_marginals_and_improves_released_rank_error():
    reference = demo_frame(2_000, seed=8)
    independent = _independent_within_target(reference, seed=91)
    release = release_rank_structure(
        reference, NUMERIC, group_col="target", min_pair_count=30
    )

    before = released_rank_mae(independent, release)
    injected = inject_released_rank_structure(independent, release, seed=17)
    after = released_rank_mae(injected, release)

    assert after < 0.10
    assert after < before * 0.25
    for target in (0, 1):
        original_group = independent.loc[independent["target"].eq(target)]
        injected_group = injected.loc[injected["target"].eq(target)]
        for col in NUMERIC:
            np.testing.assert_allclose(
                np.sort(original_group[col].to_numpy()),
                np.sort(injected_group[col].to_numpy()),
            )
    repeated = inject_released_rank_structure(independent, release, seed=17)
    pd.testing.assert_frame_equal(injected, repeated)


def test_ipf_rank_protocol_changes_only_numeric_pairing():
    training = demo_frame(1_000, seed=12)
    spec = demo_spec()
    card, _ = build_summary_card(
        training,
        spec,
        level="S4",
        policy=DisclosurePolicy(
            min_cell=10,
            coarsen_low_frequency_categories=False,
        ),
    )
    release = release_rank_structure(
        training, NUMERIC, group_col="target", min_pair_count=20
    )

    base = SummitLAGenerator(card, seed=3).generate(n=2_000)
    structured = generate_ipf_rank_synthetic(card, release, n=2_000, seed=3)

    pd.testing.assert_frame_equal(
        base[["synthetic_id", "target", "group"]],
        structured[["synthetic_id", "target", "group"]],
    )
    for target in (0, 1):
        base_group = base.loc[base["target"].eq(target)]
        structured_group = structured.loc[structured["target"].eq(target)]
        for col in NUMERIC:
            np.testing.assert_allclose(
                np.sort(base_group[col].dropna().to_numpy()),
                np.sort(structured_group[col].dropna().to_numpy()),
            )
    assert released_rank_mae(structured, release) < released_rank_mae(base, release)
    assert "training_frame" not in inspect.signature(generate_ipf_rank_synthetic).parameters


def test_increment_parameterization_guarantees_temporal_monotonicity():
    cumulative = pd.DataFrame(
        {
            "clicks_w4": [2.0, 0.0, 5.0],
            "clicks_w8": [7.0, 3.0, 5.0],
            "clicks_w12": [9.0, 9.0, 12.0],
        }
    )
    cumulative_cols = ["clicks_w4", "clicks_w8", "clicks_w12"]
    increment_cols = ["clicks_0_4", "clicks_4_8", "clicks_8_12"]

    increments = cumulative_to_increments(
        cumulative, cumulative_cols, increment_cols=increment_cols
    )
    restored = increments_to_cumulative(
        increments, increment_cols, cumulative_cols=cumulative_cols
    )
    pd.testing.assert_frame_equal(restored, cumulative)
    assert monotonic_violation_rate(restored, cumulative_cols) == 0.0

    sampled = increments.copy()
    sampled.loc[0, "clicks_4_8"] = -100.0
    repaired = increments_to_cumulative(
        sampled, increment_cols, cumulative_cols=cumulative_cols
    )
    assert monotonic_violation_rate(repaired, cumulative_cols) == 0.0


def test_decreasing_source_trajectory_is_rejected():
    invalid = pd.DataFrame({"w4": [4.0], "w8": [3.0], "w12": [8.0]})
    with np.testing.assert_raises_regex(ValueError, "decreasing trajectory"):
        cumulative_to_increments(invalid, ["w4", "w8", "w12"])


def _semantic_protocol_card() -> SummaryCard:
    rows = []
    for target, protected, region, segment, course, other in product(
        [0, 1], ["p0", "p1"], ["r0", "r1"], ["s0", "s1"],
        ["c0", "c1", "c2"], ["o0", "o1", "o2", "o3"]
    ):
        rows.append(
            {
                "learner_id": f"L{len(rows):04d}",
                "target": target,
                "protected": protected,
                "region": region,
                "segment": segment,
                "course_id": course,
                "other": other,
            }
        )
    frame = pd.DataFrame(rows)
    from summit_la.config import DatasetSpec

    spec = DatasetSpec(
        name="bounded_ipf_semantics",
        target_col="target",
        id_col="learner_id",
        categorical_cols=["other", "course_id", "segment", "protected", "region"],
        numeric_cols=[],
        protected_cols=["protected"],
        intersectional_pairs=[("segment", "region")],
        positive_label=1,
    )
    card, _ = build_summary_card(
        frame,
        spec,
        level="S3",
        policy=DisclosurePolicy(
            min_cell=1,
            coarsen_low_frequency_categories=False,
        ),
    )
    return card


def _semantically_reordered_card(card: SummaryCard) -> SummaryCard:
    payload = card.to_dict()
    payload["categorical_cols"] = list(reversed(payload["categorical_cols"]))
    payload["protected_cols"] = list(reversed(payload["protected_cols"]))
    payload["intersectional_pairs"] = [
        list(reversed(pair)) for pair in reversed(payload["intersectional_pairs"])
    ]
    payload["categorical_levels"] = {
        key: list(reversed(values))
        for key, values in reversed(list(payload["categorical_levels"].items()))
    }
    payload["tables"] = {
        key: {**value, "counts": list(reversed(value["counts"]))}
        for key, value in reversed(list(payload["tables"].items()))
    }
    return SummaryCard.from_dict(payload)


def test_bounded_ipf_is_invariant_to_semantic_reordering():
    card_a = _semantic_protocol_card()
    card_b = _semantically_reordered_card(card_a)
    result_a = run_bounded_ipf_protocol(card_a, max_cells=50)
    result_b = run_bounded_ipf_protocol(card_b, max_cells=50)

    assert result_a.selection.selected_cols == result_b.selection.selected_cols
    assert result_a.selection.actual_grid_cells == 48
    assert result_b.selection.actual_grid_cells == 48
    assert result_a.canonical_constraints == result_b.canonical_constraints
    pd.testing.assert_frame_equal(result_a.joint, result_b.joint)
    pd.testing.assert_frame_equal(
        sample_bounded_ipf_protocol(result_a, n=500, seed=19),
        sample_bounded_ipf_protocol(result_b, n=500, seed=19),
    )


def _minimal_card(
    categorical_levels: dict[str, list[str]],
    *,
    protected_cols: list[str] | None = None,
    empty_target: bool = False,
) -> SummaryCard:
    target_counts = [] if empty_target else [
        {"target": 0, "count": 50},
        {"target": 1, "count": 50},
    ]
    return SummaryCard(
        dataset_name="hard_budget_fixture",
        level="S3",
        n=100,
        target_col="target",
        positive_label=1,
        categorical_cols=list(categorical_levels),
        numeric_cols=[],
        protected_cols=list(protected_cols or []),
        intersectional_pairs=[],
        policy={},
        categorical_levels=categorical_levels,
        tables={
            "target": ReleasedTable(
                name="target", dims=["target"], counts=target_counts, report={}
            )
        },
    )


@pytest.mark.parametrize(
    ("card", "budget", "expected_cols", "expected_cells"),
    [
        (_minimal_card({"course_id": ["a", "b", "c"]}), 6, ("course_id",), 6),
        (_minimal_card({"course_id": ["a", "b", "c"]}), 5, (), 2),
        (
            _minimal_card({"huge": [str(i) for i in range(10)], "small": ["a", "b"]}),
            5,
            ("small",),
            4,
        ),
        (_minimal_card({"dup": ["a", "a", "b"]}), 4, ("dup",), 4),
        (_minimal_card({}, empty_target=True), 2, (), 2),
    ],
)
def test_bounded_ipf_never_exceeds_hard_max_cells(
    card: SummaryCard,
    budget: int,
    expected_cols: tuple[str, ...],
    expected_cells: int,
):
    selection = select_bounded_ipf_protocol(card, max_cells=budget)
    assert selection.selected_cols == expected_cols
    assert selection.actual_grid_cells == expected_cells
    assert selection.actual_grid_cells <= budget
    result = run_bounded_ipf_protocol(card, max_cells=budget)
    assert len(result.joint) == expected_cells


def test_required_scope_over_budget_is_an_explicit_failure():
    card = _minimal_card(
        {"protected": ["a", "b", "c"]}, protected_cols=["protected"]
    )
    with pytest.raises(ValueError, match=r"required_cells=6 exceeds max_cells=5"):
        select_bounded_ipf_protocol(card, max_cells=5)


def test_explicit_empty_joint_scope_means_target_only_without_fallback():
    card = _minimal_card({"huge": [str(i) for i in range(100)]})
    result = run_bounded_ipf_protocol(card, max_cells=2, joint_cols=[])
    assert result.selection.selected_cols == ()
    assert result.selection.actual_grid_cells == 2
    assert list(result.joint.columns) == ["target", "weight"]
    assert result.joint["target"].tolist() == [0, 1]
