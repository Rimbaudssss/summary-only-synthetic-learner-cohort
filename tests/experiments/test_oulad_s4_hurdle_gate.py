from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from oulad_s4_hurdle_gate import (  # noqa: E402
    MIN_CELL,
    PROTOCOL_TAU,
    HurdleCell,
    _canonical_json_bytes,
    _numeric_scalar_count,
    _sample_hurdle_values,
    apply_oulad_numeric_dag,
    card_numeric_coverage_metrics,
    dag_violation_metrics,
    pool_card_moment,
    release_target_hurdles,
)
from summit_la.config import DatasetSpec, DisclosurePolicy  # noqa: E402
from summit_la.evaluation.metrics import numeric_moment_fidelity  # noqa: E402
from summit_la.summary.card import build_summary_card  # noqa: E402


def _minimal_spec() -> DatasetSpec:
    return DatasetSpec(
        name="oulad_week4_test",
        target_col="at_risk",
        id_col="learner_id",
        categorical_cols=["course_id", "gender"],
        numeric_cols=["clicks_week4", "late_rate_week4", "mean_score_week4"],
        protected_cols=["gender"],
        intersectional_pairs=[],
        course_col="course_id",
        split_group_col="person_id",
        week=4,
        positive_label=1,
    )


def _release_frame(n: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(9)
    target = np.arange(n) % 2
    clicks = rng.poisson(4 + 2 * target, size=n).astype(float)
    clicks[np.arange(n) % 4 == 0] = 0.0
    late = rng.beta(2, 5, size=n)
    late[np.arange(n) % 3 == 0] = 0.0
    score = rng.normal(65 + 5 * target, 8, size=n)
    return pd.DataFrame(
        {
            "learner_id": [f"L{i}" for i in range(n)],
            "person_id": [f"P{i}" for i in range(n)],
            "at_risk": target,
            "course_id": np.where(np.arange(n) % 2, "A_1", "B_1"),
            "gender": np.where(np.arange(n) % 3, "F", "M"),
            "clicks_week4": clicks,
            "late_rate_week4": late,
            "mean_score_week4": score,
        }
    )


def _dag_spec() -> DatasetSpec:
    numeric = [
        "clicks_week4",
        "active_days_week4",
        "vle_events_week4",
        "resource_diversity_week4",
        "submitted_count_week4",
        "mean_score_week4",
        "weighted_score_week4",
        "avg_delay_week4",
        "late_rate_week4",
        "assessments_due_week4",
        "missing_assessments_week4",
        "clicks_forumng_week4",
        "clicks_homepage_week4",
        "clicks_oucontent_week4",
        "clicks_resource_week4",
        "clicks_subpage_week4",
        "clicks_url_week4",
    ]
    return DatasetSpec(
        name="oulad_week4_dag_test",
        target_col="at_risk",
        id_col="learner_id",
        categorical_cols=["course_id"],
        numeric_cols=numeric,
        protected_cols=[],
        intersectional_pairs=[],
        course_col="course_id",
        split_group_col="person_id",
        week=4,
        positive_label=1,
    )


def test_target_hurdle_release_is_support_gated_and_aggregate_only():
    frame = _release_frame()
    spec = _minimal_spec()
    card, _ = build_summary_card(
        frame,
        spec,
        level="S4",
        policy=DisclosurePolicy(min_cell=MIN_CELL),
    )
    release = release_target_hurdles(frame, card, spec)
    payload = release.public_payload()
    serialized = _canonical_json_bytes(payload)

    assert payload["released_cell_count"] == 4
    assert {cell["feature"] for cell in payload["cells"]} == {
        "clicks_week4",
        "late_rate_week4",
    }
    assert all(cell["n_positive"] >= MIN_CELL for cell in payload["cells"])
    assert all(cell["n_zero"] == 0 or cell["n_zero"] >= MIN_CELL for cell in payload["cells"])
    assert b"learner_id" not in serialized
    assert b"person_id" not in serialized
    assert _numeric_scalar_count(payload) > 0
    json.loads(serialized)


def test_pooling_is_protocol_fixed_and_shrinks_second_moments():
    target = {
        "n": 1000,
        "n_observed": 900,
        "missing_rate": 0.10,
        "mean": 10.0,
        "std": 2.0,
        "q25": 8.0,
        "q50": 10.0,
        "q75": 12.0,
        "min": 0.0,
        "max": 20.0,
    }
    subgroup = {
        "n": 100,
        "n_observed": 100,
        "missing_rate": 0.0,
        "mean": 20.0,
        "std": 4.0,
        "q25": 16.0,
        "q50": 20.0,
        "q75": 24.0,
        "min": 0.0,
        "max": 40.0,
    }
    pooled = pool_card_moment(target, subgroup, tau=PROTOCOL_TAU)

    assert pooled["pooling_tau"] == 100.0
    assert pooled["pooling_weight"] == 0.5
    assert pooled["mean"] == 15.0
    expected_second = 0.5 * (4.0**2 + 20.0**2) + 0.5 * (2.0**2 + 10.0**2)
    assert np.isclose(pooled["std"], np.sqrt(expected_second - 15.0**2))
    assert target["mean"] < pooled["mean"] < subgroup["mean"]


def test_hurdle_sampler_is_deterministic_nonnegative_and_integer_for_counts():
    cell = HurdleCell(
        feature="clicks_week4",
        target=1,
        n=1000,
        n_observed=1000,
        n_zero=300,
        n_positive=700,
        missing_rate=0.0,
        zero_rate=0.3,
        positive_mean=8.0,
        positive_std=4.0,
        positive_q05=2.0,
        positive_q25=5.0,
        positive_q50=7.0,
        positive_q75=10.0,
        positive_q95=16.0,
    )
    first = _sample_hurdle_values(cell, n=5000, seed=12, kind="count")
    second = _sample_hurdle_values(cell, n=5000, seed=12, kind="count")
    third = _sample_hurdle_values(cell, n=5000, seed=13, kind="count")

    assert np.array_equal(first, second)
    assert not np.array_equal(first, third)
    assert np.all(first >= 0)
    assert np.allclose(first, np.rint(first))
    assert abs(np.mean(first == 0) - cell.zero_rate) < 0.03


def test_numeric_dag_repairs_every_declared_constraint_without_touching_categories():
    spec = _dag_spec()
    frame = pd.DataFrame(
        {
            "synthetic_id": ["S0", "S1", "S2"],
            "course_id": ["A_1", "B_1", "C_1"],
            "at_risk": [0, 1, 1],
            "clicks_week4": [3.2, -2.0, 0.0],
            "active_days_week4": [20.4, 12.0, 4.0],
            "vle_events_week4": [5.0, 0.0, 0.0],
            "resource_diversity_week4": [9.0, 4.0, 2.0],
            "submitted_count_week4": [5.0, -1.0, 0.0],
            "mean_score_week4": [80.0, 60.0, 40.0],
            "weighted_score_week4": [30.0, 10.0, 7.0],
            "avg_delay_week4": [2.0, 3.0, 1.0],
            "late_rate_week4": [1.2, -0.2, 0.8],
            "assessments_due_week4": [2.0, 1.0, 0.0],
            "missing_assessments_week4": [99.0, -3.0, 4.0],
            "clicks_forumng_week4": [8.0, 2.0, 1.0],
            "clicks_homepage_week4": [7.0, 1.0, 1.0],
            "clicks_oucontent_week4": [6.0, 1.0, 1.0],
            "clicks_resource_week4": [5.0, 1.0, 1.0],
            "clicks_subpage_week4": [4.0, 1.0, 1.0],
            "clicks_url_week4": [3.0, 1.0, 1.0],
        }
    )
    repaired = apply_oulad_numeric_dag(frame, spec)
    violations = dag_violation_metrics(repaired, spec)

    assert repaired["synthetic_id"].tolist() == frame["synthetic_id"].tolist()
    assert repaired["course_id"].tolist() == frame["course_id"].tolist()
    assert repaired["at_risk"].tolist() == frame["at_risk"].tolist()
    assert all(value == 0.0 for value in violations.values())
    assert repaired["missing_assessments_week4"].equals(
        repaired["assessments_due_week4"] - repaired["submitted_count_week4"]
    )


def test_cached_numeric_fidelity_matches_production_evaluator_definition():
    frame = _release_frame()
    spec = _minimal_spec()
    card, _ = build_summary_card(
        frame,
        spec,
        level="S4",
        policy=DisclosurePolicy(min_cell=MIN_CELL),
    )
    synthetic = frame.copy()
    synthetic["clicks_week4"] = synthetic["clicks_week4"] * 1.15
    cached = card_numeric_coverage_metrics(synthetic, card)
    production = pd.DataFrame(numeric_moment_fidelity(synthetic, card))
    evaluated = production["evaluation_status"].eq("evaluated")

    assert np.isclose(cached["numeric_moment_coverage_rate"], evaluated.mean())
    assert np.isclose(
        cached["numeric_mean_scaled_error"],
        production.loc[evaluated, "mean_scaled_error"].mean(),
    )
    assert np.isclose(
        cached["numeric_std_abs_error"],
        production.loc[evaluated, "std_abs_error"].mean(),
    )
    assert np.isclose(
        cached["numeric_missing_rate_error"],
        production.loc[evaluated, "missing_rate_error"].mean(),
    )
