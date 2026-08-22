from __future__ import annotations

import numpy as np
import pandas as pd

from summit_la.generation.numeric import (
    NUMERIC_FEATURE_TYPING,
    NUMERIC_MISSINGNESS,
    NUMERIC_SAMPLING,
    ConditionalMomentSampler,
    _feature_type,
    _sample_values,
)
from summit_la.summary.card import SummaryCard


class _RecordingGenerator:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def negative_binomial(self, shape, probability, size):
        self.calls.append("negative_binomial")
        return np.full(size, 2.0)

    def poisson(self, mean, size):
        self.calls.append("poisson")
        return np.full(size, 3.0)


def _count_moment(std: float) -> dict[str, float]:
    return {"mean": 10.0, "std": std, "min": 0.0, "max": 100.0}


def test_numeric_semantics_use_tokens_bounds_and_variance() -> None:
    assert _feature_type(
        "date_registration", {"min": -300.0, "max": 20.0}
    ) == "continuous"
    assert _feature_type("activity_ratio", {"min": 0.0, "max": 1.0}) == "rate"
    assert _feature_type(
        "activity_ratio", {"min": -1.0, "max": 100.0}
    ) == "continuous"
    assert _feature_type("click_count", {"min": 0.0, "max": 100.0}) == "count"
    assert _feature_type("assessment_score", {"min": 0.0, "max": 100.0}) == "score"

    overdispersed = _RecordingGenerator()
    _sample_values(overdispersed, _count_moment(std=4.0), "click_count", 5)
    assert overdispersed.calls == ["negative_binomial"]

    underdispersed = _RecordingGenerator()
    _sample_values(underdispersed, _count_moment(std=3.0), "click_count", 5)
    assert underdispersed.calls == ["poisson"]


def _moment(target: int) -> dict[str, float | int | str]:
    return {
        "feature": "signal",
        "group_dims": "target",
        "target": target,
        "n": 10,
        "n_observed": 7,
        "missing_rate": 0.3,
        "mean": 20.0 + target,
        "std": 4.0,
        "q25": 17.0 + target,
        "q50": 20.0 + target,
        "q75": 23.0 + target,
        "min": 10.0,
        "max": 30.0,
    }


def _card() -> SummaryCard:
    return SummaryCard(
        dataset_name="numeric_sampling",
        level="S4",
        n=20,
        target_col="target",
        positive_label=1,
        categorical_cols=[],
        numeric_cols=["signal"],
        protected_cols=[],
        intersectional_pairs=[],
        policy={},
        categorical_levels={},
        numeric_moments=[_moment(0), _moment(1)],
    )


def test_exact_missing_allocation_and_named_seed_permute_fixed_values() -> None:
    frame = pd.DataFrame({"target": [0] * 11 + [1] * 9}, index=range(50, 70))
    first = ConditionalMomentSampler(_card(), seed=101).generate(frame)
    second = ConditionalMomentSampler(_card(), seed=202).generate(frame)

    assert first.index.equals(pd.RangeIndex(len(first)))
    assert first.groupby("target")["signal"].apply(lambda values: values.isna().sum()).to_dict() == {
        0: 3,
        1: 3,
    }
    for target in (0, 1):
        first_values = np.sort(first.loc[first["target"].eq(target), "signal"].dropna())
        second_values = np.sort(second.loc[second["target"].eq(target), "signal"].dropna())
        np.testing.assert_array_equal(first_values, second_values)
    assert not first["signal"].equals(second["signal"])


def test_numeric_provenance_names_are_stable_and_unversioned() -> None:
    assert NUMERIC_SAMPLING == "stratified_released_quantiles"
    assert NUMERIC_FEATURE_TYPING == "token_and_released_bounds"
    assert NUMERIC_MISSINGNESS == "largest_remainder_exact"
    assert all(
        "version" not in value.lower()
        for value in (NUMERIC_SAMPLING, NUMERIC_FEATURE_TYPING, NUMERIC_MISSINGNESS)
    )
