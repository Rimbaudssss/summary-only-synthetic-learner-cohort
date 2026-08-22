from __future__ import annotations

import inspect

import pandas as pd
import pytest

from experimental_same_card_numeric import ExistingMomentNumericSampler
from summit_la.config import DatasetSpec
from summit_la.generation.numeric import ConditionalMomentSampler
from summit_la.summary.card import SummaryCard


NUMERIC_COLUMNS = (
    "date_registration",
    "activity_ratio",
    "click_count",
    "assessment_score",
)


def _moment(
    feature: str,
    *,
    dims: str = "",
    n: int = 48,
    n_observed: int = 43,
    mean: float,
    std: float,
    q25: float,
    q50: float,
    q75: float,
    minimum: float,
    maximum: float,
    **keys: object,
) -> dict[str, object]:
    return {
        "feature": feature,
        "group_dims": dims,
        "n": n,
        "n_observed": n_observed,
        "missing_rate": 1.0 - n_observed / n,
        "mean": mean,
        "std": std,
        "q25": q25,
        "q50": q50,
        "q75": q75,
        "min": minimum,
        "max": maximum,
        **keys,
    }


def _feature_moment(feature: str, *, dims: str = "", shift: float = 0.0, **keys: object) -> dict[str, object]:
    if feature == "date_registration":
        return _moment(
            feature,
            dims=dims,
            mean=-80.0 + shift,
            std=32.0,
            q25=-110.0 + shift,
            q50=-78.0 + shift,
            q75=-48.0 + shift,
            minimum=-300.0,
            maximum=20.0,
            **keys,
        )
    if feature == "activity_ratio":
        return _moment(
            feature,
            dims=dims,
            mean=0.32 + shift / 100.0,
            std=0.16,
            q25=0.12,
            q50=0.29,
            q75=0.51,
            minimum=0.0,
            maximum=1.0,
            **keys,
        )
    if feature == "click_count":
        return _moment(
            feature,
            dims=dims,
            mean=15.0 + shift,
            std=6.0,
            q25=8.0 + shift,
            q50=14.0 + shift,
            q75=21.0 + shift,
            minimum=0.0,
            maximum=100.0,
            **keys,
        )
    if feature == "assessment_score":
        return _moment(
            feature,
            dims=dims,
            mean=62.0 + shift,
            std=17.0,
            q25=49.0 + shift,
            q50=64.0 + shift,
            q75=76.0 + shift,
            minimum=0.0,
            maximum=100.0,
            **keys,
        )
    raise AssertionError(feature)


def _fixture() -> tuple[SummaryCard, DatasetSpec, pd.DataFrame]:
    schema = DatasetSpec(
        name="numeric_parity_fixture",
        target_col="at_risk",
        positive_label=1,
        id_col="learner_id",
        categorical_cols=["group"],
        numeric_cols=list(NUMERIC_COLUMNS),
        protected_cols=["group"],
        intersectional_pairs=[],
        split_group_col="learner_id",
    )
    moments: list[dict[str, object]] = []
    for feature in NUMERIC_COLUMNS:
        moments.append(_feature_moment(feature))
        for target in (0, 1):
            moments.append(
                _feature_moment(
                    feature,
                    dims="at_risk",
                    shift=4.0 * target,
                    at_risk=target,
                )
            )
            for group_index, group in enumerate(("A", "B")):
                record = _feature_moment(
                    feature,
                    dims="group|at_risk",
                    shift=3.0 * group_index + 4.0 * target,
                    group=group,
                    at_risk=target,
                )
                record["n"] = 12
                record["n_observed"] = 9 + group_index
                record["missing_rate"] = 1.0 - record["n_observed"] / record["n"]
                moments.append(record)
    card = SummaryCard(
        dataset_name=schema.name,
        level="S4",
        n=48,
        target_col=schema.target_col,
        positive_label=schema.positive_label,
        categorical_cols=list(schema.categorical_cols),
        numeric_cols=list(schema.numeric_cols),
        protected_cols=list(schema.protected_cols),
        intersectional_pairs=[],
        policy={"min_cell": 10},
        categorical_levels={"group": ["A", "B", "C"]},
        numeric_moments=moments,
    )
    frame = pd.DataFrame(
        {
            "group": (["A", "B", "C"] * 16),
            "at_risk": ([0, 1, 1, 0, 1, 0] * 8),
        },
        index=range(100, 148),
    )
    return card, schema, frame


@pytest.mark.parametrize("numeric_seed", [101, 10_101, 20_101])
def test_production_sampler_is_exactly_equal_to_frozen_selected_sampler(numeric_seed: int):
    card, schema, frame = _fixture()
    expected = ExistingMomentNumericSampler(
        card,
        schema,
        numeric_seed,
        shrinkage=False,
        stratified_quantiles=True,
    ).generate(frame)
    actual = ConditionalMomentSampler(
        card,
        seed=numeric_seed,
        hierarchy_mode="full",
    ).generate(frame)

    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert actual["date_registration"].min() < -1.0
    assert actual["activity_ratio"].dropna().between(0.0, 1.0).all()
    assert actual["click_count"].dropna().mod(1).eq(0).all()


@pytest.mark.parametrize("level", ["S1", "S2", "S3"])
def test_lower_release_levels_cannot_consume_accidental_conditional_moments(level: str):
    card, schema, frame = _fixture()
    card.level = level
    global_only = SummaryCard.from_dict(card.to_dict())
    global_only.numeric_moments = [
        moment
        for moment in global_only.numeric_moments
        if str(moment.get("group_dims", "")) == ""
    ]
    expected = ExistingMomentNumericSampler(
        global_only,
        schema,
        101,
        shrinkage=False,
        stratified_quantiles=True,
    ).generate(frame)
    actual = ConditionalMomentSampler(card, seed=101, hierarchy_mode="full").generate(frame)

    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_production_sampler_has_card_only_inputs_and_no_experimental_dependency():
    parameters = tuple(inspect.signature(ConditionalMomentSampler.__init__).parameters)
    assert parameters == ("self", "card", "seed", "hierarchy_mode")
    module = inspect.getmodule(ConditionalMomentSampler)
    assert module is not None
    source = inspect.getsource(module)
    assert "experimental_same_card_numeric" not in source
    assert "tests." not in source

