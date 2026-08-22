from __future__ import annotations

import inspect

import numpy as np
import pandas as pd

from experimental_same_card_numeric import (
    GENERATOR_CLASSES,
    MOMENT_FIELD_ALLOWLIST,
    PROJECTION_MOMENT_FIELDS,
    ExistingMomentNumericSampler,
    ShrunkStratifiedCardOnlyGenerator,
    canonical_sha256,
    classification_mismatches,
    corrected_parametric_family,
    generator_constructor_has_only_parity_inputs,
    hierarchy_shadowing_diagnostics,
    json_roundtrip_card,
    json_roundtrip_schema,
    numeric_multiset_signature,
    safe_feature_type,
    simultaneous_mean_projection,
)
from summit_la.config import DatasetSpec
from summit_la.generation.numeric import ConditionalMomentSampler, _sample_values
from summit_la.summary.card import SummaryCard


def _moment(
    feature: str,
    *,
    dims: str = "",
    n: int = 1000,
    n_observed: int = 900,
    mean: float = 10.0,
    std: float = 3.0,
    **keys,
) -> dict:
    return {
        "feature": feature,
        "group_dims": dims,
        "n": n,
        "n_observed": n_observed,
        "missing_rate": 1.0 - n_observed / n,
        "mean": mean,
        "std": std,
        "q25": mean - 2.0,
        "q50": mean,
        "q75": mean + 2.0,
        "min": mean - 8.0,
        "max": mean + 8.0,
        "ignored_private_statistic": 123456,
        **keys,
    }


def _fixture() -> tuple[SummaryCard, DatasetSpec]:
    schema = DatasetSpec(
        name="fixture",
        target_col="at_risk",
        positive_label=1,
        id_col="learner_id",
        categorical_cols=["group"],
        numeric_cols=["date_registration", "late_rate", "click_count"],
        protected_cols=["group"],
        intersectional_pairs=[],
        split_group_col="learner_id",
    )
    moments = [
        _moment("date_registration", mean=-70.0, std=30.0),
        _moment(
            "late_rate",
            mean=0.2,
            std=0.1,
            q25=0.1,
            q50=0.2,
            q75=0.3,
            min=0.0,
            max=1.0,
        ),
        _moment("click_count", mean=20.0, std=8.0, min=0.0, max=100.0),
    ]
    for target in (0, 1):
        moments.extend(
            [
                _moment(
                    feature,
                    dims="at_risk",
                    n=500,
                    n_observed=450,
                    mean=float(base + target * 2),
                    std=std,
                    at_risk=target,
                )
                for feature, base, std in (
                    ("date_registration", -72.0, 28.0),
                    ("late_rate", 0.15, 0.08),
                    ("click_count", 18.0, 7.0),
                )
            ]
        )
        for group, support, delta in (("small", 20, 10.0), ("large", 200, 10.0)):
            moments.append(
                _moment(
                    "date_registration",
                    dims="group|at_risk",
                    n=support,
                    n_observed=support,
                    mean=-72.0 + target * 2 + delta,
                    std=20.0,
                    group=group,
                    at_risk=target,
                )
            )
    card = SummaryCard(
        dataset_name="fixture",
        level="S4",
        n=1000,
        target_col="at_risk",
        positive_label=1,
        categorical_cols=["group"],
        numeric_cols=list(schema.numeric_cols),
        protected_cols=["group"],
        intersectional_pairs=[],
        policy={"min_cell": 10},
        categorical_levels={"group": ["small", "large"]},
        numeric_moments=moments,
    )
    return card, schema


def test_production_uses_released_quantiles_and_safe_feature_typing():
    source = inspect.getsource(ConditionalMomentSampler) + inspect.getsource(_sample_values)
    assert "q25" in source
    assert "q75" in source
    date_moment = {"min": -300.0, "max": 100.0, "mean": -70.0, "std": 30.0}
    rate_moment = {"min": 0.0, "max": 1.0, "mean": 0.2, "std": 0.1}
    assert safe_feature_type("date_registration", date_moment) == "continuous"
    assert safe_feature_type("late_rate", rate_moment) == "rate"
    assert corrected_parametric_family(
        "click_count", {"min": 0, "max": 100, "mean": 10, "std": 4}
    ) == "negative_binomial"
    assert corrected_parametric_family(
        "click_count", {"min": 0, "max": 100, "mean": 10, "std": 3}
    ) == "poisson"
    assert PROJECTION_MOMENT_FIELDS.issubset(MOMENT_FIELD_ALLOWLIST)


def test_root_n_shrinkage_is_fixed_and_more_reliable_for_large_cells():
    card, schema = _fixture()
    sampler = ExistingMomentNumericSampler(
        json_roundtrip_card(card),
        json_roundtrip_schema(schema),
        17,
        shrinkage=True,
        stratified_quantiles=False,
        feature_subset=["date_registration"],
    )
    small = sampler._record_for(
        "date_registration", ("group", "at_risk"), ("small", 0)
    )
    large = sampler._record_for(
        "date_registration", ("group", "at_risk"), ("large", 0)
    )
    assert small is not None and large is not None
    small_effective = sampler._effective_moment(small)
    large_effective = sampler._effective_moment(large)
    assert 0 < small_effective["reliability"] < large_effective["reliability"] < 1
    child_mean = -62.0
    assert abs(small_effective["mean"] - child_mean) > abs(
        large_effective["mean"] - child_mean
    )


def test_stratified_quantile_seed_only_rearranges_fixed_multiset_and_exact_missing_count():
    card, schema = _fixture()
    frame = pd.DataFrame(
        {
            "group": ["unknown"] * 37,
            "at_risk": [0] * 37,
        }
    )
    outputs = []
    diagnostics = []
    for seed in (11, 29):
        sampler = ExistingMomentNumericSampler(
            json_roundtrip_card(card),
            json_roundtrip_schema(schema),
            seed,
            shrinkage=False,
            stratified_quantiles=True,
            feature_subset=["date_registration"],
        )
        outputs.append(sampler.generate(frame))
        diagnostics.append(sampler.diagnostics)
    signature_a = numeric_multiset_signature(
        outputs[0], feature="date_registration", strata=["at_risk"]
    )
    signature_b = numeric_multiset_signature(
        outputs[1], feature="date_registration", strata=["at_risk"]
    )
    assert signature_a == signature_b
    # The target-conditioned released moment has 10% missingness: round(37 * .10)=4.
    assert outputs[0]["date_registration"].isna().sum() == 4
    assert not outputs[0]["date_registration"].equals(outputs[1]["date_registration"])
    assert diagnostics[0].seed_role == "within-stratum permutation only"
    assert set(diagnostics[0].accessed_moment_fields).issubset(
        MOMENT_FIELD_ALLOWLIST.union({"group", "at_risk"})
    )
    assert "ignored_private_statistic" not in diagnostics[0].accessed_moment_fields


def test_all_generator_objects_have_identical_roundtrip_inputs_and_no_sidecar():
    card, schema = _fixture()
    roundtrip_card = json_roundtrip_card(card)
    roundtrip_schema = json_roundtrip_schema(schema)
    expected_card_hash = canonical_sha256(roundtrip_card.to_dict())
    expected_schema_hash = canonical_sha256(roundtrip_schema.to_dict())
    generators = [klass(roundtrip_card, roundtrip_schema, 7) for klass in GENERATOR_CLASSES]
    assert all(generator_constructor_has_only_parity_inputs(klass) for klass in GENERATOR_CLASSES)
    assert {generator.card_hash for generator in generators} == {expected_card_hash}
    assert {generator.schema_hash for generator in generators} == {expected_schema_hash}
    assert all(generator.component_manifest()["sidecar_bytes"] == 0 for generator in generators)
    assert all(not generator.component_manifest()["raw_train_received"] for generator in generators)
    assert all(not generator.component_manifest()["heldout_received"] for generator in generators)
    assert classification_mismatches(roundtrip_card, roundtrip_schema) == ()


def test_multiview_pool_is_card_order_invariant_and_uses_all_applicable_views():
    card, schema = _fixture()
    frame = pd.DataFrame(
        {
            "group": ["small"] * 30 + ["large"] * 30,
            "at_risk": [0] * 15 + [1] * 15 + [0] * 15 + [1] * 15,
        }
    )
    outputs = []
    for reverse in (False, True):
        candidate = json_roundtrip_card(card)
        if reverse:
            candidate.numeric_moments = list(reversed(candidate.numeric_moments))
        sampler = ExistingMomentNumericSampler(
            candidate,
            json_roundtrip_schema(schema),
            41,
            shrinkage=False,
            stratified_quantiles=True,
            multi_view=True,
            feature_subset=["date_registration"],
        )
        outputs.append(sampler.generate(frame))
        assert sampler.diagnostics.mean_applicable_view_count >= 3
        assert sampler.diagnostics.multi_view_row_fraction == 1.0
    pd.testing.assert_frame_equal(outputs[0], outputs[1])


def test_simultaneous_projection_reduces_all_view_mean_residual_without_side_information():
    card, schema = _fixture()
    frame = pd.DataFrame(
        {
            "group": ["small"] * 40 + ["large"] * 40,
            "at_risk": [0] * 20 + [1] * 20 + [0] * 20 + [1] * 20,
            "date_registration": np.linspace(-120, -20, 80),
            "late_rate": np.linspace(0.0, 0.5, 80),
            "click_count": np.linspace(0, 40, 80),
        }
    )
    projected, diagnostics = simultaneous_mean_projection(
        frame, json_roundtrip_card(card), json_roundtrip_schema(schema)
    )
    reversed_card = json_roundtrip_card(card)
    reversed_card.numeric_moments = list(reversed(reversed_card.numeric_moments))
    projected_reversed, reversed_diagnostics = simultaneous_mean_projection(
        frame, reversed_card, json_roundtrip_schema(schema)
    )
    assert diagnostics["projection_constraint_count"] > 0
    assert diagnostics["projection_after_scaled_mean_abs_residual"] < diagnostics[
        "projection_before_scaled_mean_abs_residual"
    ]
    assert list(projected.columns) == list(frame.columns)
    assert projected[schema.numeric_cols].notna().equals(
        frame[schema.numeric_cols].notna()
    )
    assert projected["late_rate"].between(0.0, 1.0).all()
    assert np.allclose(projected["click_count"], np.round(projected["click_count"]))
    pd.testing.assert_frame_equal(projected, projected_reversed)
    assert diagnostics == reversed_diagnostics


def test_projection_fields_are_explicitly_included_in_access_diagnostics():
    card, schema = _fixture()
    generator = ShrunkStratifiedCardOnlyGenerator(
        json_roundtrip_card(card), json_roundtrip_schema(schema), 19
    )
    categorical_frame = pd.DataFrame(
        {
            "group": ["small"] * 40 + ["large"] * 40,
            "at_risk": [0] * 20 + [1] * 20 + [0] * 20 + [1] * 20,
        }
    )
    generator._legacy = lambda n: categorical_frame.copy()  # type: ignore[method-assign]
    generator.generate(n=80)
    assert generator.numeric_diagnostics is not None
    assert PROJECTION_MOMENT_FIELDS.issubset(
        set(generator.numeric_diagnostics.accessed_moment_fields)
    )


def test_hierarchy_shadowing_audit_is_aggregate_only():
    card, schema = _fixture()
    frame = pd.DataFrame(
        {
            "group": ["small"] * 12 + ["large"] * 8,
            "at_risk": [0, 1] * 10,
        }
    )
    audit = hierarchy_shadowing_diagnostics(frame, card, schema)
    assert set(audit["feature"]) == set(schema.numeric_cols)
    assert (audit["multiple_applicable_view_rate"] > 0).all()
    assert not any(column in audit.columns for column in ("learner_id", "synthetic_id"))
