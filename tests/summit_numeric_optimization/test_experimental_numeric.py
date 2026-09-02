from __future__ import annotations

import numpy as np
import pandas as pd

from summit_la.config import DatasetSpec, DisclosurePolicy
from summit_la.generation.numeric import AdaptiveSparseMomentSampler
from summit_la.summary.card import build_summary_card
from tests.summit_numeric_optimization.experimental_numeric import (
    ExperimentalNumericSampler,
    PROTOTYPES,
)
from tests.summit_numeric_optimization.moment_coupling import (
    COUPLING_VARIANTS,
    MomentInvariantCoupler,
    assert_conditional_pools_equal,
)


def _fixture():
    frame = pd.DataFrame(
        {
            "target": [0] * 40 + [1] * 40,
            "group": ["a", "b"] * 40,
            "score": np.r_[np.linspace(0, 4, 40), np.linspace(5, 10, 40)],
            "activity": np.r_[np.linspace(0, 2, 40), np.linspace(3, 8, 40)],
        }
    )
    spec = DatasetSpec(
        name="numeric_prototype_fixture",
        target_col="target",
        id_col="id",
        categorical_cols=["group"],
        numeric_cols=["score", "activity"],
        protected_cols=[],
    )
    card, _ = build_summary_card(
        frame,
        spec,
        level="S4",
        policy=DisclosurePolicy(min_cell=5),
    )
    return frame[["target", "group"]].copy(), card


def test_sampler_is_deterministic_and_card_only() -> None:
    base, card = _fixture()
    left = ExperimentalNumericSampler(card, 19, PROTOTYPES["budget_050"]).generate(base)
    right = ExperimentalNumericSampler(card, 19, PROTOTYPES["budget_050"]).generate(base)
    pd.testing.assert_frame_equal(left, right)
    assert set(left) == {"target", "group", "score", "activity"}


def test_global_numeric_removes_target_mean_shift() -> None:
    base, card = _fixture()
    generated = ExperimentalNumericSampler(
        card,
        23,
        PROTOTYPES["global_numeric"],
    ).generate(base)
    means = generated.groupby("target")["score"].mean()
    # A single global draw may have a finite-sample group imbalance, but it must
    # remove the roughly five-point target shift in the released fixture.
    assert abs(float(means.loc[1] - means.loc[0])) < 1.0


def test_budget_strength_is_bounded() -> None:
    _, card = _fixture()
    sampler = ExperimentalNumericSampler(card, 29, PROTOTYPES["budget_050"])
    assert 0.0 <= sampler.base_strength <= PROTOTYPES["budget_050"].max_strength


def test_sparse_injection_selects_largest_released_effect() -> None:
    _, card = _fixture()
    sampler = ExperimentalNumericSampler(card, 31, PROTOTYPES["top1_full"])
    assert len(sampler.selected_features) == 1
    expected = max(sampler.feature_effects, key=sampler.feature_effects.get)
    assert sampler.selected_features == {expected}


def test_adaptive_sparse_gate_uses_only_released_effects() -> None:
    _, card = _fixture()
    sampler = ExperimentalNumericSampler(card, 37, PROTOTYPES["adaptive_sparse"])
    ranked = sorted(
        sampler.feature_effects,
        key=sampler.feature_effects.get,
        reverse=True,
    )
    assert sampler.selected_features.issubset(set(ranked[:3]))
    assert len(sampler.selected_features) <= 3


def test_adaptive_parameter_variants_are_valid() -> None:
    _, card = _fixture()
    names = [
        name
        for name in PROTOTYPES
        if name.startswith("adaptive_") and name != "adaptive_sparse"
    ]
    for name in names:
        sampler = ExperimentalNumericSampler(card, 39, PROTOTYPES[name])
        generated = sampler.generate(_fixture()[0])
        assert len(generated) == 80
        assert sampler.selected_features.issubset(set(card.numeric_cols))


def test_adaptive_parameter_grid_uses_common_random_numbers() -> None:
    base, card = _fixture()
    reference = ExperimentalNumericSampler(
        card,
        43,
        PROTOTYPES["adaptive_sparse"],
    ).generate(base)
    # The fixture has strong released effects, so weak-mode strength is
    # inactive. With common random numbers, changing only that inactive
    # parameter must leave the generated cohort bit-for-bit unchanged.
    comparison = ExperimentalNumericSampler(
        card,
        43,
        PROTOTYPES["adaptive_weak_060"],
    ).generate(base)
    pd.testing.assert_frame_equal(reference, comparison)


def test_maintained_sampler_matches_locked_candidate() -> None:
    base, card = _fixture()
    maintained = AdaptiveSparseMomentSampler(card, 47).generate(base)
    locked = ExperimentalNumericSampler(
        card,
        47,
        PROTOTYPES["adaptive_sparse"],
    ).generate(base)
    pd.testing.assert_frame_equal(maintained, locked)


def test_rank_coupling_preserves_conditional_numeric_marginals() -> None:
    base, card = _fixture()
    current = ExperimentalNumericSampler(card, 41, PROTOTYPES["smooth_full"]).generate(base)
    coupled = ExperimentalNumericSampler(card, 43, PROTOTYPES["rank_050"]).generate(current)
    for target_value in (0, 1):
        for feature in card.numeric_cols:
            left = np.sort(current.loc[current[card.target_col] == target_value, feature].to_numpy())
            right = np.sort(coupled.loc[coupled[card.target_col] == target_value, feature].to_numpy())
            np.testing.assert_allclose(left, right)


def test_all_moment_invariant_couplers_preserve_conditional_pools() -> None:
    base, card = _fixture()
    current = ExperimentalNumericSampler(card, 47, PROTOTYPES["smooth_full"]).generate(base)
    for mode in COUPLING_VARIANTS:
        coupled = MomentInvariantCoupler(card, seed=53, mode=mode).generate(current)
        assert_conditional_pools_equal(current, coupled, card)


def test_moment_invariant_couplers_are_deterministic() -> None:
    base, card = _fixture()
    current = ExperimentalNumericSampler(card, 59, PROTOTYPES["smooth_full"]).generate(base)
    left = MomentInvariantCoupler(card, 61, "coupling_mixture").generate(current)
    right = MomentInvariantCoupler(card, 61, "coupling_mixture").generate(current)
    pd.testing.assert_frame_equal(left, right)
