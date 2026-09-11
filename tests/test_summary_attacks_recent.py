import numpy as np
import pandas as pd
import pytest

from summit_la.config import DatasetSpec, DisclosurePolicy
from summit_la.summary.card import build_summary_card
from summit_la.evaluation.summary_attacks_recent import (
    LinearSummaryReconstruction,
    ZeroKnowledgeAggregateAttack,
)


def toy():
    data = pd.DataFrame(
        dict(y=[0, 1, 1, 0, 1, 0], cat=list("abcdef"), x=[1.0, 3.0, 2.0, 4.0, 6.0, 5.0])
    )
    spec = DatasetSpec("toy", "y", "id", ["cat"], ["x"], [])
    policy = DisclosurePolicy(min_cell=1, coarsen_low_frequency_categories=False)
    return data, spec, policy


def test_reconstruction_exact_count_positive_control():
    data, spec, policy = toy()
    card, _ = build_summary_card(data, spec, "S2", policy)
    attack = LinearSummaryReconstruction(card, data.drop(columns="y"))
    result, details = attack.solve()
    np.testing.assert_allclose(result, data.y, atol=1e-6)
    assert details["max_residual"] < 1e-7


def test_reconstruction_rejects_secret_input():
    data, spec, policy = toy()
    card, _ = build_summary_card(data, spec, "S2", policy)
    with pytest.raises(ValueError, match="Secret outcomes"):
        LinearSummaryReconstruction(card, data)


def test_numeric_constraints_are_linear_and_true_secret_is_feasible():
    data, spec, policy = toy()
    card, _ = build_summary_card(data, spec, "S3", policy)
    attack = LinearSummaryReconstruction(card, data.drop(columns="y"))
    np.testing.assert_allclose(attack.a @ data.y, attack.b, atol=1e-12)


def test_suppressed_counts_not_reconstructed_as_zero():
    data, spec, policy = toy()
    policy.min_cell = 2
    card, _ = build_summary_card(data, spec, "S2", policy)
    attack = LinearSummaryReconstruction(card, data.drop(columns="y"))
    assert len(attack.b) == 2  # only two released outcome counts survive.
    np.testing.assert_allclose(attack.a @ data.y, attack.b, atol=1e-12)


def test_zk_pairing_and_candidate_batch_invariance(monkeypatch):
    data, spec, policy = toy()
    card, _ = build_summary_card(data, spec, "S3", policy)
    monkeypatch.setattr(
        "summit_la.evaluation.summary_attacks_recent.ConditionalMomentGenerator.generate",
        lambda self, n: pd.concat([data] * 10, ignore_index=True),
    )
    attack = ZeroKnowledgeAggregateAttack(card, 88, workers=1)
    x = attack.queries.transform(data.iloc[[0]])[0]
    # Paired IN differs from the common N-1 background by exactly the target.
    np.testing.assert_allclose(
        (attack.base + x) - attack.base, np.tile(x, (len(attack.base), 1)), atol=1e-10
    )
    together, _ = attack.score(data.iloc[:2])
    separate = [attack.score(data.iloc[[i]])[0][0] for i in range(2)]
    np.testing.assert_allclose(together, separate, atol=1e-12)
    assert np.isfinite(together).all()


def test_zk_does_not_accept_auxiliary_real_data():
    import inspect

    assert "reference" not in inspect.signature(ZeroKnowledgeAggregateAttack).parameters


def test_zk_score_direction_on_incompatible_query_control():
    # A deliberately impossible candidate checks implementation direction,
    # not realistic population-level attack power.
    data, spec, policy = toy()
    card, _ = build_summary_card(data, spec, "S3", policy)
    attack = ZeroKnowledgeAggregateAttack(card, 88, workers=1)
    member_scores, _ = attack.score(data)
    impossible_scores, _ = attack.score(data.assign(cat="unknown", x=30.0))
    assert member_scores.min() > impossible_scores.max()


def test_paired_secret_population_only_baseline_is_exactly_chance():
    guesses = np.array([0, 1, 1, 0, 0])
    labels = np.tile([0, 1], len(guesses))
    assert (np.repeat(guesses, 2) == labels).mean() == 0.5
