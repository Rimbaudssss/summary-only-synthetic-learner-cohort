from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.metrics import roc_auc_score

from summit_la.evaluation.summary_attacks_extended import (
    FrequencyLikelihoodAttack,
    RobustTracingAttack,
    public_query_bounds,
)
from summit_la.summary.card import ReleasedTable


def card_from(frame):
    cats = [c for c in frame if c.startswith("cat")]
    numeric = [c for c in frame if c.startswith("num")]
    return SimpleNamespace(
        n=len(frame),
        target_col="y",
        categorical_cols=cats,
        numeric_cols=numeric,
        categorical_levels={c: ["0", "1"] for c in cats},
        policy={},
        tables={
            c: ReleasedTable(
                c,
                [c],
                [{c: str(v), "count": int((frame[c] == v).sum())} for v in (0, 1)],
                {},
            )
            for c in cats
        },
        numeric_moments=[
            dict(
                feature=c,
                group_dims="",
                n_observed=len(frame),
                mean=frame[c].mean(),
                std=frame[c].std(ddof=1),
                min=frame[c].min(),
                max=frame[c].max(),
            )
            for c in numeric
        ],
    )


def test_frequency_score_equals_exact_bernoulli_count_likelihood_ratio():
    train = pd.DataFrame(dict(cat0=[1] * 7 + [0] * 13, y=0))
    reference = pd.DataFrame(dict(cat0=[1] * 4 + [0] * 6, y=0))
    card = card_from(train)
    # One binary query, without the redundant complement.
    card.tables["cat0"].counts = card.tables["cat0"].counts[1:]
    attack = FrequencyLikelihoodAttack(card, reference)
    candidate = pd.DataFrame(dict(cat0=[0, 1], y=0))
    scores, _ = attack.score(candidate)
    expected = [binom.logpmf(7 - x, 19, 0.4) - binom.logpmf(7, 20, 0.4) for x in (0, 1)]
    np.testing.assert_allclose(scores, expected, rtol=1e-12, atol=1e-12)


def test_frequency_does_not_invent_numeric_histograms_or_zero_cells():
    train = pd.DataFrame(dict(cat0=[0, 1, 1, 0], num0=[1.0, 2.0, 3.0, 4.0], y=0))
    card = card_from(train)
    card.tables["cat0"].counts = [{"cat0": "1", "count": 2}]
    attack = FrequencyLikelihoodAttack(card, train)
    assert attack.valid.sum() == 1
    scores, _ = attack.score(train)
    card.numeric_moments[0]["mean"] = 9999  # Not used by this attack.
    changed, _ = FrequencyLikelihoodAttack(card, train).score(train)
    np.testing.assert_array_equal(scores, changed)


def test_constant_frequency_coordinates_are_explicitly_excluded():
    train = pd.DataFrame(dict(cat0=[1, 1, 1, 1], y=0))
    attack = FrequencyLikelihoodAttack(card_from(train), train)
    score, used = attack.score(train)
    np.testing.assert_array_equal(score, 0)
    np.testing.assert_array_equal(used, 0)


def test_tracing_matches_scalar_formula_and_disjoint_reference_split():
    train = pd.DataFrame(
        dict(cat0=[0, 1, 1, 0], num0=[-2.0, 1.0, 4.0, 3.0], y=0, learner=[0, 1, 2, 3])
    )
    reference = pd.DataFrame(
        dict(
            cat0=[0, 0, 1, 1, 1, 0],
            num0=[-3.0, 2.0, 3.0, 6.0, 0.0, 1.0],
            y=0,
            learner=[8, 8, 9, 10, 11, 12],
        )
    )
    attack = RobustTracingAttack(card_from(train), reference, "learner", seed=20)
    scores, _ = attack.score(train)
    x = attack._encode(attack.queries.transform(train))
    expected = [
        sum(
            (y[j] - attack.z[j])
            * max(-attack.eta, min(attack.eta, attack.q[j] - attack.w[j]))
            for j in range(len(y))
        )
        for y in x
    ]
    np.testing.assert_allclose(scores, expected)
    w = reference[reference.learner.astype(str) != attack.z_group]
    np.testing.assert_allclose(
        attack.w, attack._encode(attack.queries.transform(w)).mean(0)
    )
    assert attack.n_center_groups == reference.learner.nunique() - 1
    np.testing.assert_allclose(x.mean(0), attack.q)
    lo, hi = public_query_bounds(attack.queries)
    assert (hi >= lo).all()


def test_new_attacks_have_end_to_end_signal_and_independent_null():
    rng = np.random.default_rng(510)

    def frame(n):
        value = pd.DataFrame(
            rng.binomial(1, 0.5, size=(n, 180)), columns=[f"cat{i}" for i in range(180)]
        )
        value["y"], value["learner"] = 0, np.arange(n)
        return value

    train, reference, control = frame(24), frame(4000), frame(480)
    card = card_from(train)
    candidates = pd.concat([train, control], ignore_index=True)
    labels = np.r_[np.ones(len(train)), np.zeros(len(control))]
    for attack in (
        FrequencyLikelihoodAttack(card, reference),
        RobustTracingAttack(card, reference, "learner", 123),
    ):
        scores, _ = attack.score(candidates)
        assert roc_auc_score(labels, scores) > 0.85
        null, _ = attack.score(frame(480))
        assert 0.42 < roc_auc_score(np.arange(480) % 2, null) < 0.58
        alone, _ = attack.score(candidates.iloc[:1])
        np.testing.assert_allclose(alone, scores[:1])
