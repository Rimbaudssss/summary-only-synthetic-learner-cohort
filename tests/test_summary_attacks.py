"""Formula, release-boundary, null, and planted-signal checks for Card MIA."""

import itertools
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from summit_la.evaluation.summary_attacks import (
    AggregateLikelihoodAttack,
    ReleasedQueries,
    gaussian_log_ratio,
)
from summit_la.summary.card import ReleasedTable


def tiny_card():
    return SimpleNamespace(
        n=4,
        target_col="y",
        categorical_cols=["cat"],
        numeric_cols=["x"],
        categorical_levels={"cat": ["a", "b"]},
        policy={},
        tables={"cat": ReleasedTable("cat", ["cat"], [{"cat": "a", "count": 3}], {})},
        numeric_moments=[
            dict(feature="x", group_dims="", n_observed=3, mean=2.0, std=1.0)
        ],
    )


def test_public_numeric_moments_reconstruct_sums_and_missingness():
    queries = ReleasedQueries(tiny_card())
    frame = pd.DataFrame(
        dict(y=[0, 1, 0, 1], cat=["a", "a", "b", "a"], x=[1.0, 2.0, 3.0, np.nan])
    )
    np.testing.assert_allclose(queries.transform(frame).sum(0), [3, 3, 6, 14])
    np.testing.assert_allclose(queries.observed, [3, 3, 6, 14])


def test_suppressed_category_never_becomes_a_zero_count_query():
    queries = ReleasedQueries(tiny_card())
    assert len([q for q in queries.queries if q.kind == "count"]) == 1
    assert all(q.conditions != (("cat", "b"),) for q in queries.queries)


def test_other_mapping_uses_only_public_support():
    card = tiny_card()
    card.categorical_levels["cat"] = ["a", "__OTHER__"]
    card.tables["other"] = ReleasedTable(
        "other", ["cat"], [{"cat": "__OTHER__", "count": 1}], {}
    )
    queries = ReleasedQueries(card)
    frame = pd.DataFrame(dict(y=[0], cat=["never_published"], x=[2.0]))
    assert queries.transform(frame)[0, 1] == 1


def test_analytic_parameters_equal_exhaustive_paired_bootstrap():
    reference = np.array([0.0, 1.0, 3.0])
    n, target = 3, 2.0
    worlds = np.array(list(itertools.product(reference, repeat=n)))
    out, inside = worlds.sum(1), target + worlds[:, 1:].sum(1)
    mean, var = reference.mean(), reference.var()
    np.testing.assert_allclose(
        [out.mean(), out.var(), inside.mean(), inside.var()],
        [n * mean, n * var, (n - 1) * mean + target, (n - 1) * var],
    )
    observed = 5.0
    expected = norm.logpdf(observed, inside.mean(), inside.std()) - norm.logpdf(
        observed, out.mean(), out.std()
    )
    actual, _, _ = gaussian_log_ratio(observed, mean, var, target, n)
    np.testing.assert_allclose(actual, expected)


def test_reference_constant_queries_give_finite_zero_evidence():
    frame = pd.DataFrame(dict(y=[0] * 4, cat=["a"] * 4, x=[1.0] * 4))
    attack = AggregateLikelihoodAttack(tiny_card(), frame)
    score, used = attack.score(frame)
    np.testing.assert_array_equal(score, 0)
    np.testing.assert_array_equal(used, 0)


def test_fixed_direction_recovers_planted_membership_not_null():
    rng = np.random.default_rng(321)
    n, dimensions, targets = 10, 300, 1200
    target = rng.normal(size=(targets, dimensions))
    labels = np.arange(targets) % 2
    released = rng.normal(scale=np.sqrt(n), size=target.shape)
    # Independent IN/OUT worlds, population moments known for this positive control.
    released[labels == 1] = target[labels == 1] + rng.normal(
        scale=np.sqrt(n - 1), size=(int(labels.sum()), dimensions)
    )
    ratios, zo, zi = gaussian_log_ratio(
        released, np.zeros(dimensions), np.ones(dimensions), target, n
    )
    from scipy.special import ndtr

    valid = ((ndtr(zo) >= 0.1) & (ndtr(zo) <= 0.9)) | (
        (ndtr(zi) >= 0.1) & (ndtr(zi) <= 0.9)
    )
    score = np.where(valid, ratios, 0).sum(1)
    assert roc_auc_score(labels, score) > 0.85
    null_labels = rng.permutation(labels)
    assert 0.44 < roc_auc_score(null_labels, score) < 0.56


def test_candidate_batch_composition_does_not_change_scores():
    reference = pd.DataFrame(
        dict(y=[0, 1, 0, 1], cat=["a", "a", "b", "a"], x=[1.0, 2.0, 3.0, 4.0])
    )
    attack = AggregateLikelihoodAttack(tiny_card(), reference)
    together, _ = attack.score(reference)
    separate = [attack.score(reference.iloc[[i]])[0][0] for i in range(4)]
    np.testing.assert_allclose(together, separate)


def test_end_to_end_numeric_card_membership_positive_and_independent_null():
    rng = np.random.default_rng(812)
    columns = [f"x{i}" for i in range(160)]

    def frame(size):
        data = pd.DataFrame(rng.normal(size=(size, len(columns))), columns=columns)
        data["y"] = 0
        return data

    train, reference, controls = frame(24), frame(4000), frame(480)
    card = SimpleNamespace(
        n=len(train),
        target_col="y",
        categorical_cols=[],
        numeric_cols=columns,
        categorical_levels={},
        policy={},
        tables={},
        numeric_moments=[
            dict(
                feature=col,
                group_dims="",
                n_observed=len(train),
                mean=train[col].mean(),
                std=train[col].std(ddof=1),
            )
            for col in columns
        ],
    )
    attack = AggregateLikelihoodAttack(card, reference)
    candidates = pd.concat([train, controls], ignore_index=True)
    scores, used = attack.score(candidates)
    labels = np.r_[np.ones(len(train)), np.zeros(len(controls))]
    assert used.min() > 0
    assert roc_auc_score(labels, scores) > 0.85
    independent = frame(480)
    null_scores, _ = attack.score(independent)
    assert 0.43 < roc_auc_score(np.arange(480) % 2, null_scores) < 0.57
