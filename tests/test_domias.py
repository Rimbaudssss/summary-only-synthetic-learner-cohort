"""Independent formula, controls, source isolation and numerical checks."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import gaussian_kde
from sklearn.metrics import roc_auc_score

from summit_la.config import DatasetSpec
from summit_la.evaluation.domias import (
    DensityEncoder,
    GaussianKDE,
    density_attack,
    make_pools,
)


def spec():
    return DatasetSpec("toy", "y", "id", ["c"], ["x"], ["c"], split_group_col="id")


def frame(n, start=0):
    rng = np.random.default_rng(n + start)
    return pd.DataFrame(
        {
            "id": np.arange(start, start + n),
            "y": rng.integers(2, size=n),
            "c": rng.choice(["a", "b"], n),
            "x": rng.normal(size=n),
        }
    )


def test_gaussian_kde_matches_scipy_without_regularization():
    rng = np.random.default_rng(12)
    fit, query = rng.normal(size=(120, 4)), rng.normal(size=(24, 4))
    np.testing.assert_allclose(
        GaussianKDE(fit, ridge=0).logpdf(query),
        gaussian_kde(fit.T).logpdf(query.T),
        atol=1e-10,
    )


def test_kde_gpu_cpu_equivalence_and_extreme_log_density():
    import torch

    fit = np.random.default_rng(14).normal(size=(100, 3))
    query = np.array([[0, 0, 0], [1e4, 1e4, 1e4]])
    kde = GaussianKDE(fit)
    cpu = kde.logpdf(query)
    assert np.isfinite(cpu).all() and cpu[-1] < -10000
    if torch.cuda.is_available():
        np.testing.assert_allclose(
            cpu, kde.logpdf(query, "cuda"), atol=1e-6, rtol=1e-10
        )


def test_reference_and_scored_learners_disjoint_deterministic():
    train, holdout = frame(120), frame(80, 1000)
    train = pd.concat([train, train.iloc[:20]], ignore_index=True)
    a, b = make_pools(train, holdout, spec(), 0), make_pools(train, holdout, spec(), 0)
    assert len(a.reference) == len(a.members) == len(a.controls) == 40
    for name in ("reference", "members", "controls"):
        pd.testing.assert_frame_equal(getattr(a, name), getattr(b, name))
    assert not set(a.reference.id) & set(a.controls.id)
    assert not set(a.members.id) & set(a.controls.id)
    with pytest.raises(ValueError):
        make_pools(train, train, spec(), 0)


def test_log_ratio_formula_and_candidate_free_fit():
    reference, synthetic, candidates = frame(80), frame(100, 1000), frame(20, 2000)
    score, log_syn, log_ref, diag = density_attack(
        reference, synthetic, candidates, spec()
    )
    np.testing.assert_allclose(score, log_syn - log_ref)
    extended = pd.concat([candidates, frame(40, 3000)], ignore_index=True)
    other, _, _, _ = density_attack(reference, synthetic, extended, spec())
    np.testing.assert_allclose(score, other[: len(score)])
    assert diag["n_reference"] == 80 and np.isfinite(score).all()
    zero, _, _, _ = density_attack(reference, reference, candidates, spec())
    np.testing.assert_allclose(zero, 0, atol=1e-12)


def test_nominal_label_permutation_missing_and_constant_features():
    r, s, q = frame(80), frame(100, 1000), frame(20, 2000)
    r.loc[0, "x"] = np.nan
    q.loc[0, "c"] = "unknown"
    q.loc[1, "x"] = np.nan
    original = density_attack(r, s, q, spec())[0]

    def relabel(f):
        return f.assign(c=f.c.map({"a": "z", "b": "b", "unknown": "q"}))

    mapped = density_attack(*[relabel(f) for f in (r, s, q)], spec())[0]
    np.testing.assert_allclose(original, mapped, atol=1e-8)
    assert np.isfinite(DensityEncoder().fit(r, s, spec()).transform(q)).all()


def test_copy_positive_control_and_independent_negative_control():
    rng = np.random.default_rng(5)
    reference = rng.normal(size=(800, 12))
    members, controls = rng.normal(size=(100, 12)), rng.normal(size=(100, 12))
    query = np.r_[members, controls]
    labels = np.r_[np.ones(100), np.zeros(100)]
    ref = GaussianKDE(reference).logpdf(query)
    copied = GaussianKDE(members).logpdf(query) - ref
    assert roc_auc_score(labels, copied) > 0.8
    null = GaussianKDE(rng.normal(size=(800, 12))).logpdf(query) - ref
    assert 0.35 < roc_auc_score(labels, null) < 0.65
