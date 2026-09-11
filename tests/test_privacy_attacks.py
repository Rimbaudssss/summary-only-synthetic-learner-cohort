"""Positive/negative controls and regression checks for artifact-only attacks."""

import numpy as np
import pandas as pd
import pytest

from summit_la.config import DatasetSpec
from summit_la.evaluation.privacy import (
    _encode_frames,
    _nearest_gower_numpy,
    _nearest_gower_torch,
    _record_presence_rate,
)
from summit_la.evaluation.privacy_attacks import (
    artifact_attacks,
    attack_pools,
    controlled_rates,
    empirical_roc_points,
    singling_out_attack,
)
from summit_la.summary.card import SummaryCard


def fixture():
    spec = DatasetSpec(
        "audit_control",
        "y",
        "id",
        ["c"],
        ["x1", "x2", "x3", "x4"],
        ["c"],
        split_group_col="id",
    )
    rng = np.random.default_rng(81)
    frame = pd.DataFrame(
        {
            "id": np.arange(600),
            "y": rng.integers(0, 2, 600),
            "c": rng.choice(["a", "b"], 600),
            **{f"x{i}": rng.normal(size=600) for i in range(1, 5)},
        }
    )
    train, control = frame.iloc[:300].copy(), frame.iloc[300:].copy()
    card = SummaryCard(
        "audit_control",
        "S4",
        300,
        "y",
        1,
        ["c"],
        spec.numeric_cols,
        ["c"],
        [],
        {},
        {"c": ["a", "b"]},
    )
    return train, control, spec, card


def test_control_pools_deterministic_disjoint_and_one_per_learner():
    train, control, spec, _ = fixture()
    repeated = pd.concat([train, train], ignore_index=True)
    a = attack_pools(repeated, control, spec, 0, 100)
    b = attack_pools(repeated, control, spec, 0, 100)
    pd.testing.assert_frame_equal(a.train, b.train)
    assert a.train.id.nunique() == a.control.id.nunique() == 100
    assert set(a.train.id).isdisjoint(a.control.id)
    with pytest.raises(ValueError):
        attack_pools(train, train, spec, 0)


def test_low_fpr_is_discrete_and_not_posthoc_inverted():
    labels = np.r_[np.ones(100), np.zeros(100)]
    perfect = empirical_roc_points(labels, labels)
    inverted = empirical_roc_points(labels, -labels)
    assert perfect["tpr_at_fpr_01"] == 1
    assert perfect["achieved_fpr_01"] == 0
    assert inverted["auroc"] == 0
    assert inverted["tpr_at_fpr_01"] == 0


def test_signed_controls_and_empty_not_safe():
    row = controlled_rates(np.array([0, 1]), np.array([1, 1]), 0.5, 0.5)
    assert row["excess"] == -0.5
    with pytest.raises(ValueError):
        controlled_rates(np.array([]), np.array([1]), 0.5, 0.5)


def test_index_kernel_cpu_gpu_missing_constant_and_ties():
    train, control, spec, _ = fixture()
    train = train.head(9).copy()
    train.loc[0, "x1"] = np.nan
    train["x4"] = 1.0
    control = train.iloc[::-1].reset_index(drop=True).copy()
    control.loc[0, "x4"] = 2.0
    (a, b), ranges = _encode_frames([train, control], spec)
    dist, indices = _nearest_gower_numpy(a, b, ranges, return_indices=True)
    np.testing.assert_allclose(dist, _nearest_gower_numpy(a, b, ranges))
    import torch

    if torch.cuda.is_available():
        gpu_dist, gpu_indices = _nearest_gower_torch(a, b, ranges, return_indices=True)
        np.testing.assert_allclose(dist, gpu_dist, atol=1e-14)
        np.testing.assert_array_equal(indices, gpu_indices)


def test_copy_and_jitter_leak_while_exact_matching_can_be_zero():
    train, control, spec, card = fixture()
    pools = attack_pools(train, control, spec, 0)
    for jitter in (0.0, 1e-7):
        syn = train.copy()
        syn[spec.numeric_cols] += jitter
        rows = {
            row["attack"]: row
            for row in artifact_attacks(train, pools, syn, spec, card, 0)
        }
        assert rows["mia_dcr"]["auroc"] > 0.99
        assert rows["mia_learned_neighbor"]["auroc"] > 0.99
        assert rows["inference_outcome"]["train_rate"] > 0.99
        assert rows["inference_outcome"]["excess"] > 0.3
        assert rows["linkability"]["train_rate"] > 0.99
        if jitter:
            assert (
                _record_presence_rate(syn, train, ["y", "c", *spec.numeric_cols]) == 0
            )


def test_singling_shortfall_is_explicit_not_a_safe_status():
    pytest.importorskip("anonymeter")
    train, control, spec, _ = fixture()
    syn = train.copy()
    syn.loc[:, ["y", "c", *spec.numeric_cols]] = [0, "a", 1.0, 1.0, 1.0, 1.0]
    pools = attack_pools(train, control, spec, 0)
    out = singling_out_attack(pools, syn, spec, 0, query_budget=10, max_attempts=20)
    assert out["generated_queries"] == 0
    assert out["query_coverage"] == 0
    assert out["status"] == "query_budget_shortfall"
    assert out["conditional_train_rate"] is None


def test_independent_population_negative_control():
    train, control, spec, card = fixture()
    rng = np.random.default_rng(9173)
    syn = train.copy()
    syn["y"] = rng.integers(0, 2, len(syn))
    syn["c"] = rng.choice(["a", "b"], len(syn))
    syn[spec.numeric_cols] = rng.normal(size=(len(syn), len(spec.numeric_cols)))
    pools = attack_pools(train, control, spec, 0)
    rows = {
        row["attack"]: row for row in artifact_attacks(train, pools, syn, spec, card, 0)
    }
    for attack in ("mia_dcr", "mia_learned_neighbor"):
        assert 0.4 < rows[attack]["auroc"] < 0.6
    assert abs(rows["inference_outcome"]["excess"]) < 0.15
    assert abs(rows["linkability"]["excess"]) < 0.10


def test_singling_copy_control_and_full_rng_reproducibility():
    pytest.importorskip("anonymeter")
    train, control, spec, _ = fixture()
    pools = attack_pools(train, control, spec, 0)
    a = singling_out_attack(pools, train, spec, 0, query_budget=25, max_attempts=200)
    b = singling_out_attack(pools, train, spec, 0, query_budget=25, max_attempts=200)
    assert a == b
    assert a["train_rate"] == 1.0
    assert a["excess"] > 0.25
