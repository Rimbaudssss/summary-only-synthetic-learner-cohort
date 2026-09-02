from __future__ import annotations

import numpy as np
import pandas as pd

from summit_la.config import DatasetSpec
from summit_la.evaluation.privacy import _encode_frames, exact_privacy_metrics


def _spec() -> DatasetSpec:
    return DatasetSpec(
        name="privacy_fixture",
        target_col="target",
        id_col="row_id",
        split_group_col="learner_id",
        categorical_cols=["group"],
        numeric_cols=["score"],
        protected_cols=["group"],
    )


def _frame(prefix: str, offset: float) -> pd.DataFrame:
    rows = []
    for index in range(8):
        rows.append(
            {
                "row_id": f"{prefix}-row-{index}",
                "learner_id": f"{prefix}-learner-{index // 2}",
                "target": index % 2,
                "group": "a" if index < 4 else "b",
                "score": offset + float(index),
            }
        )
    return pd.DataFrame(rows)


def test_numeric_distance_ranges_use_training_rows_only() -> None:
    spec = _spec()
    train = _frame("train", 0.0)
    test = _frame("test", 1_000.0)
    syn = _frame("syn", 2_000.0)

    _, ranges = _encode_frames([train, test, syn], spec)

    np.testing.assert_allclose(ranges, np.asarray([7.0]))


def test_privacy_reports_strict_and_categorical_matches_separately() -> None:
    spec = _spec()
    train = _frame("train", 0.0)
    test = _frame("test", 100.0)
    syn = train.iloc[:4].copy()
    syn["row_id"] = [f"syn-{index}" for index in range(len(syn))]
    syn.loc[0, "score"] += 0.25

    metrics = exact_privacy_metrics(
        train,
        test,
        syn,
        spec,
        batch_size=16,
        seed=11,
    )

    assert metrics["exact_train_match_rate"] == 0.75
    assert metrics["categorical_train_match_rate"] == 1.0
    assert metrics["exact_match_scope"] == "target_categorical_numeric_strict"
    assert metrics["categorical_match_scope"] == "target_and_categorical"
    assert metrics["numeric_range_reference"] == "train_only"
    assert metrics["proximity_comparison_scope"] == "deterministic_equal_row_pools"
    assert metrics["proximity_comparison_n_per_pool"] == len(test)
    assert metrics["whitebox_mia_cv"] == "stratified_group"
    assert metrics["whitebox_mia_n_groups"] == 8
    assert np.isfinite(metrics["whitebox_mia_auc"])


def test_equal_pool_proximity_is_deterministic_for_a_fixed_seed() -> None:
    spec = _spec()
    train = pd.concat([_frame("train-a", 0.0), _frame("train-b", 10.0)], ignore_index=True)
    test = _frame("test", 100.0)
    syn = _frame("syn", 20.0)

    first = exact_privacy_metrics(train, test, syn, spec, batch_size=16, seed=7)
    second = exact_privacy_metrics(train, test, syn, spec, batch_size=16, seed=7)

    for key in (
        "dcr_privacy_gap_mean",
        "train_closer_rate",
        "test_closer_rate",
        "train_test_distance_tie_rate",
    ):
        assert first[key] == second[key]
