import numpy as np
import pandas as pd
import pytest

from run_experiment import _split
from summit_la.config import DatasetSpec
from summit_la.data.splitting import (
    binary_group_split_indices,
    binary_group_train_test_split,
)


def _balanced_group_frame() -> pd.DataFrame:
    # Unequal group sizes exercise row-count balancing rather than merely
    # selecting 30% of learner IDs.
    rows = []
    for learner in range(80):
        group_size = 1 + learner % 4
        target = learner % 2
        for visit in range(group_size):
            rows.append(
                {
                    "learner_id": f"L{learner:03d}",
                    "at_risk": target,
                    "visit": visit,
                }
            )
    return pd.DataFrame(rows)


def test_binary_group_split_is_disjoint_and_approximately_stratified():
    frame = _balanced_group_frame()

    train, test = binary_group_train_test_split(
        frame,
        target_col="at_risk",
        group_col="learner_id",
        test_size=0.30,
        seed=17,
    )

    assert set(train["learner_id"]).isdisjoint(test["learner_id"])
    assert len(train) + len(test) == len(frame)
    assert set(train["at_risk"]) == {0, 1}
    assert set(test["at_risk"]) == {0, 1}
    assert abs(len(test) / len(frame) - 0.30) <= 0.02
    assert abs(test["at_risk"].mean() - frame["at_risk"].mean()) <= 0.02


def test_same_seed_is_deterministic_and_independent_of_row_order():
    frame = _balanced_group_frame()
    shuffled = frame.sample(frac=1.0, random_state=91).reset_index(drop=True)

    train_a, test_a = binary_group_train_test_split(
        frame,
        target_col="at_risk",
        group_col="learner_id",
        seed=8,
    )
    train_b, test_b = binary_group_train_test_split(
        frame,
        target_col="at_risk",
        group_col="learner_id",
        seed=8,
    )
    _, test_shuffled = binary_group_train_test_split(
        shuffled,
        target_col="at_risk",
        group_col="learner_id",
        seed=8,
    )

    pd.testing.assert_frame_equal(train_a, train_b)
    pd.testing.assert_frame_equal(test_a, test_b)
    assert set(test_a["learner_id"]) == set(test_shuffled["learner_id"])


def test_different_seeds_select_different_valid_group_sets():
    frame = _balanced_group_frame()
    _, test_a = binary_group_train_test_split(
        frame,
        target_col="at_risk",
        group_col="learner_id",
        seed=3,
    )
    _, test_b = binary_group_train_test_split(
        frame,
        target_col="at_risk",
        group_col="learner_id",
        seed=4,
    )

    assert set(test_a["learner_id"]) != set(test_b["learner_id"])


def test_index_api_returns_positional_indices_covering_every_row_once():
    frame = _balanced_group_frame()
    train_idx, test_idx = binary_group_split_indices(
        frame["at_risk"], frame["learner_id"], seed=2
    )

    combined = np.concatenate([train_idx, test_idx])
    assert len(np.unique(combined)) == len(frame)
    assert set(combined) == set(range(len(frame)))
    assert set(frame.iloc[train_idx]["learner_id"]).isdisjoint(
        frame.iloc[test_idx]["learner_id"]
    )


@pytest.mark.parametrize("test_size", [0, 1, -0.1, 1.1, True])
def test_invalid_test_size_has_clear_error(test_size):
    frame = _balanced_group_frame()
    with pytest.raises(ValueError, match="test_size must be a number strictly between 0 and 1"):
        binary_group_split_indices(
            frame["at_risk"], frame["learner_id"], test_size=test_size
        )


def test_rejects_nonbinary_or_missing_targets_and_groups():
    with pytest.raises(ValueError, match="exactly two target classes"):
        binary_group_split_indices([0, 0, 0, 0], ["a", "b", "c", "d"])

    with pytest.raises(ValueError, match="target contains missing values"):
        binary_group_split_indices([0, 1, np.nan, 0], ["a", "b", "c", "d"])

    with pytest.raises(ValueError, match="groups contains missing learner identifiers"):
        binary_group_split_indices([0, 1, 0, 1], ["a", "b", None, "d"])


def test_rejects_class_confined_to_one_group():
    target = [1, 1, 0, 0, 0, 0]
    groups = ["positive_only", "positive_only", "n1", "n2", "n3", "n4"]

    with pytest.raises(ValueError, match="positive class occurs in only 1 learner group"):
        binary_group_split_indices(target, groups)


def test_rejects_test_fraction_that_leaves_no_training_group():
    target = [0, 1, 0, 1]
    groups = ["a", "a", "b", "b"]

    with pytest.raises(ValueError, match="leaves no groups for training"):
        binary_group_split_indices(target, groups, test_size=0.75)


def test_frame_wrapper_reports_missing_columns():
    frame = pd.DataFrame({"learner_id": ["a", "b"], "at_risk": [0, 1]})
    with pytest.raises(ValueError, match="missing required column"):
        binary_group_train_test_split(
            frame,
            target_col="outcome",
            group_col="learner_id",
        )


def test_experiment_split_uses_declared_learner_groups_and_records_diagnostics():
    frame = _balanced_group_frame().rename(columns={"learner_id": "person_id"})
    frame.insert(0, "row_id", [f"R{i}" for i in range(len(frame))])
    spec = DatasetSpec(
        name="oulad_fixture",
        target_col="at_risk",
        id_col="row_id",
        split_group_col="person_id",
        categorical_cols=[],
        numeric_cols=["visit"],
        protected_cols=[],
    )

    train, test, diagnostics = _split(frame, spec, seed=5, test_size=0.30)

    assert set(train["person_id"]).isdisjoint(test["person_id"])
    assert diagnostics["split_strategy"] == "learner_group_disjoint"
    assert diagnostics["split_group_col"] == "person_id"
    assert diagnostics["split_seed"] == 5
    assert diagnostics["group_overlap_count"] == 0
    assert diagnostics["n_train_groups"] + diagnostics["n_test_groups"] == 80
    assert len(diagnostics["train_group_fingerprint"]) == 64
    assert len(diagnostics["test_group_fingerprint"]) == 64


def test_known_education_dataset_refuses_legacy_row_split_metadata():
    frame = pd.DataFrame(
        {
            "row_id": ["a", "b", "c", "d"],
            "at_risk": [0, 1, 0, 1],
        }
    )
    spec = DatasetSpec(
        name="uci_legacy_early",
        target_col="at_risk",
        id_col="row_id",
        categorical_cols=[],
        numeric_cols=[],
        protected_cols=[],
    )

    with pytest.raises(ValueError, match="requires learner-disjoint splitting"):
        _split(frame, spec, seed=0, test_size=0.30)
