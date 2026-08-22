from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def _as_series(values: Sequence[Any] | pd.Series, name: str) -> pd.Series:
    """Return a position-indexed one-dimensional Series with clear errors."""
    if isinstance(values, pd.Series):
        return values.reset_index(drop=True)
    try:
        return pd.Series(values, name=name)
    except Exception as exc:  # pragma: no cover - pandas supplies the details
        raise ValueError(f"{name} must be a one-dimensional sequence") from exc


def binary_group_split_indices(
    target: Sequence[Any] | pd.Series,
    groups: Sequence[Any] | pd.Series,
    *,
    test_size: float = 0.30,
    seed: int = 0,
    positive_label: Any = 1,
    n_candidates: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Choose a deterministic, approximately stratified group-disjoint split.

    The returned arrays contain positional row indices. Entire groups are assigned
    to either train or test. Among ``n_candidates`` seeded group-shuffle splits,
    the function chooses the split closest to both the requested row count and the
    requested positive/negative class counts. Both classes must be present in both
    partitions.

    This is intended for learner-level evaluation when a learner can contribute
    multiple rows. It balances the binary target at the row level; groups may
    contain one or both target classes.

    Parameters
    ----------
    target:
        Binary row-level target values.
    groups:
        Learner/group identifier for every row.
    test_size:
        Desired fraction of rows in the test partition.
    seed:
        Integer seed controlling the reproducible candidate sequence.
    positive_label:
        Which of the two observed labels is treated as positive.
    n_candidates:
        Number of group-disjoint candidates to search. More candidates can improve
        balance for unequal group sizes.

    Raises
    ------
    ValueError
        If inputs are invalid or a two-class split is impossible/not found.
    """
    y = _as_series(target, "target")
    group = _as_series(groups, "groups")

    if len(y) != len(group):
        raise ValueError(
            f"target and groups must have the same length; got {len(y)} and {len(group)}"
        )
    if len(y) < 2:
        raise ValueError("at least two rows are required for a train/test split")
    if y.isna().any():
        raise ValueError("target contains missing values; resolve them before splitting")
    if group.isna().any():
        raise ValueError("groups contains missing learner identifiers")
    if (
        not isinstance(test_size, Real)
        or isinstance(test_size, bool)
        or not 0 < float(test_size) < 1
    ):
        raise ValueError(
            f"test_size must be a number strictly between 0 and 1; got {test_size!r}"
        )
    if not isinstance(seed, Integral) or isinstance(seed, bool):
        raise ValueError(f"seed must be an integer; got {seed!r}")
    if (
        not isinstance(n_candidates, Integral)
        or isinstance(n_candidates, bool)
        or n_candidates < 1
    ):
        raise ValueError(f"n_candidates must be a positive integer; got {n_candidates!r}")

    classes = list(pd.unique(y))
    if len(classes) != 2:
        raise ValueError(
            "binary group splitting requires exactly two target classes; "
            f"observed {len(classes)}: {classes!r}"
        )
    if not any(label == positive_label for label in classes):
        raise ValueError(
            f"positive_label {positive_label!r} is not present in target classes {classes!r}"
        )

    try:
        n_groups = int(group.nunique(dropna=False))
    except TypeError as exc:
        raise ValueError(
            "groups must contain hashable scalar learner identifiers"
        ) from exc
    if n_groups < 2:
        raise ValueError(
            f"at least two distinct learner groups are required; observed {n_groups}"
        )
    requested_test_groups = int(np.ceil(float(test_size) * n_groups))
    if requested_test_groups >= n_groups:
        raise ValueError(
            f"test_size={float(test_size):g} with {n_groups} learner groups leaves no groups "
            "for training; reduce test_size or provide more groups"
        )

    positive = y.eq(positive_label).to_numpy(dtype=bool)
    negative = ~positive
    for class_name, class_mask in (("positive", positive), ("negative", negative)):
        class_group_count = int(group[class_mask].nunique(dropna=False))
        if class_group_count < 2:
            raise ValueError(
                f"the {class_name} class occurs in only {class_group_count} learner group(s); "
                "each class must occur in at least two groups so train and test can both contain it"
            )

    n_rows = len(y)
    total_positive = int(positive.sum())
    total_negative = n_rows - total_positive
    requested_test_size = float(test_size)
    target_test_rows = n_rows * requested_test_size
    target_test_positive = total_positive * requested_test_size
    target_test_negative = total_negative * requested_test_size

    splitter = GroupShuffleSplit(
        n_splits=int(n_candidates),
        test_size=requested_test_size,
        random_state=int(seed),
    )
    placeholder = np.zeros(n_rows, dtype=np.uint8)
    group_values = group.to_numpy()

    best_indices: tuple[np.ndarray, np.ndarray] | None = None
    best_score: tuple[float, float, float, float] | None = None

    try:
        candidates = splitter.split(placeholder, positive.astype(np.uint8), groups=group_values)
        for train_idx, test_idx in candidates:
            train_positive = int(positive[train_idx].sum())
            test_positive = int(positive[test_idx].sum())
            train_negative = len(train_idx) - train_positive
            test_negative = len(test_idx) - test_positive
            if min(train_positive, test_positive, train_negative, test_negative) == 0:
                continue

            size_error = abs(len(test_idx) - target_test_rows) / n_rows
            positive_allocation_error = abs(test_positive - target_test_positive) / total_positive
            negative_allocation_error = abs(test_negative - target_test_negative) / total_negative
            class_allocation_error = 0.5 * (
                positive_allocation_error + negative_allocation_error
            )
            test_prevalence_error = abs(test_positive / len(test_idx) - total_positive / n_rows)

            # The first two terms select the best joint size/class allocation.
            # Later terms give deterministic, interpretable tie-breaking.
            score = (
                size_error + class_allocation_error,
                max(size_error, class_allocation_error),
                size_error,
                test_prevalence_error,
            )
            if best_score is None or score < best_score:
                best_score = score
                best_indices = (train_idx.copy(), test_idx.copy())
    except TypeError as exc:
        raise ValueError(
            "learner group identifiers must be comparable scalar values suitable for grouping"
        ) from exc
    except ValueError as exc:
        raise ValueError(f"could not generate learner-group split candidates: {exc}") from exc

    if best_indices is None:
        raise ValueError(
            "could not find a group-disjoint split containing both target classes in train and test "
            f"after {int(n_candidates)} candidates; increase n_candidates or inspect class-by-group support"
        )

    train_idx, test_idx = best_indices
    train_groups = set(group.iloc[train_idx].tolist())
    test_groups = set(group.iloc[test_idx].tolist())
    if train_groups.intersection(test_groups):  # defensive invariant
        raise RuntimeError("internal error: learner groups overlap between train and test")

    return train_idx, test_idx


def binary_group_train_test_split(
    frame: pd.DataFrame,
    *,
    target_col: str,
    group_col: str,
    test_size: float = 0.30,
    seed: int = 0,
    positive_label: Any = 1,
    n_candidates: int = 512,
    reset_index: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a frame by learner group using :func:`binary_group_split_indices`.

    This wrapper has the same train/test return shape as the current experiment
    splitter, making later integration a direct replacement.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"frame must be a pandas DataFrame; got {type(frame).__name__}")
    missing_columns = [col for col in (target_col, group_col) if col not in frame.columns]
    if missing_columns:
        raise ValueError(f"frame is missing required column(s): {missing_columns}")

    train_idx, test_idx = binary_group_split_indices(
        frame[target_col],
        frame[group_col],
        test_size=test_size,
        seed=seed,
        positive_label=positive_label,
        n_candidates=n_candidates,
    )
    train = frame.iloc[train_idx].copy()
    test = frame.iloc[test_idx].copy()
    if reset_index:
        train = train.reset_index(drop=True)
        test = test.reset_index(drop=True)
    return train, test
