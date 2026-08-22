"""Tests-only prototypes for structured aggregate releases.

Nothing in this module is imported by the production experiment.  It provides a
small protocol harness for asking whether a released, target-conditional rank
matrix can improve a Summary-Card/IPF sample without giving the generator raw
learner rows.  It also contains the increment parameterization needed to test
temporal monotonicity by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from summit_la.config import DatasetSpec
from summit_la.generation.baselines import SummitLAGenerator
from summit_la.summary.card import SummaryCard


GLOBAL_BLOCK = "__GLOBAL__"


@dataclass(frozen=True)
class BoundedIPFSelection:
    """Canonical, hard-budgeted categorical scope for a tests-only IPF run."""

    selected_cols: tuple[str, ...]
    required_cols: tuple[str, ...]
    target_levels: tuple[Any, ...]
    categorical_levels: Mapping[str, tuple[str, ...]]
    actual_grid_cells: int
    max_cells: int


@dataclass(frozen=True)
class CanonicalConstraint:
    name: str
    dims: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]


@dataclass
class BoundedIPFResult:
    selection: BoundedIPFSelection
    canonical_constraints: tuple[CanonicalConstraint, ...]
    joint: pd.DataFrame
    convergence: tuple[float, ...]


def _group_key(value: Any) -> str:
    if pd.isna(value):
        return "missing"
    if isinstance(value, (int, np.integer)):
        return f"int:{int(value)}"
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return f"int:{int(value)}"
    return f"str:{value}"


def _canonical_target(value: Any) -> Any:
    if pd.isna(value):
        return "__MISSING__"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isfinite(numeric) and numeric.is_integer():
        return int(numeric)
    return str(value)


def _canonical_categorical_levels(card: SummaryCard, col: str) -> tuple[str, ...]:
    levels = {str(value) for value in card.categorical_levels.get(col, [])}
    return tuple(sorted(levels)) or ("__MISSING__",)


def _canonical_target_levels(card: SummaryCard) -> tuple[Any, ...]:
    target = card.get_table("target") if "target" in card.tables else pd.DataFrame()
    if card.target_col not in target.columns or target.empty:
        return (0, 1)
    levels = {_canonical_target(value) for value in target[card.target_col].tolist()}
    return tuple(sorted(levels, key=lambda value: (str(type(value)), str(value)))) or (0, 1)


def _canonical_required_cols(card: SummaryCard) -> tuple[str, ...]:
    categorical = set(card.categorical_cols)
    required = {col for col in card.protected_cols if col in categorical}
    normalized_pairs = sorted(
        {
            tuple(sorted((a, b)))
            for a, b in card.intersectional_pairs
            if a in categorical and b in categorical
        }
    )
    for pair in normalized_pairs:
        required.update(pair)
    return tuple(sorted(required))


def _optional_role(col: str) -> tuple[int, str]:
    course_order = {"course_id": 0, "code_module": 1, "code_presentation": 2}
    return (course_order.get(col, 3), col)


def select_bounded_ipf_protocol(
    card: SummaryCard,
    *,
    max_cells: int,
    joint_cols: Sequence[str] | None = None,
) -> BoundedIPFSelection:
    """Select a canonical IPF scope with a strict Cartesian-grid ceiling.

    Required columns are the union of protected columns and normalized
    intersection members.  Optional columns use a stable course-root-first,
    then column-name order.  Passing ``joint_cols=[]`` explicitly means a
    target-only grid and never falls back to all categorical columns.
    """

    if max_cells < 1:
        raise ValueError("max_cells must be positive")
    target_levels = _canonical_target_levels(card)
    target_cells = len(target_levels)
    if target_cells > max_cells:
        raise ValueError(
            f"required_cells={target_cells} exceeds max_cells={max_cells}"
        )
    canonical_levels = {
        col: _canonical_categorical_levels(card, col)
        for col in sorted(set(card.categorical_cols))
    }
    required = _canonical_required_cols(card)

    if joint_cols is not None:
        unknown = sorted(set(joint_cols).difference(canonical_levels))
        if unknown:
            raise ValueError(f"unknown explicit joint columns: {unknown}")
        selected = tuple(sorted(set(joint_cols), key=_optional_role))
        actual = target_cells
        for col in selected:
            actual *= len(canonical_levels[col])
        if actual > max_cells:
            raise ValueError(
                f"explicit_cells={actual} exceeds max_cells={max_cells}"
            )
        return BoundedIPFSelection(
            selected_cols=selected,
            required_cols=tuple(col for col in required if col in selected),
            target_levels=target_levels,
            categorical_levels={col: canonical_levels[col] for col in selected},
            actual_grid_cells=int(actual),
            max_cells=int(max_cells),
        )

    required_cells = target_cells
    for col in required:
        required_cells *= len(canonical_levels[col])
    if required_cells > max_cells:
        raise ValueError(
            f"required_cells={required_cells} exceeds max_cells={max_cells}"
        )

    selected = list(required)
    actual = required_cells
    optional = sorted(set(canonical_levels).difference(required), key=_optional_role)
    for col in optional:
        candidate_cells = actual * len(canonical_levels[col])
        if candidate_cells <= max_cells:
            selected.append(col)
            actual = candidate_cells
    return BoundedIPFSelection(
        selected_cols=tuple(selected),
        required_cols=required,
        target_levels=target_levels,
        categorical_levels={col: canonical_levels[col] for col in selected},
        actual_grid_cells=int(actual),
        max_cells=int(max_cells),
    )


def _canonical_constraints(
    card: SummaryCard,
    selection: BoundedIPFSelection,
) -> tuple[CanonicalConstraint, ...]:
    allowed = set(selection.selected_cols + (card.target_col,))
    constraints: list[CanonicalConstraint] = []
    for name, released in card.tables.items():
        dims = tuple(released.dims)
        if not set(dims).issubset(allowed):
            continue
        table = released.to_frame().copy()
        if table.empty or "count" not in table.columns:
            continue
        for col in dims:
            if col == card.target_col:
                table[col] = table[col].map(_canonical_target)
            else:
                table[col] = table[col].astype(str)
        table["count"] = pd.to_numeric(table["count"], errors="coerce").fillna(0.0)
        table = table.groupby(list(dims), dropna=False, as_index=False)["count"].sum()
        table = table.sort_values(
            list(dims),
            key=lambda values: values.astype(str),
            kind="mergesort",
        ).reset_index(drop=True)
        rows = tuple(
            tuple(row[col] for col in dims) + (float(row["count"]),)
            for _, row in table.iterrows()
        )
        constraints.append(CanonicalConstraint(name=name, dims=dims, rows=rows))
    return tuple(
        sorted(constraints, key=lambda item: (len(item.dims), item.dims, item.name))
    )


def run_bounded_ipf_protocol(
    card: SummaryCard,
    *,
    max_cells: int,
    joint_cols: Sequence[str] | None = None,
    max_iter: int = 100,
    tol: float = 1e-6,
    smoothing: float = 1e-9,
) -> BoundedIPFResult:
    """Run a deterministic tests-only IPF with canonical constraints."""

    selection = select_bounded_ipf_protocol(
        card, max_cells=max_cells, joint_cols=joint_cols
    )
    columns = list(selection.selected_cols) + [card.target_col]
    levels = [selection.categorical_levels[col] for col in selection.selected_cols]
    levels.append(selection.target_levels)
    joint = pd.DataFrame(list(product(*levels)), columns=columns)
    joint["weight"] = 1.0 / len(joint)
    constraints = _canonical_constraints(card, selection)
    convergence: list[float] = []
    for _ in range(max_iter):
        max_change = 0.0
        for constraint in constraints:
            dims = list(constraint.dims)
            released = pd.DataFrame(
                constraint.rows, columns=dims + ["count"]
            )
            current = joint.groupby(dims, dropna=False)["weight"].sum().reset_index(
                name="current"
            )
            adjustment = released.merge(current, on=dims, how="left")
            adjustment["current"] = adjustment["current"].fillna(0.0)
            adjustment["target_prob"] = adjustment["count"] / float(card.n)
            adjustment["factor"] = adjustment["target_prob"] / (
                adjustment["current"] + smoothing
            )
            adjustment["factor"] = adjustment["factor"].replace(
                [np.inf, -np.inf], 1.0
            ).clip(0.0, 1e6)
            before = joint["weight"].to_numpy(copy=True)
            joint = joint.merge(adjustment[dims + ["factor"]], on=dims, how="left")
            joint["weight"] *= joint["factor"].fillna(1.0)
            joint = joint.drop(columns="factor")
            total = joint["weight"].sum()
            if total > 0:
                joint["weight"] /= total
            max_change = max(
                max_change,
                float(np.max(np.abs(joint["weight"].to_numpy() - before))),
            )
        convergence.append(max_change)
        if max_change < tol:
            break
    joint = joint.sort_values(
        columns,
        key=lambda values: values.astype(str),
        kind="mergesort",
    ).reset_index(drop=True)
    if len(joint) != selection.actual_grid_cells or len(joint) > max_cells:
        raise RuntimeError("bounded IPF violated its declared hard grid budget")
    return BoundedIPFResult(
        selection=selection,
        canonical_constraints=constraints,
        joint=joint,
        convergence=tuple(convergence),
    )


def sample_bounded_ipf_protocol(
    result: BoundedIPFResult,
    *,
    n: int,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    probabilities = result.joint["weight"].to_numpy(dtype=float)
    probabilities = probabilities / probabilities.sum()
    indices = rng.choice(len(result.joint), size=n, replace=True, p=probabilities)
    return result.joint.iloc[indices].drop(columns="weight").reset_index(drop=True)


def _nearest_correlation(matrix: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    """Return a deterministic positive-semidefinite correlation matrix."""

    corr = np.asarray(matrix, dtype=float)
    corr = np.where(np.isfinite(corr), corr, 0.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    eigenvalues = np.maximum(eigenvalues, floor)
    corr = (eigenvectors * eigenvalues) @ eigenvectors.T
    scale = np.sqrt(np.maximum(np.diag(corr), floor))
    corr = corr / np.outer(scale, scale)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def _spearman_matrix(
    frame: pd.DataFrame,
    numeric_cols: Sequence[str],
    min_pair_count: int,
) -> np.ndarray:
    values = frame.loc[:, list(numeric_cols)].apply(pd.to_numeric, errors="coerce")
    size = len(numeric_cols)
    corr = np.eye(size, dtype=float)
    for left in range(size):
        for right in range(left + 1, size):
            pair = values.iloc[:, [left, right]].dropna()
            rho = 0.0
            if len(pair) >= min_pair_count:
                candidate = pair.iloc[:, 0].corr(pair.iloc[:, 1], method="spearman")
                if pd.notna(candidate):
                    rho = float(candidate)
            corr[left, right] = corr[right, left] = rho
    return _nearest_correlation(corr)


@dataclass(frozen=True)
class ReleasedRankStructure:
    """Aggregate-only rank structure passed to the tests-only generator."""

    numeric_cols: tuple[str, ...]
    group_col: str | None
    min_pair_count: int
    correlations: Mapping[str, np.ndarray]
    group_counts: Mapping[str, int]

    def public_payload(self) -> dict[str, Any]:
        return {
            "numeric_cols": list(self.numeric_cols),
            "group_col": self.group_col,
            "min_pair_count": int(self.min_pair_count),
            "correlations": {
                key: np.asarray(value, dtype=float).tolist()
                for key, value in self.correlations.items()
            },
            "group_counts": {key: int(value) for key, value in self.group_counts.items()},
        }


def release_rank_structure(
    training_frame: pd.DataFrame,
    numeric_cols: Sequence[str],
    *,
    group_col: str | None = None,
    min_pair_count: int = 10,
) -> ReleasedRankStructure:
    """Extract global and optional group-conditional aggregate rank matrices.

    This function represents the institution-side release step.  The returned
    object contains matrices and group counts only; row values are not retained.
    """

    cols = tuple(numeric_cols)
    if len(cols) < 2:
        raise ValueError("rank structure requires at least two numerical columns")
    missing = [col for col in cols if col not in training_frame.columns]
    if group_col is not None and group_col not in training_frame.columns:
        missing.append(group_col)
    if missing:
        raise ValueError(f"training frame is missing required columns: {missing}")
    if min_pair_count < 2:
        raise ValueError("min_pair_count must be at least 2")

    correlations: dict[str, np.ndarray] = {
        GLOBAL_BLOCK: _spearman_matrix(training_frame, cols, min_pair_count)
    }
    counts: dict[str, int] = {GLOBAL_BLOCK: int(len(training_frame))}
    if group_col is not None:
        for value, group in training_frame.groupby(group_col, dropna=False, sort=True):
            if len(group) < min_pair_count:
                continue
            key = _group_key(value)
            correlations[key] = _spearman_matrix(group, cols, min_pair_count)
            counts[key] = int(len(group))
    return ReleasedRankStructure(
        numeric_cols=cols,
        group_col=group_col,
        min_pair_count=int(min_pair_count),
        correlations=correlations,
        group_counts=counts,
    )


def inject_released_rank_structure(
    synthetic_frame: pd.DataFrame,
    release: ReleasedRankStructure,
    *,
    seed: int = 0,
) -> pd.DataFrame:
    """Rank-reorder existing values while preserving every marginal multiset."""

    required = list(release.numeric_cols)
    if release.group_col is not None:
        required.append(release.group_col)
    missing = [col for col in required if col not in synthetic_frame.columns]
    if missing:
        raise ValueError(f"synthetic frame is missing required columns: {missing}")

    out = synthetic_frame.copy()
    rng = np.random.default_rng(seed)
    if release.group_col is None:
        blocks = [(GLOBAL_BLOCK, np.arange(len(out), dtype=int))]
    else:
        encoded = out[release.group_col].map(_group_key).to_numpy(dtype=str)
        blocks = [(key, np.flatnonzero(encoded == key)) for key in sorted(set(encoded))]

    for key, positions in blocks:
        if len(positions) == 0:
            continue
        corr = np.asarray(
            release.correlations.get(key, release.correlations[GLOBAL_BLOCK]),
            dtype=float,
        )
        latent = rng.multivariate_normal(
            mean=np.zeros(len(release.numeric_cols), dtype=float),
            cov=_nearest_correlation(corr),
            size=len(positions),
            check_valid="raise",
        )
        for feature_index, feature in enumerate(release.numeric_cols):
            column_index = out.columns.get_loc(feature)
            original = pd.to_numeric(
                out.iloc[positions, column_index], errors="coerce"
            ).to_numpy(dtype=float)
            finite_relative = np.flatnonzero(np.isfinite(original))
            if len(finite_relative) < 2:
                continue
            destination_relative = finite_relative[
                np.argsort(latent[finite_relative, feature_index], kind="mergesort")
            ]
            destination = positions[destination_relative]
            out.iloc[destination, column_index] = np.sort(original[finite_relative])
    return out


def released_rank_mae(
    candidate: pd.DataFrame,
    release: ReleasedRankStructure,
) -> float:
    """Mean absolute off-diagonal error against released rank matrices."""

    if release.group_col is None:
        blocks = [(GLOBAL_BLOCK, candidate)]
    else:
        blocks = []
        encoded = candidate[release.group_col].map(_group_key)
        for key in release.correlations:
            if key == GLOBAL_BLOCK:
                continue
            block = candidate.loc[encoded.eq(key)]
            if len(block) >= release.min_pair_count:
                blocks.append((key, block))
    errors: list[float] = []
    triangle = np.triu_indices(len(release.numeric_cols), k=1)
    for key, block in blocks:
        observed = _spearman_matrix(
            block, release.numeric_cols, release.min_pair_count
        )
        expected = np.asarray(release.correlations[key], dtype=float)
        errors.extend(np.abs(observed[triangle] - expected[triangle]).tolist())
    return float(np.mean(errors)) if errors else float("nan")


def generate_ipf_rank_synthetic(
    card: SummaryCard,
    release: ReleasedRankStructure,
    *,
    n: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Generate from the existing IPF/SUMMIT protocol, then inject released ranks."""

    base = SummitLAGenerator(card, seed=seed).generate(n=n)
    return inject_released_rank_structure(base, release, seed=seed + 10_003)


def cumulative_to_increments(
    frame: pd.DataFrame,
    cumulative_cols: Sequence[str],
    *,
    increment_cols: Sequence[str] | None = None,
    tolerance: float = 1e-12,
) -> pd.DataFrame:
    """Convert valid cumulative trajectories into non-negative increments."""

    names = list(increment_cols or [f"delta__{col}" for col in cumulative_cols])
    if len(names) != len(cumulative_cols):
        raise ValueError("increment_cols and cumulative_cols must have equal length")
    cumulative = frame.loc[:, list(cumulative_cols)].apply(pd.to_numeric, errors="raise")
    values = cumulative.to_numpy(dtype=float)
    increments = np.diff(
        np.column_stack([np.zeros(len(values), dtype=float), values]), axis=1
    )
    if np.any(increments < -tolerance):
        raise ValueError("cumulative source contains a decreasing trajectory")
    return pd.DataFrame(np.maximum(increments, 0.0), columns=names, index=frame.index)


def increments_to_cumulative(
    frame: pd.DataFrame,
    increment_cols: Sequence[str],
    *,
    cumulative_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Clip sampled increments at zero and accumulate, guaranteeing monotonicity."""

    names = list(cumulative_cols or [f"cumulative__{col}" for col in increment_cols])
    if len(names) != len(increment_cols):
        raise ValueError("cumulative_cols and increment_cols must have equal length")
    increments = frame.loc[:, list(increment_cols)].apply(pd.to_numeric, errors="raise")
    cumulative = np.cumsum(np.maximum(increments.to_numpy(dtype=float), 0.0), axis=1)
    return pd.DataFrame(cumulative, columns=names, index=frame.index)


def monotonic_violation_rate(
    frame: pd.DataFrame,
    cumulative_cols: Sequence[str],
    *,
    tolerance: float = 1e-12,
) -> float:
    values = frame.loc[:, list(cumulative_cols)].apply(pd.to_numeric, errors="coerce")
    invalid = np.any(np.diff(values.to_numpy(dtype=float), axis=1) < -tolerance, axis=1)
    return float(np.mean(invalid)) if len(invalid) else 0.0


def demo_frame(n: int = 2_000, seed: int = 0) -> pd.DataFrame:
    """Deterministic fixture with different target-conditional rank structure."""

    if n < 100:
        raise ValueError("demo_frame requires at least 100 rows")
    rng = np.random.default_rng(seed)
    target = rng.integers(0, 2, size=n)
    base = rng.normal(size=n)
    noise = rng.normal(scale=0.20, size=(n, 2))
    feature_b = np.where(target == 0, base + noise[:, 0], -base + noise[:, 0])
    feature_c = np.where(target == 0, -base + noise[:, 1], 0.7 * base + noise[:, 1])
    return pd.DataFrame(
        {
            "learner_id": [f"D{i:06d}" for i in range(n)],
            "target": target,
            "group": np.where(base > 0, "A", "B"),
            "feature_a": base + 0.4 * target,
            "feature_b": feature_b + 0.2 * target,
            "feature_c": feature_c - 0.3 * target,
        }
    )


def demo_spec() -> DatasetSpec:
    return DatasetSpec(
        name="tests_only_rank_demo",
        target_col="target",
        id_col="learner_id",
        categorical_cols=["group"],
        numeric_cols=["feature_a", "feature_b", "feature_c"],
        protected_cols=["group"],
        intersectional_pairs=[],
        positive_label=1,
    )
