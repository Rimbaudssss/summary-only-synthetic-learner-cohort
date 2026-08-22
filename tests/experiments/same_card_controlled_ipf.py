"""Tests-only canonical and controlled-integerized SUMMIT-S4 prototype.

The generator accepts exactly one serialized :class:`SummaryCard`.  It does
not add fields, release a sidecar, inspect learner rows, or infer unreported
cross-feature dependencies.  Public schema FDs are an explicit post-processing
arm so their fidelity effect can be measured separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from experiments.factorized_ipf import FunctionalDependency, public_schema_fds
from experiments.task_aware_forest import (
    _fit_to_integer_margins,
    _integral_transport,
    _round_matrix_preserving_margins,
)
from summit_la.generation.numeric import ConditionalMomentSampler
from summit_la.summary.card import SummaryCard


PROTOCOL_VERSION = "same-card-controlled-ipf-v1"


@dataclass(frozen=True)
class CanonicalConstraint:
    name: str
    dims: tuple[str, ...]
    group_index: np.ndarray
    target_probabilities: np.ndarray
    released_group_count: int


@dataclass
class CanonicalIPFFit:
    joint_cols: tuple[str, ...]
    states: pd.DataFrame
    constraints: tuple[CanonicalConstraint, ...]
    convergence: tuple[float, ...]
    max_probability_residual: float
    mean_probability_residual: float
    max_cells: int


def canonical_target(value: Any) -> Any:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isfinite(number) and number.is_integer():
        return int(number)
    return str(value)


def canonical_target_counts(card: SummaryCard) -> dict[Any, int]:
    table = card.get_table("target").copy()
    table[card.target_col] = table[card.target_col].map(canonical_target)
    table["count"] = pd.to_numeric(table["count"], errors="raise")
    grouped = table.groupby(card.target_col, dropna=False)["count"].sum()
    if not np.isclose(float(grouped.sum()), float(card.n)):
        raise ValueError("controlled integerization requires a complete target table")
    if not np.allclose(grouped.to_numpy(), np.rint(grouped.to_numpy())):
        raise ValueError("target counts must be integral")
    return {
        target: int(round(float(count)))
        for target, count in sorted(grouped.items(), key=lambda item: str(item[0]))
    }


def canonical_joint_columns(
    card: SummaryCard,
    *,
    max_cells: int = 200_000,
) -> tuple[str, ...]:
    """Canonical form of the existing bounded-IPF priority protocol.

    Priority tiers are unchanged: protected/intersectional audit variables,
    the public course tuple, then remaining categoricals.  Ordering inside the
    data-driven tiers is lexical, so serialized dictionary/list order cannot
    change the selected set.  Unlike production, no first column may exceed the
    hard state budget.
    """

    if max_cells < 1:
        raise ValueError("max_cells must be positive")
    categorical = set(card.categorical_cols)
    audit = set(card.protected_cols)
    audit.update(value for pair in card.intersectional_pairs for value in pair)
    tier_one = sorted(categorical.intersection(audit))
    course = [
        col
        for col in ("course_id", "code_module", "code_presentation")
        if col in categorical and col not in tier_one
    ]
    remainder = sorted(categorical.difference(tier_one).difference(course))
    ordered = tier_one + course + remainder
    target_levels = max(1, len(canonical_target_counts(card)))
    selected: list[str] = []
    state_count = target_levels
    for col in ordered:
        levels = max(1, len({str(v) for v in card.categorical_levels[col]}))
        if state_count * levels <= max_cells:
            selected.append(col)
            state_count *= levels
    return tuple(selected)


def _canonical_table(
    card: SummaryCard,
    name: str,
) -> tuple[tuple[str, ...], pd.DataFrame]:
    released = card.tables[name]
    dims = tuple(released.dims)
    table = released.to_frame().copy()
    for dim in dims:
        if dim == card.target_col:
            table[dim] = table[dim].map(canonical_target)
        else:
            table[dim] = table[dim].astype(str)
    table["count"] = pd.to_numeric(table["count"], errors="raise").astype(float)
    table = (
        table.groupby(list(dims), as_index=False, dropna=False)["count"]
        .sum()
        .sort_values(
            list(dims),
            key=lambda column: column.astype(str),
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    return dims, table


def _canonical_states(
    card: SummaryCard,
    joint_cols: Sequence[str],
) -> pd.DataFrame:
    levels: list[tuple[Any, ...]] = [
        tuple(sorted({str(v) for v in card.categorical_levels[col]}))
        for col in joint_cols
    ]
    levels.append(tuple(canonical_target_counts(card)))
    states = pd.DataFrame(
        product(*levels), columns=list(joint_cols) + [card.target_col]
    )
    states[card.target_col] = states[card.target_col].map(canonical_target)
    states["weight"] = 1.0 / max(len(states), 1)
    return states


def _constraint(
    states: pd.DataFrame,
    *,
    name: str,
    dims: tuple[str, ...],
    table: pd.DataFrame,
    card_n: int,
) -> CanonicalConstraint:
    keys = [tuple(row) for row in table[list(dims)].itertuples(index=False, name=None)]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate released keys in {name}")
    key_index = {key: index for index, key in enumerate(keys)}
    complement_index = len(keys)
    groups = np.fromiter(
        (
            key_index.get(tuple(row), complement_index)
            for row in states[list(dims)].itertuples(index=False, name=None)
        ),
        dtype=np.int32,
        count=len(states),
    )
    unreachable = [
        keys[index]
        for index in range(len(keys))
        if not np.any(groups == index)
    ]
    if unreachable:
        raise ValueError(f"released cells are outside the canonical grid: {unreachable[:3]}")
    released_probabilities = table["count"].to_numpy(dtype=float) / float(card_n)
    complement = 1.0 - float(released_probabilities.sum())
    if complement < -1e-10:
        raise ValueError(f"released mass exceeds card.n in {name}")
    if abs(complement) < 1e-12:
        complement = 0.0
    targets = np.append(released_probabilities, max(0.0, complement))
    return CanonicalConstraint(
        name=name,
        dims=dims,
        group_index=groups,
        target_probabilities=targets,
        released_group_count=len(keys),
    )


def fit_canonical_ipf(
    card: SummaryCard,
    *,
    max_cells: int = 200_000,
    max_iter: int = 1_000,
    tol: float = 1e-11,
) -> CanonicalIPFFit:
    joint_cols = canonical_joint_columns(card, max_cells=max_cells)
    states = _canonical_states(card, joint_cols)
    if len(states) > max_cells:
        raise ValueError(f"hard state budget exceeded: {len(states)} > {max_cells}")
    allowed = set(joint_cols) | {card.target_col}
    constraints: list[CanonicalConstraint] = []
    for name in sorted(card.tables):
        dims, table = _canonical_table(card, name)
        if not set(dims).issubset(allowed) or table.empty:
            continue
        constraints.append(
            _constraint(
                states,
                name=name,
                dims=dims,
                table=table,
                card_n=card.n,
            )
        )
    constraints.sort(key=lambda item: (len(item.dims), item.dims, item.name))

    weights = states["weight"].to_numpy(dtype=float)
    convergence: list[float] = []
    for _ in range(max_iter):
        max_change = 0.0
        for constraint in constraints:
            current = np.bincount(
                constraint.group_index,
                weights=weights,
                minlength=len(constraint.target_probabilities),
            )
            target = constraint.target_probabilities
            if np.any((current <= 0) & (target > 0)):
                raise RuntimeError(f"positive target is unreachable in {constraint.name}")
            factors = np.divide(
                target,
                current,
                out=np.ones_like(target),
                where=current > 0,
            )
            before = weights.copy()
            weights *= factors[constraint.group_index]
            total = float(weights.sum())
            if total <= 0:
                raise RuntimeError("canonical IPF lost all probability mass")
            weights /= total
            max_change = max(max_change, float(np.max(np.abs(weights - before))))
        convergence.append(max_change)
        if max_change < tol:
            break

    residuals: list[float] = []
    for constraint in constraints:
        current = np.bincount(
            constraint.group_index,
            weights=weights,
            minlength=len(constraint.target_probabilities),
        )
        residuals.extend(
            np.abs(current - constraint.target_probabilities).tolist()
        )
    states["weight"] = weights
    return CanonicalIPFFit(
        joint_cols=joint_cols,
        states=states,
        constraints=tuple(constraints),
        convergence=tuple(convergence),
        max_probability_residual=float(max(residuals, default=0.0)),
        mean_probability_residual=float(np.mean(residuals)) if residuals else 0.0,
        max_cells=int(max_cells),
    )


def _namespaced_rng(seed: int, namespace: str) -> np.random.Generator:
    digest = sha256(
        f"{PROTOCOL_VERSION}|{int(seed)}|{namespace}".encode("utf-8")
    ).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little", signed=False))


def _namespaced_seed(seed: int, namespace: str) -> int:
    digest = sha256(
        f"{PROTOCOL_VERSION}|{int(seed)}|{namespace}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "little", signed=False)


def controlled_counts(probabilities: np.ndarray, n: int) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = np.maximum(probabilities, 0.0)
    if len(probabilities) == 0 or probabilities.sum() <= 0:
        raise ValueError("cannot integerize an empty distribution")
    probabilities /= probabilities.sum()
    expected = probabilities * int(n)
    counts = np.floor(expected + 1e-12).astype(int)
    remainder = int(n) - int(counts.sum())
    fractional = expected - counts
    order = np.lexsort((np.arange(len(counts)), -fractional))
    if remainder > 0:
        counts[order[:remainder]] += 1
    elif remainder < 0:
        removable = [index for index in order[::-1] if counts[index] > 0]
        counts[removable[: -remainder]] -= 1
    return counts


def _scaled_target_counts(card: SummaryCard, n: int) -> dict[Any, int]:
    source = canonical_target_counts(card)
    keys = tuple(source)
    counts = controlled_counts(np.asarray([source[key] for key in keys], dtype=float), n)
    return {key: int(value) for key, value in zip(keys, counts)}


def _complete_node_target_counts(
    card: SummaryCard,
    col: str,
    target: Any,
    n_target: int,
) -> tuple[tuple[str, ...], np.ndarray]:
    levels, targets, source = _complete_node_target_matrix(card, col)
    normalized_target = canonical_target(target)
    if normalized_target not in targets:
        raise ValueError(f"unknown target label {target!r} for {col}")
    target_index = targets.index(normalized_target)
    source_counts = source[:, target_index]
    source_target_n = canonical_target_counts(card)[normalized_target]
    if int(n_target) == source_target_n:
        return levels, source_counts.copy()
    if int(n_target) == 0:
        return levels, np.zeros(len(levels), dtype=int)
    return levels, controlled_counts(source_counts, int(n_target))


def _complete_node_target_matrix(
    card: SummaryCard,
    col: str,
) -> tuple[tuple[str, ...], tuple[Any, ...], np.ndarray]:
    """Complete anonymous node-by-target cells under both public margins.

    Released node-by-target cells remain fixed.  Their anonymous complement is
    transported so target totals and every released ``marginal::<col>`` cell
    are simultaneously exact.  Unreleased marginal levels retain only their
    public lower bounds and split remaining mass deterministically.
    """

    levels = tuple(sorted({str(v) for v in card.categorical_levels[col]}))
    target_counts = canonical_target_counts(card)
    targets = tuple(target_counts)
    level_index = {value: index for index, value in enumerate(levels)}
    target_index = {value: index for index, value in enumerate(targets)}
    table_name = f"group_outcome::{col}"
    if table_name not in card.tables:
        raise ValueError(f"missing public conditional table: {table_name}")
    table = card.get_table(table_name).copy()
    table[col] = table[col].astype(str)
    table[card.target_col] = table[card.target_col].map(canonical_target)
    table["count"] = pd.to_numeric(table["count"], errors="raise").astype(float)
    if not np.allclose(table["count"], np.rint(table["count"])):
        raise ValueError(f"{table_name} counts must be integral")
    fixed = np.zeros((len(levels), len(targets)), dtype=int)
    public_mask = np.zeros_like(fixed, dtype=bool)
    grouped = table.groupby([col, card.target_col], as_index=False)["count"].sum()
    for level, target_value, count in grouped.itertuples(index=False, name=None):
        if level not in level_index or target_value not in target_index:
            raise ValueError(f"{table_name} contains a key outside Card levels")
        row = level_index[level]
        column = target_index[target_value]
        fixed[row, column] = int(round(float(count)))
        public_mask[row, column] = True

    target_totals = np.asarray([target_counts[value] for value in targets], dtype=int)
    target_residual = target_totals - fixed.sum(axis=0)
    if (target_residual < 0).any():
        raise ValueError(f"released {table_name} cells exceed target totals")

    marginal_name = f"marginal::{col}"
    marginal_lookup: dict[str, int] = {}
    if marginal_name in card.tables:
        marginal = card.get_table(marginal_name).copy()
        marginal[col] = marginal[col].astype(str)
        marginal["count"] = pd.to_numeric(
            marginal["count"], errors="raise"
        ).astype(float)
        if not np.allclose(marginal["count"], np.rint(marginal["count"])):
            raise ValueError(f"{marginal_name} counts must be integral")
        marginal_lookup = {
            str(level): int(round(float(count)))
            for level, count in marginal.groupby(col)["count"].sum().items()
        }
        unknown = sorted(set(marginal_lookup).difference(level_index))
        if unknown:
            raise ValueError(f"{marginal_name} contains unknown levels: {unknown}")

    fixed_by_level = fixed.sum(axis=1)
    desired_by_level = fixed_by_level.copy()
    released_level = np.asarray(
        [level in marginal_lookup for level in levels], dtype=bool
    )
    for row, level in enumerate(levels):
        if released_level[row]:
            desired_by_level[row] = marginal_lookup[level]
    if (desired_by_level < fixed_by_level).any():
        raise ValueError(f"released {table_name} cells exceed public marginal totals")
    remaining = int(card.n) - int(desired_by_level.sum())
    anonymous_levels = ~released_level
    if remaining < 0:
        raise ValueError(f"public {marginal_name} mass exceeds card.n")
    if remaining and not anonymous_levels.any():
        raise ValueError(
            f"{marginal_name} has unexplained mass without anonymous levels"
        )
    if remaining:
        weights = (fixed_by_level + 1).astype(float)
        weights[~anonymous_levels] = 0.0
        desired_by_level += controlled_counts(weights, remaining)
    if int(desired_by_level.sum()) != int(card.n):
        raise RuntimeError(f"completed {marginal_name} changed total n")

    level_residual = desired_by_level - fixed_by_level
    if int(level_residual.sum()) != int(target_residual.sum()):
        raise ValueError(f"{table_name} complements have incompatible totals")
    residual = np.zeros_like(fixed)
    if int(level_residual.sum()):
        allowed = ~public_mask
        preference = np.outer(level_residual, target_residual).astype(float)
        try:
            fitted = _fit_to_integer_margins(
                preference,
                level_residual,
                target_residual,
                allowed_mask=allowed,
            )
            residual = _round_matrix_preserving_margins(
                fitted,
                level_residual,
                target_residual,
                allowed_mask=allowed,
            )
        except RuntimeError:
            residual = _integral_transport(
                level_residual,
                target_residual,
                allowed,
                preference=preference,
            )
    completed = fixed + residual
    if not np.array_equal(completed.sum(axis=0), target_totals):
        raise RuntimeError(f"completed {table_name} misses target totals")
    if not np.array_equal(completed.sum(axis=1), desired_by_level):
        raise RuntimeError(f"completed {table_name} misses marginal totals")
    return levels, targets, completed


def _repair_column_margin(
    states: pd.DataFrame,
    counts: np.ndarray,
    weights: np.ndarray,
    joint_cols: Sequence[str],
    col: str,
    target: Any,
    levels: Sequence[str],
    desired: np.ndarray,
    key_index: Mapping[tuple[Any, ...], int],
    target_col: str,
) -> None:
    mask = states[target_col].eq(target).to_numpy()
    current = np.asarray(
        [int(counts[mask & states[col].eq(level).to_numpy()].sum()) for level in levels]
    )
    delta = desired.astype(int) - current
    if not delta.any():
        return
    donor_remaining = {index: int(-value) for index, value in enumerate(delta) if value < 0}
    receiver_remaining = {index: int(value) for index, value in enumerate(delta) if value > 0}
    if sum(donor_remaining.values()) != sum(receiver_remaining.values()):
        raise RuntimeError(f"incompatible repair totals for {col}|{target}")
    columns = list(joint_cols) + [target_col]
    col_index = columns.index(col)
    for donor_level_index in sorted(donor_remaining):
        donor_level = str(levels[donor_level_index])
        source_indices = np.flatnonzero(
            mask & states[col].eq(donor_level).to_numpy() & (counts > 0)
        )
        source_indices = sorted(
            source_indices,
            key=lambda index: (-int(counts[index]), tuple(states.iloc[index][columns].astype(str))),
        )
        remaining = donor_remaining[donor_level_index]
        for source_index in source_indices:
            if remaining <= 0:
                break
            source_key = list(states.iloc[source_index][columns])
            candidate_receivers: list[tuple[float, int, int]] = []
            for receiver_level_index, receiver_need in receiver_remaining.items():
                if receiver_need <= 0:
                    continue
                receiver_key = list(source_key)
                receiver_key[col_index] = str(levels[receiver_level_index])
                destination = key_index[tuple(receiver_key)]
                ratio = float(weights[destination] / max(weights[source_index], 1e-300))
                candidate_receivers.append((-ratio, receiver_level_index, destination))
            for _, receiver_level_index, destination in sorted(candidate_receivers):
                available = min(
                    int(counts[source_index]),
                    remaining,
                    receiver_remaining[receiver_level_index],
                )
                if available <= 0:
                    continue
                counts[source_index] -= available
                counts[destination] += available
                remaining -= available
                receiver_remaining[receiver_level_index] -= available
                if remaining <= 0:
                    break
        if remaining:
            raise RuntimeError(f"could not repair {col}|{target} margin")
    if any(value for value in receiver_remaining.values()):
        raise RuntimeError(f"unfilled receiver margin for {col}|{target}")


def controlled_joint_counts(
    card: SummaryCard,
    fit: CanonicalIPFFit,
    *,
    n: int | None = None,
) -> np.ndarray:
    """Largest-remainder full-joint counts with an exact target margin."""

    n = int(card.n if n is None else n)
    states = fit.states
    weights = states["weight"].to_numpy(dtype=float)
    target_counts = _scaled_target_counts(card, n)
    counts = np.zeros(len(states), dtype=int)
    for target, target_n in target_counts.items():
        indices = np.flatnonzero(states[card.target_col].eq(target).to_numpy())
        conditional = weights[indices]
        counts[indices] = controlled_counts(conditional, target_n)

    if int(counts.sum()) != n:
        raise RuntimeError("controlled joint counts changed total n")
    return counts


def _complete_public_edge(
    card: SummaryCard,
    left: str,
    right: str,
    released: pd.DataFrame,
    target: Any,
    target_n: int,
) -> tuple[tuple[str, ...], tuple[str, ...], np.ndarray]:
    """Fix released cells and allocate only their anonymous complement."""

    left_levels, left_counts = _complete_node_target_counts(
        card, left, target, target_n
    )
    right_levels, right_counts = _complete_node_target_counts(
        card, right, target, target_n
    )
    group = released.copy()
    group[left] = group[left].astype(str)
    group[right] = group[right].astype(str)
    group[card.target_col] = group[card.target_col].map(canonical_target)
    group["count"] = pd.to_numeric(group["count"], errors="raise")
    group = group.loc[group[card.target_col].eq(target)]
    fixed = (
        group.pivot_table(
            index=left,
            columns=right,
            values="count",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reindex(index=left_levels, columns=right_levels, fill_value=0.0)
        .to_numpy(dtype=float)
    )
    if not np.allclose(fixed, np.rint(fixed)):
        raise ValueError("released edge counts must be integral")
    fixed = np.rint(fixed).astype(int)
    public_mask = np.zeros_like(fixed, dtype=bool)
    left_index = {value: index for index, value in enumerate(left_levels)}
    right_index = {value: index for index, value in enumerate(right_levels)}
    for a, b in group[[left, right]].itertuples(index=False, name=None):
        public_mask[left_index[str(a)], right_index[str(b)]] = True
    row_residual = left_counts - fixed.sum(axis=1)
    col_residual = right_counts - fixed.sum(axis=0)
    if (row_residual < 0).any() or (col_residual < 0).any():
        raise ValueError("released edge cells exceed public node margins")
    if int(row_residual.sum()) != int(col_residual.sum()):
        raise ValueError("edge complement has incompatible public node margins")
    residual = np.zeros_like(fixed)
    if row_residual.sum():
        allowed = ~public_mask
        initial = np.outer(row_residual, col_residual).astype(float)
        try:
            fitted = _fit_to_integer_margins(
                initial,
                row_residual,
                col_residual,
                allowed_mask=allowed,
            )
            residual = _round_matrix_preserving_margins(
                fitted,
                row_residual,
                col_residual,
                allowed_mask=allowed,
            )
        except RuntimeError:
            residual = _integral_transport(
                row_residual,
                col_residual,
                allowed,
                preference=initial,
            )
    return left_levels, right_levels, fixed + residual


def _intersection_edges(
    card: SummaryCard,
    joint_cols: Sequence[str],
) -> tuple[tuple[str, str, pd.DataFrame], ...]:
    allowed = set(joint_cols)
    edges: list[tuple[str, str, pd.DataFrame]] = []
    seen: set[tuple[str, str]] = set()
    for first, second in card.intersectional_pairs:
        if first not in allowed or second not in allowed:
            continue
        pair = tuple(sorted((first, second)))
        if pair in seen:
            continue
        name = f"intersection::{first}::{second}"
        if name not in card.tables:
            continue
        table = card.get_table(name).copy()
        edges.append((first, second, table))
        seen.add(pair)
    return tuple(edges)


def _edge_components(
    edges: Sequence[tuple[str, str, pd.DataFrame]],
) -> tuple[tuple[str, ...], ...]:
    adjacency: dict[str, set[str]] = {}
    for left, right, _ in edges:
        adjacency.setdefault(left, set()).add(right)
        adjacency.setdefault(right, set()).add(left)
    components: list[tuple[str, ...]] = []
    unseen = set(adjacency)
    while unseen:
        start = min(unseen)
        stack = [start]
        found: set[str] = set()
        while stack:
            node = stack.pop()
            if node in found:
                continue
            found.add(node)
            stack.extend(sorted(adjacency[node].difference(found), reverse=True))
        unseen.difference_update(found)
        components.append(tuple(sorted(found)))
    return tuple(sorted(components))


def _desired_component_counts(
    card: SummaryCard,
    component: Sequence[str],
    edges: Sequence[tuple[str, str, pd.DataFrame]],
    target: Any,
    target_n: int,
) -> Counter[tuple[str, ...]]:
    relevant = [edge for edge in edges if edge[0] in component and edge[1] in component]
    if len(relevant) != len(component) - 1:
        raise ValueError("published intersection component must be an acyclic forest")
    adjacency: dict[str, set[str]] = {node: set() for node in component}
    edge_matrices: dict[
        frozenset[str], tuple[str, str, tuple[str, ...], tuple[str, ...], np.ndarray]
    ] = {}
    for left, right, released in relevant:
        left_levels, right_levels, matrix = _complete_public_edge(
            card, left, right, released, target, target_n
        )
        adjacency[left].add(right)
        adjacency[right].add(left)
        edge_matrices[frozenset((left, right))] = (
            left,
            right,
            left_levels,
            right_levels,
            matrix,
        )

    root = min(component)
    root_levels, root_counts = _complete_node_target_counts(
        card, root, target, target_n
    )
    desired = pd.DataFrame(
        {root: np.concatenate([np.repeat(level, count) for level, count in zip(root_levels, root_counts)])}
    )
    visited = {root}
    queue = [root]
    while queue:
        parent = queue.pop(0)
        for child in sorted(adjacency[parent].difference(visited)):
            edge = edge_matrices[frozenset((parent, child))]
            left, _, left_levels, right_levels, matrix = edge
            if parent == left:
                parent_levels, child_levels, oriented = left_levels, right_levels, matrix
            else:
                parent_levels, child_levels, oriented = right_levels, left_levels, matrix.T
            desired[child] = pd.Series(index=desired.index, dtype=object)
            for parent_index, parent_level in enumerate(parent_levels):
                positions = np.flatnonzero(desired[parent].eq(parent_level).to_numpy())
                child_values = np.concatenate(
                    [
                        np.repeat(level, count)
                        for level, count in zip(child_levels, oriented[parent_index])
                    ]
                )
                if len(child_values) != len(positions):
                    raise RuntimeError("completed edge misses a parent margin")
                desired.loc[positions, child] = child_values
            visited.add(child)
            queue.append(child)
    ordered = list(component)
    return Counter(
        tuple(str(value) for value in row)
        for row in desired[ordered].itertuples(index=False, name=None)
    )


def _minimal_tuple_projection(
    frame: pd.DataFrame,
    positions: np.ndarray,
    columns: Sequence[str],
    desired: Mapping[tuple[str, ...], int],
) -> None:
    current_positions: dict[tuple[str, ...], list[int]] = {}
    for position in positions:
        key = tuple(str(frame.at[int(position), col]) for col in columns)
        current_positions.setdefault(key, []).append(int(position))
    surplus: list[tuple[int, tuple[str, ...]]] = []
    deficits: Counter[tuple[str, ...]] = Counter()
    all_keys = sorted(set(current_positions) | set(desired))
    for key in all_keys:
        available = current_positions.get(key, [])
        keep = min(len(available), int(desired.get(key, 0)))
        surplus.extend((position, key) for position in available[keep:])
        if int(desired.get(key, 0)) > keep:
            deficits[key] = int(desired[key]) - keep
    if len(surplus) != sum(deficits.values()):
        raise RuntimeError("projection source and destination totals differ")
    for position, old_key in sorted(surplus, key=lambda item: (item[1], item[0])):
        choices = [key for key, count in deficits.items() if count > 0]
        new_key = min(
            choices,
            key=lambda key: (
                sum(left != right for left, right in zip(old_key, key)),
                key,
            ),
        )
        for col, value in zip(columns, new_key):
            frame.at[position, col] = value
        deficits[new_key] -= 1
    if any(deficits.values()):
        raise RuntimeError("projection left an unfilled tuple deficit")


def _project_published_margins(
    frame: pd.DataFrame,
    card: SummaryCard,
    joint_cols: Sequence[str],
) -> None:
    """Minimum-change projection onto existing node/edge-by-target margins."""

    edges = _intersection_edges(card, joint_cols)
    components = _edge_components(edges)
    component_nodes = {node for component in components for node in component}
    target_counts = _scaled_target_counts(card, len(frame))
    for target, target_n in target_counts.items():
        positions = np.flatnonzero(frame[card.target_col].eq(target).to_numpy())
        for component in components:
            desired = _desired_component_counts(
                card, component, edges, target, target_n
            )
            _minimal_tuple_projection(frame, positions, component, desired)
        for col in sorted(set(joint_cols).difference(component_nodes)):
            levels, counts = _complete_node_target_counts(
                card, col, target, target_n
            )
            desired = Counter(
                {(str(level),): int(count) for level, count in zip(levels, counts)}
            )
            _minimal_tuple_projection(frame, positions, (col,), desired)


def _assign_nonjoint(
    frame: pd.DataFrame,
    card: SummaryCard,
    col: str,
    *,
    seed: int,
) -> None:
    frame[col] = pd.Series(index=frame.index, dtype=object)
    for target in sorted(frame[card.target_col].unique(), key=str):
        positions = np.flatnonzero(frame[card.target_col].eq(target).to_numpy())
        levels, counts = _complete_node_target_counts(
            card, col, target, len(positions)
        )
        values = np.concatenate(
            [np.repeat(level, count) for level, count in zip(levels, counts)]
        )
        rng = _namespaced_rng(seed, f"nonjoint={col}|target={target}")
        frame.loc[positions, col] = values[rng.permutation(len(values))]


def sample_controlled_joint(
    card: SummaryCard,
    fit: CanonicalIPFFit,
    *,
    n: int | None = None,
    seed: int = 0,
    repair_fds: bool = False,
    schema_name: str | None = None,
    diagnostics: dict[str, float] | None = None,
) -> pd.DataFrame:
    n = int(card.n if n is None else n)
    counts = controlled_joint_counts(card, fit, n=n)
    chosen = np.repeat(np.arange(len(fit.states)), counts)
    rng = _namespaced_rng(seed, "joint-row-order")
    chosen = chosen[rng.permutation(len(chosen))]
    out = fit.states.iloc[chosen][list(fit.joint_cols) + [card.target_col]].reset_index(
        drop=True
    )
    before_projection = out[list(fit.joint_cols)].copy()
    _project_published_margins(out, card, fit.joint_cols)
    projection_changes = before_projection.ne(out[list(fit.joint_cols)])
    if diagnostics is not None:
        diagnostics["joint_projection_row_change_rate"] = float(
            projection_changes.any(axis=1).mean()
        )
        diagnostics["joint_projection_cell_change_rate"] = float(
            projection_changes.to_numpy().mean()
        )
    for col in sorted(set(card.categorical_cols).difference(fit.joint_cols)):
        _assign_nonjoint(out, card, col, seed=seed)

    if repair_fds:
        before_fd = out[list(card.categorical_cols)].copy()
        for fd in public_schema_fds(card, schema_name=schema_name):
            resolved = out[fd.determinant].astype(str).map(fd.resolver)
            for dependent in fd.dependents:
                out[dependent] = resolved.map(lambda row: str(row[dependent]))
        if diagnostics is not None:
            fd_changes = before_fd.ne(out[list(card.categorical_cols)])
            diagnostics["fd_repair_row_change_rate"] = float(
                fd_changes.any(axis=1).mean()
            )
            diagnostics["fd_repair_cell_change_rate"] = float(
                fd_changes.to_numpy().mean()
            )
    elif diagnostics is not None:
        diagnostics["fd_repair_row_change_rate"] = 0.0
        diagnostics["fd_repair_cell_change_rate"] = 0.0
    out[card.target_col] = out[card.target_col].map(canonical_target).astype(int)
    missing = sorted(set(card.categorical_cols).difference(out.columns))
    if missing:
        raise RuntimeError(f"controlled sampler omitted categoricals: {missing}")
    return out[list(card.categorical_cols) + [card.target_col]]


def released_count_errors(
    synthetic: pd.DataFrame,
    card: SummaryCard,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    allowed = set(card.categorical_cols) | {card.target_col}
    for name in sorted(card.tables):
        dims, released = _canonical_table(card, name)
        if not set(dims).issubset(allowed):
            continue
        observed = (
            synthetic.groupby(list(dims), dropna=False)
            .size()
            .rename("observed")
            .reset_index()
        )
        for dim in dims:
            if dim == card.target_col:
                observed[dim] = observed[dim].map(canonical_target)
            else:
                observed[dim] = observed[dim].astype(str)
        merged = released.merge(observed, on=list(dims), how="left").fillna(
            {"observed": 0}
        )
        for record in merged.to_dict(orient="records"):
            rows.append(
                {
                    "table": name,
                    "dims": "|".join(dims),
                    "released": float(record["count"]),
                    "observed": float(record["observed"]),
                    "error": float(record["observed"] - record["count"]),
                }
            )
    return pd.DataFrame(rows)


class SameCardControlledGenerator:
    name = "same_card_controlled"

    def __init__(
        self,
        card: SummaryCard,
        *,
        fit: CanonicalIPFFit | None = None,
        seed: int = 0,
        max_cells: int = 200_000,
        repair_fds: bool = False,
        schema_name: str | None = None,
    ) -> None:
        self.card = card
        self.fit = fit or fit_canonical_ipf(card, max_cells=max_cells)
        self.seed = int(seed)
        self.repair_fds = bool(repair_fds)
        self.schema_name = schema_name
        self.last_diagnostics: dict[str, float] = {}

    def generate(self, n: int | None = None) -> pd.DataFrame:
        categorical = sample_controlled_joint(
            self.card,
            self.fit,
            n=n,
            seed=self.seed,
            repair_fds=self.repair_fds,
            schema_name=self.schema_name,
            diagnostics=self.last_diagnostics,
        )
        numeric = ConditionalMomentSampler(
            self.card,
            seed=_namespaced_seed(self.seed, "numeric"),
            hierarchy_mode="full",
        ).generate(categorical)
        suffix = "fd" if self.repair_fds else "base"
        numeric.insert(
            0,
            "synthetic_id",
            [
                f"SYN_{self.name}_{suffix}_{self.seed}_{index:07d}"
                for index in range(len(numeric))
            ],
        )
        return numeric


def functional_dependency_violation_rate(
    frame: pd.DataFrame,
    dependencies: Iterable[FunctionalDependency],
) -> float:
    violations = np.zeros(len(frame), dtype=bool)
    for fd in dependencies:
        for index, determinant in enumerate(frame[fd.determinant].astype(str)):
            try:
                expected = fd.resolver(determinant)
            except ValueError:
                violations[index] = True
                continue
            for dependent in fd.dependents:
                if str(frame.iloc[index][dependent]) != str(expected[dependent]):
                    violations[index] = True
    return float(violations.mean()) if len(frame) else float("nan")
