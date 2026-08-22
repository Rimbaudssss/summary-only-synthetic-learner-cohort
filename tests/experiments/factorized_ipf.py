"""Tests-only FD-aware, target-conditioned factorized IPF prototype.

This module is deliberately outside :mod:`summit_la`.  Its generator consumes a
public ``SummaryCard`` plus a named public schema; learner-level rows are not an
input.  Raw rows are used only by the separate experiment runner for evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from summit_la.generation.numeric import ConditionalMomentSampler
from summit_la.summary.card import SummaryCard


@dataclass(frozen=True)
class FunctionalDependency:
    determinant: str
    dependents: tuple[str, ...]
    resolver: Callable[[str], Mapping[str, str]]


@dataclass(frozen=True)
class PartitionConstraint:
    name: str
    dims: tuple[str, ...]
    group_index: np.ndarray
    target_probabilities: np.ndarray
    labels: tuple[tuple[Any, ...] | str, ...]


@dataclass
class FactorFit:
    roots: tuple[str, ...]
    observables: tuple[str, ...]
    states: pd.DataFrame
    constraints: tuple[PartitionConstraint, ...]
    convergence: tuple[float, ...]
    max_probability_residual: float
    mean_probability_residual: float


@dataclass
class FactorizedIPFResult:
    factors: tuple[FactorFit, ...]
    total_state_count: int
    max_states: int
    max_probability_residual: float
    mean_probability_residual: float


def _resolve_oulad_course(course_id: str) -> Mapping[str, str]:
    """Public OULAD naming rule: ``MODULE_PRESENTATION``."""

    left, separator, right = str(course_id).rpartition("_")
    if not separator or not left or not right:
        raise ValueError(
            f"course_id={course_id!r} does not follow public OULAD MODULE_PRESENTATION syntax"
        )
    return {"code_module": left, "code_presentation": right}


PUBLIC_SCHEMA_FDS: dict[str, tuple[FunctionalDependency, ...]] = {
    "oulad": (
        FunctionalDependency(
            determinant="course_id",
            dependents=("code_module", "code_presentation"),
            resolver=_resolve_oulad_course,
        ),
    ),
}


def public_schema_fds(card: SummaryCard, schema_name: str | None = None) -> tuple[FunctionalDependency, ...]:
    """Return applicable FDs without inspecting any learner rows."""

    key = schema_name or ("oulad" if card.dataset_name.startswith("oulad_") else "none")
    candidates = PUBLIC_SCHEMA_FDS.get(key, ())
    categorical = set(card.categorical_cols)
    return tuple(
        fd
        for fd in candidates
        if fd.determinant in categorical and set(fd.dependents).issubset(categorical)
    )


def _canonical_target(value: Any) -> Any:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isfinite(number) and number.is_integer():
        return int(number)
    return str(value)


def _target_levels(card: SummaryCard) -> tuple[Any, ...]:
    table = card.get_table("target")
    values = {_canonical_target(value) for value in table[card.target_col]}
    return tuple(sorted(values, key=lambda value: (str(type(value)), str(value))))


def _dependency_maps(
    card: SummaryCard,
    dependencies: Sequence[FunctionalDependency],
) -> tuple[dict[str, str], dict[str, FunctionalDependency]]:
    dependent_to_root: dict[str, str] = {}
    root_to_fd: dict[str, FunctionalDependency] = {}
    for fd in dependencies:
        if fd.determinant in dependent_to_root:
            raise ValueError("nested functional dependencies are not supported in this prototype")
        if fd.determinant in root_to_fd:
            raise ValueError(f"duplicate FD determinant: {fd.determinant}")
        root_to_fd[fd.determinant] = fd
        for dependent in fd.dependents:
            if dependent in dependent_to_root:
                raise ValueError(f"dependent appears in multiple FDs: {dependent}")
            dependent_to_root[dependent] = fd.determinant
    for root, fd in root_to_fd.items():
        root_levels = sorted({str(v) for v in card.categorical_levels[root]})
        for value in root_levels:
            resolved = fd.resolver(value)
            for dependent in fd.dependents:
                if dependent not in resolved:
                    raise ValueError(f"FD resolver did not produce {dependent} for {root}={value!r}")
                allowed = {str(v) for v in card.categorical_levels[dependent]}
                if str(resolved[dependent]) not in allowed:
                    raise ValueError(
                        f"public schema produces unavailable {dependent}={resolved[dependent]!r} "
                        f"for {root}={value!r}"
                    )
    return dependent_to_root, root_to_fd


def factor_components(
    card: SummaryCard,
    dependencies: Sequence[FunctionalDependency] = (),
) -> tuple[tuple[str, ...], ...]:
    """Canonical connected components induced by released intersection factors."""

    dependent_to_root, _ = _dependency_maps(card, dependencies)
    roots = sorted(set(card.categorical_cols).difference(dependent_to_root))
    adjacency = {col: set() for col in roots}
    for left, right in card.intersectional_pairs:
        left_root = dependent_to_root.get(left, left)
        right_root = dependent_to_root.get(right, right)
        if left_root in adjacency and right_root in adjacency and left_root != right_root:
            adjacency[left_root].add(right_root)
            adjacency[right_root].add(left_root)

    components: list[tuple[str, ...]] = []
    unseen = set(roots)
    while unseen:
        start = min(unseen)
        stack = [start]
        component: set[str] = set()
        while stack:
            current = stack.pop()
            if current in component:
                continue
            component.add(current)
            stack.extend(sorted(adjacency[current].difference(component), reverse=True))
        unseen.difference_update(component)
        components.append(tuple(sorted(component)))
    return tuple(sorted(components))


def _component_states(
    card: SummaryCard,
    roots: tuple[str, ...],
    root_to_fd: Mapping[str, FunctionalDependency],
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    levels = [tuple(sorted({str(v) for v in card.categorical_levels[col]})) for col in roots]
    levels.append(_target_levels(card))
    states = pd.DataFrame(list(product(*levels)), columns=list(roots) + [card.target_col])
    observables = list(roots)
    for root in roots:
        fd = root_to_fd.get(root)
        if fd is None:
            continue
        resolved = states[root].map(lambda value: fd.resolver(str(value)))
        for dependent in fd.dependents:
            states[dependent] = resolved.map(lambda record: str(record[dependent]))
            observables.append(dependent)
    states[card.target_col] = states[card.target_col].map(_canonical_target)
    states["weight"] = 1.0 / max(len(states), 1)
    return states, tuple(sorted(observables))


def _canonical_released_table(card: SummaryCard, name: str) -> tuple[tuple[str, ...], pd.DataFrame]:
    released = card.tables[name]
    dims = tuple(released.dims)
    table = released.to_frame().copy()
    for dim in dims:
        if dim == card.target_col:
            table[dim] = table[dim].map(_canonical_target)
        else:
            table[dim] = table[dim].astype(str)
    table["count"] = pd.to_numeric(table["count"], errors="raise").astype(float)
    table = table.groupby(list(dims), as_index=False, dropna=False)["count"].sum()
    table = table.sort_values(
        list(dims), key=lambda column: column.astype(str), kind="mergesort"
    ).reset_index(drop=True)
    return dims, table


def _build_partition_constraint(
    states: pd.DataFrame,
    *,
    name: str,
    dims: tuple[str, ...],
    table: pd.DataFrame,
    card_n: int,
) -> PartitionConstraint:
    keys = [tuple(row) for row in table[list(dims)].itertuples(index=False, name=None)]
    if len(keys) != len(set(keys)):
        raise ValueError(f"constraint {name} has duplicate canonical keys")
    key_index = {key: index for index, key in enumerate(keys)}
    state_keys = states[list(dims)].itertuples(index=False, name=None)
    other_index = len(keys)
    groups = np.fromiter(
        (key_index.get(tuple(row), other_index) for row in state_keys),
        dtype=int,
        count=len(states),
    )
    unreachable = [keys[index] for index in range(len(keys)) if not np.any(groups == index)]
    if unreachable:
        raise ValueError(f"constraint {name} contains states forbidden by the public schema: {unreachable[:3]}")
    released_probabilities = table["count"].to_numpy(dtype=float) / float(card_n)
    remainder = 1.0 - float(released_probabilities.sum())
    if remainder < -1e-10:
        raise ValueError(f"constraint {name} released mass exceeds card.n")
    if abs(remainder) < 1e-12:
        remainder = 0.0
    probabilities = np.append(released_probabilities, max(0.0, remainder))
    return PartitionConstraint(
        name=name,
        dims=dims,
        group_index=groups,
        target_probabilities=probabilities,
        labels=tuple(keys) + ("__UNRELEASED_COMPLEMENT__",),
    )


def _factor_constraints(
    card: SummaryCard,
    states: pd.DataFrame,
    observables: Sequence[str],
) -> tuple[PartitionConstraint, ...]:
    allowed = set(observables) | {card.target_col}
    constraints: list[PartitionConstraint] = []
    for name in sorted(card.tables):
        dims, table = _canonical_released_table(card, name)
        categorical_dims = set(dims).difference({card.target_col})
        if not set(dims).issubset(allowed):
            continue
        if name != "target" and not categorical_dims:
            continue
        constraints.append(
            _build_partition_constraint(
                states,
                name=name,
                dims=dims,
                table=table,
                card_n=card.n,
            )
        )
    constraints.sort(key=lambda item: (len(item.dims), item.dims, item.name))
    return tuple(constraints)


def _fit_factor(
    card: SummaryCard,
    roots: tuple[str, ...],
    root_to_fd: Mapping[str, FunctionalDependency],
    *,
    max_iter: int,
    tol: float,
) -> FactorFit:
    states, observables = _component_states(card, roots, root_to_fd)
    constraints = _factor_constraints(card, states, observables)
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
                raise RuntimeError(f"positive target became unreachable in {constraint.name}")
            factor = np.divide(target, current, out=np.ones_like(target), where=current > 0)
            before = weights.copy()
            weights *= factor[constraint.group_index]
            total = float(weights.sum())
            if total <= 0:
                raise RuntimeError(f"factor {roots} lost all probability mass")
            weights /= total
            max_change = max(max_change, float(np.max(np.abs(weights - before))))
        convergence.append(max_change)
        if max_change < tol:
            break

    errors: list[float] = []
    for constraint in constraints:
        current = np.bincount(
            constraint.group_index,
            weights=weights,
            minlength=len(constraint.target_probabilities),
        )
        errors.extend(np.abs(current - constraint.target_probabilities).tolist())
    states["weight"] = weights
    return FactorFit(
        roots=roots,
        observables=observables,
        states=states,
        constraints=constraints,
        convergence=tuple(convergence),
        max_probability_residual=float(max(errors, default=0.0)),
        mean_probability_residual=float(np.mean(errors)) if errors else 0.0,
    )


def fit_factorized_ipf(
    card: SummaryCard,
    *,
    schema_name: str | None = None,
    max_states: int = 200_000,
    max_iter: int = 2_000,
    tol: float = 1e-10,
) -> FactorizedIPFResult:
    """Fit all target-separated factors using only the public card and schema."""

    if max_states < 1:
        raise ValueError("max_states must be positive")
    dependencies = public_schema_fds(card, schema_name=schema_name)
    _, root_to_fd = _dependency_maps(card, dependencies)
    fits: list[FactorFit] = []
    total_states = 0
    for roots in factor_components(card, dependencies):
        fit = _fit_factor(
            card,
            roots,
            root_to_fd,
            max_iter=max_iter,
            tol=tol,
        )
        total_states += len(fit.states)
        if total_states > max_states:
            raise ValueError(
                f"factorized state budget exceeded: {total_states} > {max_states}"
            )
        fits.append(fit)
    all_errors = [
        error
        for fit in fits
        for constraint in fit.constraints
        for error in np.abs(
            np.bincount(
                constraint.group_index,
                weights=fit.states["weight"].to_numpy(dtype=float),
                minlength=len(constraint.target_probabilities),
            )
            - constraint.target_probabilities
        ).tolist()
    ]
    return FactorizedIPFResult(
        factors=tuple(fits),
        total_state_count=int(total_states),
        max_states=int(max_states),
        max_probability_residual=float(max(all_errors, default=0.0)),
        mean_probability_residual=float(np.mean(all_errors)) if all_errors else 0.0,
    )


def _namespaced_rng(seed: int, namespace: str) -> np.random.Generator:
    digest = sha256(f"factorized-ipf-v2|{int(seed)}|{namespace}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], byteorder="little", signed=False))


def _controlled_counts(probabilities: np.ndarray, n: int) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = np.maximum(probabilities, 0.0)
    probabilities /= probabilities.sum()
    expected = probabilities * int(n)
    counts = np.floor(expected).astype(int)
    remainder = int(n) - int(counts.sum())
    if remainder:
        fractional = expected - counts
        order = np.argsort(-fractional, kind="mergesort")
        counts[order[:remainder]] += 1
    return counts


def _exact_target_vector(card: SummaryCard, n: int, seed: int) -> np.ndarray:
    dims, table = _canonical_released_table(card, "target")
    if dims != (card.target_col,):
        raise ValueError("target table must be one-dimensional")
    if not np.isclose(table["count"].sum(), card.n):
        raise ValueError("prototype requires complete released target support")
    probabilities = table["count"].to_numpy(dtype=float)
    counts = _controlled_counts(probabilities, n)
    values = np.concatenate(
        [np.repeat(table.iloc[index][card.target_col], count) for index, count in enumerate(counts)]
    )
    return values[_namespaced_rng(seed, "target").permutation(len(values))]


def sample_factorized_ipf(
    card: SummaryCard,
    result: FactorizedIPFResult,
    *,
    n: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Controlled-integerize each factor conditional on a shared target vector."""

    n = int(card.n if n is None else n)
    target = _exact_target_vector(card, n, seed)
    out = pd.DataFrame({card.target_col: target})
    for factor in result.factors:
        namespace = "+".join(factor.roots)
        rng = _namespaced_rng(seed, namespace)
        overlapping = sorted(set(factor.observables).intersection(out.columns))
        if overlapping:
            raise RuntimeError(f"factor overlap for {overlapping}")
        for col in factor.observables:
            out[col] = pd.Series(index=out.index, dtype=object)
        for y in sorted(pd.unique(target), key=str):
            positions = np.flatnonzero(target == y)
            states = factor.states.loc[factor.states[card.target_col].eq(y)].copy()
            probabilities = states["weight"].to_numpy(dtype=float)
            probabilities /= probabilities.sum()
            counts = _controlled_counts(probabilities, len(positions))
            chosen = np.repeat(np.arange(len(states)), counts)
            chosen = chosen[rng.permutation(len(chosen))]
            sampled = states.iloc[chosen]
            for col in factor.observables:
                if col not in sampled.columns:
                    continue
                out.loc[positions, col] = sampled[col].to_numpy()
    missing = sorted(set(card.categorical_cols).difference(out.columns))
    if missing:
        raise RuntimeError(f"factorized sampler omitted categorical columns: {missing}")
    out[card.target_col] = out[card.target_col].astype(int)
    return out[list(card.categorical_cols) + [card.target_col]]


def factor_released_probability_errors(result: FactorizedIPFResult) -> np.ndarray:
    """Residuals on named released cells (excluding the anonymous complement)."""

    errors: list[float] = []
    for factor in result.factors:
        weights = factor.states["weight"].to_numpy(dtype=float)
        for constraint in factor.constraints:
            current = np.bincount(
                constraint.group_index,
                weights=weights,
                minlength=len(constraint.target_probabilities),
            )
            errors.extend(
                np.abs(current[:-1] - constraint.target_probabilities[:-1]).tolist()
            )
    return np.asarray(errors, dtype=float)


class FactorizedSummitGenerator:
    """Isolated SUMMIT-S4 variant with factorized categorical reconstruction."""

    name = "factorized_ipf_v2"

    def __init__(
        self,
        card: SummaryCard,
        *,
        seed: int = 0,
        schema_name: str | None = None,
        max_states: int = 200_000,
    ) -> None:
        self.card = card
        self.seed = int(seed)
        self.schema_name = schema_name
        self.fit = fit_factorized_ipf(card, schema_name=schema_name, max_states=max_states)

    def generate(self, n: int | None = None) -> pd.DataFrame:
        categorical = sample_factorized_ipf(self.card, self.fit, n=n, seed=self.seed)
        numeric = ConditionalMomentSampler(
            self.card, seed=self.seed + 101, hierarchy_mode="full"
        ).generate(categorical)
        numeric.insert(
            0,
            "synthetic_id",
            [f"SYN_{self.name}_{self.seed}_{index:07d}" for index in range(len(numeric))],
        )
        return numeric


def functional_dependency_violation_rate(
    frame: pd.DataFrame,
    dependencies: Iterable[FunctionalDependency],
) -> float:
    """Evaluate logical consistency from the public schema, not from raw rows."""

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
