"""Tests-only deterministic target-conditional dependency-forest prototype.

The module deliberately lives outside :mod:`summit_la`.  It consumes a public
``SummaryCard`` and aggregate ``[left, right, target, count]`` sidecar tables;
learner-level records are never accepted by the compiler or sampler.

Omitted sidecar cells are treated as suppressed, not as structural zero.  They
are completed by deterministic maximum-entropy transport using the public
``node x target`` margins already in the card.  Thus public edge cells and node
margins are both reproduced exactly when ``n == card.n``.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from summit_la.generation.numeric import ConditionalMomentSampler
from summit_la.summary.card import SummaryCard

from experiments.factorized_ipf import (
    FunctionalDependency,
    fit_factorized_ipf,
    public_schema_fds,
    sample_factorized_ipf,
)


PROTOCOL_VERSION = "task-aware-forest-v1"
_COUNT_TOL = 1e-8


@dataclass
class ForestEdgeCandidate:
    """A complete aggregate target-conditional pair table.

    ``score`` is a public task-value-per-release-cost score.  When omitted,
    conditional mutual information ``I(left; right | target)`` is computed from
    the deterministically completed table (without an additional cost penalty).
    ``incremental_cost`` can be zero for a table already present in the card;
    otherwise the canonical number of non-zero released cells is charged.
    """

    left: str
    right: str
    counts: pd.DataFrame | Sequence[Mapping[str, Any]]
    score: float | None = None
    mandatory: bool = False
    name: str | None = None
    incremental_cost: int | None = None


@dataclass(frozen=True)
class CompiledForestEdge:
    name: str
    left: str
    right: str
    score: float
    release_cells: int
    budget_cost: int
    table_digest: str
    released_counts: tuple[tuple[str, str, Any, float], ...]
    counts: tuple[tuple[str, str, Any, float], ...]


@dataclass(frozen=True)
class ForestDecision:
    name: str
    left: str
    right: str
    selected: bool
    reason: str
    score: float
    release_cells: int
    budget_cost: int


@dataclass(frozen=True)
class DependencyForestManifest:
    protocol_version: str
    dataset_name: str
    target_col: str
    card_n: int
    budget_cells: int
    used_budget_cells: int
    max_states: int | None
    implicit_state_count: int
    released_cells: int
    selected_edge_names: tuple[str, ...]
    decisions: tuple[ForestDecision, ...]
    roots: tuple[str, ...]
    functional_dependencies: tuple[tuple[str, tuple[str, ...]], ...]
    digest: str


@dataclass(frozen=True)
class CompiledDependencyForest:
    manifest: DependencyForestManifest
    edges: tuple[CompiledForestEdge, ...]
    dependencies: tuple[FunctionalDependency, ...]


def _canonical_target(value: Any) -> Any:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isfinite(number) and number.is_integer():
        return int(number)
    return str(value)


def _target_counts(card: SummaryCard) -> dict[Any, int]:
    table = card.get_table("target").copy()
    if list(card.tables["target"].dims) != [card.target_col]:
        raise ValueError("target table must be one-dimensional")
    table[card.target_col] = table[card.target_col].map(_canonical_target)
    table["count"] = pd.to_numeric(table["count"], errors="raise")
    grouped = table.groupby(card.target_col, dropna=False)["count"].sum()
    if not np.isclose(float(grouped.sum()), float(card.n), atol=_COUNT_TOL):
        raise ValueError("forest protocol requires a complete target table")
    if not np.allclose(grouped.to_numpy(), np.rint(grouped.to_numpy()), atol=_COUNT_TOL):
        raise ValueError("target counts must be integral")
    return {
        key: int(round(float(value)))
        for key, value in sorted(grouped.items(), key=lambda item: str(item[0]))
    }


def _candidate_frame(
    card: SummaryCard,
    candidate: ForestEdgeCandidate,
) -> tuple[str, str, pd.DataFrame]:
    if candidate.left == candidate.right:
        raise ValueError("forest self-edges are not allowed")
    categorical = set(card.categorical_cols)
    if candidate.left not in categorical or candidate.right not in categorical:
        raise ValueError(
            f"edge endpoints must be categorical card columns: "
            f"{candidate.left!r}, {candidate.right!r}"
        )
    left, right = sorted((candidate.left, candidate.right))
    frame = (
        candidate.counts.copy()
        if isinstance(candidate.counts, pd.DataFrame)
        else pd.DataFrame(list(candidate.counts))
    )
    required = {candidate.left, candidate.right, card.target_col, "count"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"candidate edge is missing columns: {missing}")
    frame = frame[[left, right, card.target_col, "count"]].copy()
    frame[left] = frame[left].astype(str)
    frame[right] = frame[right].astype(str)
    frame[card.target_col] = frame[card.target_col].map(_canonical_target)
    frame["count"] = pd.to_numeric(frame["count"], errors="raise").astype(float)
    if not np.isfinite(frame["count"]).all() or (frame["count"] < 0).any():
        raise ValueError("candidate counts must be finite and non-negative")
    allowed_left = {str(value) for value in card.categorical_levels[left]}
    allowed_right = {str(value) for value in card.categorical_levels[right]}
    unknown_left = sorted(set(frame[left]).difference(allowed_left))
    unknown_right = sorted(set(frame[right]).difference(allowed_right))
    if unknown_left or unknown_right:
        raise ValueError(
            f"candidate contains levels absent from card: "
            f"{left}={unknown_left[:3]}, {right}={unknown_right[:3]}"
        )
    frame = (
        frame.groupby([left, right, card.target_col], as_index=False, dropna=False)["count"]
        .sum()
        .sort_values(
            [left, right, card.target_col],
            key=lambda column: column.astype(str),
            kind="mergesort",
        )
        .reset_index(drop=True)
    )
    return left, right, frame


def _conditional_mutual_information(
    table: pd.DataFrame,
    left: str,
    right: str,
    target_col: str,
) -> float:
    total = float(table["count"].sum())
    if total <= 0:
        return 0.0
    score = 0.0
    for _, group in table.groupby(target_col, sort=True, dropna=False):
        matrix = group.pivot_table(
            index=left,
            columns=right,
            values="count",
            aggfunc="sum",
            fill_value=0.0,
        ).to_numpy(dtype=float)
        group_total = float(matrix.sum())
        if group_total <= 0:
            continue
        joint = matrix / group_total
        row = joint.sum(axis=1, keepdims=True)
        col = joint.sum(axis=0, keepdims=True)
        denominator = row @ col
        mask = (joint > 0) & (denominator > 0)
        score += (group_total / total) * float(
            np.sum(joint[mask] * np.log(joint[mask] / denominator[mask]))
        )
    return score


def _public_node_target_margin(
    card: SummaryCard,
    node: str,
    target_counts: Mapping[Any, int],
) -> dict[Any, dict[str, int]]:
    name = f"group_outcome::{node}"
    if name not in card.tables:
        raise ValueError(f"card is missing required public node-by-target table: {name}")
    table = card.get_table(name).copy()
    table[node] = table[node].astype(str)
    table[card.target_col] = table[card.target_col].map(_canonical_target)
    table["count"] = pd.to_numeric(table["count"], errors="raise")
    grouped = table.groupby([card.target_col, node], dropna=False)["count"].sum()
    levels = tuple(sorted({str(value) for value in card.categorical_levels[node]}))
    result: dict[Any, dict[str, int]] = {}
    for target, target_n in target_counts.items():
        values = {
            level: int(round(float(grouped.get((target, level), 0.0))))
            for level in levels
        }
        if sum(values.values()) != int(target_n):
            raise ValueError(
                f"{name} is itself suppressed/incomplete for target={target!r}; "
                "the edge complement cannot be identified from public node margins"
            )
        result[target] = values
    return result


def _complete_sparse_edge(
    card: SummaryCard,
    left: str,
    right: str,
    released: pd.DataFrame,
    targets: Mapping[Any, int],
) -> pd.DataFrame:
    left_margin = _public_node_target_margin(card, left, targets)
    right_margin = _public_node_target_margin(card, right, targets)
    left_levels = tuple(sorted({str(value) for value in card.categorical_levels[left]}))
    right_levels = tuple(sorted({str(value) for value in card.categorical_levels[right]}))
    completed: list[pd.DataFrame] = []
    for target in sorted(targets, key=str):
        group = released.loc[released[card.target_col].eq(target)]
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
        public_mask = np.zeros_like(fixed, dtype=bool)
        left_index = {value: index for index, value in enumerate(left_levels)}
        right_index = {value: index for index, value in enumerate(right_levels)}
        for a, b in group[[left, right]].itertuples(index=False, name=None):
            public_mask[left_index[str(a)], right_index[str(b)]] = True
        row_target = np.asarray([left_margin[target][value] for value in left_levels], dtype=int)
        col_target = np.asarray([right_margin[target][value] for value in right_levels], dtype=int)
        row_residual = row_target - np.rint(fixed.sum(axis=1)).astype(int)
        col_residual = col_target - np.rint(fixed.sum(axis=0)).astype(int)
        if (row_residual < 0).any() or (col_residual < 0).any():
            raise ValueError(
                f"released edge cells exceed public node margins for {left}--{right}, "
                f"target={target!r}"
            )
        if int(row_residual.sum()) != int(col_residual.sum()):
            raise ValueError(
                f"released edge complement has inconsistent mass for {left}--{right}, "
                f"target={target!r}"
            )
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
        matrix = np.rint(fixed).astype(int) + residual
        records = [
            {
                left: a,
                right: b,
                card.target_col: target,
                "count": int(matrix[i, j]),
            }
            for i, a in enumerate(left_levels)
            for j, b in enumerate(right_levels)
            if matrix[i, j] > 0
        ]
        completed.append(pd.DataFrame(records))
    return pd.concat(completed, ignore_index=True)


def _canonical_edge(
    card: SummaryCard,
    candidate: ForestEdgeCandidate,
) -> CompiledForestEdge:
    left, right, frame = _candidate_frame(card, candidate)
    targets = _target_counts(card)
    if not np.allclose(frame["count"], np.rint(frame["count"]), atol=_COUNT_TOL):
        raise ValueError("aggregate sidecar counts must be integral")
    frame["count"] = np.rint(frame["count"]).astype(int)
    frame = frame.loc[frame["count"] > 0].reset_index(drop=True)
    observed = frame.groupby(card.target_col, dropna=False)["count"].sum().to_dict()
    unknown_targets = sorted(set(observed).difference(targets), key=str)
    if unknown_targets:
        raise ValueError(f"edge contains unknown targets: {unknown_targets}")
    for target, observed_n in observed.items():
        if observed_n > targets[target]:
            raise ValueError(f"edge mass exceeds target mass for target={target!r}")
    released_records = tuple(
        (str(a), str(b), _canonical_target(y), float(count))
        for a, b, y, count in frame.itertuples(index=False, name=None)
    )
    completed = _complete_sparse_edge(card, left, right, frame, targets)
    records = tuple(
        (str(a), str(b), _canonical_target(y), float(count))
        for a, b, y, count in completed.itertuples(index=False, name=None)
    )
    payload = json.dumps(
        released_records, ensure_ascii=False, separators=(",", ":"), default=str
    )
    digest = sha256(payload.encode("utf-8")).hexdigest()
    release_cells = len(released_records)
    cost = release_cells if candidate.incremental_cost is None else int(candidate.incremental_cost)
    if cost < 0:
        raise ValueError("incremental_cost must be non-negative")
    score = (
        _conditional_mutual_information(completed, left, right, card.target_col)
        if candidate.score is None
        else float(candidate.score)
    )
    if not np.isfinite(score) or score < 0:
        raise ValueError("edge score must be finite and non-negative")
    name = candidate.name or f"edge::{left}::{right}::{card.target_col}"
    return CompiledForestEdge(
        name=str(name),
        left=left,
        right=right,
        score=score,
        release_cells=release_cells,
        budget_cost=cost,
        table_digest=digest,
        released_counts=released_records,
        counts=records,
    )


class _UnionFind:
    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            value, self.parent[value] = self.parent[value], root
        return root

    def union(self, left: str, right: str) -> bool:
        a, b = self.find(left), self.find(right)
        if a == b:
            return False
        low, high = sorted((a, b))
        self.parent[high] = low
        return True


def _implicit_state_count(
    card: SummaryCard,
    union: _UnionFind,
    roots: Sequence[str],
    projected_edge: tuple[str, str] | None = None,
) -> int:
    """Size of the equivalent full target-conditioned component supports."""

    labels = {root: union.find(root) for root in roots}
    if projected_edge is not None:
        left_root = labels[projected_edge[0]]
        right_root = labels[projected_edge[1]]
        keep, replace = sorted((left_root, right_root))
        labels = {
            root: keep if component == replace else component
            for root, component in labels.items()
        }
    components: dict[str, list[str]] = {}
    for root, component in labels.items():
        components.setdefault(component, []).append(root)
    target_levels = len(_target_counts(card))
    return int(
        target_levels
        * sum(
            int(np.prod([len(card.categorical_levels[node]) for node in nodes]))
            for nodes in components.values()
        )
    )


def _projected_implicit_state_count(
    card: SummaryCard,
    union: _UnionFind,
    roots: Sequence[str],
    left: str,
    right: str,
) -> int:
    return _implicit_state_count(card, union, roots, (left, right))


def _node_margins(
    edge: CompiledForestEdge,
    target_col: str,
) -> dict[tuple[str, Any], tuple[tuple[str, int], ...]]:
    frame = pd.DataFrame(edge.counts, columns=[edge.left, edge.right, target_col, "count"])
    margins: dict[tuple[str, Any], tuple[tuple[str, int], ...]] = {}
    for node in (edge.left, edge.right):
        grouped = frame.groupby([target_col, node], dropna=False)["count"].sum()
        for target in sorted(frame[target_col].unique(), key=str):
            values = grouped.loc[target] if target in grouped.index.get_level_values(0) else pd.Series(dtype=float)
            margins[(node, target)] = tuple(
                (str(level), int(round(float(count))))
                for level, count in sorted(values.items(), key=lambda item: str(item[0]))
                if count > 0
            )
    return margins


def _validate_shared_node_margins(
    edges: Sequence[CompiledForestEdge],
    target_col: str,
) -> None:
    expected: dict[tuple[str, Any], tuple[tuple[str, int], ...]] = {}
    origin: dict[tuple[str, Any], str] = {}
    for edge in edges:
        for key, margin in _node_margins(edge, target_col).items():
            if key in expected and expected[key] != margin:
                raise ValueError(
                    f"incompatible node margin for {key[0]} at target={key[1]!r}: "
                    f"{origin[key]} conflicts with {edge.name}"
                )
            expected[key] = margin
            origin[key] = edge.name


def _manifest_digest_payload(
    card: SummaryCard,
    budget_cells: int,
    max_states: int | None,
    implicit_state_count: int,
    roots: Sequence[str],
    dependencies: Sequence[FunctionalDependency],
    selected: Sequence[CompiledForestEdge],
    decisions: Sequence[ForestDecision],
) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "dataset_name": card.dataset_name,
        "target_col": card.target_col,
        "card_n": int(card.n),
        "budget_cells": int(budget_cells),
        "max_states": None if max_states is None else int(max_states),
        "implicit_state_count": int(implicit_state_count),
        "roots": list(roots),
        "functional_dependencies": [
            [fd.determinant, list(fd.dependents)] for fd in dependencies
        ],
        "selected": [
            {
                "name": edge.name,
                "left": edge.left,
                "right": edge.right,
                "score": edge.score,
                "release_cells": edge.release_cells,
                "budget_cost": edge.budget_cost,
                "table_digest": edge.table_digest,
            }
            for edge in selected
        ],
        "decisions": [decision.__dict__ for decision in decisions],
    }


def compile_dependency_forest(
    card: SummaryCard,
    candidate_sidecar: Sequence[ForestEdgeCandidate],
    budget_cells: int,
    *,
    schema_name: str | None = None,
    max_states: int | None = None,
) -> CompiledDependencyForest:
    """Select a canonical target-conditional forest under a hard cell budget.

    Mandatory candidates are processed first.  Optional candidates use the
    precomputed task score with stable semantic tie-breakers.  Kruskal's rule
    guarantees an acyclic graph.  A mandatory cycle or budget overflow is an
    explicit protocol error; optional candidates receive a recorded drop reason.
    """

    if budget_cells < 0:
        raise ValueError("budget_cells must be non-negative")
    if max_states is not None and max_states < 1:
        raise ValueError("max_states must be positive when provided")
    dependencies = public_schema_fds(card, schema_name=schema_name)
    dependent_to_root = {
        dependent: fd.determinant
        for fd in dependencies
        for dependent in fd.dependents
    }
    roots = tuple(sorted(set(card.categorical_cols).difference(dependent_to_root)))

    normalized: list[tuple[ForestEdgeCandidate, CompiledForestEdge]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for candidate in candidate_sidecar:
        edge = _canonical_edge(card, candidate)
        if edge.left in dependent_to_root or edge.right in dependent_to_root:
            raise ValueError(
                f"edge {edge.left}--{edge.right} uses an FD-dependent endpoint; "
                f"release the determinant endpoint instead"
            )
        pair = (edge.left, edge.right)
        if pair in seen_pairs:
            raise ValueError(f"duplicate semantic candidate edge: {pair}")
        seen_pairs.add(pair)
        normalized.append((candidate, edge))

    mandatory = sorted(
        ((candidate, edge) for candidate, edge in normalized if candidate.mandatory),
        key=lambda item: (item[1].left, item[1].right, item[1].name, item[1].table_digest),
    )
    optional = sorted(
        ((candidate, edge) for candidate, edge in normalized if not candidate.mandatory),
        key=lambda item: (
            -item[1].score,
            item[1].budget_cost,
            item[1].left,
            item[1].right,
            item[1].name,
            item[1].table_digest,
        ),
    )
    union = _UnionFind(roots)
    selected: list[CompiledForestEdge] = []
    decisions: list[ForestDecision] = []
    used = 0

    for candidate, edge in mandatory + optional:
        is_mandatory = bool(candidate.mandatory)
        if union.find(edge.left) == union.find(edge.right):
            if is_mandatory:
                raise ValueError(f"mandatory edge would create a cycle: {edge.name}")
            reason = "cycle"
            choose = False
        elif used + edge.budget_cost > budget_cells:
            if is_mandatory:
                raise ValueError(
                    f"mandatory edges exceed budget: {used + edge.budget_cost} > {budget_cells}"
                )
            reason = "budget"
            choose = False
        elif max_states is not None and _projected_implicit_state_count(
            card, union, roots, edge.left, edge.right
        ) > max_states:
            if is_mandatory:
                raise ValueError(
                    f"mandatory edge exceeds state budget: {edge.name}"
                )
            reason = "state_budget"
            choose = False
        else:
            choose = True
            reason = "mandatory" if is_mandatory else "selected_by_task_score"
            union.union(edge.left, edge.right)
            selected.append(edge)
            used += edge.budget_cost
        decisions.append(
            ForestDecision(
                name=edge.name,
                left=edge.left,
                right=edge.right,
                selected=choose,
                reason=reason,
                score=edge.score,
                release_cells=edge.release_cells,
                budget_cost=edge.budget_cost,
            )
        )

    selected.sort(key=lambda edge: (edge.left, edge.right, edge.name, edge.table_digest))
    _validate_shared_node_margins(selected, card.target_col)
    implicit_state_count = _implicit_state_count(card, union, roots)
    if max_states is not None and implicit_state_count > max_states:
        raise ValueError(
            f"base forest exceeds state budget: {implicit_state_count} > {max_states}"
        )
    payload = _manifest_digest_payload(
        card,
        budget_cells,
        max_states,
        implicit_state_count,
        roots,
        dependencies,
        selected,
        decisions,
    )
    digest = sha256(
        json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()
    manifest = DependencyForestManifest(
        protocol_version=PROTOCOL_VERSION,
        dataset_name=card.dataset_name,
        target_col=card.target_col,
        card_n=int(card.n),
        budget_cells=int(budget_cells),
        used_budget_cells=int(used),
        max_states=None if max_states is None else int(max_states),
        implicit_state_count=int(implicit_state_count),
        released_cells=int(sum(edge.release_cells for edge in selected)),
        selected_edge_names=tuple(edge.name for edge in selected),
        decisions=tuple(decisions),
        roots=roots,
        functional_dependencies=tuple(
            (fd.determinant, tuple(fd.dependents)) for fd in dependencies
        ),
        digest=digest,
    )
    return CompiledDependencyForest(
        manifest=manifest,
        edges=tuple(selected),
        dependencies=tuple(dependencies),
    )


def _namespaced_rng(seed: int, namespace: str) -> np.random.Generator:
    digest = sha256(
        f"{PROTOCOL_VERSION}|{int(seed)}|{namespace}".encode("utf-8")
    ).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little", signed=False))


def _controlled_counts(probabilities: np.ndarray, n: int) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=float)
    if len(probabilities) == 0 or probabilities.sum() <= 0:
        raise ValueError("cannot integerize an empty distribution")
    probabilities = np.maximum(probabilities, 0.0)
    probabilities /= probabilities.sum()
    expected = probabilities * int(n)
    counts = np.floor(expected + 1e-12).astype(int)
    remainder = int(n) - int(counts.sum())
    order = np.lexsort((np.arange(len(counts)), -(expected - counts)))
    if remainder > 0:
        counts[order[:remainder]] += 1
    elif remainder < 0:
        removable = [index for index in order[::-1] if counts[index] > 0]
        counts[removable[: -remainder]] -= 1
    return counts


def _fit_to_integer_margins(
    initial: np.ndarray,
    row_counts: np.ndarray,
    col_counts: np.ndarray,
    *,
    allowed_mask: np.ndarray | None = None,
    max_iter: int = 10_000,
    tol: float = 1e-10,
) -> np.ndarray:
    initial = np.asarray(initial, dtype=float)
    row_counts = np.asarray(row_counts, dtype=int)
    col_counts = np.asarray(col_counts, dtype=int)
    if initial.shape != (len(row_counts), len(col_counts)):
        raise ValueError("matrix and target margins have incompatible shapes")
    if int(row_counts.sum()) != int(col_counts.sum()):
        raise ValueError("row and column margins have different totals")
    if int(row_counts.sum()) == 0:
        return np.zeros_like(initial)
    if allowed_mask is None:
        allowed_mask = np.ones_like(initial, dtype=bool)
    else:
        allowed_mask = np.asarray(allowed_mask, dtype=bool)
        if allowed_mask.shape != initial.shape:
            raise ValueError("allowed mask has an incompatible shape")
    # A very small completion gives arbitrary-n rounding a feasible support.
    # At card.n an already complete integral source matrix bypasses this path.
    matrix = np.where(allowed_mask, np.maximum(initial, 0.0) + 1e-12, 0.0)
    if np.any((row_counts > 0) & (matrix.sum(axis=1) <= 0)) or np.any(
        (col_counts > 0) & (matrix.sum(axis=0) <= 0)
    ):
        raise ValueError("allowed complement cannot satisfy public node margins")
    for _ in range(max_iter):
        row_sum = matrix.sum(axis=1)
        matrix *= np.divide(
            row_counts,
            row_sum,
            out=np.zeros_like(row_sum),
            where=row_sum > 0,
        )[:, None]
        col_sum = matrix.sum(axis=0)
        matrix *= np.divide(
            col_counts,
            col_sum,
            out=np.zeros_like(col_sum),
            where=col_sum > 0,
        )[None, :]
        error = max(
            float(np.max(np.abs(matrix.sum(axis=1) - row_counts), initial=0.0)),
            float(np.max(np.abs(matrix.sum(axis=0) - col_counts), initial=0.0)),
        )
        if error <= tol:
            return matrix
    raise RuntimeError("biproportional projection did not converge")


def _integral_transport(
    row_counts: np.ndarray,
    col_counts: np.ndarray,
    allowed_mask: np.ndarray,
    preference: np.ndarray | None = None,
) -> np.ndarray:
    """Deterministic capacitated transport on an arbitrary allowed support.

    This is the feasibility fallback for sparse anonymous complements where
    biproportional fitting can converge arbitrarily slowly.  It is a compact
    Dinic max-flow implementation with canonical, preference-aware edge order;
    integer capacities therefore produce an exactly integral table.
    """

    row_counts = np.asarray(row_counts, dtype=int)
    col_counts = np.asarray(col_counts, dtype=int)
    allowed_mask = np.asarray(allowed_mask, dtype=bool)
    if allowed_mask.shape != (len(row_counts), len(col_counts)):
        raise ValueError("allowed mask has an incompatible shape")
    if (row_counts < 0).any() or (col_counts < 0).any():
        raise ValueError("transport margins must be non-negative")
    total = int(row_counts.sum())
    if total != int(col_counts.sum()):
        raise ValueError("row and column margins have different totals")
    if total == 0:
        return np.zeros_like(allowed_mask, dtype=int)
    if preference is None:
        preference = np.outer(row_counts, col_counts).astype(float)
    else:
        preference = np.asarray(preference, dtype=float)
        if preference.shape != allowed_mask.shape:
            raise ValueError("transport preference has an incompatible shape")

    n_rows, n_cols = allowed_mask.shape
    source = 0
    row_start = 1
    col_start = row_start + n_rows
    sink = col_start + n_cols
    graph: list[list[list[int]]] = [[] for _ in range(sink + 1)]

    def add_edge(origin: int, destination: int, capacity: int) -> int:
        forward_index = len(graph[origin])
        reverse_index = len(graph[destination])
        graph[origin].append([destination, reverse_index, int(capacity)])
        graph[destination].append([origin, forward_index, 0])
        return forward_index

    for row, capacity in enumerate(row_counts):
        add_edge(source, row_start + row, int(capacity))
    edge_refs: dict[tuple[int, int], tuple[int, int, int]] = {}
    for row in range(n_rows):
        allowed = np.flatnonzero(allowed_mask[row])
        order = np.lexsort((allowed, -preference[row, allowed]))
        for col in allowed[order]:
            col = int(col)
            origin = row_start + row
            index = add_edge(origin, col_start + col, total)
            edge_refs[(row, col)] = (origin, index, total)
    for col, capacity in enumerate(col_counts):
        add_edge(col_start + col, sink, int(capacity))

    flow = 0
    while flow < total:
        level = [-1] * len(graph)
        level[source] = 0
        queue = [source]
        for node in queue:
            for destination, _, capacity in graph[node]:
                if capacity > 0 and level[destination] < 0:
                    level[destination] = level[node] + 1
                    queue.append(destination)
        if level[sink] < 0:
            break
        cursor = [0] * len(graph)

        def send(node: int, amount: int) -> int:
            if node == sink:
                return amount
            while cursor[node] < len(graph[node]):
                index = cursor[node]
                destination, reverse_index, capacity = graph[node][index]
                if capacity > 0 and level[destination] == level[node] + 1:
                    pushed = send(destination, min(amount, capacity))
                    if pushed:
                        graph[node][index][2] -= pushed
                        graph[destination][reverse_index][2] += pushed
                        return pushed
                cursor[node] += 1
            return 0

        while flow < total:
            pushed = send(source, total - flow)
            if not pushed:
                break
            flow += pushed
    if flow != total:
        raise ValueError("allowed complement cannot satisfy public node margins")

    result = np.zeros((n_rows, n_cols), dtype=int)
    for (row, col), (origin, index, initial_capacity) in edge_refs.items():
        result[row, col] = initial_capacity - graph[origin][index][2]
    if not np.array_equal(result.sum(axis=1), row_counts):
        raise RuntimeError("integral transport misses a row margin")
    if not np.array_equal(result.sum(axis=0), col_counts):
        raise RuntimeError("integral transport misses a column margin")
    return result


def _binary_transport(
    row_deficit: np.ndarray,
    col_deficit: np.ndarray,
    fractional: np.ndarray,
    allowed_mask: np.ndarray,
) -> np.ndarray:
    """Deterministic integral b-matching for matrix rounding residuals."""

    row_deficit = np.asarray(row_deficit, dtype=int)
    col_deficit = np.asarray(col_deficit, dtype=int)
    n_rows, n_cols = fractional.shape
    if int(row_deficit.sum()) != int(col_deficit.sum()):
        raise ValueError("rounding deficits have different totals")
    result = np.zeros((n_rows, n_cols), dtype=int)
    row_remaining = row_deficit.copy()
    col_remaining = col_deficit.copy()
    # Ford-Fulkerson on the complete row/column bipartite graph.  Ordering by
    # fractional preference, then canonical indices, makes the result stable.
    adjacency = []
    for row in range(n_rows):
        allowed = np.flatnonzero(allowed_mask[row])
        order = np.lexsort((allowed, -fractional[row, allowed]))
        adjacency.append(list(allowed[order]))

    def augment(row: int, seen_rows: set[int], seen_cols: set[int]) -> bool:
        seen_rows.add(row)
        for col in adjacency[row]:
            col = int(col)
            if col in seen_cols:
                continue
            seen_cols.add(col)
            if col_remaining[col] > 0:
                result[row, col] = 1
                col_remaining[col] -= 1
                return True
            owners = [
                other
                for other in range(n_rows)
                if result[other, col] and other not in seen_rows
            ]
            for other in owners:
                result[other, col] = 0
                if augment(other, seen_rows, seen_cols):
                    result[row, col] = 1
                    return True
                result[other, col] = 1
        return False

    for row in range(n_rows):
        for _ in range(int(row_remaining[row])):
            if not augment(row, set(), set()):
                raise RuntimeError("could not round matrix while preserving both margins")
            row_remaining[row] -= 1
    if row_remaining.any() or col_remaining.any():
        raise RuntimeError("transport rounding left a non-zero deficit")
    return result


def _round_matrix_preserving_margins(
    matrix: np.ndarray,
    row_counts: np.ndarray,
    col_counts: np.ndarray,
    *,
    allowed_mask: np.ndarray | None = None,
) -> np.ndarray:
    if allowed_mask is None:
        allowed_mask = np.ones_like(matrix, dtype=bool)
    else:
        allowed_mask = np.asarray(allowed_mask, dtype=bool)
    floors = np.floor(np.maximum(matrix, 0.0) + 1e-10).astype(int)
    floors[~allowed_mask] = 0
    # Numerical tolerance must never let a floor exceed its integer target.
    while np.any(floors.sum(axis=1) > row_counts) or np.any(
        floors.sum(axis=0) > col_counts
    ):
        candidates = np.argwhere(floors > 0)
        if not len(candidates):
            raise RuntimeError("cannot repair numerical over-rounding")
        row, col = min(
            (tuple(pair) for pair in candidates),
            key=lambda pair: (matrix[pair] - floors[pair], pair[0], pair[1]),
        )
        floors[row, col] -= 1
    row_deficit = row_counts - floors.sum(axis=1)
    col_deficit = col_counts - floors.sum(axis=0)
    additions = _binary_transport(
        row_deficit,
        col_deficit,
        matrix - floors,
        allowed_mask,
    )
    rounded = floors + additions
    if not np.array_equal(rounded.sum(axis=1), row_counts):
        raise RuntimeError("rounded edge misses a row margin")
    if not np.array_equal(rounded.sum(axis=0), col_counts):
        raise RuntimeError("rounded edge misses a column margin")
    return rounded


def _edge_frame(edge: CompiledForestEdge, target_col: str) -> pd.DataFrame:
    return pd.DataFrame(
        edge.counts,
        columns=[edge.left, edge.right, target_col, "count"],
    )


def _released_edge_frame(edge: CompiledForestEdge, target_col: str) -> pd.DataFrame:
    return pd.DataFrame(
        edge.released_counts,
        columns=[edge.left, edge.right, target_col, "count"],
    )


def _scaled_edge_matrices(
    card: SummaryCard,
    forest: CompiledDependencyForest,
    target: Any,
    n_target: int,
) -> tuple[
    dict[str, tuple[tuple[str, ...], np.ndarray]],
    dict[str, tuple[tuple[str, ...], tuple[str, ...], np.ndarray]],
]:
    source_target_n = _target_counts(card)[target]
    node_sources: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    raw_matrices: dict[str, tuple[tuple[str, ...], tuple[str, ...], np.ndarray]] = {}
    for edge in forest.edges:
        frame = _edge_frame(edge, card.target_col)
        frame = frame.loc[frame[card.target_col].eq(target)]
        left_levels = tuple(sorted({str(v) for v in card.categorical_levels[edge.left]}))
        right_levels = tuple(sorted({str(v) for v in card.categorical_levels[edge.right]}))
        matrix = (
            frame.pivot_table(
                index=edge.left,
                columns=edge.right,
                values="count",
                aggfunc="sum",
                fill_value=0.0,
            )
            .reindex(index=left_levels, columns=right_levels, fill_value=0.0)
            .to_numpy(dtype=float)
        )
        raw_matrices[edge.name] = (left_levels, right_levels, matrix)
        for node, levels, margin in (
            (edge.left, left_levels, matrix.sum(axis=1)),
            (edge.right, right_levels, matrix.sum(axis=0)),
        ):
            scaled = _controlled_counts(margin, n_target)
            value = (levels, scaled)
            if node in node_sources and (
                node_sources[node][0] != levels
                or not np.array_equal(node_sources[node][1], scaled)
            ):
                raise RuntimeError(f"scaled node margin became inconsistent for {node}")
            node_sources[node] = value

    matrices: dict[str, tuple[tuple[str, ...], tuple[str, ...], np.ndarray]] = {}
    for edge in forest.edges:
        left_levels, right_levels, source = raw_matrices[edge.name]
        row_counts = node_sources[edge.left][1]
        col_counts = node_sources[edge.right][1]
        if n_target == source_target_n:
            rounded = np.rint(source).astype(int)
            if not np.array_equal(rounded.sum(axis=1), row_counts) or not np.array_equal(
                rounded.sum(axis=0), col_counts
            ):
                raise RuntimeError("source edge is inconsistent with its node margins")
        else:
            fitted = _fit_to_integer_margins(source, row_counts, col_counts)
            rounded = _round_matrix_preserving_margins(fitted, row_counts, col_counts)
        matrices[edge.name] = (left_levels, right_levels, rounded)
    return node_sources, matrices


def _forest_components(
    edges: Sequence[CompiledForestEdge],
) -> tuple[tuple[str, ...], ...]:
    adjacency: dict[str, set[str]] = {}
    for edge in edges:
        adjacency.setdefault(edge.left, set()).add(edge.right)
        adjacency.setdefault(edge.right, set()).add(edge.left)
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


def sample_dependency_forest(
    card: SummaryCard,
    forest: CompiledDependencyForest,
    *,
    n: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Generate categorical rows with exact selected forest margins at card.n."""

    if forest.manifest.dataset_name != card.dataset_name:
        raise ValueError("compiled forest belongs to a different dataset")
    n = int(card.n if n is None else n)
    if n < 1:
        raise ValueError("n must be positive")
    base_fit = fit_factorized_ipf(card)
    out = sample_factorized_ipf(card, base_fit, n=n, seed=seed)
    if not forest.edges:
        return out

    edge_by_pair = {
        frozenset((edge.left, edge.right)): edge for edge in forest.edges
    }
    adjacency: dict[str, set[str]] = {}
    for edge in forest.edges:
        adjacency.setdefault(edge.left, set()).add(edge.right)
        adjacency.setdefault(edge.right, set()).add(edge.left)

    for target_value in sorted(pd.unique(out[card.target_col]), key=str):
        target_positions = np.flatnonzero(out[card.target_col].eq(target_value).to_numpy())
        node_margins, matrices = _scaled_edge_matrices(
            card, forest, target_value, len(target_positions)
        )
        for component in _forest_components(forest.edges):
            root = min(component)
            root_levels, root_counts = node_margins[root]
            root_values = np.concatenate(
                [np.repeat(level, count) for level, count in zip(root_levels, root_counts)]
            )
            root_rng = _namespaced_rng(seed, f"target={target_value}|root={root}")
            root_values = root_values[root_rng.permutation(len(root_values))]
            out.loc[target_positions, root] = root_values

            visited = {root}
            queue = [root]
            while queue:
                parent = queue.pop(0)
                for child in sorted(adjacency[parent].difference(visited)):
                    edge = edge_by_pair[frozenset((parent, child))]
                    left_levels, right_levels, matrix = matrices[edge.name]
                    if parent == edge.left:
                        parent_levels, child_levels, oriented = (
                            left_levels,
                            right_levels,
                            matrix,
                        )
                    else:
                        parent_levels, child_levels, oriented = (
                            right_levels,
                            left_levels,
                            matrix.T,
                        )
                    for parent_index, parent_level in enumerate(parent_levels):
                        positions = target_positions[
                            out.loc[target_positions, parent]
                            .astype(str)
                            .eq(parent_level)
                            .to_numpy()
                        ]
                        child_values = np.concatenate(
                            [
                                np.repeat(level, count)
                                for level, count in zip(
                                    child_levels, oriented[parent_index]
                                )
                            ]
                        )
                        if len(child_values) != len(positions):
                            raise RuntimeError("edge transport misses a parent-node margin")
                        rng = _namespaced_rng(
                            seed,
                            f"target={target_value}|edge={edge.name}|parent={parent_level}",
                        )
                        out.loc[positions, child] = child_values[
                            rng.permutation(len(child_values))
                        ]
                    visited.add(child)
                    queue.append(child)

    # Determinants are the only sampled FD nodes.  Re-expand all dependents so
    # no overwritten course root can leave a stale or impossible tuple behind.
    for fd in forest.dependencies:
        resolved = out[fd.determinant].astype(str).map(fd.resolver)
        for dependent in fd.dependents:
            out[dependent] = resolved.map(lambda row: str(row[dependent]))
    return out[list(card.categorical_cols) + [card.target_col]]


def selected_edge_count_errors(
    synthetic: pd.DataFrame,
    card: SummaryCard,
    forest: CompiledDependencyForest,
) -> pd.DataFrame:
    """Return cell-wise synthetic-minus-released residuals for selected edges."""

    rows: list[dict[str, Any]] = []
    for edge in forest.edges:
        released = _released_edge_frame(edge, card.target_col)
        observed = (
            synthetic.groupby(
                [edge.left, edge.right, card.target_col],
                dropna=False,
            )
            .size()
            .rename("observed")
            .reset_index()
        )
        merged = released.merge(
            observed,
            on=[edge.left, edge.right, card.target_col],
            how="left",
        ).fillna({"count": 0, "observed": 0})
        for record in merged.to_dict(orient="records"):
            rows.append(
                {
                    "edge": edge.name,
                    edge.left: record[edge.left],
                    edge.right: record[edge.right],
                    card.target_col: record[card.target_col],
                    "released": int(round(float(record["count"]))),
                    "observed": int(round(float(record["observed"]))),
                    "error": int(round(float(record["observed"] - record["count"]))),
                }
            )
    return pd.DataFrame(rows)


class TaskAwareForestGenerator:
    """Tests-only SUMMIT-S4 variant with categorical forest transport."""

    name = "task_aware_forest"

    def __init__(
        self,
        card: SummaryCard,
        forest: CompiledDependencyForest,
        *,
        seed: int = 0,
    ) -> None:
        self.card = card
        self.forest = forest
        self.seed = int(seed)

    def generate(self, n: int | None = None) -> pd.DataFrame:
        categorical = sample_dependency_forest(
            self.card,
            self.forest,
            n=n,
            seed=self.seed,
        )
        numeric = ConditionalMomentSampler(
            self.card,
            seed=self.seed + 101,
            hierarchy_mode="full",
        ).generate(categorical)
        numeric.insert(
            0,
            "synthetic_id",
            [f"SYN_{self.name}_{self.seed}_{index:07d}" for index in range(len(numeric))],
        )
        return numeric
