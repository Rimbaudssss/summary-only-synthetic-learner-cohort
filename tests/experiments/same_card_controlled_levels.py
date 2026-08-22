"""Tests-only, release-level-safe controlled categorical skeletons.

S1 deliberately has no public feature-by-target tables.  Its controlled
sampler therefore integerizes each released one-way margin independently and
pairs every feature with the target through a separately namespaced
permutation.  S2--S4 delegate to the frozen controlled-IPF implementation,
which may use only tables actually released at the requested level.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

from experiments.same_card_controlled_ipf import (
    CanonicalIPFFit,
    canonical_target,
    canonical_target_counts,
    controlled_counts,
    fit_canonical_ipf,
    released_count_errors,
    sample_controlled_joint,
    _namespaced_rng,
)
from experiments.task_aware_forest import _integral_transport
from summit_la.summary.card import ReleasedTable
from summit_la.summary.card import SummaryCard


PROTOCOL_VERSION = "tests-only-release-level-controlled-categorical-v1"
S1_FALLBACK_MODE = "S1_independent_exact_target_marginals"
CONTROLLED_IPF_MODE = "released_level_controlled_ipf"
_LEVELS_WITH_GROUP_OUTCOME = {"S2", "S3", "S4"}
_LEVELS_WITH_INTERSECTIONS = {"S3", "S4"}


@dataclass(frozen=True)
class LevelBoundFit:
    """A cached fit cryptographically bound to one serialized release Card."""

    fit: CanonicalIPFFit
    source_card_sha256: str
    working_card_sha256: str
    level: str
    max_cells: int
    fit_sha256: str
    used_table_names: tuple[str, ...]
    empty_table_names: tuple[str, ...]
    derived_anonymous_table_names: tuple[str, ...]
    ignored_intersection_due_budget: tuple[str, ...]


@dataclass(frozen=True)
class ControlledSkeleton:
    frame: pd.DataFrame
    fit: LevelBoundFit | None
    diagnostics: dict[str, Any]


def _card_bytes(card: SummaryCard) -> bytes:
    return json.dumps(
        card.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _card_sha256(card: SummaryCard) -> str:
    return hashlib.sha256(_card_bytes(card)).hexdigest()


def _fit_sha256(fit: CanonicalIPFFit) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(list(fit.joint_cols), separators=(",", ":")).encode())
    digest.update(
        pd.util.hash_pandas_object(fit.states, index=True)
        .to_numpy(dtype=np.uint64)
        .tobytes()
    )
    for constraint in fit.constraints:
        digest.update(constraint.name.encode("utf-8"))
        digest.update(json.dumps(list(constraint.dims), separators=(",", ":")).encode())
        digest.update(np.asarray(constraint.group_index, dtype=np.int64).tobytes())
        digest.update(
            np.asarray(constraint.target_probabilities, dtype=np.float64).tobytes()
        )
        digest.update(str(int(constraint.released_group_count)).encode())
    digest.update(str(int(fit.max_cells)).encode())
    return digest.hexdigest()


def _expected_tables(card: SummaryCard) -> dict[str, tuple[str, ...]]:
    expected: dict[str, tuple[str, ...]] = {
        "target": (card.target_col,),
        **{
            f"marginal::{col}": (col,)
            for col in card.categorical_cols
        },
    }
    if card.level in _LEVELS_WITH_GROUP_OUTCOME:
        expected.update(
            {
                f"group_outcome::{col}": (col, card.target_col)
                for col in card.categorical_cols
            }
        )
    if card.level in _LEVELS_WITH_INTERSECTIONS:
        expected.update(
            {
                f"intersection::{left}::{right}": (
                    left,
                    right,
                    card.target_col,
                )
                for left, right in card.intersectional_pairs
            }
        )
    return expected


def _assert_intersection_forest(card: SummaryCard) -> None:
    seen_edges: set[frozenset[str]] = set()
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for left, right in card.intersectional_pairs:
        if left == right:
            raise ValueError("intersectional self-pairs are not allowed")
        edge = frozenset((left, right))
        if edge in seen_edges:
            raise ValueError("duplicate unordered intersectional pair")
        seen_edges.add(edge)
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            raise ValueError("intersectional pairs must form an acyclic forest")
        parent[right_root] = left_root


def validate_level_release_scope(card: SummaryCard) -> dict[str, Any]:
    """Fail closed on tables/moments not legal for the serialized level."""

    if card.level not in {"S1", "S2", "S3", "S4"}:
        raise ValueError(f"unsupported Summary Card level: {card.level}")
    expected = _expected_tables(card)
    missing = sorted(set(expected).difference(card.tables))
    extra = sorted(set(card.tables).difference(expected))
    if missing or extra:
        raise ValueError(
            f"{card.level} table namespace mismatch: missing={missing}, extra={extra}"
        )
    if card.level in _LEVELS_WITH_INTERSECTIONS:
        _assert_intersection_forest(card)

    target_values: set[Any] | None = None
    empty: list[str] = []
    for name, dims in expected.items():
        released = card.tables[name]
        if released.name != name:
            raise ValueError(f"table dictionary key/name mismatch for {name}")
        if tuple(released.dims) != dims:
            raise ValueError(
                f"table dims mismatch for {name}: {tuple(released.dims)} != {dims}"
            )
        if not released.counts:
            empty.append(name)
            continue
        keys: set[tuple[Any, ...]] = set()
        for record in released.counts:
            if set(record) != {*dims, "count"}:
                raise ValueError(f"table record schema mismatch for {name}")
            count = float(record["count"])
            if not np.isfinite(count) or count < 0 or not np.isclose(count, round(count)):
                raise ValueError(f"table counts must be finite non-negative integers: {name}")
            normalized: list[Any] = []
            for dim in dims:
                if dim == card.target_col:
                    value = canonical_target(record[dim])
                else:
                    value = str(record[dim])
                    allowed = {str(item) for item in card.categorical_levels[dim]}
                    if value not in allowed:
                        raise ValueError(f"{name} contains a value outside categorical_levels")
                normalized.append(value)
            key = tuple(normalized)
            if key in keys:
                raise ValueError(f"duplicate released cell in {name}: {key}")
            keys.add(key)
        if name == "target":
            target_values = {key[0] for key in keys}

    if "target" in empty:
        raise ValueError("public target table is empty")
    # The target release cannot be anonymously completed without inventing the
    # class prior, so controlled generation always fails closed here.
    target_counts = canonical_target_counts(card)
    if target_values != set(target_counts):
        raise ValueError("public target table is not complete")

    allowed_numeric_dims = {""}
    if card.level == "S4":
        allowed_numeric_dims.add(card.target_col)
        allowed_numeric_dims.update(
            f"{col}|{card.target_col}"
            for col in card.protected_cols
            if col in card.categorical_cols
        )
        allowed_numeric_dims.update(
            f"{left}|{right}|{card.target_col}"
            for left, right in card.intersectional_pairs
        )
    numeric_dims: set[str] = set()
    for moment in card.numeric_moments:
        dims = str(moment.get("group_dims", ""))
        if dims not in allowed_numeric_dims:
            raise ValueError(
                f"{card.level} Card contains illegal numeric conditioning dims: {dims!r}"
            )
        numeric_dims.add(dims)
    return {
        "released_table_names": sorted(expected),
        "empty_table_names": sorted(empty),
        "numeric_group_dims": sorted(numeric_dims),
        "numeric_non_global_moment_count": int(
            sum(str(moment.get("group_dims", "")) != "" for moment in card.numeric_moments)
        ),
        "target_table_complete": True,
    }


def _integral_counts(table: pd.DataFrame, key: str) -> dict[Any, int]:
    if table.empty:
        return {}
    missing = sorted({key, "count"}.difference(table.columns))
    if missing:
        raise ValueError(f"released {key} table is missing columns: {missing}")
    work = table[[key, "count"]].copy()
    work["count"] = pd.to_numeric(work["count"], errors="raise")
    if (
        not np.isfinite(work["count"]).all()
        or (work["count"] < 0).any()
        or not np.allclose(work["count"].to_numpy(), np.rint(work["count"].to_numpy()))
    ):
        raise ValueError(f"released {key} counts must be integral")
    grouped = work.groupby(key, dropna=False)["count"].sum()
    return {
        (canonical_target(value) if key == "__target__" else str(value)): int(
            round(float(count))
        )
        for value, count in grouped.items()
    }


def _s1_column_counts(card: SummaryCard, col: str) -> dict[str, int]:
    table_name = f"marginal::{col}"
    if table_name not in card.tables:
        raise ValueError(f"S1 controlled sampler requires {table_name}")
    table = card.get_table(table_name)
    released = _integral_counts(table, col)
    levels = tuple(sorted({str(value) for value in card.categorical_levels[col]}))
    unknown = sorted(set(released).difference(levels))
    if unknown:
        raise ValueError(f"released {table_name} levels absent from public levels: {unknown}")
    released_total = int(sum(released.values()))
    if released_total > card.n:
        raise ValueError(f"released {table_name} mass exceeds card.n")
    hidden_levels = tuple(level for level in levels if level not in released)
    complement = int(card.n) - released_total
    if complement and not hidden_levels:
        raise ValueError(
            f"{table_name} has anonymous complement mass but no unreleased public level"
        )
    result = {level: int(released.get(level, 0)) for level in levels}
    if complement:
        allocated = controlled_counts(np.ones(len(hidden_levels), dtype=float), complement)
        for level, count in zip(hidden_levels, allocated):
            result[level] = int(count)
    if sum(result.values()) != card.n:
        raise RuntimeError(f"S1 integerization changed total for {col}")
    return result


def _complete_empty_node_target_table(
    card: SummaryCard,
    col: str,
) -> list[dict[str, Any]]:
    """Maximum-entropy integer transport for a fully suppressed X-by-Y table."""

    level_counts = _s1_column_counts(card, col)
    target_counts = canonical_target_counts(card)
    levels = tuple(sorted(level_counts))
    targets = tuple(sorted(target_counts, key=str))
    row_sums = np.asarray([level_counts[level] for level in levels], dtype=int)
    col_sums = np.asarray([target_counts[target] for target in targets], dtype=int)
    allowed = np.ones((len(levels), len(targets)), dtype=bool)
    preference = np.outer(row_sums, col_sums).astype(float)
    completed = _integral_transport(
        row_sums,
        col_sums,
        allowed,
        preference=preference,
    )
    return [
        {col: level, card.target_col: target, "count": int(completed[row, column])}
        for row, level in enumerate(levels)
        for column, target in enumerate(targets)
        if int(completed[row, column]) > 0
    ]


def _prepare_working_card(
    card: SummaryCard,
    scope: dict[str, Any],
) -> tuple[SummaryCard, tuple[str, ...]]:
    """Derive anonymous completions without changing the serialized source Card."""

    working = SummaryCard.from_dict(json.loads(_card_bytes(card).decode("utf-8")))
    derived: list[str] = []
    for name in scope["empty_table_names"]:
        if name.startswith("marginal::"):
            col = name.split("::", 1)[1]
            counts = _s1_column_counts(card, col)
            working.tables[name].counts = [
                {col: level, "count": int(count)}
                for level, count in sorted(counts.items())
                if int(count) > 0
            ]
            derived.append(name)
        elif name.startswith("group_outcome::"):
            col = name.split("::", 1)[1]
            working.tables[name].counts = _complete_empty_node_target_table(card, col)
            derived.append(name)
        elif name.startswith("intersection::"):
            # With no fixed public cells, this edge contains no dependence
            # information.  Removing it from the internal working view is an
            # explicit local fallback to the S2 node-by-target constraints.
            del working.tables[name]
        elif name == "target":
            raise ValueError("a fully suppressed target table cannot be completed")
    return working, tuple(sorted(derived))


def _released_count_residual_max(frame: pd.DataFrame, card: SummaryCard) -> float:
    """Check only cells actually present in a possibly fully suppressed table."""

    check_card = SummaryCard.from_dict(json.loads(_card_bytes(card).decode("utf-8")))
    check_card.tables = {
        name: table for name, table in check_card.tables.items() if table.counts
    }
    residuals = released_count_errors(frame, check_card)
    return float(residuals["error"].abs().max()) if len(residuals) else 0.0


def _permuted_values(
    counts: dict[Any, int], *, seed: int, namespace: str
) -> np.ndarray:
    ordered = sorted(counts, key=str)
    values = np.concatenate(
        [np.repeat(value, int(counts[value])) for value in ordered]
    )
    rng = _namespaced_rng(seed, namespace)
    return values[rng.permutation(len(values))]


def sample_s1_independent_exact(
    card: SummaryCard,
    *,
    seed: int,
    n: int | None = None,
) -> ControlledSkeleton:
    """Use only S1 target/one-way margins; never infer feature-target cells."""

    n = int(card.n if n is None else n)
    if card.level != "S1":
        raise ValueError("S1 fallback may only consume a serialized S1 Card")
    if n != card.n:
        raise ValueError("exact S1 release integerization requires n == card.n")
    scope = validate_level_release_scope(card)
    before_hash = _card_sha256(card)

    target_counts = canonical_target_counts(card)
    out = pd.DataFrame(
        {
            card.target_col: _permuted_values(
                target_counts, seed=seed, namespace="s1-independent::target"
            )
        }
    )
    used = {"target"}
    for col in sorted(card.categorical_cols):
        counts = _s1_column_counts(card, col)
        out[col] = _permuted_values(
            counts, seed=seed, namespace=f"s1-independent::{col}"
        )
        used.add(f"marginal::{col}")
    out[card.target_col] = out[card.target_col].map(canonical_target).astype(int)
    out = out[list(card.categorical_cols) + [card.target_col]]
    max_residual = _released_count_residual_max(out, card)
    if max_residual != 0.0:
        raise RuntimeError(f"S1 released margin residual is nonzero: {max_residual}")
    if _card_sha256(card) != before_hash:
        raise RuntimeError("S1 controlled sampler mutated the serialized Card")
    return ControlledSkeleton(
        frame=out,
        fit=None,
        diagnostics={
            "controlled_fallback_mode": S1_FALLBACK_MODE,
            "controlled_used_table_names": sorted(used),
            "controlled_fit_state_count": 0,
            "released_count_residual_max_before_numeric": max_residual,
            "s1_conditional_table_count": 0,
            "s1_feature_target_pairing": "independent_namespaced_permutations",
            "source_card_sha256": before_hash,
            "working_card_sha256": before_hash,
            "released_table_names": scope["released_table_names"],
            "empty_table_names": scope["empty_table_names"],
            "derived_anonymous_table_names": [],
            "ignored_intersection_due_budget": [],
            "numeric_group_dims": scope["numeric_group_dims"],
            "numeric_non_global_moment_count": scope[
                "numeric_non_global_moment_count"
            ],
            "target_table_complete": scope["target_table_complete"],
            "source_card_bytes_unchanged": True,
        },
    )


def _controlled_used_tables(card: SummaryCard, fit: CanonicalIPFFit) -> list[str]:
    used = {"target"}
    used.update(f"marginal::{col}" for col in card.categorical_cols)
    used.update(f"group_outcome::{col}" for col in card.categorical_cols)
    joint = set(fit.joint_cols)
    for left, right in card.intersectional_pairs:
        name = f"intersection::{left}::{right}"
        if left in joint and right in joint and name in card.tables:
            used.add(name)
    used.update(constraint.name for constraint in fit.constraints)
    missing = sorted(used.difference(card.tables))
    if missing:
        raise RuntimeError(f"controlled sampler expected unreleased tables: {missing}")
    return sorted(used)


def generate_controlled_categorical_skeleton(
    card: SummaryCard,
    *,
    seed: int,
    n: int | None = None,
    max_cells: int = 200_000,
    fit: LevelBoundFit | None = None,
) -> ControlledSkeleton:
    """Generate a categorical/target skeleton under the Card's release level."""

    if card.level == "S1":
        if fit is not None:
            raise ValueError("S1 independent fallback does not accept an IPF fit")
        return sample_s1_independent_exact(card, seed=seed, n=n)
    if card.level not in {"S2", "S3", "S4"}:
        raise ValueError(f"unsupported Summary Card level: {card.level}")
    scope = validate_level_release_scope(card)
    source_hash = _card_sha256(card)
    working_card, derived = _prepare_working_card(card, scope)
    working_hash = _card_sha256(working_card)
    if fit is None:
        actual_fit = fit_canonical_ipf(working_card, max_cells=max_cells)
        used = tuple(_controlled_used_tables(working_card, actual_fit))
        public_nonempty_intersections = {
            name
            for name, table in card.tables.items()
            if name.startswith("intersection::") and table.counts
        }
        ignored_budget = tuple(
            sorted(public_nonempty_intersections.difference(used))
        )
        bound_fit = LevelBoundFit(
            fit=actual_fit,
            source_card_sha256=source_hash,
            working_card_sha256=working_hash,
            level=card.level,
            max_cells=int(max_cells),
            fit_sha256=_fit_sha256(actual_fit),
            used_table_names=used,
            empty_table_names=tuple(scope["empty_table_names"]),
            derived_anonymous_table_names=derived,
            ignored_intersection_due_budget=ignored_budget,
        )
    else:
        if not isinstance(fit, LevelBoundFit):
            raise TypeError("cached controlled fit must be a LevelBoundFit")
        if (
            fit.source_card_sha256 != source_hash
            or fit.working_card_sha256 != working_hash
            or fit.level != card.level
            or fit.max_cells != int(max_cells)
            or fit.fit_sha256 != _fit_sha256(fit.fit)
        ):
            raise ValueError("cached controlled fit is not bound to this Card/level")
        bound_fit = fit
        actual_fit = fit.fit

    frame = sample_controlled_joint(working_card, actual_fit, n=n, seed=seed)
    max_residual = _released_count_residual_max(frame, card)
    if int(card.n if n is None else n) == card.n and max_residual != 0.0:
        raise RuntimeError(f"controlled released margin residual is nonzero: {max_residual}")
    if _card_sha256(card) != source_hash:
        raise RuntimeError("controlled sampler mutated the serialized source Card")
    return ControlledSkeleton(
        frame=frame,
        fit=bound_fit,
        diagnostics={
            "controlled_fallback_mode": CONTROLLED_IPF_MODE,
            "controlled_used_table_names": list(bound_fit.used_table_names),
            "controlled_fit_state_count": int(len(actual_fit.states)),
            "controlled_fit_sha256": bound_fit.fit_sha256,
            "controlled_fit_max_probability_residual": float(
                actual_fit.max_probability_residual
            ),
            "released_count_residual_max_before_numeric": max_residual,
            "s1_conditional_table_count": np.nan,
            "s1_feature_target_pairing": "not_applicable",
            "source_card_sha256": source_hash,
            "working_card_sha256": working_hash,
            "released_table_names": scope["released_table_names"],
            "empty_table_names": list(bound_fit.empty_table_names),
            "derived_anonymous_table_names": list(
                bound_fit.derived_anonymous_table_names
            ),
            "ignored_intersection_due_budget": list(
                bound_fit.ignored_intersection_due_budget
            ),
            "numeric_group_dims": scope["numeric_group_dims"],
            "numeric_non_global_moment_count": scope[
                "numeric_non_global_moment_count"
            ],
            "target_table_complete": scope["target_table_complete"],
            "source_card_bytes_unchanged": True,
        },
    )
