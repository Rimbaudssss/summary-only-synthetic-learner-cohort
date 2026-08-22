"""Tests-only Task-Anchored Residual Dependency Forest (TARDF).

The institution-side compiler consumes learner rows but returns only a sparse,
quantized aggregate forest.  The developer-side transport consumes that forest
and an existing S4 synthetic cohort.  Production modules do not import this
file.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import inspect
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import StratifiedGroupKFold

from summit_la.config import DatasetSpec
from summit_la.summary.card import SummaryCard

from experimental_rank_shrinkage import oulad_semantic_blocks


PROTOCOL_NAME = "tests-only-task-anchored-residual-dependency-forest-v1"


def _target_key(value: Any) -> int | str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isfinite(numeric) and numeric.is_integer():
        return int(numeric)
    return str(value)


def preservation_columns(spec: DatasetSpec) -> tuple[str, ...]:
    """The finest joint partition that preserves every current S4 moment."""

    return tuple(
        dict.fromkeys(
            [col for col in spec.protected_cols if col in spec.categorical_cols]
            + [spec.target_col]
        )
    )


def residual_normal_scores(
    frame: pd.DataFrame,
    *,
    numeric_cols: Sequence[str],
    preservation_cols: Sequence[str],
) -> pd.DataFrame:
    """Within-cell rank-normalize, center, and scale numeric observations."""

    required = set(numeric_cols).union(preservation_cols)
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"frame is missing residual-score columns: {missing}")
    work = frame.reset_index(drop=True)
    group_id = work.groupby(
        list(preservation_cols), dropna=False, sort=True
    ).ngroup()
    result = pd.DataFrame(index=work.index)
    for feature in numeric_cols:
        values = pd.to_numeric(work[feature], errors="coerce")
        ranks = values.groupby(group_id, sort=False).rank(
            method="average", na_option="keep"
        )
        counts = values.notna().groupby(group_id, sort=False).transform("sum")
        probability = (ranks - 0.5) / counts.where(counts > 0)
        score = pd.Series(
            norm.ppf(probability.clip(1e-9, 1.0 - 1e-9)), index=work.index
        )
        group_mean = score.groupby(group_id, sort=False).transform("mean")
        centered = score - group_mean
        group_std = centered.groupby(group_id, sort=False).transform(
            lambda values: float(np.sqrt(np.mean(np.square(values.dropna()))))
            if values.notna().any()
            else np.nan
        )
        result[feature] = centered / group_std.where(group_std > 1e-12)
    return result


def learner_disjoint_inner_folds(
    frame: pd.DataFrame,
    spec: DatasetSpec,
    *,
    n_splits: int = 5,
    random_state: int = 31_415,
) -> tuple[np.ndarray, ...]:
    """Return deterministic validation-fold positions with no learner overlap."""

    group_col = spec.split_group_col
    if not group_col or group_col not in frame.columns:
        raise ValueError("learner-disjoint inner folds require split_group_col")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    placeholder = np.zeros(len(frame), dtype=np.uint8)
    target = frame[spec.target_col].astype(int).to_numpy()
    groups = frame[group_col].astype(str).to_numpy()
    folds = tuple(
        np.sort(validation.astype(int))
        for _, validation in splitter.split(placeholder, target, groups)
    )
    if len(folds) != n_splits:
        raise RuntimeError("inner splitter returned an unexpected fold count")
    concatenated = np.concatenate(folds)
    if len(concatenated) != len(frame) or len(np.unique(concatenated)) != len(frame):
        raise RuntimeError("inner folds do not form an exact row partition")
    group_sets = [set(groups[index].tolist()) for index in folds]
    for left, right in combinations(range(n_splits), 2):
        if group_sets[left].intersection(group_sets[right]):
            raise RuntimeError("inner folds overlap in learner identifiers")
    return folds


def task_signal_from_card(
    card: SummaryCard,
    numeric_cols: Sequence[str],
) -> dict[str, float]:
    """Standardized outcome mean separation derived only from S4 moments."""

    target_records: dict[str, dict[int | str, Mapping[str, Any]]] = {}
    for record in card.numeric_moments:
        if str(record.get("group_dims", "")) != card.target_col:
            continue
        feature = str(record.get("feature", ""))
        if feature not in numeric_cols or card.target_col not in record:
            continue
        target_records.setdefault(feature, {})[_target_key(record[card.target_col])] = record

    signals: dict[str, float] = {}
    positive = _target_key(card.positive_label)
    for feature in numeric_cols:
        records = target_records.get(feature, {})
        other_keys = sorted(
            [key for key in records if key != positive], key=lambda value: str(value)
        )
        if positive not in records or not other_keys:
            signals[feature] = 0.0
            continue
        pos = records[positive]
        neg = records[other_keys[0]]
        try:
            mean_delta = abs(float(pos["mean"]) - float(neg["mean"]))
            variance = 0.5 * (
                float(pos.get("std", 0.0) or 0.0) ** 2
                + float(neg.get("std", 0.0) or 0.0) ** 2
            )
        except (TypeError, ValueError, KeyError):
            signals[feature] = 0.0
            continue
        signals[feature] = float(mean_delta / np.sqrt(max(variance, 1e-12)))
    return signals


@dataclass(frozen=True)
class ForestEdge:
    block: str
    parent: str
    child: str
    correlation: float
    selection_weight: float
    fold_sign_agreement: float
    fold_median_abs_correlation: float
    fold_correlation_mad: float
    minimum_fold_support: int

    @property
    def undirected_key(self) -> tuple[str, str]:
        return tuple(sorted((self.parent, self.child)))

    def public_payload(self) -> dict[str, Any]:
        return {
            "parent": self.parent,
            "child": self.child,
            "correlation": self.correlation,
            "fold_sign_agreement": self.fold_sign_agreement,
            "minimum_fold_support_tier": _support_tier(self.minimum_fold_support),
        }


@dataclass(frozen=True)
class ForestBlock:
    name: str
    features: tuple[str, ...]
    roots: tuple[str, ...]
    edges: tuple[ForestEdge, ...]
    candidate_pair_count: int
    support_eligible_pair_count: int
    direction_stable_pair_count: int
    effect_stable_pair_count: int

    def public_payload(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "features": list(self.features),
            "roots": list(self.roots),
            "edges": [edge.public_payload() for edge in self.edges],
        }


@dataclass(frozen=True)
class ReleasedDependencyForest:
    target_col: str
    numeric_cols: tuple[str, ...]
    preservation_cols: tuple[str, ...]
    blocks: tuple[ForestBlock, ...]
    task_signals: Mapping[str, float]
    min_pair_support: int
    required_sign_folds: int
    inner_fold_count: int
    min_median_abs_correlation: float
    correlation_decimals: int
    correlation_cap: float
    min_transport_rows: int
    inner_fold_learner_overlap_count: int = 0

    def public_payload(self) -> dict[str, Any]:
        return {
            "protocol": PROTOCOL_NAME,
            "target_col": self.target_col,
            "numeric_cols": list(self.numeric_cols),
            "preservation_cols": list(self.preservation_cols),
            "min_pair_support": self.min_pair_support,
            "required_sign_folds": self.required_sign_folds,
            "inner_fold_count": self.inner_fold_count,
            "min_median_abs_correlation": self.min_median_abs_correlation,
            "correlation_decimals": self.correlation_decimals,
            "correlation_cap": self.correlation_cap,
            "min_transport_rows": self.min_transport_rows,
            "blocks": [block.public_payload() for block in self.blocks],
        }


@dataclass(frozen=True)
class TransportDiagnostics:
    block_row_observations: int
    eligible_block_row_observations: int
    selected_feature_values: int
    transported_feature_values: int
    edge_group_attempts: int
    edge_group_applications: int
    small_pattern_skips: int
    degenerate_edge_skips: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "block_row_observations": self.block_row_observations,
            "eligible_block_row_observations": self.eligible_block_row_observations,
            "eligible_block_row_coverage": (
                self.eligible_block_row_observations / self.block_row_observations
                if self.block_row_observations
                else np.nan
            ),
            "selected_feature_values": self.selected_feature_values,
            "transported_feature_values": self.transported_feature_values,
            "transported_selected_value_coverage": (
                self.transported_feature_values / self.selected_feature_values
                if self.selected_feature_values
                else np.nan
            ),
            "edge_group_attempts": self.edge_group_attempts,
            "edge_group_applications": self.edge_group_applications,
            "edge_group_application_rate": (
                self.edge_group_applications / self.edge_group_attempts
                if self.edge_group_attempts
                else np.nan
            ),
            "small_pattern_skips": self.small_pattern_skips,
            "degenerate_edge_skips": self.degenerate_edge_skips,
        }


@dataclass
class TransportResult:
    frame: pd.DataFrame
    diagnostics: TransportDiagnostics


def _support_tier(count: int) -> str:
    if count < 100:
        return "30-99"
    if count < 1_000:
        return "100-999"
    return "1000+"


def _pair_correlation(
    scores: pd.DataFrame,
    left: str,
    right: str,
) -> tuple[float, int]:
    pair = scores[[left, right]].dropna()
    support = int(len(pair))
    if support < 2:
        return np.nan, support
    correlation = pair[left].corr(pair[right], method="pearson")
    return (float(correlation) if pd.notna(correlation) else np.nan), support


class _DisjointSet:
    def __init__(self, values: Sequence[str]):
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> bool:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return False
        if left_root < right_root:
            self.parent[right_root] = left_root
        else:
            self.parent[left_root] = right_root
        return True


def _orient_forest(
    block_name: str,
    features: Sequence[str],
    selected: Sequence[dict[str, Any]],
    task_signals: Mapping[str, float],
) -> tuple[tuple[str, ...], tuple[ForestEdge, ...]]:
    adjacency: dict[str, list[tuple[str, dict[str, Any]]]] = {
        feature: [] for feature in features
    }
    for edge in selected:
        adjacency[edge["left"]].append((edge["right"], edge))
        adjacency[edge["right"]].append((edge["left"], edge))

    roots: list[str] = []
    oriented: list[ForestEdge] = []
    unseen = set(features)
    while unseen:
        start = min(unseen)
        component: set[str] = set()
        stack = [start]
        while stack:
            current = stack.pop()
            if current in component:
                continue
            component.add(current)
            stack.extend(neighbor for neighbor, _ in adjacency[current])
        root = sorted(component, key=lambda item: (-task_signals.get(item, 0.0), item))[0]
        roots.append(root)
        unseen.difference_update(component)
        visited = {root}
        queue = [root]
        while queue:
            parent = queue.pop(0)
            neighbors = sorted(
                adjacency[parent],
                key=lambda item: (-float(item[1]["weight"]), item[0]),
            )
            for child, edge in neighbors:
                if child in visited:
                    continue
                visited.add(child)
                queue.append(child)
                oriented.append(
                    ForestEdge(
                        block=block_name,
                        parent=parent,
                        child=child,
                        correlation=float(edge["correlation"]),
                        selection_weight=float(edge["weight"]),
                        fold_sign_agreement=float(edge["sign_agreement"]),
                        fold_median_abs_correlation=float(edge["median_abs"]),
                        fold_correlation_mad=float(edge["mad"]),
                        minimum_fold_support=int(edge["min_support"]),
                    )
                )
    return tuple(sorted(roots)), tuple(oriented)


def compile_dependency_forest(
    institution_frame: pd.DataFrame,
    card: SummaryCard,
    spec: DatasetSpec,
    *,
    inner_fold_count: int = 5,
    inner_fold_random_state: int = 31_415,
    min_pair_support: int = 30,
    required_sign_folds: int = 4,
    min_median_abs_correlation: float = 0.10,
    correlation_decimals: int = 2,
    correlation_cap: float = 0.95,
    min_transport_rows: int = 30,
) -> ReleasedDependencyForest:
    """Compile a fixed sparse aggregate forest inside the institution."""

    if card.level != "S4":
        raise ValueError("Task-Anchored forest requires an S4 Summary Card")
    if required_sign_folds > inner_fold_count:
        raise ValueError("required_sign_folds cannot exceed inner_fold_count")
    blocks = oulad_semantic_blocks(spec)
    preserve = preservation_columns(spec)
    required = set(spec.numeric_cols).union(preserve)
    if not spec.split_group_col:
        raise ValueError("split_group_col is required")
    required.add(spec.split_group_col)
    missing = sorted(required.difference(institution_frame.columns))
    if missing:
        raise ValueError(f"institution frame is missing compiler columns: {missing}")

    fold_positions = learner_disjoint_inner_folds(
        institution_frame,
        spec,
        n_splits=inner_fold_count,
        random_state=inner_fold_random_state,
    )
    fold_scores = [
        residual_normal_scores(
            institution_frame.iloc[positions].reset_index(drop=True),
            numeric_cols=spec.numeric_cols,
            preservation_cols=preserve,
        )
        for positions in fold_positions
    ]
    task_signals = task_signal_from_card(card, spec.numeric_cols)
    compiled_blocks: list[ForestBlock] = []
    for block_name, raw_features in blocks.items():
        features = tuple(sorted(raw_features))
        max_signal = max((task_signals.get(feature, 0.0) for feature in features), default=0.0)
        normalized_signal = {
            feature: (
                task_signals.get(feature, 0.0) / max_signal
                if max_signal > 1e-12
                else 0.0
            )
            for feature in features
        }
        candidate_count = len(features) * (len(features) - 1) // 2
        support_eligible = 0
        direction_stable = 0
        effect_stable = 0
        eligible_edges: list[dict[str, Any]] = []
        for left, right in combinations(features, 2):
            fold_values: list[float] = []
            fold_supports: list[int] = []
            for scores in fold_scores:
                correlation, support = _pair_correlation(scores, left, right)
                fold_values.append(correlation)
                fold_supports.append(support)
            if min(fold_supports) < min_pair_support or not np.isfinite(fold_values).all():
                continue
            support_eligible += 1
            values = np.asarray(fold_values, dtype=float)
            positive = int((values > 0).sum())
            negative = int((values < 0).sum())
            agreement_count = max(positive, negative)
            sign_agreement = agreement_count / inner_fold_count
            if agreement_count < required_sign_folds:
                continue
            direction_stable += 1
            median_abs = float(np.median(np.abs(values)))
            if median_abs < min_median_abs_correlation:
                continue
            effect_stable += 1
            majority_sign = 1.0 if positive >= negative else -1.0
            robust_correlation = majority_sign * median_abs
            robust_correlation = float(
                np.round(
                    np.clip(robust_correlation, -correlation_cap, correlation_cap),
                    correlation_decimals,
                )
            )
            if robust_correlation == 0.0:
                continue
            mutual_information = -0.5 * np.log(
                max(1.0 - robust_correlation**2, 1e-12)
            )
            weight = mutual_information * (
                1.0 + normalized_signal[left] + normalized_signal[right]
            )
            median = float(np.median(values))
            mad = float(np.median(np.abs(values - median)))
            eligible_edges.append(
                {
                    "left": left,
                    "right": right,
                    "correlation": robust_correlation,
                    "weight": float(weight),
                    "sign_agreement": sign_agreement,
                    "median_abs": median_abs,
                    "mad": mad,
                    "min_support": min(fold_supports),
                }
            )

        selected: list[dict[str, Any]] = []
        disjoint = _DisjointSet(features)
        for edge in sorted(
            eligible_edges,
            key=lambda item: (-float(item["weight"]), item["left"], item["right"]),
        ):
            if disjoint.union(edge["left"], edge["right"]):
                selected.append(edge)
            if len(selected) >= max(len(features) - 1, 0):
                break
        roots, oriented = _orient_forest(
            block_name, features, selected, task_signals
        )
        compiled_blocks.append(
            ForestBlock(
                name=block_name,
                features=features,
                roots=roots,
                edges=oriented,
                candidate_pair_count=candidate_count,
                support_eligible_pair_count=support_eligible,
                direction_stable_pair_count=direction_stable,
                effect_stable_pair_count=effect_stable,
            )
        )
    return ReleasedDependencyForest(
        target_col=spec.target_col,
        numeric_cols=tuple(spec.numeric_cols),
        preservation_cols=preserve,
        blocks=tuple(compiled_blocks),
        task_signals=task_signals,
        min_pair_support=min_pair_support,
        required_sign_folds=required_sign_folds,
        inner_fold_count=inner_fold_count,
        min_median_abs_correlation=min_median_abs_correlation,
        correlation_decimals=correlation_decimals,
        correlation_cap=correlation_cap,
        min_transport_rows=min_transport_rows,
        inner_fold_learner_overlap_count=0,
    )


def _normal_rank_score(values: np.ndarray) -> np.ndarray:
    series = pd.Series(np.asarray(values, dtype=float))
    ranks = series.rank(method="average").to_numpy(dtype=float)
    score = norm.ppf(np.clip((ranks - 0.5) / len(ranks), 1e-9, 1 - 1e-9))
    score -= score.mean()
    scale = float(np.sqrt(np.mean(np.square(score))))
    return score / scale if scale > 1e-12 else np.zeros(len(score), dtype=float)


def _induced_oriented_edges(
    block: ForestBlock,
    active_features: set[str],
    task_signals: Mapping[str, float],
) -> tuple[tuple[str, ...], tuple[ForestEdge, ...]]:
    selected = [
        {
            "left": min(edge.parent, edge.child),
            "right": max(edge.parent, edge.child),
            "correlation": edge.correlation,
            "weight": edge.selection_weight,
            "sign_agreement": edge.fold_sign_agreement,
            "median_abs": edge.fold_median_abs_correlation,
            "mad": edge.fold_correlation_mad,
            "min_support": edge.minimum_fold_support,
        }
        for edge in block.edges
        if edge.parent in active_features and edge.child in active_features
    ]
    return _orient_forest(
        block.name, sorted(active_features), selected, task_signals
    )


def deterministic_forest_transport(
    synthetic_frame: pd.DataFrame,
    release: ReleasedDependencyForest,
) -> TransportResult:
    """Apply base-anchored residual rank transport with no extra RNG."""

    required = set(release.numeric_cols).union(release.preservation_cols)
    missing = sorted(required.difference(synthetic_frame.columns))
    if missing:
        raise ValueError(f"synthetic frame is missing transport columns: {missing}")
    out = synthetic_frame.reset_index(drop=True).copy()
    base = out.copy()
    strata = base.groupby(
        list(release.preservation_cols), dropna=False, sort=True
    ).indices
    block_rows = 0
    eligible_block_rows = 0
    selected_values = 0
    transported_values = 0
    edge_attempts = 0
    edge_applications = 0
    small_skips = 0
    degenerate_skips = 0

    for raw_positions in strata.values():
        stratum_positions = np.asarray(raw_positions, dtype=int)
        for block in release.blocks:
            block_rows += len(stratum_positions)
            missing_pattern = base.iloc[stratum_positions][list(block.features)].notna()
            pattern_codes = missing_pattern.astype(np.uint8).astype(str).agg(
                "".join, axis=1
            ).reset_index(drop=True)
            for relative_positions in pattern_codes.groupby(
                pattern_codes, sort=True
            ).indices.values():
                relative = np.asarray(relative_positions, dtype=int)
                positions = stratum_positions[relative]
                active = {
                    feature
                    for feature in block.features
                    if pd.notna(base.iloc[positions[0]][feature])
                }
                roots, edges = _induced_oriented_edges(
                    block, active, release.task_signals
                )
                child_features = {edge.child for edge in edges}
                selected_values += len(positions) * len(child_features)
                if len(positions) < release.min_transport_rows:
                    small_skips += 1
                    continue
                eligible_block_rows += len(positions)
                if not edges:
                    continue
                original_values = {
                    feature: pd.to_numeric(
                        base.iloc[positions][feature], errors="coerce"
                    ).to_numpy(dtype=float)
                    for feature in active
                }
                base_scores = {
                    feature: _normal_rank_score(values)
                    for feature, values in original_values.items()
                }
                new_scores = {root: base_scores[root].copy() for root in roots}
                applied_children: set[str] = set()
                for edge in edges:
                    edge_attempts += 1
                    parent = new_scores.get(edge.parent, base_scores[edge.parent]).copy()
                    parent -= parent.mean()
                    parent_scale = float(np.sqrt(np.mean(np.square(parent))))
                    child_base = base_scores[edge.child].copy()
                    child_base -= child_base.mean()
                    child_scale = float(np.sqrt(np.mean(np.square(child_base))))
                    if parent_scale <= 1e-12 or child_scale <= 1e-12:
                        new_scores[edge.child] = child_base
                        degenerate_skips += 1
                        continue
                    parent /= parent_scale
                    child_base /= child_scale
                    association = float(np.mean(parent * child_base))
                    residual = child_base - association * parent
                    residual -= residual.mean()
                    # Re-project after centering to guarantee numerical orthogonality.
                    residual -= float(np.mean(residual * parent)) * parent
                    residual_scale = float(np.sqrt(np.mean(np.square(residual))))
                    if residual_scale <= 1e-12:
                        new_scores[edge.child] = child_base
                        degenerate_skips += 1
                        continue
                    residual /= residual_scale
                    correlation = float(edge.correlation)
                    child_new = (
                        correlation * parent
                        + np.sqrt(max(1.0 - correlation**2, 0.0)) * residual
                    )
                    new_scores[edge.child] = child_new
                    edge_applications += 1
                    applied_children.add(edge.child)
                for feature in sorted(applied_children):
                    destination_order = np.argsort(
                        new_scores[feature], kind="mergesort"
                    )
                    destination = positions[destination_order]
                    column_index = out.columns.get_loc(feature)
                    out.iloc[destination, column_index] = np.sort(
                        original_values[feature]
                    )
                    transported_values += len(positions)

    diagnostics = TransportDiagnostics(
        block_row_observations=int(block_rows),
        eligible_block_row_observations=int(eligible_block_rows),
        selected_feature_values=int(selected_values),
        transported_feature_values=int(transported_values),
        edge_group_attempts=int(edge_attempts),
        edge_group_applications=int(edge_applications),
        small_pattern_skips=int(small_skips),
        degenerate_edge_skips=int(degenerate_skips),
    )
    return TransportResult(frame=out, diagnostics=diagnostics)


def forest_edge_fidelity(
    candidate: pd.DataFrame,
    release: ReleasedDependencyForest,
) -> dict[str, float | int]:
    """Evaluate only aggregate residual edges present in the public forest."""

    scores = residual_normal_scores(
        candidate,
        numeric_cols=release.numeric_cols,
        preservation_cols=release.preservation_cols,
    )
    errors: list[float] = []
    directions: list[bool] = []
    evaluated = 0
    released = 0
    for block in release.blocks:
        for edge in block.edges:
            released += 1
            observed, support = _pair_correlation(
                scores, edge.parent, edge.child
            )
            if support < release.min_pair_support or not np.isfinite(observed):
                continue
            evaluated += 1
            errors.append(abs(observed - edge.correlation))
            directions.append(np.sign(observed) == np.sign(edge.correlation))
    return {
        "edge_rank_mae": float(np.mean(errors)) if errors else np.nan,
        "edge_direction_agreement": float(np.mean(directions)) if directions else np.nan,
        "released_edge_count": int(released),
        "evaluated_edge_count": int(evaluated),
        "edge_evaluation_coverage": (
            float(evaluated / released) if released else np.nan
        ),
    }


def release_diagnostics(
    release: ReleasedDependencyForest,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for block in release.blocks:
        selected = list(block.edges)
        rows.append(
            {
                "block": block.name,
                "feature_count": len(block.features),
                "candidate_pair_count": block.candidate_pair_count,
                "support_eligible_pair_count": block.support_eligible_pair_count,
                "direction_stable_pair_count": block.direction_stable_pair_count,
                "effect_stable_pair_count": block.effect_stable_pair_count,
                "selected_edge_count": len(selected),
                "maximum_forest_edge_count": max(len(block.features) - 1, 0),
                "component_count": len(block.roots),
                "selected_edge_sign_agreement_min": (
                    min(edge.fold_sign_agreement for edge in selected)
                    if selected
                    else np.nan
                ),
                "selected_edge_sign_agreement_mean": (
                    float(np.mean([edge.fold_sign_agreement for edge in selected]))
                    if selected
                    else np.nan
                ),
                "selected_edge_median_abs_rho_mean": (
                    float(np.mean([edge.fold_median_abs_correlation for edge in selected]))
                    if selected
                    else np.nan
                ),
                "selected_edge_fold_mad_mean": (
                    float(np.mean([edge.fold_correlation_mad for edge in selected]))
                    if selected
                    else np.nan
                ),
                "selected_edge_minimum_support": (
                    min(edge.minimum_fold_support for edge in selected)
                    if selected
                    else np.nan
                ),
                "inner_fold_learner_overlap_count": release.inner_fold_learner_overlap_count,
            }
        )
    return rows


def edge_records(release: ReleasedDependencyForest) -> list[dict[str, Any]]:
    """Aggregate edge records suitable for cross-card stability aggregation."""

    rows: list[dict[str, Any]] = []
    for block in release.blocks:
        for edge in block.edges:
            left, right = edge.undirected_key
            rows.append(
                {
                    "block": block.name,
                    "left": left,
                    "right": right,
                    "parent": edge.parent,
                    "child": edge.child,
                    "correlation": edge.correlation,
                    "direction": int(np.sign(edge.correlation)),
                    "fold_sign_agreement": edge.fold_sign_agreement,
                    "fold_median_abs_correlation": edge.fold_median_abs_correlation,
                    "fold_correlation_mad": edge.fold_correlation_mad,
                    "minimum_fold_support": edge.minimum_fold_support,
                }
            )
    return rows


def developer_signature_has_no_rng() -> bool:
    """Machine-checkable audit helper for the no-extra-latent-RNG claim."""

    parameters = inspect.signature(deterministic_forest_transport).parameters
    return "seed" not in parameters and "rng" not in parameters
