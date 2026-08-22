"""Tests-only OULAD S4 hurdle, pooling, and numeric-DAG gate.

The institution-side portion consumes learner rows only to build the ordinary
public S4 Summary Card and one target-conditioned hurdle sidecar.  The public
sidecar contains aggregate counts/rates and positive-only moments; generators
never receive learner rows.  Synthetic and learner rows remain in memory and
the runner writes aggregate metrics only below ``tests/experimental_results``.

This module is deliberately isolated from production code.  It compares the
current outcome-conditioned and SUMMIT-S4 generators with two candidates that
share SUMMIT's categorical skeleton:

* ``hurdle_target`` replaces numerical sampling with target-level hurdle
  summaries for sparse non-negative variables;
* ``hurdle_pool_dag`` additionally shrinks already-public S4 subgroup moments
  toward target moments with a protocol-fixed ``tau`` and applies OULAD's
  public numerical schema DAG.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
for _path in (REPO_ROOT, EXPERIMENT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from oulad_increment_longitudinal import (  # noqa: E402
    WEEKS,
    load_linked_oulad,
    to_week_frame,
)
from summit_la.config import DatasetSpec, DisclosurePolicy  # noqa: E402
from summit_la.data.splitting import binary_group_train_test_split  # noqa: E402
from summit_la.evaluation.modeling import train_and_evaluate  # noqa: E402
from summit_la.generation.baselines import make_generator  # noqa: E402
from summit_la.generation.numeric import _sample_values  # noqa: E402
from summit_la.summary.card import SummaryCard, build_summary_card  # noqa: E402


PROTOCOL = "tests-only-oulad-s4-hurdle-pool-dag-v1"
METHODS: tuple[str, ...] = (
    "outcome_conditioned",
    "summit_s4",
    "hurdle_target",
    "hurdle_pool_dag",
)
SYNTHESIS_OFFSETS: tuple[int, ...] = (0, 10_000, 20_000)
PROTOCOL_TAU = 100.0
MIN_CELL = 10
QUANTIZATION_DECIMALS = 6

# Hurdle fields have a meaningful zero atom and a non-negative positive tail.
# ``mean_score`` has fewer than ten observed zeros in some target cells, while
# ``avg_delay`` and ``date_registration`` are signed, so those three continue
# to use already-public S4 moments.
HURDLE_BASES: frozenset[str] = frozenset(
    {
        "clicks",
        "active_days",
        "vle_events",
        "resource_diversity",
        "submitted_count",
        "weighted_score",
        "assessments_due",
        "missing_assessments",
        "late_rate",
        "clicks_forumng",
        "clicks_homepage",
        "clicks_oucontent",
        "clicks_resource",
        "clicks_subpage",
        "clicks_url",
    }
)
COUNT_BASES: frozenset[str] = frozenset(
    {
        "clicks",
        "active_days",
        "vle_events",
        "resource_diversity",
        "submitted_count",
        "assessments_due",
        "missing_assessments",
        "clicks_forumng",
        "clicks_homepage",
        "clicks_oucontent",
        "clicks_resource",
        "clicks_subpage",
        "clicks_url",
    }
)
RATE_BASES: frozenset[str] = frozenset({"late_rate"})
SCORE_BASES: frozenset[str] = frozenset({"mean_score", "weighted_score"})
CLICK_COMPONENT_BASES: tuple[str, ...] = (
    "clicks_forumng",
    "clicks_homepage",
    "clicks_oucontent",
    "clicks_resource",
    "clicks_subpage",
    "clicks_url",
)


def _base_name(feature: str, week: int) -> str:
    suffix = f"_week{int(week)}"
    return feature[: -len(suffix)] if feature.endswith(suffix) else feature


def _quantize(value: float, decimals: int = QUANTIZATION_DECIMALS) -> float:
    if not np.isfinite(value):
        raise ValueError("public aggregate must be finite")
    return float(np.round(float(value), decimals))


def _named_rng(seed: int, *parts: object) -> np.random.Generator:
    payload = "\x1f".join([PROTOCOL, str(int(seed)), *(str(part) for part in parts)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "little"))


@dataclass(frozen=True)
class HurdleCell:
    feature: str
    target: int
    n: int
    n_observed: int
    n_zero: int
    n_positive: int
    missing_rate: float
    zero_rate: float
    positive_mean: float
    positive_std: float
    positive_q05: float
    positive_q25: float
    positive_q50: float
    positive_q75: float
    positive_q95: float


@dataclass(frozen=True)
class TargetHurdleRelease:
    protocol: str
    target_col: str
    min_cell: int
    quantization_decimals: int
    cells: tuple[HurdleCell, ...]
    candidate_cell_count: int
    suppressed_cell_count: int

    def index(self) -> dict[tuple[int, str], HurdleCell]:
        return {(int(cell.target), cell.feature): cell for cell in self.cells}

    def public_payload(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "target_col": self.target_col,
            "min_cell": int(self.min_cell),
            "quantization_decimals": int(self.quantization_decimals),
            "candidate_cell_count": int(self.candidate_cell_count),
            "released_cell_count": int(len(self.cells)),
            "suppressed_cell_count": int(self.suppressed_cell_count),
            "cells": [asdict(cell) for cell in self.cells],
        }


def _card_target_counts(card: SummaryCard) -> dict[int, int]:
    table = card.get_table("target")
    return {
        int(row[card.target_col]): int(row["count"])
        for row in table.to_dict(orient="records")
    }


def release_target_hurdles(
    train: pd.DataFrame,
    card: SummaryCard,
    spec: DatasetSpec,
    *,
    min_cell: int = MIN_CELL,
    quantization_decimals: int = QUANTIZATION_DECIMALS,
) -> TargetHurdleRelease:
    """Release only support-gated target-level hurdle aggregates."""

    expected_counts = _card_target_counts(card)
    hurdle_features = tuple(
        feature
        for feature in spec.numeric_cols
        if _base_name(feature, int(spec.week)) in HURDLE_BASES
    )
    cells: list[HurdleCell] = []
    candidate_count = 0
    suppressed_count = 0
    for target, group in train.groupby(spec.target_col, sort=True):
        label = int(target)
        if len(group) != expected_counts.get(label):
            raise ValueError("training target counts do not match the public S4 card")
        for feature in hurdle_features:
            candidate_count += 1
            series = pd.to_numeric(group[feature], errors="coerce")
            observed = series.dropna().to_numpy(dtype=float)
            zero_n = int(np.sum(observed == 0))
            positive = observed[observed > 0]
            # Publishing a rate would reveal a non-zero small zero/positive cell.
            supported_zero = zero_n == 0 or zero_n >= min_cell
            supported_positive = len(positive) >= min_cell
            if len(observed) < min_cell or not supported_zero or not supported_positive:
                suppressed_count += 1
                continue
            quantiles = np.quantile(positive, [0.05, 0.25, 0.50, 0.75, 0.95])
            cells.append(
                HurdleCell(
                    feature=feature,
                    target=label,
                    n=int(len(series)),
                    n_observed=int(len(observed)),
                    n_zero=zero_n,
                    n_positive=int(len(positive)),
                    missing_rate=_quantize(series.isna().mean(), quantization_decimals),
                    zero_rate=_quantize(zero_n / len(observed), quantization_decimals),
                    positive_mean=_quantize(np.mean(positive), quantization_decimals),
                    positive_std=_quantize(
                        np.std(positive, ddof=1) if len(positive) > 1 else 0.0,
                        quantization_decimals,
                    ),
                    positive_q05=_quantize(quantiles[0], quantization_decimals),
                    positive_q25=_quantize(quantiles[1], quantization_decimals),
                    positive_q50=_quantize(quantiles[2], quantization_decimals),
                    positive_q75=_quantize(quantiles[3], quantization_decimals),
                    positive_q95=_quantize(quantiles[4], quantization_decimals),
                )
            )
    return TargetHurdleRelease(
        protocol=PROTOCOL,
        target_col=spec.target_col,
        min_cell=int(min_cell),
        quantization_decimals=int(quantization_decimals),
        cells=tuple(sorted(cells, key=lambda cell: (cell.target, cell.feature))),
        candidate_cell_count=int(candidate_count),
        suppressed_cell_count=int(suppressed_count),
    )


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _numeric_scalar_count(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, (int, float)):
        return 1
    if isinstance(value, Mapping):
        return sum(_numeric_scalar_count(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_numeric_scalar_count(item) for item in value)
    return 0


class CardMomentIndex:
    """Lookup already-public S4 moments without accessing learner rows."""

    def __init__(self, card: SummaryCard) -> None:
        self.card = card
        self.index: dict[tuple[str, str, tuple[Any, ...]], dict[str, Any]] = {}
        for record in card.numeric_moments:
            row = dict(record)
            dims = str(row.get("group_dims", ""))
            if dims == "GLOBAL_CORRELATION":
                continue
            group_cols = [] if not dims else dims.split("|")
            key = tuple(row.get(col) for col in group_cols)
            self.index[(str(row["feature"]), dims, key)] = row
        self.full_hierarchy: list[list[str]] = [
            [a, b, card.target_col] for a, b in card.intersectional_pairs
        ] + [
            [col, card.target_col] for col in card.protected_cols
        ]

    def target(self, feature: str, label: int) -> dict[str, Any]:
        key = (feature, self.card.target_col, (int(label),))
        value = self.index.get(key)
        if value is None:
            value = self.index.get((feature, "", tuple()))
        if value is None:
            raise KeyError(f"no target/global S4 moment for {feature!r}, target={label}")
        return dict(value)

    def most_specific(
        self,
        feature: str,
        row: pd.Series,
    ) -> dict[str, Any] | None:
        for dims in self.full_hierarchy:
            if not all(col in row.index for col in dims):
                continue
            key_values = tuple(row[col] for col in dims)
            value = self.index.get((feature, "|".join(dims), key_values))
            if value is not None:
                return dict(value)
        return None


def pool_card_moment(
    target_moment: Mapping[str, Any],
    subgroup_moment: Mapping[str, Any] | None,
    *,
    tau: float = PROTOCOL_TAU,
) -> dict[str, Any]:
    """Deterministically shrink a public subgroup moment toward target level."""

    target = dict(target_moment)
    if subgroup_moment is None:
        return target
    subgroup = dict(subgroup_moment)
    support = max(float(subgroup.get("n_observed", 0) or 0), 0.0)
    weight = support / (support + float(tau)) if support > 0 else 0.0
    target_mean = float(target.get("mean", 0.0) or 0.0)
    subgroup_mean = float(subgroup.get("mean", target_mean) or target_mean)
    target_std = max(float(target.get("std", 0.0) or 0.0), 0.0)
    subgroup_std = max(float(subgroup.get("std", target_std) or target_std), 0.0)
    pooled_mean = weight * subgroup_mean + (1.0 - weight) * target_mean
    target_second = target_std**2 + target_mean**2
    subgroup_second = subgroup_std**2 + subgroup_mean**2
    pooled_second = weight * subgroup_second + (1.0 - weight) * target_second
    pooled_std = math.sqrt(max(pooled_second - pooled_mean**2, 0.0))

    target_n = max(float(target.get("n", 0) or 0), 0.0)
    subgroup_n = max(float(subgroup.get("n", 0) or 0), 0.0)
    missing_weight = subgroup_n / (subgroup_n + float(tau)) if subgroup_n else 0.0
    pooled = dict(target)
    pooled.update(
        {
            "mean": float(pooled_mean),
            "std": float(pooled_std),
            "missing_rate": float(
                missing_weight * float(subgroup.get("missing_rate", 0.0) or 0.0)
                + (1.0 - missing_weight)
                * float(target.get("missing_rate", 0.0) or 0.0)
            ),
            "pooling_weight": float(weight),
            "pooling_tau": float(tau),
            "n": int(round(weight * subgroup_n + (1.0 - weight) * target_n)),
            "n_observed": int(round(support)),
        }
    )
    for key in ("q25", "q50", "q75", "min", "max"):
        target_value = target.get(key)
        subgroup_value = subgroup.get(key)
        if target_value is None or subgroup_value is None:
            continue
        if np.isfinite(float(target_value)) and np.isfinite(float(subgroup_value)):
            pooled[key] = float(
                weight * float(subgroup_value) + (1.0 - weight) * float(target_value)
            )
    return pooled


def _positive_parameters(
    cell: HurdleCell,
    pooled_moment: Mapping[str, Any] | None,
) -> tuple[float, float, float, float]:
    """Return positive mean/std and robust lower/upper guards."""

    mean = float(cell.positive_mean)
    std = max(float(cell.positive_std), 0.0)
    scale = 1.0
    if pooled_moment is not None:
        zero_rate = float(cell.zero_rate)
        observed_mass = max(1.0 - zero_rate, 1e-9)
        pooled_mean = max(float(pooled_moment.get("mean", 0.0) or 0.0), 0.0)
        pooled_std = max(float(pooled_moment.get("std", 0.0) or 0.0), 0.0)
        candidate_mean = pooled_mean / observed_mass
        candidate_second = (pooled_std**2 + pooled_mean**2) / observed_mass
        candidate_variance = candidate_second - candidate_mean**2
        if candidate_mean > 0 and candidate_variance >= -1e-8:
            mean = float(candidate_mean)
            std = math.sqrt(max(candidate_variance, 0.0))
            scale = mean / max(float(cell.positive_mean), 1e-9)
    lower = max(float(cell.positive_q05) * scale * 0.25, 1e-9)
    upper = max(
        float(cell.positive_q95) * scale * 4.0,
        mean + 8.0 * std,
        mean,
    )
    return mean, std, lower, upper


def _sample_hurdle_values(
    cell: HurdleCell,
    *,
    n: int,
    seed: int,
    kind: str,
    pooled_moment: Mapping[str, Any] | None = None,
) -> np.ndarray:
    rng = _named_rng(seed, "hurdle", cell.target, cell.feature)
    missing_rate = (
        float(pooled_moment.get("missing_rate", cell.missing_rate))
        if pooled_moment is not None
        else float(cell.missing_rate)
    )
    out = np.full(int(n), np.nan, dtype=float)
    observed_positions = np.flatnonzero(rng.random(int(n)) >= missing_rate)
    if not len(observed_positions):
        return out
    positive_mask = rng.random(len(observed_positions)) >= float(cell.zero_rate)
    positive_positions = observed_positions[positive_mask]
    out[observed_positions] = 0.0
    if not len(positive_positions):
        return out

    mean, std, lower, upper = _positive_parameters(cell, pooled_moment)
    if std <= 1e-12:
        sampled = np.full(len(positive_positions), mean, dtype=float)
    elif kind == "rate":
        clipped_mean = float(np.clip(mean, 1e-5, 1 - 1e-5))
        variance = std**2
        common = clipped_mean * (1.0 - clipped_mean) / max(variance, 1e-12) - 1.0
        if common > 0:
            sampled = rng.beta(
                max(clipped_mean * common, 1e-3),
                max((1.0 - clipped_mean) * common, 1e-3),
                size=len(positive_positions),
            )
        else:
            sampled = rng.normal(mean, std, size=len(positive_positions))
        sampled = np.clip(sampled, max(lower, 1e-9), 1.0)
    else:
        variance = std**2
        shape = float(np.clip(mean**2 / max(variance, 1e-12), 1e-3, 1e6))
        scale = float(np.clip(variance / max(mean, 1e-12), 1e-9, 1e9))
        sampled = rng.gamma(shape, scale, size=len(positive_positions))
        sampled = np.clip(sampled, lower, upper)
    if kind == "count":
        sampled = np.maximum(np.rint(sampled), 1.0)
    out[positive_positions] = sampled
    return out


def _feature_kind(feature: str, week: int) -> str:
    base = _base_name(feature, week)
    if base in COUNT_BASES:
        return "count"
    if base in RATE_BASES:
        return "rate"
    if base in SCORE_BASES:
        return "score"
    return "continuous"


def _assign_target_hurdles(
    out: pd.DataFrame,
    release: TargetHurdleRelease,
    spec: DatasetSpec,
    *,
    seed: int,
) -> pd.DataFrame:
    result = out.copy()
    index = release.index()
    target = result[spec.target_col].astype(int).to_numpy()
    for feature in spec.numeric_cols:
        for label in sorted(np.unique(target)):
            cell = index.get((int(label), feature))
            if cell is None:
                continue
            positions = np.flatnonzero(target == label)
            result.loc[positions, feature] = _sample_hurdle_values(
                cell,
                n=len(positions),
                seed=seed,
                kind=_feature_kind(feature, int(spec.week)),
            )
    return result


def generate_hurdle_target(
    categorical_skeleton: pd.DataFrame,
    card: SummaryCard,
    release: TargetHurdleRelease,
    spec: DatasetSpec,
    *,
    seed: int,
) -> pd.DataFrame:
    """Target-only S4 sampling with released hurdle replacements."""

    # This baseline fallback consumes only the already-public target S4 moments.
    from summit_la.generation.numeric import ConditionalMomentSampler

    out = ConditionalMomentSampler(
        card,
        seed=seed + 101,
        hierarchy_mode="target",
    ).generate(categorical_skeleton.copy())
    return _assign_target_hurdles(out, release, spec, seed=seed + 401)


def _row_group_assignments(
    skeleton: pd.DataFrame,
    feature: str,
    moment_index: CardMomentIndex,
) -> dict[tuple[str, tuple[Any, ...]], tuple[np.ndarray, dict[str, Any] | None]]:
    assignments: dict[
        tuple[str, tuple[Any, ...]], tuple[np.ndarray, dict[str, Any] | None]
    ] = {}
    remaining = np.ones(len(skeleton), dtype=bool)
    for dims in moment_index.full_hierarchy:
        positions = np.flatnonzero(remaining)
        if not len(positions) or not all(dim in skeleton.columns for dim in dims):
            continue
        subset = skeleton.iloc[positions]
        for raw_key, group in subset.groupby(dims, dropna=False, sort=True):
            key_values = raw_key if isinstance(raw_key, tuple) else (raw_key,)
            moment = moment_index.index.get(
                (feature, "|".join(dims), tuple(key_values))
            )
            if moment is None:
                continue
            selected = group.index.to_numpy(dtype=int)
            assignment_key = ("|".join(dims), tuple(key_values))
            assignments[assignment_key] = (selected, dict(moment))
            remaining[selected] = False
    if remaining.any():
        positions = np.flatnonzero(remaining)
        assignments[("", tuple())] = (positions, None)
    return assignments


def generate_hurdle_pool(
    categorical_skeleton: pd.DataFrame,
    card: SummaryCard,
    release: TargetHurdleRelease,
    spec: DatasetSpec,
    *,
    seed: int,
    tau: float = PROTOCOL_TAU,
) -> pd.DataFrame:
    """Sample numerical columns from partial-pooled public S4 moments."""

    out = categorical_skeleton.copy().reset_index(drop=True)
    moment_index = CardMomentIndex(card)
    hurdle_index = release.index()
    labels = out[spec.target_col].astype(int).to_numpy()
    for feature in spec.numeric_cols:
        values = np.full(len(out), np.nan, dtype=float)
        assignments = _row_group_assignments(out, feature, moment_index)
        for assignment_key, (positions, subgroup_moment) in assignments.items():
            # A protected/intersection group is target-homogeneous by construction.
            for label in sorted(np.unique(labels[positions])):
                label_positions = positions[labels[positions] == label]
                target_moment = moment_index.target(feature, int(label))
                pooled = pool_card_moment(
                    target_moment,
                    subgroup_moment,
                    tau=tau,
                )
                cell = hurdle_index.get((int(label), feature))
                group_seed = int(
                    _named_rng(seed, "pool-group", feature, assignment_key, label).integers(
                        0, np.iinfo(np.int64).max
                    )
                )
                if cell is not None:
                    sampled = _sample_hurdle_values(
                        cell,
                        n=len(label_positions),
                        seed=group_seed,
                        kind=_feature_kind(feature, int(spec.week)),
                        pooled_moment=pooled,
                    )
                else:
                    sampled = _sample_values(
                        _named_rng(group_seed, "ordinary"),
                        pooled,
                        feature,
                        size=len(label_positions),
                    )
                    missing_rate = float(pooled.get("missing_rate", 0.0) or 0.0)
                    if missing_rate > 0:
                        missing_rng = _named_rng(group_seed, "ordinary-missing")
                        sampled[missing_rng.random(len(sampled)) < missing_rate] = np.nan
                values[label_positions] = sampled
        out[feature] = values
    return out


def _largest_remainder_allocation(total: int, weights: np.ndarray) -> np.ndarray:
    weights = np.maximum(np.asarray(weights, dtype=float), 0.0)
    if total <= 0 or weights.sum() <= 0:
        return np.zeros(len(weights), dtype=int)
    expected = int(total) * weights / weights.sum()
    counts = np.floor(expected).astype(int)
    remainder = int(total) - int(counts.sum())
    order = np.argsort(-(expected - counts), kind="mergesort")
    counts[order[:remainder]] += 1
    return counts


def apply_oulad_numeric_dag(
    frame: pd.DataFrame,
    spec: DatasetSpec,
) -> pd.DataFrame:
    """Apply public OULAD numerical identities/bounds without learner rows."""

    out = frame.copy().reset_index(drop=True)
    week = int(spec.week)
    col = lambda base: f"{base}_week{week}"

    # First normalize all count fields and bounded rate/score fields.
    for feature in spec.numeric_cols:
        base = _base_name(feature, week)
        values = pd.to_numeric(out[feature], errors="coerce")
        if base in COUNT_BASES:
            out[feature] = np.maximum(np.rint(values.fillna(0.0)), 0.0)
        elif base in RATE_BASES:
            out[feature] = values.clip(0.0, 1.0)
        elif base in SCORE_BASES:
            out[feature] = values.clip(0.0, 100.0)

    due = out[col("assessments_due")].to_numpy(dtype=float)
    submitted = np.minimum(
        out[col("submitted_count")].to_numpy(dtype=float),
        due,
    )
    submitted = np.maximum(np.rint(submitted), 0.0)
    out[col("submitted_count")] = submitted
    out[col("missing_assessments")] = due - submitted
    no_submission = submitted <= 0
    out.loc[no_submission, col("weighted_score")] = 0.0
    out.loc[no_submission, col("mean_score")] = np.nan
    out.loc[no_submission, col("avg_delay")] = np.nan
    out.loc[no_submission, col("late_rate")] = 0.0

    events = out[col("vle_events")].to_numpy(dtype=float)
    active = np.minimum(
        out[col("active_days")].to_numpy(dtype=float),
        np.minimum(events, week * 7 + 1),
    )
    diversity = np.minimum(
        out[col("resource_diversity")].to_numpy(dtype=float),
        events,
    )
    out[col("active_days")] = np.maximum(np.rint(active), 0.0)
    out[col("resource_diversity")] = np.maximum(np.rint(diversity), 0.0)

    total_clicks = np.maximum(
        np.rint(out[col("clicks")].to_numpy(dtype=float)),
        0.0,
    ).astype(int)
    out[col("clicks")] = total_clicks.astype(float)
    component_cols = [col(base) for base in CLICK_COMPONENT_BASES]
    raw_components = np.maximum(
        np.rint(out.loc[:, component_cols].to_numpy(dtype=float)),
        0.0,
    )
    repaired = np.zeros_like(raw_components, dtype=float)
    for row_index, total in enumerate(total_clicks):
        components = raw_components[row_index]
        if components.sum() <= total:
            repaired[row_index] = components
        else:
            repaired[row_index] = _largest_remainder_allocation(total, components)
    out.loc[:, component_cols] = repaired

    no_events = events <= 0
    out.loc[no_events, col("clicks")] = 0.0
    out.loc[no_events, col("active_days")] = 0.0
    out.loc[no_events, col("resource_diversity")] = 0.0
    out.loc[no_events, component_cols] = 0.0
    return out


def dag_violation_metrics(frame: pd.DataFrame, spec: DatasetSpec) -> dict[str, float]:
    week = int(spec.week)
    col = lambda base: f"{base}_week{week}"
    numeric = {
        feature: pd.to_numeric(frame[feature], errors="coerce").to_numpy(dtype=float)
        for feature in spec.numeric_cols
    }
    due = numeric[col("assessments_due")]
    submitted = numeric[col("submitted_count")]
    missing = numeric[col("missing_assessments")]
    events = numeric[col("vle_events")]
    active = numeric[col("active_days")]
    diversity = numeric[col("resource_diversity")]
    total = numeric[col("clicks")]
    components = np.column_stack([numeric[col(base)] for base in CLICK_COMPONENT_BASES])

    count_cols = [
        feature
        for feature in spec.numeric_cols
        if _base_name(feature, week) in COUNT_BASES
    ]
    count_matrix = np.column_stack([numeric[feature] for feature in count_cols])
    nonnegative_cols = [
        feature
        for feature in spec.numeric_cols
        if _base_name(feature, week) in HURDLE_BASES
    ]
    nonnegative_matrix = np.column_stack(
        [numeric[feature] for feature in nonnegative_cols]
    )
    no_submission = submitted <= 0
    assessment_missingness = (
        no_submission
        & (
            np.isfinite(numeric[col("mean_score")])
            | np.isfinite(numeric[col("avg_delay")])
            | (np.nan_to_num(numeric[col("weighted_score")]) != 0)
            | (np.nan_to_num(numeric[col("late_rate")]) != 0)
        )
    )
    rate = numeric[col("late_rate")]
    scores = np.column_stack(
        [numeric[col("mean_score")], numeric[col("weighted_score")]]
    )
    return {
        "dag_assessment_identity_violation": float(
            np.mean(np.abs(missing - (due - submitted)) > 1e-9)
        ),
        "dag_assessment_order_violation": float(
            np.mean((submitted < -1e-9) | (submitted > due + 1e-9))
        ),
        "dag_submission_missingness_violation": float(np.mean(assessment_missingness)),
        "dag_engagement_order_violation": float(
            np.mean(
                (active > events + 1e-9)
                | (diversity > events + 1e-9)
                | (active > week * 7 + 1 + 1e-9)
            )
        ),
        "dag_click_composition_violation": float(
            np.mean(
                np.any(components > total[:, None] + 1e-9, axis=1)
                | (np.nansum(components, axis=1) > total + 1e-9)
            )
        ),
        "dag_nonnegative_violation": float(
            np.mean(np.any(nonnegative_matrix < -1e-9, axis=1))
        ),
        "dag_integer_violation": float(
            np.mean(
                np.any(
                    np.isfinite(count_matrix)
                    & (np.abs(count_matrix - np.rint(count_matrix)) > 1e-9),
                    axis=1,
                )
            )
        ),
        "dag_range_violation": float(
            np.mean(
                ((rate < -1e-9) | (rate > 1.0 + 1e-9))
                | np.any(
                    np.isfinite(scores)
                    & ((scores < -1e-9) | (scores > 100.0 + 1e-9)),
                    axis=1,
                )
            )
        ),
    }


def hurdle_fidelity_metrics(
    synthetic: pd.DataFrame,
    release: TargetHurdleRelease,
) -> dict[str, float]:
    zero_errors: list[float] = []
    missing_errors: list[float] = []
    positive_mean_errors: list[float] = []
    positive_std_errors: list[float] = []
    positive_quantile_errors: list[float] = []
    evaluated = 0
    for cell in release.cells:
        group = synthetic.loc[
            synthetic[release.target_col].astype(int).eq(int(cell.target)), cell.feature
        ]
        values = pd.to_numeric(group, errors="coerce")
        observed = values.dropna().to_numpy(dtype=float)
        positive = observed[observed > 0]
        if not len(observed) or not len(positive):
            continue
        evaluated += 1
        scale = max(float(cell.positive_std), 1.0)
        zero_errors.append(abs(float(np.mean(observed == 0)) - float(cell.zero_rate)))
        missing_errors.append(abs(float(values.isna().mean()) - float(cell.missing_rate)))
        positive_mean_errors.append(
            abs(float(np.mean(positive)) - float(cell.positive_mean)) / scale
        )
        positive_std_errors.append(
            abs(
                float(np.std(positive, ddof=1) if len(positive) > 1 else 0.0)
                - float(cell.positive_std)
            )
            / scale
        )
        observed_quantiles = np.quantile(positive, [0.05, 0.25, 0.50, 0.75, 0.95])
        released_quantiles = np.asarray(
            [
                cell.positive_q05,
                cell.positive_q25,
                cell.positive_q50,
                cell.positive_q75,
                cell.positive_q95,
            ],
            dtype=float,
        )
        positive_quantile_errors.append(
            float(np.mean(np.abs(observed_quantiles - released_quantiles)) / scale)
        )
    mean_or_nan = lambda values: float(np.mean(values)) if values else float("nan")
    return {
        "hurdle_cell_coverage_rate": float(evaluated / len(release.cells))
        if release.cells
        else 0.0,
        "zero_rate_abs_error": mean_or_nan(zero_errors),
        "missing_rate_abs_error": mean_or_nan(missing_errors),
        "positive_mean_scaled_error": mean_or_nan(positive_mean_errors),
        "positive_std_scaled_error": mean_or_nan(positive_std_errors),
        "positive_quantile_scaled_error": mean_or_nan(positive_quantile_errors),
    }


def card_numeric_coverage_metrics(
    synthetic: pd.DataFrame,
    card: SummaryCard,
) -> dict[str, float]:
    records = [
        dict(record)
        for record in card.numeric_moments
        if str(record.get("group_dims", "")) != "GLOBAL_CORRELATION"
    ]
    if not records:
        return {
            "numeric_moment_coverage_rate": 0.0,
            "numeric_mean_scaled_error": float("nan"),
            "numeric_std_abs_error": float("nan"),
            "numeric_missing_rate_error": float("nan"),
        }

    # The production evaluator intentionally favors clarity and filters the
    # complete synthetic frame once per released moment.  This gate evaluates
    # 180 cells, so cache each grouped aggregate once while preserving exactly
    # the same comparison definitions.
    def canonical(value: Any, *, numeric: bool) -> str:
        if pd.isna(value):
            return "__NA__"
        if numeric:
            try:
                number = float(value)
                if np.isfinite(number) and number.is_integer():
                    return str(int(number))
            except (TypeError, ValueError):
                pass
        return str(value)

    cache: dict[tuple[str, tuple[str, ...], str], tuple[int, int, float, float, float]] = {}
    dimension_sets = sorted({str(record.get("group_dims", "")) for record in records})
    for dims_string in dimension_sets:
        dims = [] if not dims_string else dims_string.split("|")
        if dims and not all(dim in synthetic.columns for dim in dims):
            continue
        groups: Iterable[tuple[Any, pd.DataFrame]]
        if dims:
            groups = synthetic.groupby(dims, dropna=False, sort=False)
        else:
            groups = [(tuple(), synthetic)]
        for raw_key, group in groups:
            key_values = raw_key if isinstance(raw_key, tuple) else (raw_key,)
            canonical_key = tuple(
                canonical(value, numeric=dim == card.target_col)
                for dim, value in zip(dims, key_values)
            )
            for feature in card.numeric_cols:
                if feature not in group:
                    continue
                values = pd.to_numeric(group[feature], errors="coerce")
                observed = values.dropna()
                cache[(dims_string, canonical_key, feature)] = (
                    int(len(group)),
                    int(len(observed)),
                    float(observed.mean()) if len(observed) else np.nan,
                    float(observed.std(ddof=1))
                    if len(observed) > 1
                    else (0.0 if len(observed) == 1 else np.nan),
                    float(values.isna().mean()),
                )

    evaluated = 0
    mean_errors: list[float] = []
    std_errors: list[float] = []
    missing_errors: list[float] = []
    for record in records:
        dims_string = str(record.get("group_dims", ""))
        dims = [] if not dims_string else dims_string.split("|")
        key = tuple(
            canonical(record.get(dim), numeric=dim == card.target_col) for dim in dims
        )
        observed = cache.get((dims_string, key, str(record["feature"])))
        if observed is None:
            continue
        _, _, mean_syn, std_syn, missing_syn = observed
        evaluated += 1
        scale = float(record.get("std", 0.0) or 0.0)
        if not np.isfinite(scale) or scale <= 1e-9:
            scale = 1.0
        reference_mean = float(record.get("mean", np.nan))
        reference_std = float(record.get("std", np.nan))
        reference_missing = float(record.get("missing_rate", np.nan))
        if np.isfinite(mean_syn) and np.isfinite(reference_mean):
            mean_errors.append(abs(mean_syn - reference_mean) / scale)
        if np.isfinite(std_syn) and np.isfinite(reference_std):
            std_errors.append(abs(std_syn - reference_std))
        if np.isfinite(missing_syn) and np.isfinite(reference_missing):
            missing_errors.append(abs(missing_syn - reference_missing))
    return {
        "numeric_moment_coverage_rate": float(evaluated / len(records)),
        "numeric_mean_scaled_error": float(np.mean(mean_errors)),
        "numeric_std_abs_error": float(np.mean(std_errors)),
        "numeric_missing_rate_error": float(np.mean(missing_errors)),
    }


def _release_burden(release: TargetHurdleRelease) -> dict[str, int]:
    payload = release.public_payload()
    return {
        "sidecar_bytes": int(len(_canonical_json_bytes(payload))),
        "sidecar_numeric_scalars": int(_numeric_scalar_count(payload)),
        "sidecar_released_cells": int(len(release.cells)),
        "sidecar_suppressed_cells": int(release.suppressed_cell_count),
    }


def _evaluate_candidate(
    synthetic: pd.DataFrame,
    test: pd.DataFrame,
    spec: DatasetSpec,
    card: SummaryCard,
    release: TargetHurdleRelease,
    *,
    split_seed: int,
) -> dict[str, Any]:
    _, model_metrics, _ = train_and_evaluate(
        synthetic,
        test,
        spec,
        model_name="logistic",
        random_state=split_seed,
    )
    return {
        **{
            key: float(model_metrics[key])
            for key in ("auroc", "auprc", "top10_recall", "ece")
        },
        **hurdle_fidelity_metrics(synthetic, release),
        **card_numeric_coverage_metrics(synthetic, card),
        **dag_violation_metrics(synthetic, spec),
    }


def run_split_week(
    train: pd.DataFrame,
    test: pd.DataFrame,
    spec: DatasetSpec,
    *,
    split_seed: int,
    synthesis_offset: int,
    tau: float = PROTOCOL_TAU,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    card, _ = build_summary_card(
        train,
        spec,
        level="S4",
        policy=DisclosurePolicy(min_cell=MIN_CELL),
    )
    release = release_target_hurdles(train, card, spec)
    burden = _release_burden(release)
    synthesis_seed = int(split_seed + synthesis_offset)

    outcome = make_generator(
        "outcome_conditioned", card, seed=synthesis_seed
    ).generate(n=len(train))
    summit = make_generator("summit", card, seed=synthesis_seed).generate(n=len(train))
    skeleton_cols = [
        col
        for col in summit.columns
        if col == "synthetic_id" or col in spec.categorical_cols or col == spec.target_col
    ]
    skeleton = summit.loc[:, skeleton_cols].copy().reset_index(drop=True)
    hurdle = generate_hurdle_target(
        skeleton,
        card,
        release,
        spec,
        seed=synthesis_seed,
    )
    pooled = generate_hurdle_pool(
        skeleton,
        card,
        release,
        spec,
        seed=synthesis_seed,
        tau=tau,
    )
    pooled_dag = apply_oulad_numeric_dag(pooled, spec)

    candidates = {
        "outcome_conditioned": outcome,
        "summit_s4": summit,
        "hurdle_target": hurdle,
        "hurdle_pool_dag": pooled_dag,
    }
    common = {
        "week": int(spec.week),
        "split_seed": int(split_seed),
        "synthesis_offset": int(synthesis_offset),
        "synthesis_seed": synthesis_seed,
        "tau": float(tau),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "evaluation_status": "ok",
        **burden,
    }
    rows = []
    for method, synthetic in candidates.items():
        rows.append(
            {
                **common,
                "method": method,
                **_evaluate_candidate(
                    synthetic,
                    test,
                    spec,
                    card,
                    release,
                    split_seed=split_seed,
                ),
            }
        )
    release_row = {
        "week": int(spec.week),
        "split_seed": int(split_seed),
        "tau": float(tau),
        **burden,
        "sidecar_candidate_cells": int(release.candidate_cell_count),
        "sidecar_sha256": hashlib.sha256(
            _canonical_json_bytes(release.public_payload())
        ).hexdigest(),
    }
    return rows, release_row


def _aggregate_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    identifiers = {
        "week",
        "split_seed",
        "synthesis_offset",
        "synthesis_seed",
        "tau",
        "n_train",
        "n_test",
        "evaluation_status",
        "method",
        "sidecar_bytes",
        "sidecar_numeric_scalars",
        "sidecar_released_cells",
        "sidecar_suppressed_cells",
    }
    metric_cols = [
        col
        for col in metrics.columns
        if col not in identifiers and pd.api.types.is_numeric_dtype(metrics[col])
    ]
    rows: list[dict[str, Any]] = []
    for (week, method), group in metrics.groupby(["week", "method"], sort=True):
        for metric in metric_cols:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            rows.append(
                {
                    "week": int(week),
                    "method": method,
                    "metric": metric,
                    "n": int(len(values)),
                    "mean": float(values.mean()) if len(values) else np.nan,
                    "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "min": float(values.min()) if len(values) else np.nan,
                    "max": float(values.max()) if len(values) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _paired_deltas(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidate_methods = ("hurdle_target", "hurdle_pool_dag")
    baseline_methods = ("outcome_conditioned", "summit_s4")
    metric_cols = (
        "auroc",
        "auprc",
        "top10_recall",
        "ece",
        "zero_rate_abs_error",
        "positive_mean_scaled_error",
        "positive_std_scaled_error",
        "numeric_moment_coverage_rate",
    )
    index_cols = ["week", "split_seed", "synthesis_offset"]
    indexed = metrics.set_index(index_cols + ["method"])
    rows: list[dict[str, Any]] = []
    for key in metrics.loc[:, index_cols].drop_duplicates().itertuples(index=False):
        natural_key = tuple(key)
        for candidate in candidate_methods:
            for baseline in baseline_methods:
                candidate_row = indexed.loc[natural_key + (candidate,)]
                baseline_row = indexed.loc[natural_key + (baseline,)]
                row = {
                    "week": int(natural_key[0]),
                    "split_seed": int(natural_key[1]),
                    "synthesis_offset": int(natural_key[2]),
                    "candidate": candidate,
                    "baseline": baseline,
                }
                for metric in metric_cols:
                    row[f"delta_{metric}"] = float(
                        candidate_row[metric] - baseline_row[metric]
                    )
                rows.append(row)
    paired = pd.DataFrame(rows)
    aggregate_rows: list[dict[str, Any]] = []
    delta_cols = [col for col in paired.columns if col.startswith("delta_")]
    for keys, group in paired.groupby(
        ["week", "candidate", "baseline"], sort=True
    ):
        week, candidate, baseline = keys
        for metric in delta_cols:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            aggregate_rows.append(
                {
                    "week": int(week),
                    "candidate": candidate,
                    "baseline": baseline,
                    "metric": metric,
                    "n": int(len(values)),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)),
                    "positive_count": int(np.sum(values > 0)),
                }
            )
    return paired, pd.DataFrame(aggregate_rows)


def _offset_sensitivity(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, group in metrics.groupby(["week", "method"], sort=True):
        week, method = keys
        for metric in ("auroc", "auprc", "top10_recall", "ece"):
            offset_means = (
                group.groupby("synthesis_offset")[metric].mean().sort_index()
            )
            rows.append(
                {
                    "week": int(week),
                    "method": method,
                    "metric": metric,
                    "offset_mean_std": float(offset_means.std(ddof=1)),
                    "offset_mean_range": float(offset_means.max() - offset_means.min()),
                    **{
                        f"offset_{int(offset)}_mean": float(value)
                        for offset, value in offset_means.items()
                    },
                }
            )
    return pd.DataFrame(rows)


def _input_hashes(processed_dir: Path) -> list[dict[str, str]]:
    rows = []
    for week in WEEKS:
        for suffix in ("csv", "meta.json"):
            path = processed_dir / f"oulad_week{week}.{suffix}"
            rows.append(
                {
                    "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    return rows


def run_experiment(
    *,
    split_seeds: Iterable[int] = range(5),
    synthesis_offsets: Sequence[int] = SYNTHESIS_OFFSETS,
    processed_dir: str | Path = REPO_ROOT / "data" / "processed",
    result_dir: str | Path = REPO_ROOT
    / "tests"
    / "experimental_results"
    / "oulad_s4_hurdle_gate",
    tau: float = PROTOCOL_TAU,
) -> dict[str, pd.DataFrame]:
    split_seed_list = tuple(int(seed) for seed in split_seeds)
    offset_list = tuple(int(offset) for offset in synthesis_offsets)
    if len(split_seed_list) < 5:
        raise ValueError("the gate requires at least five split seeds")
    if len(offset_list) < 3:
        raise ValueError("the gate requires at least three synthesis offsets")
    if tau <= 0 or not np.isclose(float(tau), PROTOCOL_TAU):
        raise ValueError(f"tau is protocol-fixed at {PROTOCOL_TAU:g}")

    processed_path = Path(processed_dir)
    linked, specs = load_linked_oulad(processed_path)
    metric_rows: list[dict[str, Any]] = []
    release_rows: list[dict[str, Any]] = []
    for split_seed in split_seed_list:
        train_wide, test_wide = binary_group_train_test_split(
            linked,
            target_col="at_risk",
            group_col="person_id",
            test_size=0.30,
            seed=split_seed,
            positive_label=1,
            n_candidates=512,
        )
        train_people = set(train_wide["person_id"].astype(str))
        test_people = set(test_wide["person_id"].astype(str))
        if train_people.intersection(test_people):
            raise RuntimeError("learner-disjoint split contains overlap")
        for week in WEEKS:
            train = to_week_frame(train_wide, specs[week], week)
            test = to_week_frame(test_wide, specs[week], week)
            for offset_index, synthesis_offset in enumerate(offset_list):
                print(
                    "[INFO] hurdle gate "
                    f"week={week} split_seed={split_seed} offset={synthesis_offset}",
                    flush=True,
                )
                rows, release_row = run_split_week(
                    train,
                    test,
                    specs[week],
                    split_seed=split_seed,
                    synthesis_offset=synthesis_offset,
                    tau=tau,
                )
                for row in rows:
                    row.update(
                        {
                            "n_train_persons": int(len(train_people)),
                            "n_test_persons": int(len(test_people)),
                            "person_overlap_count": 0,
                        }
                    )
                metric_rows.extend(rows)
                if offset_index == 0:
                    release_rows.append(release_row)

    metrics = pd.DataFrame(metric_rows)
    expected_rows = len(WEEKS) * len(split_seed_list) * len(offset_list) * len(METHODS)
    natural_key = ["week", "split_seed", "synthesis_offset", "method"]
    if len(metrics) != expected_rows or metrics.duplicated(natural_key).any():
        raise RuntimeError("gate result natural-key coverage is incomplete")
    if not metrics["evaluation_status"].eq("ok").all():
        raise RuntimeError("gate contains failed evaluation rows")
    if int(metrics["person_overlap_count"].max()) != 0:
        raise RuntimeError("gate contains learner overlap")

    aggregate = _aggregate_metrics(metrics)
    paired, paired_aggregate = _paired_deltas(metrics)
    offset_sensitivity = _offset_sensitivity(metrics)
    releases = pd.DataFrame(release_rows)

    result_path = Path(result_dir)
    result_path.mkdir(parents=True, exist_ok=True)
    outputs = {
        "metrics": metrics,
        "aggregate": aggregate,
        "paired_deltas": paired,
        "paired_delta_aggregate": paired_aggregate,
        "offset_sensitivity": offset_sensitivity,
        "release_burden": releases,
    }
    for name, frame in outputs.items():
        frame.to_csv(result_path / f"{name}.csv", index=False)

    report = {
        "status": "tests_only_not_formal_results",
        "protocol": PROTOCOL,
        "production_modified": False,
        "learner_rows_saved": False,
        "synthetic_rows_saved": False,
        "dataset": "OULAD",
        "weeks": list(WEEKS),
        "split_seeds": list(split_seed_list),
        "synthesis_offsets": list(offset_list),
        "synthesis_seed_rule": "split_seed + synthesis_offset",
        "methods": list(METHODS),
        "tau": float(tau),
        "tau_selection": "protocol_fixed_before_gate; held-out data never used",
        "min_cell": MIN_CELL,
        "quantization_decimals": QUANTIZATION_DECIMALS,
        "test_size": 0.30,
        "model": "balanced logistic regression",
        "natural_key": natural_key,
        "expected_metric_rows": int(expected_rows),
        "input_files": _input_hashes(processed_path),
        "output_rows": {name: int(len(frame)) for name, frame in outputs.items()},
        "aggregate": aggregate.replace({np.nan: None}).to_dict(orient="records"),
        "paired_delta_aggregate": paired_aggregate.replace({np.nan: None}).to_dict(
            orient="records"
        ),
        "offset_sensitivity": offset_sensitivity.replace({np.nan: None}).to_dict(
            orient="records"
        ),
    }
    (result_path / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split_seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument(
        "--synthesis_offsets",
        nargs="+",
        type=int,
        default=list(SYNTHESIS_OFFSETS),
    )
    parser.add_argument(
        "--processed_dir",
        type=Path,
        default=REPO_ROOT / "data" / "processed",
    )
    parser.add_argument("--tau", type=float, default=PROTOCOL_TAU)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = run_experiment(
        split_seeds=args.split_seeds,
        synthesis_offsets=args.synthesis_offsets,
        processed_dir=args.processed_dir,
        tau=args.tau,
    )
    print(
        json.dumps(
            {name: int(len(frame)) for name, frame in outputs.items()},
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
