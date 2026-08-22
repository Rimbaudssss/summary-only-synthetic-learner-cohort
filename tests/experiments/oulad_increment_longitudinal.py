"""Aggregate-only OULAD longitudinal increment experiment.

This module is deliberately isolated below ``tests/experiments``.  It links the
three processed OULAD snapshots in memory, performs a person-disjoint split, and
releases only categorical counts, univariate moments/zero rates, and
target-conditional rank-correlation matrices.  Neither learner rows nor
synthetic rows are ever written to disk.

The experiment compares:

* ``independent_snapshot``: each weekly numerical marginal is sampled
  independently from its released target-conditional moments;
* ``snapshot_rank``: the same sampled marginals are rank-reordered using a
  released target-conditional cross-week rank matrix;
* ``nonnegative_increments``: genuinely cumulative fields are represented by
  non-negative 0--4, 4--8, and 8--12 week increments, rank-reordered in the
  increment space, and accumulated only after synthesis.

The last construction has exact temporal monotonicity by construction.  Running
averages/rates and outstanding-assessment counts are intentionally excluded
from the monotone set because they legitimately decrease in the real data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from summit_la.config import DatasetSpec  # noqa: E402
from summit_la.data.splitting import binary_group_train_test_split  # noqa: E402
from summit_la.evaluation.modeling import train_and_evaluate  # noqa: E402


WEEKS: tuple[int, ...] = (4, 8, 12)

# These are sums or expanding counts over an expanding [0, week * 7] window in
# process_oulad.py.  The real linked data have zero decreases for every field.
CUMULATIVE_BASES: tuple[str, ...] = (
    "clicks",
    "active_days",
    "vle_events",
    "resource_diversity",
    "submitted_count",
    "weighted_score",
    "assessments_due",
    "clicks_forumng",
    "clicks_homepage",
    "clicks_oucontent",
    "clicks_resource",
    "clicks_subpage",
    "clicks_url",
)

# These are running summaries or an outstanding balance.  They are not
# monotone quantities and must never be clipped into a monotone trajectory.
NON_MONOTONIC_BASES: tuple[str, ...] = (
    "mean_score",
    "avg_delay",
    "late_rate",
    "missing_assessments",
)

STATIC_NUMERIC: tuple[str, ...] = ("date_registration",)

COUNT_BASES: frozenset[str] = frozenset(
    set(CUMULATIVE_BASES).difference({"weighted_score"})
    | {"missing_assessments"}
)
RATE_BASES: frozenset[str] = frozenset({"late_rate"})
SCORE_BASES: frozenset[str] = frozenset({"mean_score"})
COURSE_DEPENDENTS: frozenset[str] = frozenset(
    {"code_module", "code_presentation"}
)


def _temporal_col(base: str, week: int) -> str:
    return f"{base}__w{week}"


def _increment_col(base: str, interval_index: int) -> str:
    labels = ("0_4", "4_8", "8_12")
    return f"delta__{base}__{labels[interval_index]}"


def _named_rng(seed: int, *parts: object) -> np.random.Generator:
    payload = "\x1f".join([str(int(seed)), *(str(part) for part in parts)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "little"))


@dataclass(frozen=True)
class MomentSummary:
    n: int
    observed_n: int
    missing_rate: float
    zero_rate: float
    mean: float
    std: float
    positive_mean: float
    positive_std: float


@dataclass(frozen=True)
class MomentRelease:
    target_col: str
    columns: tuple[str, ...]
    summaries: Mapping[str, MomentSummary]

    def public_payload(self) -> dict[str, Any]:
        return {
            "target_col": self.target_col,
            "columns": list(self.columns),
            "summaries": {
                key: asdict(value) for key, value in sorted(self.summaries.items())
            },
        }


@dataclass(frozen=True)
class RankRelease:
    target_col: str
    columns: tuple[str, ...]
    min_group_n: int
    group_counts: Mapping[str, int]
    correlations: Mapping[str, np.ndarray]

    def public_payload(self) -> dict[str, Any]:
        return {
            "target_col": self.target_col,
            "columns": list(self.columns),
            "min_group_n": int(self.min_group_n),
            "group_counts": {
                key: int(value) for key, value in sorted(self.group_counts.items())
            },
            "correlations": {
                key: np.asarray(value, dtype=float).tolist()
                for key, value in sorted(self.correlations.items())
            },
        }


@dataclass(frozen=True)
class CategoricalRelease:
    target_col: str
    categorical_cols: tuple[str, ...]
    target_counts: Mapping[int, int]
    conditional_counts: Mapping[str, Mapping[str, int]]

    def public_payload(self) -> dict[str, Any]:
        return {
            "target_col": self.target_col,
            "categorical_cols": list(self.categorical_cols),
            "target_counts": {
                str(key): int(value) for key, value in sorted(self.target_counts.items())
            },
            "conditional_counts": {
                key: {level: int(count) for level, count in sorted(value.items())}
                for key, value in sorted(self.conditional_counts.items())
            },
        }


def load_linked_oulad(
    processed_dir: str | Path = REPO_ROOT / "data" / "processed",
) -> tuple[pd.DataFrame, dict[int, DatasetSpec]]:
    """Load and one-to-one link registration trajectories across all horizons."""

    processed_dir = Path(processed_dir)
    frames: dict[int, pd.DataFrame] = {}
    specs: dict[int, DatasetSpec] = {}
    for week in WEEKS:
        frames[week] = pd.read_csv(processed_dir / f"oulad_week{week}.csv")
        specs[week] = DatasetSpec.load(processed_dir / f"oulad_week{week}.meta.json")
        if frames[week]["learner_id"].duplicated().any():
            raise ValueError(f"week {week} contains duplicate registration identifiers")

    first = frames[WEEKS[0]]
    static_cols = [
        "learner_id",
        "person_id",
        "at_risk",
        *specs[WEEKS[0]].categorical_cols,
        *STATIC_NUMERIC,
    ]
    linked = first.loc[:, static_cols].copy()
    for week in WEEKS:
        expected = [f"{base}_week{week}" for base in CUMULATIVE_BASES + NON_MONOTONIC_BASES]
        missing = [col for col in expected if col not in frames[week].columns]
        if missing:
            raise ValueError(f"week {week} is missing longitudinal columns: {missing}")
        temporal = frames[week].loc[:, ["learner_id", *expected]].rename(
            columns={
                f"{base}_week{week}": _temporal_col(base, week)
                for base in CUMULATIVE_BASES + NON_MONOTONIC_BASES
            }
        )
        linked = linked.merge(
            temporal,
            on="learner_id",
            how="inner",
            validate="one_to_one",
        )

    if len(linked) != len(first):
        raise ValueError(
            f"only {len(linked)} of {len(first)} registrations link across all weeks"
        )
    if linked["person_id"].isna().any():
        raise ValueError("linked OULAD frame contains missing person identifiers")
    return linked, specs


def validate_cumulative_fields(frame: pd.DataFrame, tolerance: float = 1e-9) -> None:
    """Reject a purported cumulative source field if any linked row decreases."""

    for base in CUMULATIVE_BASES:
        values = frame.loc[:, [_temporal_col(base, week) for week in WEEKS]].apply(
            pd.to_numeric, errors="coerce"
        )
        if values.isna().any().any():
            raise ValueError(f"cumulative field {base!r} contains missing values")
        minimum_delta = float(np.diff(values.to_numpy(dtype=float), axis=1).min())
        if minimum_delta < -tolerance:
            raise ValueError(
                f"cumulative field {base!r} decreases; minimum delta={minimum_delta:g}"
            )


def field_monotonic_audit(
    frame: pd.DataFrame,
    *,
    tolerance: float = 1e-9,
) -> dict[str, dict[str, float | str]]:
    """Return aggregate-only evidence for the monotone field taxonomy."""

    audit: dict[str, dict[str, float | str]] = {}
    classifications = (
        ((base, "cumulative_monotone") for base in CUMULATIVE_BASES),
        ((base, "non_monotone_summary") for base in NON_MONOTONIC_BASES),
    )
    for classified_fields in classifications:
        for base, classification in classified_fields:
            values = frame.loc[
                :, [_temporal_col(base, week) for week in WEEKS]
            ].to_numpy(dtype=float)
            differences = np.diff(values, axis=1)
            valid = np.isfinite(differences)
            decreases = valid & (differences < -tolerance)
            rows_with_comparison = valid.any(axis=1)
            row_decrease = decreases.any(axis=1)
            audit[base] = {
                "classification": classification,
                "row_decrease_rate": float(row_decrease.mean()),
                "comparable_row_decrease_rate": float(
                    row_decrease[rows_with_comparison].mean()
                    if rows_with_comparison.any()
                    else 0.0
                ),
                "transition_decrease_rate": float(
                    decreases.sum() / valid.sum() if valid.any() else 0.0
                ),
                "missing_transition_rate": float(1.0 - valid.mean()),
            }
    audit["date_registration"] = {
        "classification": "static",
        "row_decrease_rate": 0.0,
        "comparable_row_decrease_rate": 0.0,
        "transition_decrease_rate": 0.0,
        "missing_transition_rate": float(
            pd.to_numeric(frame["date_registration"], errors="coerce").isna().mean()
        ),
    }
    return audit


def cumulative_to_increment_frame(frame: pd.DataFrame) -> pd.DataFrame:
    validate_cumulative_fields(frame)
    out = pd.DataFrame({"at_risk": frame["at_risk"].astype(int).to_numpy()})
    for base in CUMULATIVE_BASES:
        cumulative = frame.loc[
            :, [_temporal_col(base, week) for week in WEEKS]
        ].to_numpy(dtype=float)
        increments = np.diff(
            np.column_stack([np.zeros(len(cumulative), dtype=float), cumulative]),
            axis=1,
        )
        for index in range(len(WEEKS)):
            out[_increment_col(base, index)] = np.maximum(increments[:, index], 0.0)
    return out


def release_moments(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    target_col: str = "at_risk",
) -> MomentRelease:
    summaries: dict[str, MomentSummary] = {}
    for target, group in frame.groupby(target_col, sort=True):
        target_key = str(int(target))
        for col in columns:
            values = pd.to_numeric(group[col], errors="coerce")
            observed = values.dropna().to_numpy(dtype=float)
            positive = observed[observed > 0]
            summaries[f"{target_key}::{col}"] = MomentSummary(
                n=int(len(values)),
                observed_n=int(len(observed)),
                missing_rate=float(values.isna().mean()),
                zero_rate=float(np.mean(observed == 0)) if len(observed) else 0.0,
                mean=float(np.mean(observed)) if len(observed) else 0.0,
                std=float(np.std(observed, ddof=1)) if len(observed) > 1 else 0.0,
                positive_mean=float(np.mean(positive)) if len(positive) else 0.0,
                positive_std=float(np.std(positive, ddof=1)) if len(positive) > 1 else 0.0,
            )
    return MomentRelease(
        target_col=target_col,
        columns=tuple(columns),
        summaries=summaries,
    )


def _nearest_correlation(matrix: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    corr = np.asarray(matrix, dtype=float)
    corr = np.where(np.isfinite(corr), corr, 0.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    values, vectors = np.linalg.eigh(corr)
    values = np.maximum(values, floor)
    corr = (vectors * values) @ vectors.T
    scale = np.sqrt(np.maximum(np.diag(corr), floor))
    corr = corr / np.outer(scale, scale)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def release_target_rank(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    target_col: str = "at_risk",
    min_group_n: int = 10,
) -> RankRelease:
    correlations: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    for target, group in frame.groupby(target_col, sort=True):
        if len(group) < min_group_n:
            continue
        values = group.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
        corr = values.corr(method="spearman", min_periods=min_group_n).to_numpy(dtype=float)
        key = str(int(target))
        correlations[key] = _nearest_correlation(corr)
        counts[key] = int(len(group))
    if not correlations:
        raise ValueError("no target group is large enough for the rank sidecar")
    return RankRelease(
        target_col=target_col,
        columns=tuple(columns),
        min_group_n=int(min_group_n),
        group_counts=counts,
        correlations=correlations,
    )


def release_categorical(
    frame: pd.DataFrame,
    categorical_cols: Sequence[str],
    *,
    target_col: str = "at_risk",
) -> CategoricalRelease:
    roots = tuple(col for col in categorical_cols if col not in COURSE_DEPENDENTS)
    target_counts = {
        int(key): int(value)
        for key, value in frame[target_col].value_counts(sort=False).items()
    }
    conditional: dict[str, dict[str, int]] = {}
    for target, group in frame.groupby(target_col, sort=True):
        for col in roots:
            counts = group[col].astype(str).value_counts(sort=False)
            conditional[f"{int(target)}::{col}"] = {
                str(level): int(count) for level, count in counts.items()
            }
    return CategoricalRelease(
        target_col=target_col,
        categorical_cols=roots,
        target_counts=target_counts,
        conditional_counts=conditional,
    )


def _largest_remainder_counts(counts: Mapping[int, int], n: int) -> dict[int, int]:
    levels = sorted(counts)
    total = float(sum(counts.values()))
    expected = {level: n * counts[level] / total for level in levels}
    assigned = {level: int(math.floor(expected[level])) for level in levels}
    remaining = n - sum(assigned.values())
    order = sorted(levels, key=lambda level: (-(expected[level] - assigned[level]), level))
    for level in order[:remaining]:
        assigned[level] += 1
    return assigned


def sample_categorical_skeleton(
    release: CategoricalRelease,
    *,
    n: int,
    seed: int,
) -> pd.DataFrame:
    target_alloc = _largest_remainder_counts(release.target_counts, n)
    target = np.concatenate(
        [np.full(target_alloc[level], level, dtype=int) for level in sorted(target_alloc)]
    )
    target = _named_rng(seed, "target-order").permutation(target)
    out = pd.DataFrame({release.target_col: target})
    for col in release.categorical_cols:
        values = np.empty(n, dtype=object)
        for level in sorted(target_alloc):
            positions = np.flatnonzero(target == level)
            counts = release.conditional_counts[f"{level}::{col}"]
            categories = np.asarray(sorted(counts), dtype=object)
            weights = np.asarray([counts[item] for item in categories], dtype=float)
            weights /= weights.sum()
            values[positions] = _named_rng(seed, "categorical", level, col).choice(
                categories, size=len(positions), replace=True, p=weights
            )
        out[col] = values
    if "course_id" in out:
        split = out["course_id"].astype(str).str.split("_", n=1, expand=True)
        out["code_module"] = split[0].astype(str)
        out["code_presentation"] = split[1].fillna("__MISSING__").astype(str)
    return out


def _sample_summary_values(
    summary: MomentSummary,
    *,
    n: int,
    seed: int,
    key: str,
    kind: str,
) -> np.ndarray:
    rng = _named_rng(seed, "moment", key)
    values = np.full(n, np.nan, dtype=float)
    observed_mask = rng.random(n) >= summary.missing_rate
    observed_positions = np.flatnonzero(observed_mask)
    if not len(observed_positions):
        return values

    if kind in {"nonnegative", "count", "rate"}:
        nonzero = rng.random(len(observed_positions)) >= summary.zero_rate
        positive_positions = observed_positions[nonzero]
        values[observed_positions] = 0.0
        if len(positive_positions):
            mean = max(summary.positive_mean, 0.0)
            std = max(summary.positive_std, 0.0)
            if mean <= 0:
                sampled = np.zeros(len(positive_positions), dtype=float)
            elif kind == "rate":
                clipped_mean = float(np.clip(mean, 1e-5, 1 - 1e-5))
                variance = std**2
                common = clipped_mean * (1 - clipped_mean) / max(variance, 1e-10) - 1
                if common > 0:
                    sampled = rng.beta(
                        max(clipped_mean * common, 1e-3),
                        max((1 - clipped_mean) * common, 1e-3),
                        size=len(positive_positions),
                    )
                else:
                    sampled = np.clip(
                        rng.normal(mean, max(std, 1e-6), len(positive_positions)),
                        0,
                        1,
                    )
            elif std <= 1e-12:
                sampled = np.full(len(positive_positions), mean, dtype=float)
            else:
                variance = std**2
                shape = float(np.clip(mean**2 / max(variance, 1e-12), 1e-3, 1e6))
                scale = float(np.clip(variance / max(mean, 1e-12), 1e-9, 1e9))
                sampled = rng.gamma(shape, scale, size=len(positive_positions))
                sampled = np.minimum(sampled, mean + 12.0 * std)
            if kind == "count":
                sampled = np.rint(sampled)
            values[positive_positions] = sampled
        return values

    std = max(summary.std, 1e-6)
    sampled = rng.normal(summary.mean, std, size=len(observed_positions))
    if kind == "score":
        sampled = np.clip(sampled, 0.0, 100.0)
    values[observed_positions] = sampled
    return values


def _kind_for_column(col: str) -> str:
    base = col
    if col.startswith("delta__"):
        base = col.split("__", 2)[1]
    elif "__w" in col:
        base = col.split("__w", 1)[0]
    if base in COUNT_BASES:
        return "count"
    if base in RATE_BASES:
        return "rate"
    if base in SCORE_BASES:
        return "score"
    if base in CUMULATIVE_BASES:
        return "nonnegative"
    return "signed"


def sample_moment_release(
    release: MomentRelease,
    target: np.ndarray,
    *,
    seed: int,
) -> pd.DataFrame:
    out = pd.DataFrame(index=np.arange(len(target)))
    for col in release.columns:
        values = np.full(len(target), np.nan, dtype=float)
        for label in sorted(np.unique(target)):
            positions = np.flatnonzero(target == label)
            key = f"{int(label)}::{col}"
            values[positions] = _sample_summary_values(
                release.summaries[key],
                n=len(positions),
                seed=seed,
                key=key,
                kind=_kind_for_column(col),
            )
        out[col] = values
    return out


def inject_target_rank(
    frame: pd.DataFrame,
    target: np.ndarray,
    release: RankRelease,
    *,
    seed: int,
) -> pd.DataFrame:
    out = frame.copy()
    for label in sorted(np.unique(target)):
        key = str(int(label))
        positions = np.flatnonzero(target == label)
        correlation = release.correlations.get(key)
        if correlation is None or len(positions) < 2:
            continue
        latent = _named_rng(seed, "rank", key).multivariate_normal(
            np.zeros(len(release.columns), dtype=float),
            _nearest_correlation(correlation),
            size=len(positions),
            check_valid="raise",
        )
        for column_index, col in enumerate(release.columns):
            source = pd.to_numeric(out.iloc[positions][col], errors="coerce").to_numpy(dtype=float)
            finite = np.flatnonzero(np.isfinite(source))
            if len(finite) < 2:
                continue
            destination_relative = finite[
                np.argsort(latent[finite, column_index], kind="mergesort")
            ]
            destination = positions[destination_relative]
            out.loc[destination, col] = np.sort(source[finite])
    return out


def reconstruct_cumulative(increments: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=increments.index)
    for base in CUMULATIVE_BASES:
        delta_cols = [_increment_col(base, index) for index in range(len(WEEKS))]
        cumulative = np.cumsum(
            np.maximum(increments.loc[:, delta_cols].to_numpy(dtype=float), 0.0),
            axis=1,
        )
        for index, week in enumerate(WEEKS):
            out[_temporal_col(base, week)] = cumulative[:, index]
    return out


def make_longitudinal_releases(
    train: pd.DataFrame,
    specs: Mapping[int, DatasetSpec],
) -> tuple[CategoricalRelease, MomentRelease, RankRelease, MomentRelease, RankRelease]:
    snapshot_cols = tuple(
        _temporal_col(base, week)
        for base in CUMULATIVE_BASES + NON_MONOTONIC_BASES
        for week in WEEKS
    ) + STATIC_NUMERIC
    cumulative_snapshot_cols = tuple(
        _temporal_col(base, week) for base in CUMULATIVE_BASES for week in WEEKS
    )
    increments = cumulative_to_increment_frame(train)
    increment_cols = tuple(
        _increment_col(base, index)
        for base in CUMULATIVE_BASES
        for index in range(len(WEEKS))
    )
    return (
        release_categorical(train, specs[WEEKS[0]].categorical_cols),
        release_moments(train, snapshot_cols),
        release_target_rank(train, cumulative_snapshot_cols),
        release_moments(increments, increment_cols),
        release_target_rank(increments, increment_cols),
    )


def generate_candidates(
    train: pd.DataFrame,
    specs: Mapping[int, DatasetSpec],
    *,
    seed: int,
) -> dict[str, pd.DataFrame]:
    categorical, snapshots, snapshot_rank, increments, increment_rank = (
        make_longitudinal_releases(train, specs)
    )
    skeleton = sample_categorical_skeleton(categorical, n=len(train), seed=seed)
    target = skeleton["at_risk"].to_numpy(dtype=int)
    sampled_snapshots = sample_moment_release(snapshots, target, seed=seed + 101)
    independent = pd.concat([skeleton.reset_index(drop=True), sampled_snapshots], axis=1)

    rank_values = inject_target_rank(
        sampled_snapshots.loc[:, list(snapshot_rank.columns)],
        target,
        snapshot_rank,
        seed=seed + 202,
    )
    snapshot_rank_candidate = independent.copy()
    snapshot_rank_candidate.loc[:, list(snapshot_rank.columns)] = rank_values

    sampled_increments = sample_moment_release(increments, target, seed=seed + 303)
    sampled_increments = inject_target_rank(
        sampled_increments,
        target,
        increment_rank,
        seed=seed + 404,
    )
    increment_candidate = independent.copy()
    reconstructed = reconstruct_cumulative(sampled_increments)
    increment_candidate.loc[:, list(reconstructed.columns)] = reconstructed

    return {
        "independent_snapshot": independent,
        "snapshot_rank": snapshot_rank_candidate,
        "nonnegative_increments": increment_candidate,
    }


def to_week_frame(frame: pd.DataFrame, spec: DatasetSpec, week: int) -> pd.DataFrame:
    out = pd.DataFrame({spec.target_col: frame[spec.target_col].astype(int)})
    for col in spec.categorical_cols:
        out[col] = frame[col].astype(str)
    for col in spec.numeric_cols:
        suffix = f"_week{week}"
        if col.endswith(suffix):
            base = col[: -len(suffix)]
            out[col] = pd.to_numeric(frame[_temporal_col(base, week)], errors="coerce")
        else:
            out[col] = pd.to_numeric(frame[col], errors="coerce")
    return out


def monotonic_metrics(frame: pd.DataFrame) -> dict[str, float]:
    violations: list[np.ndarray] = []
    for base in CUMULATIVE_BASES:
        values = frame.loc[:, [_temporal_col(base, week) for week in WEEKS]].to_numpy(
            dtype=float
        )
        violations.append(np.any(np.diff(values, axis=1) < -1e-9, axis=1))
    matrix = np.column_stack(violations)
    return {
        "monotonic_violation_any": float(matrix.any(axis=1).mean()),
        "monotonic_violation_mean_feature": float(matrix.mean()),
        "monotonic_features": float(len(CUMULATIVE_BASES)),
    }


def _rank_matrix(values: pd.DataFrame) -> np.ndarray:
    return values.corr(method="spearman", min_periods=10).fillna(0.0).to_numpy(dtype=float)


def trajectory_metrics(reference: pd.DataFrame, candidate: pd.DataFrame) -> dict[str, float]:
    all_errors: list[float] = []
    lag_errors: list[float] = []
    reference_lag: list[float] = []
    candidate_lag: list[float] = []
    candidate_long_lag: list[float] = []
    for label in sorted(reference["at_risk"].unique()):
        real_group = reference.loc[reference["at_risk"].eq(label)]
        candidate_group = candidate.loc[candidate["at_risk"].eq(label)]
        for base in CUMULATIVE_BASES:
            cols = [_temporal_col(base, week) for week in WEEKS]
            real_corr = _rank_matrix(real_group.loc[:, cols])
            syn_corr = _rank_matrix(candidate_group.loc[:, cols])
            for left, right in ((0, 1), (1, 2), (0, 2)):
                all_errors.append(abs(float(real_corr[left, right] - syn_corr[left, right])))
            for left, right in ((0, 1), (1, 2)):
                lag_errors.append(abs(float(real_corr[left, right] - syn_corr[left, right])))
                reference_lag.append(float(real_corr[left, right]))
                candidate_lag.append(float(syn_corr[left, right]))
            candidate_long_lag.append(float(syn_corr[0, 2]))
    return {
        "trajectory_rank_mae": float(np.mean(all_errors)),
        "lag1_rank_mae": float(np.mean(lag_errors)),
        "lag1_corr_reference": float(np.mean(reference_lag)),
        "lag1_corr_candidate": float(np.mean(candidate_lag)),
        "lag2_corr_candidate": float(np.mean(candidate_long_lag)),
    }


def marginal_metrics(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    spec: DatasetSpec,
) -> dict[str, float]:
    wasserstein: list[float] = []
    mean_error: list[float] = []
    std_error: list[float] = []
    zero_error: list[float] = []
    missing_error: list[float] = []
    for label in sorted(reference[spec.target_col].unique()):
        real_group = reference.loc[reference[spec.target_col].eq(label)]
        syn_group = candidate.loc[candidate[spec.target_col].eq(label)]
        for col in spec.numeric_cols:
            real_series = pd.to_numeric(real_group[col], errors="coerce")
            syn_series = pd.to_numeric(syn_group[col], errors="coerce")
            real = real_series.dropna().to_numpy(dtype=float)
            syn = syn_series.dropna().to_numpy(dtype=float)
            if not len(real) or not len(syn):
                continue
            scale = max(float(np.std(real, ddof=1)) if len(real) > 1 else 0.0, 1.0)
            wasserstein.append(float(wasserstein_distance(real, syn) / scale))
            mean_error.append(abs(float(np.mean(real) - np.mean(syn))) / scale)
            std_error.append(
                abs(float(np.std(real, ddof=1) - np.std(syn, ddof=1))) / scale
                if min(len(real), len(syn)) > 1
                else 0.0
            )
            zero_error.append(abs(float(np.mean(real == 0) - np.mean(syn == 0))))
            missing_error.append(abs(float(real_series.isna().mean() - syn_series.isna().mean())))
    return {
        "marginal_wasserstein_scaled": float(np.mean(wasserstein)),
        "marginal_mean_scaled_error": float(np.mean(mean_error)),
        "marginal_std_scaled_error": float(np.mean(std_error)),
        "marginal_zero_rate_error": float(np.mean(zero_error)),
        "marginal_missing_rate_error": float(np.mean(missing_error)),
    }


def run_seed(
    linked: pd.DataFrame,
    specs: Mapping[int, DatasetSpec],
    *,
    seed: int,
) -> list[dict[str, Any]]:
    train, test = binary_group_train_test_split(
        linked,
        target_col="at_risk",
        group_col="person_id",
        test_size=0.30,
        seed=seed,
        positive_label=1,
        n_candidates=512,
    )
    train_people = set(train["person_id"].astype(str))
    test_people = set(test["person_id"].astype(str))
    if train_people.intersection(test_people):
        raise RuntimeError("person-disjoint split contains overlapping learners")

    candidates = generate_candidates(train, specs, seed=seed)
    rows: list[dict[str, Any]] = []
    common = {
        "seed": int(seed),
        "n_train_registrations": int(len(train)),
        "n_test_registrations": int(len(test)),
        "n_train_persons": int(len(train_people)),
        "n_test_persons": int(len(test_people)),
        "person_overlap_count": 0,
    }

    real_trajectory = {**common, "scope": "trajectory", "method": "real", "week": np.nan}
    real_trajectory.update(monotonic_metrics(train))
    real_trajectory.update(trajectory_metrics(train, train))
    rows.append(real_trajectory)
    for method, candidate in candidates.items():
        record = {**common, "scope": "trajectory", "method": method, "week": np.nan}
        record.update(monotonic_metrics(candidate))
        record.update(trajectory_metrics(train, candidate))
        rows.append(record)

    for week in WEEKS:
        spec = specs[week]
        train_week = to_week_frame(train, spec, week)
        test_week = to_week_frame(test, spec, week)
        _, real_model_metrics, _ = train_and_evaluate(
            train_week, test_week, spec, model_name="logistic", random_state=seed
        )
        real_record = {
            **common,
            "scope": "weekly",
            "method": "real",
            "week": int(week),
            **{key: real_model_metrics[key] for key in ("auroc", "auprc", "top10_recall")},
            **marginal_metrics(train_week, train_week, spec),
        }
        rows.append(real_record)
        for method, candidate in candidates.items():
            candidate_week = to_week_frame(candidate, spec, week)
            _, metrics, _ = train_and_evaluate(
                candidate_week,
                test_week,
                spec,
                model_name="logistic",
                random_state=seed,
            )
            rows.append(
                {
                    **common,
                    "scope": "weekly",
                    "method": method,
                    "week": int(week),
                    **{key: metrics[key] for key in ("auroc", "auprc", "top10_recall")},
                    **marginal_metrics(train_week, candidate_week, spec),
                }
            )
    return rows


def summarize_metrics(metrics: pd.DataFrame) -> list[dict[str, Any]]:
    identifiers = {
        "seed",
        "scope",
        "method",
        "week",
        "n_train_registrations",
        "n_test_registrations",
        "n_train_persons",
        "n_test_persons",
        "person_overlap_count",
    }
    metric_cols = [
        col
        for col in metrics.columns
        if col not in identifiers and pd.api.types.is_numeric_dtype(metrics[col])
    ]
    rows: list[dict[str, Any]] = []
    for keys, group in metrics.groupby(["scope", "method", "week"], dropna=False, sort=True):
        scope, method, week = keys
        for metric in metric_cols:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            if values.empty:
                continue
            rows.append(
                {
                    "scope": str(scope),
                    "method": str(method),
                    "week": None if pd.isna(week) else int(week),
                    "metric": metric,
                    "n_seeds": int(len(values)),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "min": float(values.min()),
                    "max": float(values.max()),
                }
            )
    return rows


def run_experiment(
    *,
    seeds: Iterable[int] = range(5),
    processed_dir: str | Path = REPO_ROOT / "data" / "processed",
    result_dir: str | Path = REPO_ROOT / "tests" / "experimental_results",
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    seed_list = tuple(int(seed) for seed in seeds)
    if len(seed_list) < 5:
        raise ValueError("the longitudinal experiment requires at least five seeds")
    linked, specs = load_linked_oulad(processed_dir)
    validate_cumulative_fields(linked)
    records: list[dict[str, Any]] = []
    for seed in seed_list:
        print(f"[INFO] OULAD longitudinal increment seed={seed}", flush=True)
        records.extend(run_seed(linked, specs, seed=seed))
    metrics = pd.DataFrame(records)
    summary = summarize_metrics(metrics)

    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = result_dir / "oulad_increment_longitudinal_per_seed.csv"
    summary_path = result_dir / "oulad_increment_longitudinal_summary.json"
    metrics.to_csv(metrics_path, index=False)
    payload = {
        "scope": "tests_only_isolated_experiment",
        "production_modified": False,
        "learner_rows_saved": False,
        "synthetic_rows_saved": False,
        "seeds": list(seed_list),
        "weeks": list(WEEKS),
        "linked_registration_count": int(len(linked)),
        "linked_person_count": int(linked["person_id"].nunique()),
        "cumulative_monotone_fields": list(CUMULATIVE_BASES),
        "non_monotone_fields": list(NON_MONOTONIC_BASES),
        "static_numeric_fields": list(STATIC_NUMERIC),
        "real_linked_field_audit": field_monotonic_audit(linked),
        "release_contract": {
            "categorical": "target-conditioned aggregate counts; course components deterministically derived",
            "longitudinal": "target-conditioned moments, zero/missing rates, and Spearman matrices",
            "row_level_release": False,
        },
        "aggregate_summary": summary,
    }
    summary_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return metrics, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--processed_dir",
        type=Path,
        default=REPO_ROOT / "data" / "processed",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics, summary = run_experiment(seeds=args.seeds, processed_dir=args.processed_dir)
    print(
        json.dumps(
            {
                "aggregate_rows": int(len(metrics)),
                "summary_rows": int(len(summary)),
                "result_dir": str(REPO_ROOT / "tests" / "experimental_results"),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
