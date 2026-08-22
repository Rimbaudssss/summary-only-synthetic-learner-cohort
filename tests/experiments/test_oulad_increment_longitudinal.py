from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPERIMENT_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from oulad_increment_longitudinal import (  # noqa: E402
    CUMULATIVE_BASES,
    NON_MONOTONIC_BASES,
    WEEKS,
    cumulative_to_increment_frame,
    field_monotonic_audit,
    monotonic_metrics,
    reconstruct_cumulative,
    release_moments,
    release_target_rank,
    sample_moment_release,
)


def _toy_linked(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(4)
    target = np.arange(n) % 2
    out = pd.DataFrame({"at_risk": target})
    for feature_index, base in enumerate(CUMULATIVE_BASES):
        deltas = rng.poisson(1.0 + 0.2 * target[:, None], size=(n, len(WEEKS)))
        cumulative = np.cumsum(deltas, axis=1).astype(float)
        if base == "weighted_score":
            cumulative *= 0.25
        for week_index, week in enumerate(WEEKS):
            out[f"{base}__w{week}"] = cumulative[:, week_index]
    for base in NON_MONOTONIC_BASES:
        for week in WEEKS:
            out[f"{base}__w{week}"] = rng.normal(size=n)
    out["date_registration"] = rng.normal(-60, 20, size=n)
    return out


def test_field_taxonomy_is_disjoint_and_explicit():
    assert len(CUMULATIVE_BASES) == 13
    assert set(CUMULATIVE_BASES).isdisjoint(NON_MONOTONIC_BASES)
    assert set(NON_MONOTONIC_BASES) == {
        "mean_score",
        "avg_delay",
        "late_rate",
        "missing_assessments",
    }

    audit = field_monotonic_audit(_toy_linked())
    assert all(
        audit[base]["classification"] == "cumulative_monotone"
        and audit[base]["row_decrease_rate"] == 0.0
        for base in CUMULATIVE_BASES
    )
    assert all(
        audit[base]["classification"] == "non_monotone_summary"
        for base in NON_MONOTONIC_BASES
    )
    assert audit["date_registration"]["classification"] == "static"


def test_increment_release_contains_aggregates_only_and_reconstructs_monotone_rows():
    linked = _toy_linked()
    increments = cumulative_to_increment_frame(linked)
    columns = [col for col in increments if col != "at_risk"]
    moments = release_moments(increments, columns)
    ranks = release_target_rank(increments, columns, min_group_n=10)

    assert set(moments.public_payload()) == {"target_col", "columns", "summaries"}
    assert set(ranks.public_payload()) == {
        "target_col",
        "columns",
        "min_group_n",
        "group_counts",
        "correlations",
    }
    assert not any("learner" in key or "person" in key for key in moments.__dict__)
    assert not any("frame" in key or "rows" in key for key in ranks.__dict__)

    target = linked["at_risk"].to_numpy(dtype=int)
    sampled = sample_moment_release(moments, target, seed=19)
    cumulative = reconstruct_cumulative(sampled)
    candidate = pd.concat([linked[["at_risk"]], cumulative], axis=1)
    assert monotonic_metrics(candidate)["monotonic_violation_any"] == 0.0


def test_non_monotone_running_summaries_are_not_incremented():
    linked = _toy_linked()
    increments = cumulative_to_increment_frame(linked)
    assert all(
        not any(column.startswith(f"delta__{base}__") for column in increments)
        for base in NON_MONOTONIC_BASES
    )
