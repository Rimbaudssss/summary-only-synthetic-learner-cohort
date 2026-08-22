from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple
import json

import numpy as np
import pandas as pd

from summit_la.config import DatasetSpec, DisclosurePolicy
from summit_la.methods import SUMMARY_LEVELS
from summit_la.summary.disclosure import (
    apply_cell_suppression,
    coarsen_low_frequency_categories,
    count_table,
)


SUMMARY_LEVEL_SET = frozenset(SUMMARY_LEVELS)


@dataclass
class ReleasedTable:
    name: str
    dims: List[str]
    counts: List[Dict[str, Any]]
    report: Dict[str, Any]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.counts)


@dataclass
class SummaryCard:
    dataset_name: str
    level: str
    n: int
    target_col: str
    positive_label: int
    categorical_cols: List[str]
    numeric_cols: List[str]
    protected_cols: List[str]
    intersectional_pairs: List[Tuple[str, str]]
    policy: Dict[str, Any]
    categorical_levels: Dict[str, List[str]]
    tables: Dict[str, ReleasedTable] = field(default_factory=dict)
    numeric_moments: List[Dict[str, Any]] = field(default_factory=list)
    coarsening_report: Dict[str, Any] = field(default_factory=dict)
    release_report: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["tables"] = {k: asdict(v) for k, v in self.tables.items()}
        d["intersectional_pairs"] = [list(x) for x in self.intersectional_pairs]
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SummaryCard":
        d = dict(data)
        d["tables"] = {k: ReleasedTable(**v) for k, v in d.get("tables", {}).items()}
        d["intersectional_pairs"] = [tuple(x) for x in d.get("intersectional_pairs", [])]
        return cls(**d)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False, allow_nan=False)

    @classmethod
    def load(cls, path: str | Path) -> "SummaryCard":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def get_table(self, name: str) -> pd.DataFrame:
        return self.tables[name].to_frame()

    def iter_tables(self):
        for name, table in self.tables.items():
            yield name, table.dims, table.to_frame(), table.report


def _add_table(
    card: SummaryCard,
    df: pd.DataFrame,
    dims: List[str],
    policy: DisclosurePolicy,
    name: str,
) -> None:
    tbl = count_table(df, dims)
    released, report = apply_cell_suppression(tbl, dims=dims, policy=policy)
    report["name"] = name
    report["release_type"] = "count_table"
    public_report = {k: v for k, v in report.items() if k != "min_cell_raw"}
    card.tables[name] = ReleasedTable(
        name=name,
        dims=dims,
        counts=released.to_dict(orient="records"),
        report=public_report,
    )
    card.release_report.append(public_report)
    card.__dict__.setdefault("_evaluation_release_report", []).append(report)


def _numeric_moments_for_group(
    df: pd.DataFrame,
    numeric_cols: List[str],
    group_cols: List[str],
    min_cell: int,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    """Return releasable moments and aggregate, non-identifying diagnostics.

    A numerical summary is a feature-by-group release unit.  Its eligibility is
    therefore determined by the number of non-missing observations for that
    feature, rather than by the total number of rows in the group.
    """
    rows: List[Dict[str, Any]] = []
    observed_counts: List[int] = []
    if group_cols:
        grouped = df.groupby(group_cols, dropna=False)
    else:
        grouped = [((), df)]
    for key, g in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        base = {col: val for col, val in zip(group_cols, key)}
        n_group = len(g)
        for feature in numeric_cols:
            x = pd.to_numeric(g[feature], errors="coerce")
            observed = x.dropna()
            n_observed = int(observed.shape[0])
            observed_counts.append(n_observed)
            if n_observed < min_cell:
                continue
            row = dict(base)
            row.update(
                {
                    "feature": feature,
                    "group_dims": "|".join(group_cols),
                    "n": int(n_group),
                    "n_observed": n_observed,
                    "missing_rate": float(x.isna().mean()) if n_group else 0.0,
                    "mean": float(observed.mean()),
                    "std": float(observed.std(ddof=1)) if n_observed > 1 else 0.0,
                    "q25": float(observed.quantile(0.25)),
                    "q50": float(observed.quantile(0.50)),
                    "q75": float(observed.quantile(0.75)),
                    "min": float(observed.min()),
                    "max": float(observed.max()),
                }
            )
            rows.append(row)

    released_counts = [n for n in observed_counts if n >= min_cell]
    total = len(observed_counts)
    suppressed = total - len(released_counts)
    report: Dict[str, Any] = {
        "release_type": "numeric_moment",
        "dims": "|".join(group_cols),
        "total_cells": int(total),
        "released_cells": int(len(released_counts)),
        "suppressed_cells": int(suppressed),
        "suppression_rate": float(suppressed / total) if total else 0.0,
        "min_cell_raw": int(min(observed_counts)) if observed_counts else 0,
        "min_cell_released": int(min(released_counts)) if released_counts else 0,
        "small_cell_count": int(suppressed),
        "small_cell_rate": float(suppressed / total) if total else 0.0,
    }
    return pd.DataFrame(rows), report


def _add_numeric_moments(
    card: SummaryCard,
    frames: List[pd.DataFrame],
    df: pd.DataFrame,
    numeric_cols: List[str],
    group_cols: List[str],
    min_cell: int,
    name: str,
) -> None:
    released, report = _numeric_moments_for_group(df, numeric_cols, group_cols, min_cell)
    report["name"] = name
    if not released.empty:
        frames.append(released)

    # The public card records aggregate release burden, never the identities or
    # observed counts of suppressed feature/group rows.  The raw minimum is kept
    # only on the in-memory evaluator copy used by disclosure_metrics.
    public_report = {k: v for k, v in report.items() if k != "min_cell_raw"}
    card.release_report.append(public_report)
    card.__dict__.setdefault("_evaluation_release_report", []).append(report)


def build_summary_card(
    df: pd.DataFrame,
    spec: DatasetSpec,
    level: str = "S4",
    policy: DisclosurePolicy | None = None,
    include_global_numeric: bool = True,
) -> tuple[SummaryCard, pd.DataFrame]:
    """Build a disclosure-aware Summary Card.

    Returns the Summary Card and the coarsened training frame used to create it.
    The returned coarsened frame is not used by generators except for evaluation and
    reproducibility diagnostics; summary-only generators consume only the card.
    """
    if level not in SUMMARY_LEVEL_SET:
        raise ValueError(f"level must be one of {sorted(SUMMARY_LEVELS)}")
    policy = policy or DisclosurePolicy()
    use_cols = [spec.target_col] + spec.categorical_cols + spec.numeric_cols
    work = df[use_cols].copy()
    for col in spec.categorical_cols:
        work[col] = work[col].astype(str).fillna("__MISSING__")
    work[spec.target_col] = work[spec.target_col].astype(int)

    work, coarsening_report = coarsen_low_frequency_categories(work, spec.categorical_cols, policy)
    cat_levels = {col: sorted(work[col].astype(str).dropna().unique().tolist()) for col in spec.categorical_cols}

    card = SummaryCard(
        dataset_name=spec.name,
        level=level,
        n=int(len(work)),
        target_col=spec.target_col,
        positive_label=spec.positive_label,
        categorical_cols=list(spec.categorical_cols),
        numeric_cols=list(spec.numeric_cols),
        protected_cols=list(spec.protected_cols),
        intersectional_pairs=list(spec.intersectional_pairs),
        policy=policy.to_dict(),
        categorical_levels=cat_levels,
        coarsening_report=coarsening_report,
    )

    _add_table(card, work, [spec.target_col], policy, "target")

    if level in SUMMARY_LEVEL_SET:
        for col in spec.categorical_cols:
            _add_table(card, work, [col], policy, f"marginal::{col}")

    if level in {"S2", "S3", "S4"}:
        # Stable Summary Card table namespace, not a public generator method.
        for col in spec.categorical_cols:
            _add_table(card, work, [col, spec.target_col], policy, f"group_outcome::{col}")

    if level in {"S3", "S4"}:
        for a, b in spec.intersectional_pairs:
            if a in spec.categorical_cols and b in spec.categorical_cols:
                _add_table(card, work, [a, b, spec.target_col], policy, f"intersection::{a}::{b}")

    # S1--S3 release global moments only. S4 additionally releases target,
    # protected-by-target, and intersection-by-target moments.
    numeric_frames: List[pd.DataFrame] = []
    if level in SUMMARY_LEVEL_SET and spec.numeric_cols and include_global_numeric:
        _add_numeric_moments(
            card,
            numeric_frames,
            work,
            spec.numeric_cols,
            [],
            policy.min_cell,
            "numeric_moments::global",
        )

    if level == "S4" and spec.numeric_cols:
        _add_numeric_moments(
            card,
            numeric_frames,
            work,
            spec.numeric_cols,
            [spec.target_col],
            policy.min_cell,
            "numeric_moments::target",
        )
        for col in spec.protected_cols:
            if col in spec.categorical_cols:
                _add_numeric_moments(
                    card,
                    numeric_frames,
                    work,
                    spec.numeric_cols,
                    [col, spec.target_col],
                    policy.min_cell,
                    f"numeric_moments::protected::{col}::target",
                )
        for a, b in spec.intersectional_pairs:
            if a in spec.categorical_cols and b in spec.categorical_cols:
                _add_numeric_moments(
                    card,
                    numeric_frames,
                    work,
                    spec.numeric_cols,
                    [a, b, spec.target_col],
                    policy.min_cell,
                    f"numeric_moments::intersection::{a}::{b}::target",
                )

    if numeric_frames:
        # Keep records from different conditioning hierarchies sparse. Concatenating
        # heterogeneous frames introduces NaN placeholders for dimensions that do
        # not apply to a record, which in turn produces non-standard JSON.
        card.numeric_moments = [
            record
            for frame in numeric_frames
            if frame is not None and len(frame)
            for record in frame.to_dict(orient="records")
        ]

    return card, work
