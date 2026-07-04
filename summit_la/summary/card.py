from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple
import json

import numpy as np
import pandas as pd

from summit_la.config import DatasetSpec, DisclosurePolicy
from summit_la.summary.disclosure import (
    apply_cell_suppression,
    coarsen_low_frequency_categories,
    count_table,
)


SUMMARY_LEVELS = {"S0", "S1", "S2", "S3", "S4", "S5"}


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
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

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
    card.tables[name] = ReleasedTable(name=name, dims=dims, counts=released.to_dict(orient="records"), report=report)
    card.release_report.append(report)


def _numeric_moments_for_group(
    df: pd.DataFrame,
    numeric_cols: List[str],
    group_cols: List[str],
    min_cell: int,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if group_cols:
        grouped = df.groupby(group_cols, dropna=False)
    else:
        grouped = [((), df)]
    for key, g in grouped:
        if not isinstance(key, tuple):
            key = (key,)
        base = {col: val for col, val in zip(group_cols, key)}
        n_group = len(g)
        if n_group < min_cell and group_cols:
            continue
        for feature in numeric_cols:
            x = pd.to_numeric(g[feature], errors="coerce")
            observed = x.dropna()
            row = dict(base)
            row.update(
                {
                    "feature": feature,
                    "group_dims": "|".join(group_cols),
                    "n": int(n_group),
                    "n_observed": int(observed.shape[0]),
                    "missing_rate": float(x.isna().mean()) if n_group else 0.0,
                    "mean": float(observed.mean()) if observed.shape[0] else np.nan,
                    "std": float(observed.std(ddof=1)) if observed.shape[0] > 1 else 0.0,
                    "q25": float(observed.quantile(0.25)) if observed.shape[0] else np.nan,
                    "q50": float(observed.quantile(0.50)) if observed.shape[0] else np.nan,
                    "q75": float(observed.quantile(0.75)) if observed.shape[0] else np.nan,
                    "min": float(observed.min()) if observed.shape[0] else np.nan,
                    "max": float(observed.max()) if observed.shape[0] else np.nan,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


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
    if level not in SUMMARY_LEVELS:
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

    if level in {"S1", "S2", "S3", "S4", "S5"}:
        for col in spec.categorical_cols:
            _add_table(card, work, [col], policy, f"marginal::{col}")

    if level in {"S2", "S3", "S4", "S5"}:
        for col in spec.categorical_cols:
            _add_table(card, work, [col, spec.target_col], policy, f"group_outcome::{col}")

    if level in {"S3", "S4", "S5"}:
        for a, b in spec.intersectional_pairs:
            if a in spec.categorical_cols and b in spec.categorical_cols:
                _add_table(card, work, [a, b, spec.target_col], policy, f"intersection::{a}::{b}")

    # Always include global numeric moments. S4/S5 additionally include conditional moments.
    numeric_frames: List[pd.DataFrame] = []
    if spec.numeric_cols and include_global_numeric:
        numeric_frames.append(_numeric_moments_for_group(work, spec.numeric_cols, [], policy.min_cell))
        numeric_frames.append(_numeric_moments_for_group(work, spec.numeric_cols, [spec.target_col], policy.min_cell))

    if level in {"S4", "S5"} and spec.numeric_cols:
        for col in spec.protected_cols:
            if col in spec.categorical_cols:
                numeric_frames.append(_numeric_moments_for_group(work, spec.numeric_cols, [col, spec.target_col], policy.min_cell))
        for a, b in spec.intersectional_pairs:
            if a in spec.categorical_cols and b in spec.categorical_cols:
                numeric_frames.append(_numeric_moments_for_group(work, spec.numeric_cols, [a, b, spec.target_col], policy.min_cell))

    if level == "S5" and len(spec.numeric_cols) > 1:
        # Correlation-enhanced summaries are intentionally not used by default.
        # Store global pairwise numeric correlations only as optional metadata.
        corr = work[spec.numeric_cols].corr(numeric_only=True).stack().reset_index()
        corr.columns = ["feature_a", "feature_b", "correlation"]
        corr["group_dims"] = "GLOBAL_CORRELATION"
        numeric_frames.append(corr)

    if numeric_frames:
        numeric = pd.concat([x for x in numeric_frames if x is not None and len(x)], ignore_index=True)
        card.numeric_moments = numeric.to_dict(orient="records")

    return card, work
