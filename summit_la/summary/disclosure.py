from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import pandas as pd

from summit_la.config import DisclosurePolicy


def coarsen_low_frequency_categories(
    df: pd.DataFrame,
    categorical_cols: Iterable[str],
    policy: DisclosurePolicy,
) -> tuple[pd.DataFrame, Dict[str, Dict[str, int]]]:
    """Map categories with count < min_cell to policy.other_label.

    This is a simple disclosure-aware coarsening step. It is intentionally conservative
    and transparent rather than a formal privacy guarantee.
    """
    out = df.copy()
    report: Dict[str, Dict[str, int]] = {}
    if not policy.coarsen_low_frequency_categories:
        return out, report
    for col in categorical_cols:
        counts = out[col].astype(str).value_counts(dropna=False)
        rare = counts[counts < policy.min_cell].index.tolist()
        if rare:
            out[col] = out[col].astype(str).where(~out[col].astype(str).isin(rare), policy.other_label)
        report[col] = {
            "n_categories_before": int(len(counts)),
            "n_rare_categories": int(len(rare)),
            "n_categories_after": int(out[col].nunique(dropna=False)),
        }
    return out, report


def count_table(
    df: pd.DataFrame,
    dims: List[str],
    count_col: str = "count",
) -> pd.DataFrame:
    if not dims:
        return pd.DataFrame({count_col: [len(df)]})
    return df.groupby(dims, dropna=False).size().reset_index(name=count_col)


def apply_cell_suppression(
    table: pd.DataFrame,
    dims: List[str],
    policy: DisclosurePolicy,
    count_col: str = "count",
) -> tuple[pd.DataFrame, Dict[str, int | float]]:
    total_cells = len(table)
    if policy.suppress_small_cells:
        if policy.suppress_zero_cells:
            mask = table[count_col] >= policy.min_cell
        else:
            mask = (table[count_col] == 0) | (table[count_col] >= policy.min_cell)
        released = table.loc[mask].copy()
    else:
        released = table.copy()
    suppressed = total_cells - len(released)
    min_count = int(table[count_col].min()) if total_cells else 0
    min_released = int(released[count_col].min()) if len(released) else 0
    report = {
        "dims": "|".join(dims),
        "total_cells": int(total_cells),
        "released_cells": int(len(released)),
        "suppressed_cells": int(suppressed),
        "suppression_rate": float(suppressed / total_cells) if total_cells else 0.0,
        "min_cell_raw": min_count,
        "min_cell_released": min_released,
        "small_cell_count": int((table[count_col] < policy.min_cell).sum()) if total_cells else 0,
        "small_cell_rate": float((table[count_col] < policy.min_cell).mean()) if total_cells else 0.0,
    }
    return released.reset_index(drop=True), report
