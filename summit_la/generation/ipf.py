from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from summit_la.summary.card import SummaryCard


IPF_CONSTRAINT_ORDER = "arity_then_table_name_then_dimensions"
SUPPRESSION_HANDLING = "censored_cell_upper_bounds"


@dataclass
class IPFResult:
    joint: pd.DataFrame
    convergence: List[float]
    joint_cols: List[str]


def select_joint_columns(card: SummaryCard, max_cells: int = 200_000) -> List[str]:
    """Select a manageable set of categorical columns for IPF reconstruction.

    Full high-dimensional IPF can be impossible when many categorical variables are
    present. The method prioritizes protected attributes and intersectional audit
    variables, then adds remaining columns while keeping the Cartesian grid bounded.
    Columns not included in the IPF grid are sampled from released marginal or
    outcome-conditioned summaries by the caller.
    """
    ordered: List[str] = []
    for col in card.protected_cols:
        if col in card.categorical_cols and col not in ordered:
            ordered.append(col)
    for a, b in card.intersectional_pairs:
        for col in (a, b):
            if col in card.categorical_cols and col not in ordered:
                ordered.append(col)
    # Add course_id early if present because LA patterns are often course-specific.
    for col in ["course_id", "code_module", "code_presentation"]:
        if col in card.categorical_cols and col not in ordered:
            ordered.append(col)
    for col in card.categorical_cols:
        if col not in ordered:
            ordered.append(col)

    target_levels = max(1, len(card.get_table("target")))
    selected: List[str] = []
    prod_size = target_levels
    for col in ordered:
        n_levels = max(1, len(card.categorical_levels.get(col, [])))
        if prod_size * n_levels <= max_cells or not selected:
            selected.append(col)
            prod_size *= n_levels
    return selected


def _full_grid(card: SummaryCard, joint_cols: Optional[List[str]] = None) -> pd.DataFrame:
    joint_cols = joint_cols or card.categorical_cols
    cols = joint_cols + [card.target_col]
    levels = []
    for c in joint_cols:
        levels.append(card.categorical_levels[c])
    target_values = sorted([int(x) for x in card.get_table("target")[card.target_col].unique().tolist()])
    if not target_values:
        target_values = [0, 1]
    levels.append(target_values)
    rows = list(product(*levels))
    grid = pd.DataFrame(rows, columns=cols)
    for c in joint_cols:
        grid[c] = grid[c].astype(str)
    grid[card.target_col] = grid[card.target_col].astype(int)
    grid["weight"] = 1.0 / max(len(grid), 1)
    return grid


def _constraint_tables(card: SummaryCard, joint_cols: List[str]) -> List[Tuple[str, List[str], pd.DataFrame]]:
    allowed = set(joint_cols + [card.target_col])
    constraints: List[Tuple[str, List[str], pd.DataFrame]] = []
    for name, table in card.tables.items():
        dims = table.dims
        if not set(dims).issubset(allowed):
            continue
        df = table.to_frame().copy()
        if "count" not in df.columns or len(df) == 0:
            continue
        for col in dims:
            if col in card.categorical_cols:
                df[col] = df[col].astype(str)
            if col == card.target_col:
                df[col] = df[col].astype(int)
        constraints.append((name, dims, df))
    # IPF updates are not commutative.  Give semantically identical Cards one
    # canonical constraint order instead of inheriting dictionary insertion
    # order from an in-memory builder or JSON parser.
    constraints.sort(key=lambda item: (len(item[1]), item[0], tuple(item[1])))
    return constraints


def _full_key_frame(card: SummaryCard, dims: List[str]) -> pd.DataFrame:
    levels: List[List[object]] = []
    target_values = sorted(
        int(value)
        for value in card.get_table("target")[card.target_col].unique().tolist()
    )
    for column in dims:
        if column == card.target_col:
            levels.append(target_values)
        else:
            levels.append(list(card.categorical_levels[column]))
    frame = pd.DataFrame(product(*levels), columns=dims)
    for column in dims:
        if column == card.target_col:
            frame[column] = frame[column].astype(int)
        else:
            frame[column] = frame[column].astype(str)
    return frame


def _apply_released_projection(
    joint: pd.DataFrame,
    dims: List[str],
    table: pd.DataFrame,
    card_n: int,
    strength: float,
    smoothing: float,
) -> pd.DataFrame:
    current = joint.groupby(dims, dropna=False)["weight"].sum().reset_index(name="current")
    adjustment = table[dims + ["count"]].merge(current, on=dims, how="left")
    adjustment["current"] = adjustment["current"].fillna(0.0)
    adjustment["target_prob"] = adjustment["count"] / float(card_n)
    ratio = adjustment["target_prob"] / (adjustment["current"] + smoothing)
    adjustment["factor"] = (
        ratio.replace([np.inf, -np.inf], 1.0)
        .clip(0.0, 1e6)
        .pow(float(np.clip(strength, 0.0, 1.0)))
    )
    out = joint.merge(adjustment[dims + ["factor"]], on=dims, how="left")
    out["factor"] = out["factor"].fillna(1.0)
    out["weight"] = out["weight"] * out["factor"]
    return out.drop(columns=["factor"])


def _apply_censored_projection(
    joint: pd.DataFrame,
    card: SummaryCard,
    dims: List[str],
    table: pd.DataFrame,
    strength: float,
    smoothing: float,
) -> pd.DataFrame:
    min_cell = int(card.policy.get("min_cell", 0))
    if min_cell <= 0:
        return joint
    full_keys = _full_key_frame(card, dims)
    released_keys = table[dims].drop_duplicates()
    missing = full_keys.merge(released_keys.assign(__released__=True), on=dims, how="left")
    missing = missing[missing["__released__"].isna()].drop(columns=["__released__"])
    if missing.empty:
        return joint
    current = joint.groupby(dims, dropna=False)["weight"].sum().reset_index(name="current")
    adjustment = missing.merge(current, on=dims, how="left")
    adjustment["current"] = adjustment["current"].fillna(0.0)
    upper = max(min_cell - 1, 0) / float(max(card.n, 1))
    ratio = np.where(
        adjustment["current"].to_numpy(dtype=float) > upper,
        upper / (adjustment["current"].to_numpy(dtype=float) + smoothing),
        1.0,
    )
    adjustment["factor"] = np.power(
        np.clip(ratio, 0.0, 1.0),
        float(np.clip(strength, 0.0, 1.0)),
    )
    out = joint.merge(adjustment[dims + ["factor"]], on=dims, how="left")
    out["factor"] = out["factor"].fillna(1.0)
    out["weight"] = out["weight"] * out["factor"]
    return out.drop(columns=["factor"])


def run_censored_ipf(
    card: SummaryCard,
    *,
    max_iter: int = 100,
    tol: float = 1e-6,
    smoothing: float = 1e-9,
    max_cells: int = 200_000,
) -> IPFResult:
    """Fit a maximum-entropy joint with suppressed cells as upper bounds."""

    joint_cols = select_joint_columns(card, max_cells=max_cells)
    joint = _full_grid(card, joint_cols=joint_cols)
    constraints = _constraint_tables(card, joint_cols=joint_cols)
    convergence: List[float] = []
    if joint.empty:
        return IPFResult(joint=joint, convergence=[], joint_cols=joint_cols)

    for _ in range(max_iter):
        before_cycle = joint["weight"].to_numpy(copy=True)
        for _, dims, table in constraints:
            if table.empty:
                continue
            joint = _apply_released_projection(
                joint,
                dims,
                table,
                card.n,
                1.0,
                smoothing,
            )
            joint = _apply_censored_projection(
                joint,
                card,
                dims,
                table,
                1.0,
                smoothing,
            )
            total = float(joint["weight"].sum())
            if total > 0.0:
                joint["weight"] = joint["weight"] / total
        change = float(
            np.nanmax(np.abs(joint["weight"].to_numpy() - before_cycle))
        )
        convergence.append(change)
        if change < tol:
            break
    return IPFResult(joint=joint, convergence=convergence, joint_cols=joint_cols)


def run_ipf(
    card: SummaryCard,
    max_iter: int = 100,
    tol: float = 1e-6,
    smoothing: float = 1e-9,
    max_cells: int = 200_000,
    joint_cols: Optional[List[str]] = None,
) -> IPFResult:
    joint_cols = joint_cols or select_joint_columns(card, max_cells=max_cells)
    joint = _full_grid(card, joint_cols=joint_cols)
    constraints = _constraint_tables(card, joint_cols=joint_cols)
    convergence: List[float] = []
    if len(joint) == 0:
        return IPFResult(joint=joint, convergence=[], joint_cols=joint_cols)

    for _ in range(max_iter):
        max_rel_error = 0.0
        for _, dims, table in constraints:
            if len(table) == 0:
                continue
            current = joint.groupby(dims, dropna=False)["weight"].sum().reset_index(name="current")
            adj = table[dims + ["count"]].merge(current, on=dims, how="left")
            adj["current"] = adj["current"].fillna(0.0)
            if adj["count"].sum() <= 0:
                continue
            adj["target_prob"] = adj["count"] / float(card.n)
            adj["factor"] = adj["target_prob"] / (adj["current"] + smoothing)
            adj["factor"] = adj["factor"].replace([np.inf, -np.inf], 1.0).clip(0.0, 1e6)
            before = joint["weight"].to_numpy(copy=True)
            joint = joint.merge(adj[dims + ["factor"]], on=dims, how="left")
            joint["factor"] = joint["factor"].fillna(1.0)
            joint["weight"] = joint["weight"] * joint["factor"]
            joint = joint.drop(columns=["factor"])
            s = joint["weight"].sum()
            if s > 0:
                joint["weight"] = joint["weight"] / s
            rel = np.nanmax(np.abs(joint["weight"].to_numpy() - before))
            max_rel_error = max(max_rel_error, float(rel))
        convergence.append(max_rel_error)
        if max_rel_error < tol:
            break
    return IPFResult(joint=joint, convergence=convergence, joint_cols=joint_cols)


def sample_from_joint(
    joint: pd.DataFrame,
    n: int,
    seed: int = 0,
    weight_col: str = "weight",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    probs = joint[weight_col].to_numpy(dtype=float)
    probs = np.maximum(probs, 0)
    if probs.sum() <= 0:
        probs = np.ones_like(probs) / len(probs)
    else:
        probs = probs / probs.sum()
    idx = rng.choice(len(joint), size=n, replace=True, p=probs)
    return joint.iloc[idx].drop(columns=[weight_col], errors="ignore").reset_index(drop=True)
