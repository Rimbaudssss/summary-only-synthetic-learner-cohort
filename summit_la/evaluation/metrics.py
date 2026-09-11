from __future__ import annotations

from numbers import Number
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau

from summit_la.config import DatasetSpec
from summit_la.summary.card import SummaryCard
from summit_la.summary.disclosure import count_table
from summit_la.evaluation.modeling import expected_calibration_error


def total_variation_from_counts(a: pd.Series, b: pd.Series) -> float:
    idx = sorted(set(a.index).union(set(b.index)))
    pa = a.reindex(idx, fill_value=0).astype(float)
    pb = b.reindex(idx, fill_value=0).astype(float)
    if pa.sum() > 0:
        pa = pa / pa.sum()
    if pb.sum() > 0:
        pb = pb / pb.sum()
    return float(0.5 * np.abs(pa - pb).sum())


def summary_fidelity(syn: pd.DataFrame, card: SummaryCard) -> List[Dict[str, Any]]:
    """Measure agreement on cells that the card actually released.

    Suppressed and otherwise-unreleased keys have no published reference count,
    so they cannot validly be interpreted as zero.  They are excluded from the
    error calculation rather than introduced by an outer join.
    """
    rows: List[Dict[str, Any]] = []
    for name, dims, released, report in card.iter_tables():
        if released.empty:
            continue
        syn_tbl = count_table(syn, dims)
        merged = released.merge(syn_tbl, on=dims, how="left", suffixes=("_summary", "_syn"))
        merged["count_syn"] = merged["count_syn"].fillna(0)
        denom = max(card.n, 1)
        absolute_error = np.abs(merged["count_summary"] - merged["count_syn"])
        l1 = float(absolute_error.sum() / denom)
        mae = float(absolute_error.mean())
        max_abs = float(absolute_error.max())
        reference_mass = float(merged["count_summary"].sum())
        synthetic_mass = float(merged["count_syn"].sum())
        rows.append(
            {
                "table": name,
                "dims": "|".join(dims),
                "n_dims": len(dims),
                "comparison_scope": "released_cells_only",
                "released_cell_normalized_l1": l1,
                "released_cell_mae": mae,
                "released_cell_max_abs_error": max_abs,
                # Backwards-compatible aliases used by the plotting code. Their
                # semantics are now explicitly released-cell-only.
                "normalized_l1": l1,
                "cell_mae": mae,
                "max_abs_error": max_abs,
                "released_cells": int(len(released)),
                "released_reference_mass": reference_mass,
                "released_reference_mass_rate": float(reference_mass / denom),
                "synthetic_mass_on_released_keys": synthetic_mass,
                "synthetic_mass_on_released_keys_rate": float(synthetic_mass / max(len(syn), 1)),
            }
        )
    return rows


def _is_missing_scalar(value: Any) -> bool:
    if value is None:
        return True
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(missing) if isinstance(missing, (bool, np.bool_)) else False


def _canonical_group_value(value: Any, *, numeric: bool = False) -> tuple[str, Any]:
    """Canonicalize scalar group keys without stringifying integer labels to ``0.0``.

    Categorical columns are stored as strings by the card builder and retain exact
    string identity. Numeric keys (notably the target) normalize integral floats,
    NumPy scalars, and numeric strings to the same representation.
    """
    if _is_missing_scalar(value):
        return ("missing", None)
    if isinstance(value, np.generic):
        value = value.item()
    if numeric or isinstance(value, Number):
        try:
            number = float(value)
        except (TypeError, ValueError):
            pass
        else:
            if np.isfinite(number):
                if number.is_integer():
                    return ("number", int(number))
                return ("number", format(number, ".17g"))
    return ("string", str(value))


def _absolute_error(value: Any, reference: Any) -> float:
    try:
        value_float = float(value)
        reference_float = float(reference)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(value_float) or not np.isfinite(reference_float):
        return np.nan
    return float(abs(value_float - reference_float))


def numeric_moment_fidelity(syn: pd.DataFrame, card: SummaryCard) -> List[Dict[str, Any]]:
    if not card.numeric_moments:
        return []
    rows: List[Dict[str, Any]] = []
    # Iterate over the original records. Constructing a mixed DataFrame and then
    # using iterrows coerces integer target keys to floats (0 -> 0.0), which made
    # every conditional row miss when compared through strings.
    for moment in card.numeric_moments:
        m = dict(moment)
        if str(m.get("group_dims", "")) == "GLOBAL_CORRELATION":
            continue
        feature = m.get("feature")
        if feature not in syn.columns:
            continue
        dims = [] if str(m.get("group_dims", "")) == "" else str(m.get("group_dims", "")).split("|")
        sub = syn
        missing_dims: List[str] = []
        for d in dims:
            if d not in sub.columns or d not in m:
                missing_dims.append(d)
                continue
            reference_key = _canonical_group_value(m[d], numeric=d == card.target_col)
            # Compare inside the mapper. Comparing a Series of tuple keys with a
            # tuple scalar lets pandas/NumPy interpret the tuple as a length-two
            # array, which raises a broadcasting error once an earlier dimension
            # has already reduced ``sub`` to zero rows.
            key_mask = sub[d].map(
                lambda value: _canonical_group_value(value, numeric=d == card.target_col) == reference_key
            ).astype(bool)
            sub = sub.loc[key_mask]
        if missing_dims:
            # Do not report errors computed over a partially filtered population.
            sub = syn.iloc[0:0]
        x = pd.to_numeric(sub[feature], errors="coerce")
        obs = x.dropna()
        mean_syn = float(obs.mean()) if len(obs) else np.nan
        std_syn = float(obs.std(ddof=1)) if len(obs) > 1 else (0.0 if len(obs) == 1 else np.nan)
        missing_rate_syn = float(x.isna().mean()) if len(sub) else np.nan
        scale = float(m.get("std", 0.0) or 0.0)
        if not np.isfinite(scale) or scale <= 1e-9:
            scale = 1.0
        mean_error = _absolute_error(mean_syn, m.get("mean", np.nan))
        row: Dict[str, Any] = {
            "feature": feature,
            "group_dims": m.get("group_dims", ""),
            "comparison_scope": "released_numeric_moment",
            "evaluation_status": "missing_group_dimension" if missing_dims else ("empty_synthetic_group" if len(sub) == 0 else "evaluated"),
            "mean_abs_error": mean_error,
            "mean_scaled_error": float(mean_error / scale) if np.isfinite(mean_error) else np.nan,
            "std_abs_error": _absolute_error(std_syn, m.get("std", np.nan)),
            "missing_rate_error": _absolute_error(missing_rate_syn, m.get("missing_rate", np.nan)),
            "reference_group_n": m.get("n", np.nan),
            "reference_observed_n": m.get("n_observed", np.nan),
            "synthetic_group_n": int(len(sub)),
            "synthetic_observed_n": int(len(obs)),
        }
        for d in dims:
            row[d] = m.get(d)
        rows.append(row)
    return rows


def _group_risk(df: pd.DataFrame, group_cols: List[str], target_col: str) -> pd.DataFrame:
    if not group_cols:
        return pd.DataFrame()
    g = df.groupby(group_cols, dropna=False)[target_col].agg(["mean", "count"]).reset_index()
    g = g.rename(columns={"mean": "risk", "count": "n"})
    return g


def dashboard_fidelity(
    real: pd.DataFrame,
    syn: pd.DataFrame,
    spec: DatasetSpec,
    min_group_n: int = 10,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    group_defs: List[Tuple[str, List[str]]] = [(c, [c]) for c in spec.protected_cols if c in real.columns]
    group_defs += [(f"{a}::{b}", [a, b]) for a, b in spec.intersectional_pairs if a in real.columns and b in real.columns]
    for name, cols in group_defs:
        rr = _group_risk(real, cols, spec.target_col)
        ss = _group_risk(syn, cols, spec.target_col)
        if rr.empty or ss.empty:
            continue
        rr = rr[rr["n"] >= min_group_n].copy()
        merged = rr.merge(ss, on=cols, how="left", suffixes=("_real", "_syn"))
        merged["risk_syn"] = merged["risk_syn"].fillna(syn[spec.target_col].mean())
        mae = float(np.abs(merged["risk_real"] - merged["risk_syn"]).mean())
        max_error = float(np.abs(merged["risk_real"] - merged["risk_syn"]).max())
        if len(merged) > 1:
            rho = spearmanr(merged["risk_real"], merged["risk_syn"], nan_policy="omit").correlation
            tau = kendalltau(merged["risk_real"], merged["risk_syn"], nan_policy="omit").correlation
        else:
            rho, tau = np.nan, np.nan
        real_top = set(merged.sort_values("risk_real", ascending=False).head(top_k).index)
        syn_top = set(merged.sort_values("risk_syn", ascending=False).head(top_k).index)
        overlap = len(real_top & syn_top) / max(1, min(top_k, len(merged)))
        rows.append(
            {
                "grouping": name,
                "n_groups": int(len(merged)),
                "risk_mae": mae,
                "risk_max_error": max_error,
                "risk_spearman": float(rho) if rho is not None else np.nan,
                "risk_kendall": float(tau) if tau is not None else np.nan,
                "top_group_overlap": float(overlap),
            }
        )
    return rows


def fairness_by_group(
    test_df: pd.DataFrame,
    y_score: np.ndarray,
    spec: DatasetSpec,
    group_cols: List[str],
    threshold: float = 0.5,
    min_group_n: int = 10,
) -> pd.DataFrame:
    y_true = test_df[spec.target_col].astype(int).values
    y_pred = (y_score >= threshold).astype(int)
    frame = test_df[group_cols].copy()
    frame["y_true"] = y_true
    frame["y_pred"] = y_pred
    frame["y_score"] = y_score
    rows = []
    for key, g in frame.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        if len(g) < min_group_n:
            continue
        yt = g["y_true"].values
        yp = g["y_pred"].values
        ys = g["y_score"].values
        pos = yt == 1
        neg = yt == 0
        fnr = float(((yp == 0) & pos).sum() / max(pos.sum(), 1))
        tpr = float(((yp == 1) & pos).sum() / max(pos.sum(), 1))
        fpr = float(((yp == 1) & neg).sum() / max(neg.sum(), 1))
        recall = tpr
        ece = expected_calibration_error(yt, ys) if len(np.unique(yt)) > 1 else np.nan
        row = {c: v for c, v in zip(group_cols, key)}
        row.update({"n": int(len(g)), "fnr": fnr, "tpr": tpr, "fpr": fpr, "recall": recall, "ece": ece})
        rows.append(row)
    return pd.DataFrame(rows)


def fairness_summary_and_fidelity(
    test_df: pd.DataFrame,
    y_score: np.ndarray,
    real_y_score: np.ndarray | None,
    spec: DatasetSpec,
    min_group_n: int = 10,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    group_defs: List[Tuple[str, List[str]]] = [(c, [c]) for c in spec.protected_cols if c in test_df.columns]
    group_defs += [(f"{a}::{b}", [a, b]) for a, b in spec.intersectional_pairs if a in test_df.columns and b in test_df.columns]
    for name, cols in group_defs:
        syn_f = fairness_by_group(test_df, y_score, spec, cols, min_group_n=min_group_n)
        if syn_f.empty:
            continue
        row: Dict[str, Any] = {
            "grouping": name,
            "n_groups": int(len(syn_f)),
            "fnr_gap": float(syn_f["fnr"].max() - syn_f["fnr"].min()),
            "tpr_gap": float(syn_f["tpr"].max() - syn_f["tpr"].min()),
            "fpr_gap": float(syn_f["fpr"].max() - syn_f["fpr"].min()),
            "worst_group_recall": float(syn_f["recall"].min()),
            "group_ece_mean": float(syn_f["ece"].mean()),
        }
        if real_y_score is not None:
            real_f = fairness_by_group(test_df, real_y_score, spec, cols, min_group_n=min_group_n)
            merged = real_f.merge(syn_f, on=cols, suffixes=("_real", "_syn"))
            if not merged.empty:
                row["fnr_gap_error"] = float(abs((merged["fnr_syn"].max() - merged["fnr_syn"].min()) - (merged["fnr_real"].max() - merged["fnr_real"].min())))
                row["tpr_gap_error"] = float(abs((merged["tpr_syn"].max() - merged["tpr_syn"].min()) - (merged["tpr_real"].max() - merged["tpr_real"].min())))
                row["worst_group_recall_error"] = float(abs(merged["recall_syn"].min() - merged["recall_real"].min()))
                if len(merged) > 1:
                    row["fnr_rank_spearman"] = float(spearmanr(merged["fnr_real"], merged["fnr_syn"], nan_policy="omit").correlation)
                    real_top = set(merged.sort_values("fnr_real", ascending=False).head(top_k).index)
                    syn_top = set(merged.sort_values("fnr_syn", ascending=False).head(top_k).index)
                    row["high_fnr_overlap"] = float(len(real_top & syn_top) / max(1, min(top_k, len(merged))))
        rows.append(row)
    return rows


def disclosure_metrics(
    train: pd.DataFrame,
    syn: pd.DataFrame,
    card: SummaryCard,
    spec: DatasetSpec,
    min_cell: int = 10,
) -> Dict[str, Any]:
    # Freshly built cards carry evaluator-only aggregate diagnostics containing
    # pre-suppression minima. These minima are deliberately omitted from
    # serialized/public cards; loaded cards fall back to public diagnostics.
    report_records = getattr(card, "_evaluation_release_report", card.release_report)
    reports = pd.DataFrame(report_records)

    def _numeric_report_column(name: str) -> pd.Series:
        if reports.empty or name not in reports.columns:
            return pd.Series(dtype=float)
        return pd.to_numeric(reports[name], errors="coerce")

    released_min = _numeric_report_column("min_cell_released").replace(0, np.nan)
    raw_min = _numeric_report_column("min_cell_raw").replace(0, np.nan)
    suppression_rates = _numeric_report_column("suppression_rate")
    small_cell_rates = _numeric_report_column("small_cell_rate")
    suppressed_cells = _numeric_report_column("suppressed_cells")
    out: Dict[str, Any] = {
        "released_min_cell": float(released_min.min()) if not released_min.empty else np.nan,
        "raw_min_cell_before_suppression": float(raw_min.min()) if not raw_min.empty else np.nan,
        "mean_suppression_rate": float(suppression_rates.mean()) if not suppression_rates.empty else 0.0,
        "max_small_cell_rate": float(small_cell_rates.max()) if not small_cell_rates.empty else 0.0,
        "total_suppressed_cells": int(suppressed_cells.sum()) if not suppressed_cells.empty else 0,
    }

    if not reports.empty and "release_type" in reports.columns:
        numeric_reports = reports.loc[reports["release_type"].eq("numeric_moment")].copy()
    else:
        numeric_reports = pd.DataFrame()
    numeric_total = pd.to_numeric(numeric_reports.get("total_cells", pd.Series(dtype=float)), errors="coerce").sum()
    numeric_released = pd.to_numeric(numeric_reports.get("released_cells", pd.Series(dtype=float)), errors="coerce").sum()
    numeric_suppressed = pd.to_numeric(numeric_reports.get("suppressed_cells", pd.Series(dtype=float)), errors="coerce").sum()
    numeric_released_min = pd.to_numeric(
        numeric_reports.get("min_cell_released", pd.Series(dtype=float)), errors="coerce"
    ).replace(0, np.nan)
    numeric_raw_min = pd.to_numeric(
        numeric_reports.get("min_cell_raw", pd.Series(dtype=float)), errors="coerce"
    ).replace(0, np.nan)
    out.update(
        {
            "numeric_moment_report_count": int(len(numeric_reports)),
            "numeric_total_moments": int(numeric_total),
            "numeric_released_moments": int(numeric_released),
            "numeric_suppressed_moments": int(numeric_suppressed),
            "numeric_moment_suppression_rate": float(numeric_suppressed / numeric_total) if numeric_total else 0.0,
            "numeric_released_min_observed": float(numeric_released_min.min()) if not numeric_released_min.empty else np.nan,
            "numeric_raw_min_observed_before_suppression": float(numeric_raw_min.min()) if not numeric_raw_min.empty else np.nan,
        }
    )
    combo_cols = [c for c in spec.protected_cols if c in train.columns][:4] + [spec.target_col]
    if combo_cols:
        raw_counts = count_table(train, combo_cols)
        raw_counts["is_small"] = raw_counts["count"] < min_cell
        syn_combo = count_table(syn, combo_cols)
        merged = syn_combo.merge(raw_counts[combo_cols + ["count", "is_small"]], on=combo_cols, how="left", suffixes=("_syn", "_raw"))
        merged["is_small"] = merged["is_small"].where(merged["is_small"].notna(), True).astype(bool)
        merged["count_syn"] = merged["count_syn"].fillna(0)
        rare_records = merged.loc[merged["is_small"], "count_syn"].sum()
        out["rare_combination_exposure_rate"] = float(rare_records / max(len(syn), 1))
        out["unsupported_combination_rate"] = float(merged["count_raw"].isna().mul(merged["count_syn"]).sum() / max(len(syn), 1))
        out["protected_profile_distinct_ratio"] = float(len(syn_combo) / max(len(syn), 1))
    else:
        out["rare_combination_exposure_rate"] = np.nan
        out["unsupported_combination_rate"] = np.nan
        out["protected_profile_distinct_ratio"] = np.nan
    return out


def aggregate_records(records: List[Dict[str, Any]], extra: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [dict(extra, **r) for r in records]
