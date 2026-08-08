from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from summit_la.summary.card import SummaryCard


COUNT_HINTS = [
    "click",
    "count",
    "events",
    "days",
    "diversity",
    "missing",
    "assessments_due",
    "submitted",
    "absences",
    "failures",
]
SCORE_HINTS = ["score", "grade", "G1", "G2", "weighted_score", "mean_score"]
RATE_HINTS = ["rate", "ratio", "proportion"]


def _feature_type(feature: str, row: Dict[str, Any]) -> str:
    f = feature.lower()
    if any(h.lower() in f for h in RATE_HINTS):
        return "rate"
    if any(h.lower() in f for h in SCORE_HINTS):
        return "score"
    if any(h.lower() in f for h in COUNT_HINTS):
        return "count"
    return "continuous"


def _sample_value(rng: np.random.Generator, moment: Dict[str, Any], feature: str) -> float:
    mean = moment.get("mean", np.nan)
    std = moment.get("std", 0.0)
    min_v = moment.get("min", np.nan)
    max_v = moment.get("max", np.nan)
    if pd.isna(mean):
        return np.nan
    std = 0.0 if pd.isna(std) else float(std)
    mean = float(mean)
    ftype = _feature_type(feature, moment)

    if ftype == "rate":
        # Moment-matched beta if possible; otherwise clipped normal.
        m = np.clip(mean, 1e-4, 1 - 1e-4)
        v = max(std**2, 1e-6)
        common = m * (1 - m) / v - 1
        if common > 0:
            a = max(m * common, 1e-3)
            b = max((1 - m) * common, 1e-3)
            return float(rng.beta(a, b))
        return float(np.clip(rng.normal(mean, std), 0, 1))

    if ftype == "count":
        if mean <= 0:
            val = 0.0
        elif std > mean and std > 0:
            # Negative binomial with mean/variance.
            var = std**2
            p = np.clip(mean / var, 1e-4, 0.999)
            r = max(mean * p / (1 - p), 1e-3)
            val = rng.negative_binomial(r, p)
        else:
            val = rng.poisson(max(mean, 0))
        if not pd.isna(min_v):
            val = max(val, min_v)
        if not pd.isna(max_v):
            val = min(val, max_v)
        return float(np.round(val))

    if ftype == "score":
        # Scores are bounded in most educational datasets. Use observed min/max where possible.
        low = 0.0 if pd.isna(min_v) else float(min_v)
        high = 100.0 if pd.isna(max_v) or max_v > 100 else float(max_v)
        if high <= 20 and feature in {"G1", "G2", "G3"}:
            high = 20.0
        val = rng.normal(mean, std if std > 0 else 1e-6)
        return float(np.clip(val, low, high))

    val = rng.normal(mean, std if std > 0 else 1e-6)
    if not pd.isna(min_v):
        val = max(val, float(min_v))
    if not pd.isna(max_v):
        val = min(val, float(max_v))
    return float(val)


def _sample_values(rng: np.random.Generator, moment: Dict[str, Any], feature: str, size: int) -> np.ndarray:
    mean = moment.get("mean", np.nan)
    std = moment.get("std", 0.0)
    min_v = moment.get("min", np.nan)
    max_v = moment.get("max", np.nan)
    if pd.isna(mean) or size <= 0:
        return np.full(size, np.nan)
    std = 0.0 if pd.isna(std) else float(std)
    mean = float(mean)
    ftype = _feature_type(feature, moment)
    if ftype == "rate":
        m = np.clip(mean, 1e-4, 1 - 1e-4)
        v = max(std**2, 1e-6)
        common = m * (1 - m) / v - 1
        if common > 0:
            a = max(m * common, 1e-3)
            b = max((1 - m) * common, 1e-3)
            vals = rng.beta(a, b, size=size)
        else:
            vals = rng.normal(mean, std if std > 0 else 1e-6, size=size)
        return np.clip(vals, 0, 1).astype(float)
    if ftype == "count":
        if mean <= 0:
            vals = np.zeros(size)
        elif std > mean and std > 0:
            var = std**2
            p = np.clip(mean / var, 1e-4, 0.999)
            r = max(mean * p / (1 - p), 1e-3)
            vals = rng.negative_binomial(r, p, size=size)
        else:
            vals = rng.poisson(max(mean, 0), size=size)
        if not pd.isna(min_v):
            vals = np.maximum(vals, float(min_v))
        if not pd.isna(max_v):
            vals = np.minimum(vals, float(max_v))
        return np.round(vals).astype(float)
    vals = rng.normal(mean, std if std > 0 else 1e-6, size=size)
    if ftype == "score":
        low = 0.0 if pd.isna(min_v) else float(min_v)
        high = 100.0 if pd.isna(max_v) or max_v > 100 else float(max_v)
        if high <= 20 and feature in {"G1", "G2", "G3"}:
            high = 20.0
        vals = np.clip(vals, low, high)
    else:
        if not pd.isna(min_v):
            vals = np.maximum(vals, float(min_v))
        if not pd.isna(max_v):
            vals = np.minimum(vals, float(max_v))
    return vals.astype(float)


class ConditionalMomentSampler:
    def __init__(self, card: SummaryCard, seed: int = 0, hierarchy_mode: str = "full"):
        self.card = card
        self.rng = np.random.default_rng(seed)
        self.hierarchy_mode = hierarchy_mode
        self.moments = pd.DataFrame(card.numeric_moments)
        self.index: Dict[Tuple[str, str, Tuple[Any, ...]], Dict[str, Any]] = {}
        if len(self.moments):
            for _, row in self.moments.iterrows():
                if row.get("group_dims") == "GLOBAL_CORRELATION":
                    continue
                dims = str(row.get("group_dims", ""))
                group_cols = [] if dims == "" else dims.split("|")
                key_vals = tuple(row.get(c) for c in group_cols)
                feature = row.get("feature")
                self.index[(str(feature), dims, key_vals)] = row.to_dict()
        self.hierarchy = self._build_hierarchy()

    def _build_hierarchy(self) -> List[List[str]]:
        target = self.card.target_col
        if self.hierarchy_mode == "global":
            return [[]]
        if self.hierarchy_mode == "target":
            return [[target], []]

        h: List[List[str]] = []
        if self.hierarchy_mode == "protected_target":
            for col in self.card.protected_cols:
                h.append([col, target])
            h.append([target])
            h.append([])
            return h
        if self.hierarchy_mode != "full":
            raise ValueError("hierarchy_mode must be one of: global, target, protected_target, full")
        for a, b in self.card.intersectional_pairs:
            h.append([a, b, target])
        for col in self.card.protected_cols:
            h.append([col, target])
        h.append([target])
        h.append([])
        return h

    def _lookup(self, row: pd.Series, feature: str) -> Dict[str, Any] | None:
        for dims in self.hierarchy:
            dims_str = "|".join(dims)
            try:
                key_vals = tuple(row[c] for c in dims)
            except KeyError:
                continue
            key = (feature, dims_str, key_vals)
            if key in self.index:
                return self.index[key]
        return None

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        n = len(out)
        for feature in self.card.numeric_cols:
            values = np.full(n, np.nan, dtype=float)
            assigned = np.zeros(n, dtype=bool)
            # Assign using the most specific available hierarchy first.
            for dims in self.hierarchy:
                dims_str = "|".join(dims)
                if dims and not all(d in out.columns for d in dims):
                    continue
                if assigned.all():
                    break
                if dims:
                    grouped = out.loc[~assigned].groupby(dims, dropna=False).indices
                    # groupby indices are positional within the filtered frame, so map them back.
                    filtered_index = out.index[~assigned].to_numpy()
                    for _, rel_idx in grouped.items():
                        abs_idx = filtered_index[np.asarray(rel_idx, dtype=int)]
                        row0 = out.iloc[int(abs_idx[0])]
                        key_vals = tuple(row0[d] for d in dims)
                        moment = self.index.get((feature, dims_str, key_vals))
                        if moment is None:
                            continue
                        vals = _sample_values(self.rng, moment, feature, size=len(abs_idx))
                        miss_rate = float(moment.get("missing_rate", 0.0) or 0.0)
                        if miss_rate > 0:
                            vals[self.rng.random(len(abs_idx)) < miss_rate] = np.nan
                        values[abs_idx] = vals
                        assigned[abs_idx] = True
                else:
                    moment = self.index.get((feature, "", tuple()))
                    if moment is None:
                        continue
                    abs_idx = np.where(~assigned)[0]
                    vals = _sample_values(self.rng, moment, feature, size=len(abs_idx))
                    miss_rate = float(moment.get("missing_rate", 0.0) or 0.0)
                    if miss_rate > 0:
                        vals[self.rng.random(len(abs_idx)) < miss_rate] = np.nan
                    values[abs_idx] = vals
                    assigned[abs_idx] = True
            out[feature] = values
        return out
