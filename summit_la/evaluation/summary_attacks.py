"""Direct Summary Card membership attack; never consumes synthetic records.

Bauer & Bindschaedler (ACSAC 2020), Section 4.4, Gaussian likelihood ratio
and query plausibility filter. This is an additive-query adaptation, not the
authors' code. Exact bootstrap moments replace Monte Carlo parameter fitting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtr

from summit_la.summary.card import SummaryCard

QUERY_FILTER = 0.1


@dataclass(frozen=True)
class Query:
    name: str
    conditions: tuple[tuple[str, str], ...]
    kind: str
    feature: str | None
    released: float


class ReleasedQueries:
    """Only additive statistics recoverable from the public Card JSON.

    Unpublished/suppressed cells are ignored, NOT filled with zero. Numeric
    quantiles, extrema, and private evaluation reports are not attack inputs.
    """

    def __init__(self, card: SummaryCard):
        self.card = card
        self.queries = []
        for name, table in sorted(card.tables.items()):
            for i, row in enumerate(table.counts):
                conditions = tuple((dim, str(row[dim])) for dim in table.dims)
                self.queries.append(
                    Query(f"{name}:{i}", conditions, "count", None, float(row["count"]))
                )
        for i, row in enumerate(card.numeric_moments):
            dims = [dim for dim in row.get("group_dims", "").split("|") if dim]
            conditions = tuple((dim, str(row[dim])) for dim in dims)
            n = int(row["n_observed"])
            mean, std = float(row["mean"]), float(row["std"])
            values = {
                "observed": n,
                "sum": n * mean,
                "sum_squares": (n - 1) * std**2 + n * mean**2,
            }
            for kind, value in values.items():
                self.queries.append(
                    Query(
                        f"numeric:{i}:{kind}", conditions, kind, row["feature"], value
                    )
                )
        self.observed = np.array([q.released for q in self.queries], dtype=float)
        if not len(self.queries) or not np.isfinite(self.observed).all():
            raise ValueError("Empty or non-finite released queries")

    def transform(self, frame):
        categorical = {}
        for col in [self.card.target_col, *self.card.categorical_cols]:
            values = frame[col].astype(str).to_numpy()
            levels = self.card.categorical_levels.get(col, [])
            other = self.card.policy.get("other_label", "__OTHER__")
            if other in levels:
                values = np.where(np.isin(values, levels), values, other)
            categorical[col] = values
        numeric = {
            col: pd.to_numeric(frame[col], errors="coerce").to_numpy(float)
            for col in self.card.numeric_cols
        }
        matrix = np.empty((len(frame), len(self.queries)), dtype=float)
        for j, query in enumerate(self.queries):
            mask = np.ones(len(frame), dtype=bool)
            for col, value in query.conditions:
                mask &= categorical[col] == value
            if query.kind == "count":
                matrix[:, j] = mask
            else:
                x = numeric[query.feature]
                mask &= np.isfinite(x)
                if query.kind == "observed":
                    matrix[:, j] = mask
                else:
                    x = np.where(mask, x, 0.0)
                    matrix[:, j] = x if query.kind == "sum" else x**2
        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite query contributions")
        return matrix


def gaussian_log_ratio(observed, mean, variance, target, n):
    """Exact moments of OUT=sum(n iid rows), IN=target+sum(n-1 iid rows).

    The Gaussian density and independence assumptions are approximations;
    the returned sum is a composite score, not a calibrated posterior.
    """
    if n < 2 or np.any(np.asarray(variance) <= 0):
        raise ValueError("Positive reference variance and n>=2 required")
    out_mean, out_var = n * mean, n * variance
    in_mean, in_var = (n - 1) * mean + target, (n - 1) * variance
    z_out = (observed - out_mean) / np.sqrt(out_var)
    z_in = (observed - in_mean) / np.sqrt(in_var)
    ratio = 0.5 * (np.log(out_var / in_var) + z_out**2 - z_in**2)
    return ratio, z_out, z_in


class AggregateLikelihoodAttack:
    """Fit on public Card + independent reference; no membership-label fitting."""

    def __init__(self, card, reference, query_filter=QUERY_FILTER):
        if not 0 <= query_filter < 0.5:
            raise ValueError("Query filter must lie in [0, .5)")
        self.queries = ReleasedQueries(card)
        ref = self.queries.transform(reference)
        mean, variance = ref.mean(axis=0), ref.var(axis=0, ddof=0)
        # A constant empirical reference gives no defensible Gaussian scale.
        self.valid = variance > 1e-12 * np.maximum(1.0, mean**2)
        self.mean, self.variance = mean[self.valid], variance[self.valid]
        self.observed = self.queries.observed[self.valid]
        self.n = card.n
        self.query_filter = query_filter

    def score(self, candidates):
        target = self.queries.transform(candidates)[:, self.valid]
        ratios, z_out, z_in = gaussian_log_ratio(
            self.observed, self.mean, self.variance, target, self.n
        )
        out_cdf, in_cdf = ndtr(z_out), ndtr(z_in)
        p = self.query_filter
        plausible = ((p <= out_cdf) & (out_cdf <= 1 - p)) | (
            (p <= in_cdf) & (in_cdf <= 1 - p)
        )
        scores = np.where(plausible, ratios, 0).sum(axis=1)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite aggregate likelihood score")
        return scores, plausible.sum(axis=1)
