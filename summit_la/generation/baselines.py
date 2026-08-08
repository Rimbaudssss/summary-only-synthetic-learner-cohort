from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from summit_la.generation.ipf import run_ipf, sample_from_joint
from summit_la.generation.numeric import ConditionalMomentSampler
from summit_la.summary.card import SummaryCard


def _sample_from_count_table(
    table: pd.DataFrame,
    cols: List[str],
    n: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    if table.empty:
        return pd.DataFrame({c: [] for c in cols})
    probs = table["count"].to_numpy(dtype=float)
    probs = np.maximum(probs, 0)
    probs = probs / probs.sum() if probs.sum() > 0 else np.ones_like(probs) / len(probs)
    idx = rng.choice(len(table), size=n, replace=True, p=probs)
    return table.iloc[idx][cols].reset_index(drop=True)


def _table_for(card: SummaryCard, name: str) -> pd.DataFrame:
    if name not in card.tables:
        return pd.DataFrame()
    return card.get_table(name)


def _sample_col_conditioned_on_target(
    card: SummaryCard,
    col: str,
    target_values: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    cond_tbl = _table_for(card, f"group_outcome::{col}")
    n = len(target_values)
    out = np.empty(n, dtype=object)
    if cond_tbl.empty or card.target_col not in cond_tbl.columns:
        marg = _table_for(card, f"marginal::{col}")
        if marg.empty:
            levels = card.categorical_levels.get(col, ["__MISSING__"])
            return rng.choice(levels, size=n).astype(object)
        return _sample_from_count_table(marg, [col], n, rng)[col].astype(object).values
    marg = _table_for(card, f"marginal::{col}")
    for y in np.unique(target_values.astype(int)):
        mask = target_values.astype(int) == int(y)
        sub = cond_tbl[cond_tbl[card.target_col].astype(int) == int(y)]
        if sub.empty:
            sub = marg
        sampled = _sample_from_count_table(sub, [col], int(mask.sum()), rng)[col].astype(object).values
        out[mask] = sampled
    return out


class BaseGenerator:
    name = "base"

    def __init__(self, card: SummaryCard, seed: int = 0):
        self.card = card
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def generate(self, n: Optional[int] = None) -> pd.DataFrame:
        raise NotImplementedError

    def _add_id(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out.insert(0, "synthetic_id", [f"SYN_{self.name}_{self.seed}_{i:07d}" for i in range(len(out))])
        return out

    def _add_numeric(self, df: pd.DataFrame, hierarchy_mode: str = "full") -> pd.DataFrame:
        sampler = ConditionalMomentSampler(self.card, seed=self.seed + 101, hierarchy_mode=hierarchy_mode)
        return sampler.generate(df)


class OutcomeOnlySampler(BaseGenerator):
    name = "outcome_only"

    def generate(self, n: Optional[int] = None) -> pd.DataFrame:
        n = int(n or self.card.n)
        target_tbl = _table_for(self.card, "target")
        out = _sample_from_count_table(target_tbl, [self.card.target_col], n, self.rng)
        # Features are sampled globally and independently, so target is the only task-aware structure.
        for col in self.card.categorical_cols:
            tbl = _table_for(self.card, f"marginal::{col}")
            if tbl.empty:
                vals = self.card.categorical_levels[col]
                out[col] = self.rng.choice(vals, size=n) if vals else "__MISSING__"
            else:
                out[col] = _sample_from_count_table(tbl, [col], n, self.rng)[col].values
        out = self._add_numeric(out, hierarchy_mode="global")
        return self._add_id(out)


class IndependentMarginalSampler(BaseGenerator):
    name = "independent"

    def generate(self, n: Optional[int] = None) -> pd.DataFrame:
        n = int(n or self.card.n)
        out = pd.DataFrame(index=np.arange(n))
        for col in self.card.categorical_cols + [self.card.target_col]:
            tbl_name = "target" if col == self.card.target_col else f"marginal::{col}"
            tbl = _table_for(self.card, tbl_name)
            if tbl.empty:
                levels = [0, 1] if col == self.card.target_col else self.card.categorical_levels[col]
                out[col] = self.rng.choice(levels, size=n)
            else:
                out[col] = _sample_from_count_table(tbl, [col], n, self.rng)[col].values
        out[self.card.target_col] = out[self.card.target_col].astype(int)
        out = self._add_numeric(out, hierarchy_mode="global")
        return self._add_id(out)


class OutcomeConditionedSampler(BaseGenerator):
    name = "outcome_conditioned"

    def generate(self, n: Optional[int] = None) -> pd.DataFrame:
        n = int(n or self.card.n)
        target_tbl = _table_for(self.card, "target")
        out = _sample_from_count_table(target_tbl, [self.card.target_col], n, self.rng)
        out[self.card.target_col] = out[self.card.target_col].astype(int)
        y = out[self.card.target_col].values.astype(int)
        for col in self.card.categorical_cols:
            out[col] = _sample_col_conditioned_on_target(self.card, col, y, self.rng)
        out = self._add_numeric(out, hierarchy_mode="target")
        return self._add_id(out)


class GroupOutcomeStratifiedSampler(BaseGenerator):
    name = "group_outcome"

    def __init__(self, card: SummaryCard, seed: int = 0, group_col: Optional[str] = None):
        super().__init__(card, seed)
        self.group_col = group_col or (card.protected_cols[0] if card.protected_cols else card.categorical_cols[0])

    def generate(self, n: Optional[int] = None) -> pd.DataFrame:
        n = int(n or self.card.n)
        tbl = _table_for(self.card, f"group_outcome::{self.group_col}")
        if tbl.empty:
            return OutcomeConditionedSampler(self.card, self.seed).generate(n)
        out = _sample_from_count_table(tbl, [self.group_col, self.card.target_col], n, self.rng)
        out[self.card.target_col] = out[self.card.target_col].astype(int)
        y = out[self.card.target_col].values.astype(int)
        for col in self.card.categorical_cols:
            if col == self.group_col:
                continue
            out[col] = _sample_col_conditioned_on_target(self.card, col, y, self.rng)
        out = self._add_numeric(out, hierarchy_mode="protected_target")
        return self._add_id(out)


class IPFSampler(BaseGenerator):
    name = "ipf"

    def generate(self, n: Optional[int] = None) -> pd.DataFrame:
        n = int(n or self.card.n)
        result = run_ipf(self.card, max_iter=100)
        out = sample_from_joint(result.joint, n=n, seed=self.seed)
        out[self.card.target_col] = out[self.card.target_col].astype(int)
        self._fill_non_joint_categoricals(out, result.joint_cols)
        out = self._add_numeric(out, hierarchy_mode="global")
        return self._add_id(out)

    def _fill_non_joint_categoricals(self, out: pd.DataFrame, joint_cols: List[str]) -> None:
        missing_cols = [c for c in self.card.categorical_cols if c not in out.columns]
        y = out[self.card.target_col].values.astype(int)
        for col in missing_cols:
            out[col] = _sample_col_conditioned_on_target(self.card, col, y, self.rng)


class IPFMomentsSampler(IPFSampler):
    name = "ipf_moments"

    def generate(self, n: Optional[int] = None) -> pd.DataFrame:
        n = int(n or self.card.n)
        result = run_ipf(self.card, max_iter=100)
        out = sample_from_joint(result.joint, n=n, seed=self.seed)
        out[self.card.target_col] = out[self.card.target_col].astype(int)
        self._fill_non_joint_categoricals(out, result.joint_cols)
        out = self._add_numeric(out, hierarchy_mode="full")
        return self._add_id(out)


class SummitLAGenerator(IPFMomentsSampler):
    name = "summit"

    def generate(self, n: Optional[int] = None) -> pd.DataFrame:
        out = super().generate(n)
        # Constraint repair: force categorical domains and basic temporal monotonicity for common week features.
        for col in self.card.categorical_cols:
            if col in out:
                allowed = set(self.card.categorical_levels.get(col, []))
                if allowed:
                    out[col] = out[col].where(out[col].isin(allowed), list(allowed)[0])
        self._repair_temporal_monotonicity(out)
        return out

    def _repair_temporal_monotonicity(self, df: pd.DataFrame) -> None:
        prefixes = ["clicks", "active_days", "vle_events", "resource_diversity", "submitted_count", "missing_assessments"]
        for prefix in prefixes:
            cols = []
            for c in df.columns:
                if c.startswith(prefix + "_week"):
                    try:
                        w = int(c.split("_week")[-1])
                    except Exception:
                        continue
                    cols.append((w, c))
            cols.sort()
            for i in range(1, len(cols)):
                prev = cols[i - 1][1]
                cur = cols[i][1]
                df[cur] = np.maximum(pd.to_numeric(df[cur], errors="coerce"), pd.to_numeric(df[prev], errors="coerce"))


GENERATOR_REGISTRY = {
    "outcome_only": OutcomeOnlySampler,
    "independent": IndependentMarginalSampler,
    "outcome_conditioned": OutcomeConditionedSampler,
    "group_outcome": GroupOutcomeStratifiedSampler,
    "ipf": IPFSampler,
    "ipf_moments": IPFMomentsSampler,
    "summit": SummitLAGenerator,
}


def make_generator(method: str, card: SummaryCard, seed: int = 0) -> BaseGenerator:
    if method not in GENERATOR_REGISTRY:
        raise ValueError(f"Unknown summary-only generator: {method}")
    return GENERATOR_REGISTRY[method](card, seed=seed)
