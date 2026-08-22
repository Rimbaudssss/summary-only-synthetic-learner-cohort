from __future__ import annotations

from typing import List, Optional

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
    # ``group_outcome::`` names a released card table; it is not a generator.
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


class SummitLAGenerator(IPFSampler):
    """Bounded-IPF categorical synthesis with conditional numerical moments."""

    name = "summit"

    def generate(self, n: Optional[int] = None) -> pd.DataFrame:
        n = int(n or self.card.n)
        result = run_ipf(self.card, max_iter=100)
        out = sample_from_joint(result.joint, n=n, seed=self.seed)
        out[self.card.target_col] = out[self.card.target_col].astype(int)
        self._fill_non_joint_categoricals(out, result.joint_cols)
        out = self._add_numeric(out, hierarchy_mode="full")
        return self._add_id(out)


GENERATOR_REGISTRY = {
    "independent": IndependentMarginalSampler,
    "outcome_conditioned": OutcomeConditionedSampler,
    "ipf": IPFSampler,
    "summit": SummitLAGenerator,
}


def make_generator(method: str, card: SummaryCard, seed: int = 0) -> BaseGenerator:
    if method not in GENERATOR_REGISTRY:
        raise ValueError(f"Unknown summary-only generator: {method}")
    return GENERATOR_REGISTRY[method](card, seed=seed)
