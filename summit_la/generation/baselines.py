from __future__ import annotations

from dataclasses import replace
from typing import List, Optional

import numpy as np
import pandas as pd

from summit_la.generation.ipf import (
    run_censored_ipf,
    run_ipf,
    sample_from_joint,
)
from summit_la.generation.numeric import (
    AdaptiveSparseMomentConfig,
    AdaptiveSparseMomentSampler,
    ConditionalMomentSampler,
)
from summit_la.generation.outcome import (
    OutcomeCompilerConfig,
    SupportGatedOutcomeCompiler,
)
from summit_la.randomness import named_stream_seed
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
        self.seed = int(seed)
        self.rng = np.random.default_rng(self._stream_seed("categorical"))

    def _stream_seed(self, stream: str) -> int:
        return named_stream_seed(self.seed, stream)

    def generate(self, n: Optional[int] = None) -> pd.DataFrame:
        raise NotImplementedError

    def _add_id(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out.insert(0, "synthetic_id", [f"SYN_{self.name}_{self.seed}_{i:07d}" for i in range(len(out))])
        return out

    def _add_numeric(self, df: pd.DataFrame, hierarchy_mode: str = "full") -> pd.DataFrame:
        sampler = ConditionalMomentSampler(
            self.card,
            seed=self._stream_seed("numeric"),
            hierarchy_mode=hierarchy_mode,
        )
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
        out = sample_from_joint(
            result.joint,
            n=n,
            seed=self._stream_seed("joint-skeleton"),
        )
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
    """Bounded projection with support-gated joint outcome compilation."""

    name = "summit"

    def __init__(
        self,
        card: SummaryCard,
        seed: int = 0,
        *,
        outcome_config: OutcomeCompilerConfig | None = None,
        numeric_config: AdaptiveSparseMomentConfig | None = None,
    ) -> None:
        super().__init__(card, seed=seed)
        if outcome_config is None:
            default_outcome = OutcomeCompilerConfig()
            if numeric_config is None:
                outcome_config = default_outcome
            else:
                outcome_config = replace(
                    default_outcome,
                    **numeric_config.sampler_kwargs(),
                )
        derived_numeric_config = outcome_config.numeric_gate_config()
        if numeric_config is not None and numeric_config != derived_numeric_config:
            raise ValueError(
                "outcome_config and numeric_config must use identical numeric "
                "gate settings"
            )
        self.outcome_config = outcome_config
        self.numeric_config = numeric_config or derived_numeric_config

    def _outcome_config(self) -> OutcomeCompilerConfig:
        return self.outcome_config

    def generate(self, n: Optional[int] = None) -> pd.DataFrame:
        n = int(n or self.card.n)
        result = run_censored_ipf(self.card, max_iter=100)
        out = sample_from_joint(
            result.joint,
            n=n,
            seed=self._stream_seed("joint-skeleton"),
        )
        out[self.card.target_col] = out[self.card.target_col].astype(int)
        self._fill_non_joint_categoricals(out, result.joint_cols)
        outcome = SupportGatedOutcomeCompiler(
            self.card,
            seed=self._stream_seed("outcome"),
            config=self._outcome_config(),
        )
        if outcome.is_active:
            numeric = ConditionalMomentSampler(
                self.card,
                seed=self._stream_seed("numeric"),
                hierarchy_mode="global",
            )
            out = numeric.generate(out)
            out = outcome.compile(out)
            outcome_details = out.attrs.get("outcome_compiler_diagnostics", {})
            numeric_details = {
                "summit_numeric_sampling": "global_skeleton_for_joint_outcome",
                "summit_numeric_selected_features": outcome_details.get("active_numeric", ""),
            }
        else:
            numeric = AdaptiveSparseMomentSampler(
                self.card,
                seed=self._stream_seed("numeric"),
                hierarchy_mode="full",
                **self.numeric_config.sampler_kwargs(),
            )
            out = numeric.generate(out)
            outcome_details = {}
            numeric_details = numeric.diagnostics()
        out = self._add_id(out)
        out.attrs["generator_diagnostics"] = {
            "suppression_handling": "censored_cell_upper_bounds",
            "numeric_hierarchy": (
                "global_skeleton_plus_joint_outcome"
                if outcome.is_active
                else "adaptive_sparse_target_signal_gate"
            ),
            **numeric_details,
            **outcome.diagnostics(),
            **outcome_details,
        }
        return out


class SummitNumericAblationGenerator(SummitLAGenerator):
    """Controlled S3 ablation that keeps the joint compiler but removes
    target-conditioned numeric evidence from both scoring and candidate
    selection.

    Eligibility is enforced by the experiment runner. Given the same Card and
    seed as :class:`SummitLAGenerator`, this class constructs the identical
    categorical/global-numeric skeleton and uses the same outcome random
    stream; only the numeric-evidence switch differs.
    """

    name = "summit_numeric_ablation"

    def _outcome_config(self) -> OutcomeCompilerConfig:
        return replace(
            self.outcome_config,
            numeric_weight=0.0,
            numeric_constraint_weight=0.0,
            use_numeric_evidence=False,
        )

    def generate(self, n: Optional[int] = None) -> pd.DataFrame:
        out = super().generate(n=n)
        out.attrs["generator_diagnostics"] = {
            **out.attrs.get("generator_diagnostics", {}),
            "method_role": "controlled_ablation",
            "ablation_component": "target_conditioned_numeric_evidence",
        }
        return out


class ConditionalMomentGenerator(IPFSampler):
    """Original bounded IPF plus target-conditioned numerical moments."""

    name = "conditional_moments"

    def generate(self, n: Optional[int] = None) -> pd.DataFrame:
        n = int(n or self.card.n)
        result = run_ipf(self.card, max_iter=100)
        out = sample_from_joint(
            result.joint,
            n=n,
            seed=self._stream_seed("joint-skeleton"),
        )
        out[self.card.target_col] = out[self.card.target_col].astype(int)
        self._fill_non_joint_categoricals(out, result.joint_cols)
        out = self._add_numeric(out, hierarchy_mode="full")
        return self._add_id(out)


class CensoredEntropyGenerator(SummitLAGenerator):
    """Categorical suppression-aware ablation with global numeric moments."""

    name = "censored_entropy"

    def generate(self, n: Optional[int] = None) -> pd.DataFrame:
        n = int(n or self.card.n)
        result = run_censored_ipf(self.card, max_iter=100)
        out = sample_from_joint(
            result.joint,
            n=n,
            seed=self._stream_seed("joint-skeleton"),
        )
        out[self.card.target_col] = out[self.card.target_col].astype(int)
        self._fill_non_joint_categoricals(out, result.joint_cols)
        out = self._add_numeric(out, hierarchy_mode="global")
        return self._add_id(out)


GENERATOR_REGISTRY = {
    "independent": IndependentMarginalSampler,
    "outcome_conditioned": OutcomeConditionedSampler,
    "ipf": IPFSampler,
    "conditional_moments": ConditionalMomentGenerator,
    "censored_entropy": CensoredEntropyGenerator,
    "summit": SummitLAGenerator,
    "summit_numeric_ablation": SummitNumericAblationGenerator,
}


def make_generator(method: str, card: SummaryCard, seed: int = 0) -> BaseGenerator:
    if method not in GENERATOR_REGISTRY:
        raise ValueError(f"Unknown summary-only generator: {method}")
    return GENERATOR_REGISTRY[method](card, seed=seed)
