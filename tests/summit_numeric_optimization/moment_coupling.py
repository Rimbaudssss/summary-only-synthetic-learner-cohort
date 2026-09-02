from __future__ import annotations

import hashlib
import math
from typing import Iterable

import numpy as np
import pandas as pd

from summit_la.summary.card import SummaryCard


COUPLING_VARIANTS = frozenset({"balanced_orthogonal", "coupling_mixture"})


class MomentInvariantCoupler:
    """Reassign fixed numeric pools without changing target marginals."""

    def __init__(self, card: SummaryCard, seed: int, mode: str) -> None:
        if mode not in COUPLING_VARIANTS:
            raise ValueError(f"unknown coupling mode: {mode}")
        self.card = card
        self.seed = int(seed)
        self.mode = mode

    def _rng(self, name: str) -> np.random.Generator:
        material = f"{self.seed}|{self.mode}|{name}".encode("utf-8")
        named_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little")
        return np.random.default_rng(named_seed)

    def _profiles(self, frame: pd.DataFrame) -> pd.Series:
        columns = [column for column in self.card.categorical_cols if column in frame]
        if not columns:
            return pd.Series("__ALL__", index=frame.index, dtype=object)
        return frame[columns].astype(str).agg("\x1f".join, axis=1)

    def _balanced_order(
        self,
        positions: np.ndarray,
        profiles: pd.Series,
        name: str,
    ) -> np.ndarray:
        if len(positions) <= 1:
            return positions.copy()
        rng = self._rng(name)
        groups: list[list[int]] = []
        subset = pd.DataFrame(
            {
                "position": positions,
                "profile": profiles.iloc[positions].to_numpy(),
            }
        )
        for _, group in subset.groupby("profile", sort=True, dropna=False):
            values = group["position"].to_numpy(dtype=int)
            rng.shuffle(values)
            groups.append(values.tolist())
        rng.shuffle(groups)
        order: list[int] = []
        while groups:
            remaining: list[list[int]] = []
            for group in groups:
                if group:
                    order.append(group.pop())
                if group:
                    remaining.append(group)
            groups = remaining
        return np.asarray(order, dtype=int)

    def _coprime_stride(self, n: int, name: str) -> tuple[int, int]:
        if n <= 2:
            return 1, 0
        rng = self._rng(name)
        for _ in range(128):
            stride = int(rng.integers(2, n))
            if math.gcd(stride, n) == 1:
                return stride, int(rng.integers(0, n))
        return 1, int(rng.integers(0, n))

    def _balanced_orthogonal_feature(
        self,
        values: np.ndarray,
        observed: np.ndarray,
        profiles: pd.Series,
        feature: str,
        target_value: object,
    ) -> np.ndarray:
        sorted_values = np.sort(values[observed])
        order = self._balanced_order(
            observed,
            profiles,
            f"balanced-order::{feature}::{target_value}",
        )
        stride, offset = self._coprime_stride(
            len(order),
            f"stride::{feature}::{target_value}",
        )
        rank_indices = (stride * np.arange(len(order), dtype=int) + offset) % len(order)
        assigned = values.copy()
        assigned[order] = sorted_values[rank_indices]
        return assigned

    def _mixture_feature(
        self,
        values: np.ndarray,
        observed: np.ndarray,
        profiles: pd.Series,
        feature: str,
        target_value: object,
        feature_index: int,
        shared: np.ndarray,
    ) -> np.ndarray:
        n_blocks = 4
        sorted_values = np.sort(values[observed])
        balanced = self._balanced_order(
            observed,
            profiles,
            f"mixture-order::{feature}::{target_value}",
        )
        assigned = values.copy()
        direction = -1.0 if feature_index % 2 else 1.0
        for block in range(n_blocks):
            row_positions = balanced[block::n_blocks]
            value_pool = sorted_values[block::n_blocks]
            if not len(row_positions):
                continue
            if block == 0:
                row_order = row_positions[
                    np.argsort(direction * shared[row_positions], kind="mergesort")
                ]
            elif block == 1:
                row_order = row_positions[
                    np.argsort(-direction * shared[row_positions], kind="mergesort")
                ]
            elif block == 2:
                row_order = row_positions.copy()
                self._rng(f"independent::{feature}::{target_value}").shuffle(row_order)
            else:
                stride, offset = self._coprime_stride(
                    len(row_positions),
                    f"mixture-stride::{feature}::{target_value}",
                )
                indices = (
                    stride * np.arange(len(row_positions), dtype=int) + offset
                ) % len(row_positions)
                row_order = row_positions[indices]
            assigned[row_order] = value_pool
        return assigned

    def generate(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.reset_index(drop=True).copy()
        profiles = self._profiles(out)
        target = pd.to_numeric(out[self.card.target_col], errors="coerce").to_numpy()
        shared = self._rng("shared-block-rank").normal(size=len(out))
        for feature_index, feature in enumerate(self.card.numeric_cols):
            values = pd.to_numeric(out[feature], errors="coerce").to_numpy(dtype=float)
            assigned = values.copy()
            for target_value in sorted(pd.Series(target).dropna().unique().tolist()):
                target_positions = np.flatnonzero(target == target_value)
                observed = target_positions[np.isfinite(values[target_positions])]
                if not len(observed):
                    continue
                if self.mode == "balanced_orthogonal":
                    assigned = self._balanced_orthogonal_feature(
                        assigned,
                        observed,
                        profiles,
                        feature,
                        target_value,
                    )
                else:
                    assigned = self._mixture_feature(
                        assigned,
                        observed,
                        profiles,
                        feature,
                        target_value,
                        feature_index,
                        shared,
                    )
            out[feature] = assigned
        out.attrs["numeric_prototype"] = {
            "name": self.mode,
            "moment_invariant": True,
        }
        return out


def assert_conditional_pools_equal(
    left: pd.DataFrame,
    right: pd.DataFrame,
    card: SummaryCard,
) -> None:
    """Raise when a coupler changes a target-conditioned numeric pool."""

    for target_value in sorted(left[card.target_col].dropna().unique().tolist()):
        left_target = left[left[card.target_col] == target_value]
        right_target = right[right[card.target_col] == target_value]
        for feature in card.numeric_cols:
            left_values = np.sort(pd.to_numeric(left_target[feature], errors="coerce").dropna())
            right_values = np.sort(pd.to_numeric(right_target[feature], errors="coerce").dropna())
            np.testing.assert_allclose(left_values, right_values)

