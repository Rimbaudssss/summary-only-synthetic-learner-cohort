from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Mapping

import numpy as np
import pandas as pd

from summit_la.generation.numeric import (
    ConditionalMomentSampler,
    _clip_values,
    _feature_type,
)
from summit_la.summary.card import SummaryCard


@dataclass(frozen=True)
class NumericPrototype:
    """Configuration for a test-only conditional numeric compiler."""

    name: str
    conditional_strength: float | None = None
    signal_budget: float | None = None
    max_strength: float = 1.0
    reliability_scale: float = 0.0
    correction_strength: float = 1.0
    use_global_bounds: bool = False
    top_k: int | None = None
    adaptive_sparse: bool = False
    activation_effect: float = 0.50
    strong_effect: float = 0.70
    max_active_features: int = 3
    weak_mode_strength: float = 0.75
    rank_correlation: float | None = None

    def __post_init__(self) -> None:
        if self.conditional_strength is None and self.signal_budget is None:
            raise ValueError("set conditional_strength or signal_budget")
        for value, label in (
            (self.conditional_strength, "conditional_strength"),
            (self.max_strength, "max_strength"),
            (self.correction_strength, "correction_strength"),
        ):
            if value is not None and not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{label} must be in [0, 1]")
        if self.signal_budget is not None and self.signal_budget <= 0.0:
            raise ValueError("signal_budget must be positive")
        if self.reliability_scale < 0.0:
            raise ValueError("reliability_scale must be non-negative")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.top_k is not None and self.adaptive_sparse:
            raise ValueError("top_k and adaptive_sparse are mutually exclusive")
        if self.activation_effect < 0.0 or self.strong_effect < 0.0:
            raise ValueError("effect thresholds must be non-negative")
        if self.max_active_features <= 0:
            raise ValueError("max_active_features must be positive")
        if not 0.0 <= self.weak_mode_strength <= 1.0:
            raise ValueError("weak_mode_strength must be in [0, 1]")
        if self.rank_correlation is not None and not 0.0 <= self.rank_correlation <= 1.0:
            raise ValueError("rank_correlation must be in [0, 1]")


PROTOTYPES: dict[str, NumericPrototype] = {
    # Isolates stochastic within-quantile sampling from the maintained exact grid.
    "smooth_full": NumericPrototype(
        name="smooth_full",
        conditional_strength=1.0,
    ),
    # Removes target-specific hard support and dampens exact moment correction.
    "smooth_bounded": NumericPrototype(
        name="smooth_bounded",
        conditional_strength=1.0,
        correction_strength=0.5,
        use_global_bounds=True,
    ),
    # Fixed shrinkage points expose the utility frontier without changing the Card.
    "shrink_075": NumericPrototype(
        name="shrink_075",
        conditional_strength=0.75,
        correction_strength=0.5,
        use_global_bounds=True,
    ),
    "shrink_050": NumericPrototype(
        name="shrink_050",
        conditional_strength=0.50,
        correction_strength=0.5,
        use_global_bounds=True,
    ),
    "shrink_025": NumericPrototype(
        name="shrink_025",
        conditional_strength=0.25,
        correction_strength=0.5,
        use_global_bounds=True,
    ),
    "shrink_090": NumericPrototype(
        name="shrink_090",
        conditional_strength=0.90,
        correction_strength=1.0,
    ),
    "shrink_095": NumericPrototype(
        name="shrink_095",
        conditional_strength=0.95,
        correction_strength=1.0,
    ),
    "shrink_0975": NumericPrototype(
        name="shrink_0975",
        conditional_strength=0.975,
        correction_strength=1.0,
    ),
    "shrink_099": NumericPrototype(
        name="shrink_099",
        conditional_strength=0.99,
        correction_strength=1.0,
    ),
    # The adaptive candidates cap the joint L2 standardized target effect and
    # discount small released groups. They consume no information beyond S4.
    "budget_075": NumericPrototype(
        name="budget_075",
        signal_budget=0.75,
        max_strength=0.85,
        reliability_scale=4.0,
        correction_strength=0.5,
        use_global_bounds=True,
    ),
    "budget_050": NumericPrototype(
        name="budget_050",
        signal_budget=0.50,
        max_strength=0.75,
        reliability_scale=4.0,
        correction_strength=0.5,
        use_global_bounds=True,
    ),
    # A safety reference: all numerical columns use only global moments.
    "global_numeric": NumericPrototype(
        name="global_numeric",
        conditional_strength=0.0,
        correction_strength=0.5,
        use_global_bounds=True,
    ),
    # Sparse signal injection prevents many conditionally independent numeric
    # features from jointly encoding the target. Ranking uses standardized
    # effects that are already present in the Card.
    "top1_full": NumericPrototype(
        name="top1_full",
        conditional_strength=1.0,
        correction_strength=1.0,
        top_k=1,
    ),
    "top3_full": NumericPrototype(
        name="top3_full",
        conditional_strength=1.0,
        correction_strength=1.0,
        top_k=3,
    ),
    "top3_shrink_075": NumericPrototype(
        name="top3_shrink_075",
        conditional_strength=0.75,
        correction_strength=0.5,
        use_global_bounds=True,
        top_k=3,
    ),
    "adaptive_sparse": NumericPrototype(
        name="adaptive_sparse",
        conditional_strength=1.0,
        correction_strength=1.0,
        adaptive_sparse=True,
        activation_effect=0.50,
        strong_effect=0.70,
        max_active_features=3,
    ),
    # Parameter-only variants of the accepted adaptive rule. These remain
    # isolated in tests and are used to map the utility/fidelity frontier.
    # Keep ``name`` fixed across the grid so every configuration receives the
    # same named random streams. The PROTOTYPES key records the configuration;
    # changing a parameter must not also change the random draw.
    "adaptive_weak_060": NumericPrototype(
        name="adaptive_sparse",
        conditional_strength=1.0,
        correction_strength=1.0,
        adaptive_sparse=True,
        weak_mode_strength=0.60,
    ),
    "adaptive_weak_070": NumericPrototype(
        name="adaptive_sparse",
        conditional_strength=1.0,
        correction_strength=1.0,
        adaptive_sparse=True,
        weak_mode_strength=0.70,
    ),
    "adaptive_weak_080": NumericPrototype(
        name="adaptive_sparse",
        conditional_strength=1.0,
        correction_strength=1.0,
        adaptive_sparse=True,
        weak_mode_strength=0.80,
    ),
    "adaptive_weak_090": NumericPrototype(
        name="adaptive_sparse",
        conditional_strength=1.0,
        correction_strength=1.0,
        adaptive_sparse=True,
        weak_mode_strength=0.90,
    ),
    "adaptive_weak_095": NumericPrototype(
        name="adaptive_sparse",
        conditional_strength=1.0,
        correction_strength=1.0,
        adaptive_sparse=True,
        weak_mode_strength=0.95,
    ),
    "adaptive_weak_100": NumericPrototype(
        name="adaptive_sparse",
        conditional_strength=1.0,
        correction_strength=1.0,
        adaptive_sparse=True,
        weak_mode_strength=1.00,
    ),
    "adaptive_activation_045": NumericPrototype(
        name="adaptive_sparse",
        conditional_strength=1.0,
        correction_strength=1.0,
        adaptive_sparse=True,
        activation_effect=0.45,
    ),
    "adaptive_activation_060": NumericPrototype(
        name="adaptive_sparse",
        conditional_strength=1.0,
        correction_strength=1.0,
        adaptive_sparse=True,
        activation_effect=0.60,
    ),
    "adaptive_strong_060": NumericPrototype(
        name="adaptive_sparse",
        conditional_strength=1.0,
        correction_strength=1.0,
        adaptive_sparse=True,
        strong_effect=0.60,
    ),
    "adaptive_strong_080": NumericPrototype(
        name="adaptive_sparse",
        conditional_strength=1.0,
        correction_strength=1.0,
        adaptive_sparse=True,
        strong_effect=0.80,
    ),
    "adaptive_strong_075": NumericPrototype(
        name="adaptive_sparse",
        conditional_strength=1.0,
        correction_strength=1.0,
        adaptive_sparse=True,
        strong_effect=0.75,
    ),
    "adaptive_max1": NumericPrototype(
        name="adaptive_sparse",
        conditional_strength=1.0,
        correction_strength=1.0,
        adaptive_sparse=True,
        max_active_features=1,
    ),
    "adaptive_max2": NumericPrototype(
        name="adaptive_sparse",
        conditional_strength=1.0,
        correction_strength=1.0,
        adaptive_sparse=True,
        max_active_features=2,
    ),
    "adaptive_global_bounds": NumericPrototype(
        name="adaptive_sparse",
        conditional_strength=1.0,
        correction_strength=0.5,
        use_global_bounds=True,
        adaptive_sparse=True,
    ),
    "adaptive_correction_075": NumericPrototype(
        name="adaptive_sparse",
        conditional_strength=1.0,
        correction_strength=0.75,
        adaptive_sparse=True,
    ),
    "adaptive_bounds_only": NumericPrototype(
        name="adaptive_sparse",
        conditional_strength=1.0,
        correction_strength=1.0,
        use_global_bounds=True,
        adaptive_sparse=True,
    ),
    # Reorders, but never changes, current target-conditional numeric values.
    # The shared latent rank is oriented by the released target mean shift.
    "rank_025": NumericPrototype(
        name="rank_025",
        conditional_strength=1.0,
        rank_correlation=0.25,
    ),
    "rank_050": NumericPrototype(
        name="rank_050",
        conditional_strength=1.0,
        rank_correlation=0.50,
    ),
    "rank_075": NumericPrototype(
        name="rank_075",
        conditional_strength=1.0,
        rank_correlation=0.75,
    ),
}


class ExperimentalNumericSampler(ConditionalMomentSampler):
    """Test-only sampler with smooth quantiles and conditional-signal control."""

    def __init__(
        self,
        card: SummaryCard,
        seed: int,
        prototype: NumericPrototype,
    ) -> None:
        super().__init__(card, seed=seed, hierarchy_mode="full")
        self.prototype = prototype
        self._global_records = {
            record.feature: record
            for record in self.records.values()
            if not record.dims
        }
        self.feature_effects = self._released_feature_effects()
        self.effect_directions = self._released_effect_directions()
        self.effect_l2 = float(
            np.sqrt(np.sum(np.square(list(self.feature_effects.values()))))
        )
        if prototype.conditional_strength is not None:
            self.base_strength = float(prototype.conditional_strength)
        else:
            assert prototype.signal_budget is not None
            self.base_strength = min(
                float(prototype.max_strength),
                float(prototype.signal_budget) / max(self.effect_l2, 1e-12),
            )
        self.correction_strength = float(prototype.correction_strength)
        self.use_global_bounds = bool(prototype.use_global_bounds)
        ranked_features = sorted(
            self.feature_effects.items(),
            key=lambda item: (-item[1], item[0]),
        )
        if prototype.adaptive_sparse:
            maximum = ranked_features[0][1] if ranked_features else 0.0
            if maximum < prototype.activation_effect:
                # Weak individual effects are retained diffusely: shrink all
                # released target moments and remove target-specific hard bounds.
                # This preserves linear signal without giving trees one sharp,
                # label-coded threshold.
                self.base_strength = float(prototype.weak_mode_strength)
                self.correction_strength = 0.5
                self.use_global_bounds = True
                active_count = len(ranked_features)
            else:
                strong_count = sum(
                    effect >= prototype.strong_effect
                    for _, effect in ranked_features
                )
                active_count = min(
                    prototype.max_active_features,
                    max(1, strong_count),
                )
            self.selected_features = frozenset(
                feature for feature, _ in ranked_features[:active_count]
            )
        elif prototype.top_k is not None:
            self.selected_features = frozenset(
                feature for feature, _ in ranked_features[: prototype.top_k]
            )
        else:
            self.selected_features = frozenset(self.card.numeric_cols)

    def _released_feature_effects(self) -> dict[str, float]:
        target = self.card.target_col
        effects: dict[str, float] = {}
        for feature in self.card.numeric_cols:
            records = [
                record
                for record in self.records.values()
                if record.feature == feature and record.dims == (target,)
            ]
            if len(records) != 2:
                continue
            means = [float(record.values["mean"]) for record in records]
            variances = [float(record.values["std"]) ** 2 for record in records]
            pooled = float(np.sqrt(max(np.mean(variances), 1e-12)))
            effects[feature] = abs(means[1] - means[0]) / pooled
        return effects

    def _released_effect_directions(self) -> dict[str, float]:
        target = self.card.target_col
        directions: dict[str, float] = {}
        for feature in self.card.numeric_cols:
            records = [
                record
                for record in self.records.values()
                if record.feature == feature and record.dims == (target,)
            ]
            if len(records) != 2:
                directions[feature] = 1.0
                continue
            keyed = sorted(
                records,
                key=lambda record: float(record.key_values[0]),
            )
            shift = float(keyed[-1].values["mean"]) - float(keyed[0].values["mean"])
            directions[feature] = -1.0 if shift < 0.0 else 1.0
        return directions

    def _vector_rng(self, name: str) -> np.random.Generator:
        material = f"{self.seed}|{self.prototype.name}|{name}".encode("utf-8")
        named_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little")
        return np.random.default_rng(named_seed)

    def _rank_couple(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.reset_index(drop=True).copy()
        rho = float(self.prototype.rank_correlation or 0.0)
        shared = self._vector_rng("shared-risk-rank").normal(size=len(out))
        target = pd.to_numeric(out[self.card.target_col], errors="coerce")
        for feature in self.card.numeric_cols:
            values = pd.to_numeric(out[feature], errors="coerce").to_numpy(dtype=float)
            independent = self._vector_rng(f"independent::{feature}").normal(size=len(out))
            direction = self.effect_directions.get(feature, 1.0)
            latent = (
                np.sqrt(rho) * direction * shared
                + np.sqrt(max(1.0 - rho, 0.0)) * independent
            )
            reordered = values.copy()
            for target_value in sorted(target.dropna().unique().tolist()):
                positions = np.flatnonzero(target.to_numpy() == target_value)
                observed = positions[np.isfinite(values[positions])]
                if not len(observed):
                    continue
                assignment_order = observed[np.argsort(latent[observed], kind="mergesort")]
                reordered[assignment_order] = np.sort(values[observed])
            out[feature] = reordered
        out.attrs["numeric_prototype"] = {
            "name": self.prototype.name,
            "released_effect_l2": self.effect_l2,
            "base_strength": 1.0,
            "rank_correlation": rho,
        }
        return out

    def _strength(self, record) -> float:
        if not record.dims:
            return 0.0
        if record.feature not in self.selected_features:
            return 0.0
        reliability = 1.0
        if self.prototype.reliability_scale > 0.0:
            min_cell = max(float(self.card.policy.get("min_cell", 10)), 1.0)
            observed = max(float(record.values["n_observed"]), 0.0)
            reliability = observed / (
                observed + self.prototype.reliability_scale * min_cell
            )
        return float(np.clip(self.base_strength * reliability, 0.0, 1.0))

    def _blended_moment(self, record) -> dict[str, float]:
        conditional = self._moment_values(record)
        if not record.dims:
            return conditional
        global_record = self._global_records.get(record.feature)
        if global_record is None:
            return conditional
        global_moment = self._moment_values(global_record)
        strength = self._strength(record)
        blended = dict(conditional)
        for field in ("mean", "std", "q25", "q50", "q75", "missing_rate"):
            blended[field] = global_moment[field] + strength * (
                conditional[field] - global_moment[field]
            )
        if self.use_global_bounds:
            blended["min"] = global_moment["min"]
            blended["max"] = global_moment["max"]
        else:
            for field in ("min", "max"):
                blended[field] = global_moment[field] + strength * (
                    conditional[field] - global_moment[field]
                )
        blended["std"] = max(float(blended["std"]), 0.0)
        blended["missing_rate"] = float(
            np.clip(blended["missing_rate"], 0.0, 1.0)
        )
        return blended

    def _smooth_values(
        self,
        record,
        moment: Mapping[str, float],
        size: int,
    ) -> np.ndarray:
        if size <= 0:
            return np.empty(0, dtype=float)
        anchors = np.asarray(
            [
                moment["min"],
                moment["q25"],
                moment["q50"],
                moment["q75"],
                moment["max"],
            ],
            dtype=float,
        )
        anchors = np.maximum.accumulate(anchors)
        rng = self._named_rng(record, f"{self.prototype.name}-smooth-quantiles")
        uniforms = (np.arange(size, dtype=float) + rng.random(size)) / size
        values = np.interp(
            uniforms,
            np.asarray([0.0, 0.25, 0.5, 0.75, 1.0]),
            anchors,
        )
        target_mean = float(moment["mean"])
        target_std = max(float(moment["std"]), 0.0)
        current_std = float(values.std(ddof=1)) if size > 1 else 0.0
        if current_std > 1e-12 and target_std > 0.0:
            corrected = (values - values.mean()) * (target_std / current_std) + target_mean
        else:
            corrected = values - values.mean() + target_mean
        weight = self.correction_strength
        values = values + weight * (corrected - values)
        feature_type = _feature_type(record.feature, moment)
        values = _clip_values(values, feature_type, moment)
        return np.round(values) if feature_type == "count" else values.astype(float)

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.reset_index(drop=True).copy()
        if self.prototype.rank_correlation is not None:
            return self._rank_couple(out)
        for feature in self.card.numeric_cols:
            if feature not in self.selected_features or self.base_strength <= 1e-12:
                global_record = self._global_records.get(feature)
                groups = [] if global_record is None else [
                    (
                        global_record,
                        np.arange(len(out), dtype=int),
                        self._moment_values(global_record),
                    )
                ]
            else:
                assignments = self._assignments(out, feature)
                groups = [
                    (
                        self.records[key],
                        positions,
                        self._blended_moment(self.records[key]),
                    )
                    for key, positions in assignments.items()
                ]
            values = np.full(len(out), np.nan, dtype=float)
            missing_counts = self._missing_counts(groups)
            for record, positions, moment in groups:
                missing_count = missing_counts[record.index_key]
                observed_count = len(positions) - missing_count
                sampled = self._smooth_values(record, moment, observed_count)
                row_order = self._named_rng(
                    record,
                    f"{self.prototype.name}-row-permutation",
                ).permutation(positions)
                observed_positions = row_order[missing_count:]
                value_order = self._named_rng(
                    record,
                    f"{self.prototype.name}-value-permutation",
                ).permutation(observed_count)
                values[observed_positions] = sampled[value_order]
            out[feature] = values
        out.attrs["numeric_prototype"] = {
            "name": self.prototype.name,
            "released_effect_l2": self.effect_l2,
            "base_strength": self.base_strength,
            "selected_features": sorted(self.selected_features),
        }
        return out
