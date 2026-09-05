from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd

from summit_la.summary.card import SummaryCard


NUMERIC_SAMPLING = "stratified_released_quantiles"
NUMERIC_FEATURE_TYPING = "token_and_released_bounds"
NUMERIC_MISSINGNESS = "largest_remainder_exact"
SUMMIT_NUMERIC_SAMPLING = "adaptive_sparse_conditioned_quantiles"
SUMMIT_NUMERIC_ACTIVATION_EFFECT = 0.60
SUMMIT_NUMERIC_STRONG_EFFECT = 0.70
SUMMIT_NUMERIC_MAX_ACTIVE_FEATURES = 3
SUMMIT_NUMERIC_WEAK_MODE_STRENGTH = 0.75

_RATE_TOKENS = frozenset({"rate", "ratio", "proportion"})
_COUNT_TOKENS = frozenset(
    {
        "click",
        "clicks",
        "count",
        "counts",
        "events",
        "days",
        "diversity",
        "missing",
        "assessments",
        "due",
        "submitted",
        "absences",
        "failures",
    }
)
_SCORE_TOKENS = frozenset({"score", "scores", "grade", "g1", "g2", "g3"})
_QUANTILE_PROBABILITIES = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=float)
_NUMERIC_FIELDS = (
    "n",
    "n_observed",
    "mean",
    "std",
    "q25",
    "q50",
    "q75",
    "min",
    "max",
)
_GLOBAL_ONLY_LEVELS = frozenset({"S1", "S2"})


@dataclass(frozen=True)
class AdaptiveSparseMomentConfig:
    """Explicit configuration for the adaptive sparse numeric gate."""

    activation_effect: float = SUMMIT_NUMERIC_ACTIVATION_EFFECT
    strong_effect: float = SUMMIT_NUMERIC_STRONG_EFFECT
    max_active_features: int = SUMMIT_NUMERIC_MAX_ACTIVE_FEATURES
    weak_mode_strength: float = SUMMIT_NUMERIC_WEAK_MODE_STRENGTH

    def __post_init__(self) -> None:
        if self.activation_effect < 0.0 or self.strong_effect < 0.0:
            raise ValueError("effect thresholds must be non-negative")
        if self.max_active_features <= 0:
            raise ValueError("max_active_features must be positive")
        if not 0.0 <= self.weak_mode_strength <= 1.0:
            raise ValueError("weak_mode_strength must be in [0, 1]")

    def sampler_kwargs(self) -> dict[str, float | int]:
        """Return keyword arguments accepted by AdaptiveSparseMomentSampler."""

        return {
            "activation_effect": float(self.activation_effect),
            "strong_effect": float(self.strong_effect),
            "max_active_features": int(self.max_active_features),
            "weak_mode_strength": float(self.weak_mode_strength),
        }


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if np.isfinite(number) else default


def _feature_tokens(feature: str) -> set[str]:
    return {
        token
        for token in re.split(r"[^a-z0-9]+", str(feature).lower())
        if token
    }


def _feature_type(feature: str, row: Mapping[str, Any]) -> str:
    """Infer numeric semantics from whole name tokens and released bounds."""

    tokens = _feature_tokens(feature)
    low = _finite_float(row.get("min"), np.nan)
    high = _finite_float(row.get("max"), np.nan)
    if (
        tokens.intersection(_RATE_TOKENS)
        and np.isfinite(low)
        and np.isfinite(high)
        and low >= 0.0
        and high <= 1.0
    ):
        return "rate"
    if tokens.intersection(_SCORE_TOKENS):
        return "score"
    if tokens.intersection(_COUNT_TOKENS):
        return "count"
    return "continuous"


def _clip_values(
    values: np.ndarray,
    feature_type: str,
    moment: Mapping[str, Any],
) -> np.ndarray:
    low = _finite_float(moment.get("min"), np.nan)
    high = _finite_float(moment.get("max"), np.nan)
    if feature_type == "rate":
        low = max(low, 0.0) if np.isfinite(low) else 0.0
        high = min(high, 1.0) if np.isfinite(high) else 1.0
    elif feature_type == "score":
        low = max(low, 0.0) if np.isfinite(low) else 0.0
        high = min(high, 100.0) if np.isfinite(high) else 100.0
    if np.isfinite(low):
        values = np.maximum(values, low)
    if np.isfinite(high):
        values = np.minimum(values, high)
    return values


def _sample_values(
    rng: np.random.Generator,
    moment: Mapping[str, Any],
    feature: str,
    size: int,
) -> np.ndarray:
    """Draw from released parametric moments for direct helper callers."""

    mean = _finite_float(moment.get("mean"), np.nan)
    if size <= 0:
        return np.empty(0, dtype=float)
    if not np.isfinite(mean):
        return np.full(size, np.nan, dtype=float)
    std = max(_finite_float(moment.get("std")), 0.0)
    feature_type = _feature_type(feature, moment)

    if feature_type == "rate":
        clipped_mean = float(np.clip(mean, 1e-4, 1.0 - 1e-4))
        variance = max(std**2, 1e-6)
        common = clipped_mean * (1.0 - clipped_mean) / variance - 1.0
        if common > 0.0:
            values = rng.beta(
                max(clipped_mean * common, 1e-3),
                max((1.0 - clipped_mean) * common, 1e-3),
                size=size,
            )
        else:
            values = rng.normal(mean, std if std > 0.0 else 1e-6, size=size)
    elif feature_type == "count":
        variance = std**2
        if mean <= 0.0:
            values = np.zeros(size, dtype=float)
        elif variance > mean:
            probability = float(np.clip(mean / variance, 1e-4, 0.999))
            shape = max(mean * probability / (1.0 - probability), 1e-3)
            values = rng.negative_binomial(shape, probability, size=size)
        else:
            values = rng.poisson(mean, size=size)
    else:
        values = rng.normal(mean, std if std > 0.0 else 1e-6, size=size)

    values = _clip_values(np.asarray(values, dtype=float), feature_type, moment)
    return np.round(values) if feature_type == "count" else values.astype(float)


def _sample_value(
    rng: np.random.Generator,
    moment: Mapping[str, Any],
    feature: str,
) -> float:
    return float(_sample_values(rng, moment, feature, size=1)[0])


def _canonical_key_value(value: Any) -> tuple[str, str]:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if np.isfinite(number):
            text = str(int(number)) if number.is_integer() else format(number, ".17g")
            return ("number", text)
    return ("string", str(value))


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


@dataclass(frozen=True)
class _MomentRecord:
    feature: str
    dims: tuple[str, ...]
    key_values: tuple[Any, ...]
    values: Mapping[str, float | int]

    @property
    def index_key(self) -> tuple[str, str, tuple[tuple[str, str], ...]]:
        return (
            self.feature,
            "|".join(self.dims),
            tuple(_canonical_key_value(value) for value in self.key_values),
        )

    @property
    def lexical_key(self) -> str:
        return _canonical_json(
            {
                "feature": self.feature,
                "dims": list(self.dims),
                "keys": [list(_canonical_key_value(value)) for value in self.key_values],
            }
        )


class ConditionalMomentSampler:
    """Generate numeric columns solely from released Summary Card moments."""

    def __init__(self, card: SummaryCard, seed: int = 0, hierarchy_mode: str = "full"):
        self.card = card
        self.seed = int(seed)
        self.hierarchy_mode = hierarchy_mode
        self.moments = pd.DataFrame(card.numeric_moments)
        self.hierarchy = self._build_hierarchy()
        allowed_dims = {tuple(dims) for dims in self.hierarchy}
        self.records: Dict[
            tuple[str, str, tuple[tuple[str, str], ...]], _MomentRecord
        ] = {}
        for raw in card.numeric_moments:
            record = self._project_record(raw)
            if record is not None and record.dims in allowed_dims:
                self.records[record.index_key] = record

    def _build_hierarchy(self) -> List[List[str]]:
        target = self.card.target_col
        valid_modes = {"global", "target", "protected_target", "full"}
        if self.hierarchy_mode not in valid_modes:
            options = ", ".join(sorted(valid_modes))
            raise ValueError(f"hierarchy_mode must be one of: {options}")

        # S1 and S2 do not release conditional numeric information. Fail closed if
        # an externally supplied card contains records beyond that contract.
        if str(self.card.level).upper() in _GLOBAL_ONLY_LEVELS:
            return [[]]

        available_dims = {
            tuple(str(record.get("group_dims", "")).split("|"))
            if str(record.get("group_dims", ""))
            else tuple()
            for record in self.card.numeric_moments
            if str(record.get("group_dims", "")) != "GLOBAL_CORRELATION"
        }

        def released_only(hierarchy: Sequence[Sequence[str]]) -> List[List[str]]:
            return [
                dims
                for dims in _deduplicate_hierarchy(hierarchy)
                if tuple(dims) in available_dims
            ]

        if self.hierarchy_mode == "global":
            return released_only([[]])
        if self.hierarchy_mode == "target":
            return released_only([[target], []])
        if self.hierarchy_mode == "protected_target":
            hierarchy = [[column, target] for column in self.card.protected_cols]
            hierarchy.extend(([target], []))
            return released_only(hierarchy)

        hierarchy = [
            [left, right, target]
            for left, right in self.card.intersectional_pairs
        ]
        hierarchy.extend([column, target] for column in self.card.protected_cols)
        hierarchy.extend(([target], []))
        return released_only(hierarchy)

    def _project_record(self, raw: Mapping[str, Any]) -> _MomentRecord | None:
        dims_text = str(raw.get("group_dims", ""))
        if dims_text == "GLOBAL_CORRELATION":
            return None
        feature = str(raw.get("feature", ""))
        if feature not in self.card.numeric_cols:
            return None
        dims = tuple(dims_text.split("|")) if dims_text else tuple()
        if any(dim not in raw for dim in dims):
            return None
        key_values = tuple(raw[dim] for dim in dims)
        values: dict[str, float | int] = {}
        for field in _NUMERIC_FIELDS:
            value = raw.get(field, 0)
            values[field] = (
                int(_finite_float(value))
                if field in {"n", "n_observed"}
                else _finite_float(value)
            )
        n = max(int(values["n"]), 0)
        n_observed = min(max(int(values["n_observed"]), 0), n)
        values["n"] = n
        values["n_observed"] = n_observed
        return _MomentRecord(feature, dims, key_values, values)

    def _record_for(
        self,
        feature: str,
        dims: Sequence[str],
        key_values: Sequence[Any],
    ) -> _MomentRecord | None:
        key = (
            feature,
            "|".join(dims),
            tuple(_canonical_key_value(value) for value in key_values),
        )
        return self.records.get(key)

    def _lookup(self, row: pd.Series, feature: str) -> Dict[str, Any] | None:
        for dims in self.hierarchy:
            if not all(dim in row.index for dim in dims):
                continue
            record = self._record_for(feature, dims, tuple(row[dim] for dim in dims))
            if record is not None:
                return self._moment_values(record)
        return None

    def _assignments(
        self,
        frame: pd.DataFrame,
        feature: str,
    ) -> dict[tuple[str, str, tuple[tuple[str, str], ...]], np.ndarray]:
        assigned = np.zeros(len(frame), dtype=bool)
        groups: dict[
            tuple[str, str, tuple[tuple[str, str], ...]], list[int]
        ] = {}
        for dims_list in self.hierarchy:
            dims = tuple(dims_list)
            if dims and not all(dim in frame.columns for dim in dims):
                continue
            positions = np.flatnonzero(~assigned)
            if not len(positions):
                break
            if not dims:
                record = self._record_for(feature, tuple(), tuple())
                if record is not None:
                    groups.setdefault(record.index_key, []).extend(positions.tolist())
                    assigned[positions] = True
                continue

            subset = frame.iloc[positions][list(dims)].copy()
            subset["__position__"] = positions
            for key, group in subset.groupby(list(dims), dropna=False, sort=True):
                key_values = key if isinstance(key, tuple) else (key,)
                record = self._record_for(feature, dims, key_values)
                if record is None:
                    continue
                absolute = group["__position__"].to_numpy(dtype=int)
                groups.setdefault(record.index_key, []).extend(absolute.tolist())
                assigned[absolute] = True
        return {
            key: np.asarray(sorted(positions), dtype=int)
            for key, positions in sorted(
                groups.items(),
                key=lambda item: self.records[item[0]].lexical_key,
            )
        }

    @staticmethod
    def _moment_values(record: _MomentRecord) -> dict[str, float]:
        moment = {key: float(value) for key, value in record.values.items()}
        moment["missing_rate"] = 1.0 - moment["n_observed"] / max(moment["n"], 1.0)
        return moment

    def _named_rng(self, record: _MomentRecord, purpose: str) -> np.random.Generator:
        material = f"{self.seed}|{record.lexical_key}|{purpose}".encode("utf-8")
        named_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little")
        return np.random.default_rng(named_seed)

    def _stratified_values(
        self,
        record: _MomentRecord,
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
        uniforms = (np.arange(size, dtype=float) + 0.5) / size
        values = np.interp(uniforms, _QUANTILE_PROBABILITIES, anchors)
        target_mean = moment["mean"]
        target_std = max(moment["std"], 0.0)
        feature_type = _feature_type(record.feature, moment)
        for _ in range(3):
            current_std = float(values.std(ddof=1)) if size > 1 else 0.0
            if current_std > 1e-12 and target_std > 0.0:
                values = (values - values.mean()) * (target_std / current_std) + target_mean
            else:
                values = values - values.mean() + target_mean
            values = _clip_values(values, feature_type, moment)
        return np.round(values) if feature_type == "count" else values.astype(float)

    @staticmethod
    def _missing_counts(
        groups: Sequence[tuple[_MomentRecord, np.ndarray, Mapping[str, float]]],
    ) -> dict[tuple[str, str, tuple[tuple[str, str], ...]], int]:
        expected = [
            len(positions) * float(moment["missing_rate"])
            for _, positions, moment in groups
        ]
        floors = np.floor(expected).astype(int)
        total = int(np.rint(np.sum(expected)))
        remainder = max(total - int(floors.sum()), 0)
        order = sorted(
            range(len(groups)),
            key=lambda index: (
                -(expected[index] - floors[index]),
                groups[index][0].lexical_key,
            ),
        )
        allocated = floors.copy()
        for index in order[:remainder]:
            allocated[index] += 1
        return {
            record.index_key: int(min(max(count, 0), len(positions)))
            for (record, positions, _), count in zip(groups, allocated)
        }

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.reset_index(drop=True).copy()
        for feature in self.card.numeric_cols:
            assignments = self._assignments(out, feature)
            groups = [
                (
                    self.records[key],
                    positions,
                    self._moment_values(self.records[key]),
                )
                for key, positions in assignments.items()
            ]
            values = np.full(len(out), np.nan, dtype=float)
            missing_counts = self._missing_counts(groups)
            for record, positions, moment in groups:
                missing_count = missing_counts[record.index_key]
                observed_count = len(positions) - missing_count
                sampled = self._stratified_values(record, moment, observed_count)
                row_order = self._named_rng(record, "row-permutation").permutation(positions)
                observed_positions = row_order[missing_count:]
                value_order = self._named_rng(record, "value-permutation").permutation(
                    observed_count
                )
                values[observed_positions] = sampled[value_order]
            out[feature] = values
        return out


class AdaptiveSparseMomentSampler(ConditionalMomentSampler):
    """Compile only reliable released target signals into SUMMIT-LA numerics.

    Feature selection and every generated value use the Summary Card only. A
    weak-card mode retains diffuse target conditioning without target-specific
    support boundaries; a strong-card mode injects at most the three largest
    standardized released target effects. Unselected features use global
    released moments.
    """

    def __init__(
        self,
        card: SummaryCard,
        seed: int = 0,
        hierarchy_mode: str = "full",
        *,
        activation_effect: float = SUMMIT_NUMERIC_ACTIVATION_EFFECT,
        strong_effect: float = SUMMIT_NUMERIC_STRONG_EFFECT,
        max_active_features: int = SUMMIT_NUMERIC_MAX_ACTIVE_FEATURES,
        weak_mode_strength: float = SUMMIT_NUMERIC_WEAK_MODE_STRENGTH,
    ) -> None:
        super().__init__(card, seed=seed, hierarchy_mode=hierarchy_mode)
        if activation_effect < 0.0 or strong_effect < 0.0:
            raise ValueError("effect thresholds must be non-negative")
        if max_active_features <= 0:
            raise ValueError("max_active_features must be positive")
        if not 0.0 <= weak_mode_strength <= 1.0:
            raise ValueError("weak_mode_strength must be in [0, 1]")

        self.activation_effect = float(activation_effect)
        self.strong_effect = float(strong_effect)
        self.max_active_features = int(max_active_features)
        self.weak_mode_strength = float(weak_mode_strength)
        self._global_records = {
            record.feature: record
            for record in self.records.values()
            if not record.dims
        }
        self.feature_effects = self._released_feature_effects()
        ranked = sorted(
            self.feature_effects.items(),
            key=lambda item: (-item[1], item[0]),
        )
        maximum = ranked[0][1] if ranked else 0.0
        if maximum < self.activation_effect:
            self.gate_mode = "weak_diffuse"
            self.base_strength = self.weak_mode_strength
            self.correction_strength = 0.5
            self.use_global_bounds = True
            active_count = len(ranked)
        else:
            self.gate_mode = "strong_sparse"
            self.base_strength = 1.0
            self.correction_strength = 1.0
            self.use_global_bounds = False
            strong_count = sum(effect >= self.strong_effect for _, effect in ranked)
            active_count = min(
                self.max_active_features,
                max(1, strong_count),
            )
        self.selected_features = frozenset(
            feature for feature, _ in ranked[:active_count]
        )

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

    def _strength(self, record: _MomentRecord) -> float:
        if not record.dims or record.feature not in self.selected_features:
            return 0.0
        return self.base_strength

    def _blended_moment(self, record: _MomentRecord) -> dict[str, float]:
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
        record: _MomentRecord,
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
        rng = self._named_rng(record, "adaptive_sparse-smooth-quantiles")
        uniforms = (np.arange(size, dtype=float) + rng.random(size)) / size
        values = np.interp(uniforms, _QUANTILE_PROBABILITIES, anchors)
        target_mean = float(moment["mean"])
        target_std = max(float(moment["std"]), 0.0)
        current_std = float(values.std(ddof=1)) if size > 1 else 0.0
        if current_std > 1e-12 and target_std > 0.0:
            corrected = (values - values.mean()) * (target_std / current_std) + target_mean
        else:
            corrected = values - values.mean() + target_mean
        values = values + self.correction_strength * (corrected - values)
        feature_type = _feature_type(record.feature, moment)
        values = _clip_values(values, feature_type, moment)
        return np.round(values) if feature_type == "count" else values.astype(float)

    def diagnostics(self) -> dict[str, Any]:
        return {
            "summit_numeric_sampling": SUMMIT_NUMERIC_SAMPLING,
            "summit_numeric_gate_mode": self.gate_mode,
            "summit_numeric_activation_effect": self.activation_effect,
            "summit_numeric_strong_effect": self.strong_effect,
            "summit_numeric_max_active_features": self.max_active_features,
            "summit_numeric_weak_mode_strength": self.weak_mode_strength,
            "summit_numeric_selected_features": "|".join(sorted(self.selected_features)),
        }

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.reset_index(drop=True).copy()
        for feature in self.card.numeric_cols:
            if feature not in self.selected_features:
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
                    "adaptive_sparse-row-permutation",
                ).permutation(positions)
                observed_positions = row_order[missing_count:]
                value_order = self._named_rng(
                    record,
                    "adaptive_sparse-value-permutation",
                ).permutation(observed_count)
                values[observed_positions] = sampled[value_order]
            out[feature] = values
        return out


def _deduplicate_hierarchy(hierarchy: Sequence[Sequence[str]]) -> List[List[str]]:
    seen: set[tuple[str, ...]] = set()
    result: List[List[str]] = []
    for dims in hierarchy:
        key = tuple(dims)
        if key not in seen:
            result.append(list(dims))
            seen.add(key)
    return result
