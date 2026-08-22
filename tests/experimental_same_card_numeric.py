"""Tests-only numeric generators with strict serialized-S4 information parity.

Every public generator in this module accepts exactly a JSON-roundtripped
``SummaryCard``, a JSON-roundtripped ``DatasetSpec``, and a named seed.  No raw
training rows, held-out rows, sidecars, or additional release fields are used.
Production code does not import this module.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import inspect
import json
import re
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from summit_la.config import DatasetSpec
from summit_la.generation.baselines import SummitLAGenerator
from summit_la.generation.numeric import _feature_type as legacy_feature_type
from summit_la.summary.card import SummaryCard


PROTOCOL_NAME = "tests-only-same-serialized-s4-numeric-v1"

MOMENT_FIELD_ALLOWLIST = frozenset(
    {
        "feature",
        "group_dims",
        "n",
        "n_observed",
        "mean",
        "std",
        "q25",
        "q50",
        "q75",
        "min",
        "max",
    }
)
PROJECTION_MOMENT_FIELDS = frozenset(
    {"feature", "group_dims", "mean", "std", "min", "max"}
)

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


def canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def json_roundtrip_card(card: SummaryCard) -> SummaryCard:
    return SummaryCard.from_dict(json.loads(canonical_json(card.to_dict())))


def json_roundtrip_schema(schema: DatasetSpec) -> DatasetSpec:
    return DatasetSpec.from_dict(json.loads(canonical_json(schema.to_dict())))


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if np.isfinite(number) else default


def _tokens(feature: str) -> tuple[str, ...]:
    return tuple(token for token in re.split(r"[^a-z0-9]+", feature.lower()) if token)


def safe_feature_type(feature: str, moment: Mapping[str, Any]) -> str:
    """Classify by tokens and require released bounds before declaring a rate."""

    tokens = set(_tokens(feature))
    low = _finite_float(moment.get("min"), np.nan)
    high = _finite_float(moment.get("max"), np.nan)
    rate_name = bool(tokens.intersection(_RATE_TOKENS)) or feature.lower().endswith(
        ("_rate", "_ratio", "_proportion")
    )
    if rate_name and np.isfinite(low) and np.isfinite(high) and low >= 0.0 and high <= 1.0:
        return "rate"
    if tokens.intersection(_SCORE_TOKENS):
        return "score"
    if tokens.intersection(_COUNT_TOKENS):
        return "count"
    return "continuous"


def corrected_parametric_family(feature: str, moment: Mapping[str, Any]) -> str:
    """Expose the fixed count dispersion decision for audit tests."""

    feature_type = safe_feature_type(feature, moment)
    if feature_type != "count":
        return feature_type
    mean = max(_finite_float(moment.get("mean")), 0.0)
    variance = max(_finite_float(moment.get("std")) ** 2, 0.0)
    return "negative_binomial" if mean > 0.0 and variance > mean else "poisson"


def _canonical_key_value(value: Any) -> tuple[str, str]:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if np.isfinite(number):
            return ("number", str(int(number)) if number.is_integer() else format(number, ".17g"))
    return ("string", str(value))


@dataclass(frozen=True)
class ProjectedMoment:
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
        return canonical_json(
            {
                "feature": self.feature,
                "dims": list(self.dims),
                "keys": [list(_canonical_key_value(value)) for value in self.key_values],
            }
        )


@dataclass(frozen=True)
class NumericDiagnostics:
    feature_count: int
    assigned_row_count: int
    requested_row_count: int
    assignment_coverage: float
    shrinkage_record_count: int
    reliability_mean: float
    reliability_min: float
    reliability_max: float
    exact_missing_allocation: bool
    seed_role: str
    multi_view_pooling: bool
    mean_applicable_view_count: float
    multi_view_row_fraction: float
    accessed_moment_fields: tuple[str, ...]
    corrected_feature_types: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class ExistingMomentNumericSampler:
    """Developer-side sampler restricted to fields already present in S4."""

    def __init__(
        self,
        card: SummaryCard,
        schema: DatasetSpec,
        seed: int,
        *,
        shrinkage: bool,
        stratified_quantiles: bool,
        multi_view: bool = False,
        feature_subset: Sequence[str] | None = None,
    ):
        self.card = card
        self.schema = schema
        self.seed = int(seed)
        self.shrinkage = bool(shrinkage)
        self.stratified_quantiles = bool(stratified_quantiles)
        self.multi_view = bool(multi_view)
        self.feature_subset = tuple(
            schema.numeric_cols if feature_subset is None else feature_subset
        )
        self.accessed_fields: set[str] = set()
        self.records: dict[
            tuple[str, str, tuple[tuple[str, str], ...]], ProjectedMoment
        ] = {}
        for raw in card.numeric_moments:
            projected = self._project_record(raw)
            if projected is not None:
                self.records[projected.index_key] = projected
        self.hierarchy = self._build_hierarchy()
        self._shrunk_cache: dict[
            tuple[str, str, tuple[tuple[str, str], ...]], dict[str, float]
        ] = {}
        self._reliabilities: list[float] = []
        self.diagnostics = NumericDiagnostics(
            feature_count=len(self.feature_subset),
            assigned_row_count=0,
            requested_row_count=0,
            assignment_coverage=np.nan,
            shrinkage_record_count=0,
            reliability_mean=np.nan,
            reliability_min=np.nan,
            reliability_max=np.nan,
            exact_missing_allocation=self.stratified_quantiles,
            seed_role=(
                "within-stratum permutation only"
                if self.stratified_quantiles
                else "named parametric draws and missingness"
            ),
            multi_view_pooling=self.multi_view,
            mean_applicable_view_count=np.nan,
            multi_view_row_fraction=np.nan,
            accessed_moment_fields=tuple(),
            corrected_feature_types=tuple(),
        )

    def _read(self, record: Mapping[str, Any], field: str, default: Any = None) -> Any:
        if field not in MOMENT_FIELD_ALLOWLIST and field not in self.schema.categorical_cols + [
            self.schema.target_col
        ]:
            raise AssertionError(f"numeric sampler attempted forbidden Card field: {field}")
        self.accessed_fields.add(field)
        return record.get(field, default)

    def _project_record(self, raw: Mapping[str, Any]) -> ProjectedMoment | None:
        dims_text = str(self._read(raw, "group_dims", ""))
        if dims_text == "GLOBAL_CORRELATION":
            return None
        feature = str(self._read(raw, "feature", ""))
        if feature not in self.feature_subset:
            return None
        dims = tuple(dims_text.split("|")) if dims_text else tuple()
        key_values = tuple(self._read(raw, dim) for dim in dims)
        values: dict[str, float | int] = {}
        for field in ("n", "n_observed", "mean", "std", "q25", "q50", "q75", "min", "max"):
            raw_value = self._read(raw, field, 0)
            values[field] = int(raw_value) if field in {"n", "n_observed"} else _finite_float(raw_value)
        return ProjectedMoment(feature, dims, key_values, values)

    def _build_hierarchy(self) -> tuple[tuple[str, ...], ...]:
        hierarchy: list[tuple[str, ...]] = []
        for left, right in self.card.intersectional_pairs:
            hierarchy.append((left, right, self.card.target_col))
        for protected in self.card.protected_cols:
            hierarchy.append((protected, self.card.target_col))
        hierarchy.extend(((self.card.target_col,), tuple()))
        return tuple(hierarchy)

    def _record_for(
        self, feature: str, dims: Sequence[str], key_values: Sequence[Any]
    ) -> ProjectedMoment | None:
        key = (
            feature,
            "|".join(dims),
            tuple(_canonical_key_value(value) for value in key_values),
        )
        return self.records.get(key)

    def _assignments(
        self, frame: pd.DataFrame, feature: str
    ) -> dict[tuple[str, str, tuple[tuple[str, str], ...]], np.ndarray]:
        assigned = np.zeros(len(frame), dtype=bool)
        groups: dict[tuple[str, str, tuple[tuple[str, str], ...]], list[int]] = {}
        for dims in self.hierarchy:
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
            for key, positions in sorted(groups.items(), key=lambda item: self.records[item[0]].lexical_key)
        }

    def _parent_candidates(self, record: ProjectedMoment) -> list[ProjectedMoment]:
        dims = record.dims
        values = dict(zip(dims, record.key_values))
        candidates: list[ProjectedMoment] = []
        if not dims:
            return candidates
        if dims == (self.card.target_col,):
            parent = self._record_for(record.feature, tuple(), tuple())
            return [parent] if parent is not None else []
        if self.card.target_col in dims:
            target_value = values[self.card.target_col]
            for dim in dims:
                if dim == self.card.target_col:
                    continue
                parent_dims = (dim, self.card.target_col)
                parent = self._record_for(
                    record.feature,
                    parent_dims,
                    (values[dim], target_value),
                )
                if parent is not None and parent.index_key != record.index_key:
                    candidates.append(parent)
            if not candidates:
                parent = self._record_for(
                    record.feature, (self.card.target_col,), (target_value,)
                )
                if parent is not None:
                    candidates.append(parent)
        if not candidates:
            parent = self._record_for(record.feature, tuple(), tuple())
            if parent is not None:
                candidates.append(parent)
        return candidates

    def _effective_moment(self, record: ProjectedMoment) -> dict[str, float]:
        if record.index_key in self._shrunk_cache:
            return dict(self._shrunk_cache[record.index_key])
        child = {key: float(value) for key, value in record.values.items()}
        child["missing_rate"] = 1.0 - child["n_observed"] / max(child["n"], 1.0)
        child["reliability"] = 1.0
        if not self.shrinkage or not record.dims:
            self._shrunk_cache[record.index_key] = child
            return dict(child)
        parents = self._parent_candidates(record)
        if not parents:
            self._shrunk_cache[record.index_key] = child
            return dict(child)
        parent_record = sorted(
            parents,
            key=lambda candidate: (
                -float(candidate.values["n_observed"]),
                candidate.lexical_key,
            ),
        )[0]
        parent = self._effective_moment(parent_record)
        observed_reliability = child["n_observed"] / (
            child["n_observed"] + np.sqrt(max(parent["n_observed"], 1.0))
        )
        total_reliability = child["n"] / (
            child["n"] + np.sqrt(max(parent["n"], 1.0))
        )
        mean = observed_reliability * child["mean"] + (1.0 - observed_reliability) * parent["mean"]
        variance = (
            observed_reliability
            * (child["std"] ** 2 + (child["mean"] - mean) ** 2)
            + (1.0 - observed_reliability)
            * (parent["std"] ** 2 + (parent["mean"] - mean) ** 2)
        )
        result = dict(child)
        result["mean"] = float(mean)
        result["std"] = float(np.sqrt(max(variance, 0.0)))
        for field in ("min", "q25", "q50", "q75", "max"):
            result[field] = float(
                observed_reliability * child[field]
                + (1.0 - observed_reliability) * parent[field]
            )
        ordered = np.maximum.accumulate(
            [result["min"], result["q25"], result["q50"], result["q75"], result["max"]]
        )
        for field, value in zip(("min", "q25", "q50", "q75", "max"), ordered):
            result[field] = float(value)
        result["missing_rate"] = float(
            np.clip(
                total_reliability * child["missing_rate"]
                + (1.0 - total_reliability) * parent["missing_rate"],
                0.0,
                1.0,
            )
        )
        result["reliability"] = float(observed_reliability)
        self._reliabilities.append(float(observed_reliability))
        self._shrunk_cache[record.index_key] = result
        return dict(result)

    @staticmethod
    def _convex_pool(records: Sequence[ProjectedMoment]) -> dict[str, float]:
        """Precision-pool same-level views without depending on Card order."""

        if not records:
            raise ValueError("cannot pool an empty moment view")
        raw = [{key: float(value) for key, value in record.values.items()} for record in records]
        global_scale = max(max(item["std"] ** 2 for item in raw), 1.0)
        precision = np.asarray(
            [
                item["n_observed"]
                / max(item["std"] ** 2, global_scale * 1e-6, 1e-12)
                for item in raw
            ],
            dtype=float,
        )
        if not np.isfinite(precision).all() or precision.sum() <= 0:
            precision = np.ones(len(raw), dtype=float)
        weights = precision / precision.sum()
        mean = float(sum(weight * item["mean"] for weight, item in zip(weights, raw)))
        second = float(
            sum(
                weight * (item["std"] ** 2 + item["mean"] ** 2)
                for weight, item in zip(weights, raw)
            )
        )
        result = {
            "n": float(max(item["n"] for item in raw)),
            "n_observed": float(max(item["n_observed"] for item in raw)),
            "mean": mean,
            "std": float(np.sqrt(max(second - mean**2, 0.0))),
        }
        for field in ("min", "q25", "q50", "q75", "max"):
            result[field] = float(
                sum(weight * item[field] for weight, item in zip(weights, raw))
            )
        missing_weights = np.asarray([max(item["n"], 1.0) for item in raw], dtype=float)
        missing_weights /= missing_weights.sum()
        result["missing_rate"] = float(
            sum(
                weight * (1.0 - item["n_observed"] / max(item["n"], 1.0))
                for weight, item in zip(missing_weights, raw)
            )
        )
        ordered = np.maximum.accumulate(
            [result["min"], result["q25"], result["q50"], result["q75"], result["max"]]
        )
        for field, value in zip(("min", "q25", "q50", "q75", "max"), ordered):
            result[field] = float(value)
        return result

    def _combine_level(
        self, parent: Mapping[str, float], child: Mapping[str, float]
    ) -> dict[str, float]:
        observed_reliability = child["n_observed"] / (
            child["n_observed"] + np.sqrt(max(parent["n_observed"], 1.0))
        )
        total_reliability = child["n"] / (
            child["n"] + np.sqrt(max(parent["n"], 1.0))
        )
        mean = observed_reliability * child["mean"] + (1.0 - observed_reliability) * parent["mean"]
        variance = (
            observed_reliability
            * (child["std"] ** 2 + (child["mean"] - mean) ** 2)
            + (1.0 - observed_reliability)
            * (parent["std"] ** 2 + (parent["mean"] - mean) ** 2)
        )
        result = dict(child)
        result["mean"] = float(mean)
        result["std"] = float(np.sqrt(max(variance, 0.0)))
        for field in ("min", "q25", "q50", "q75", "max"):
            result[field] = float(
                observed_reliability * child[field]
                + (1.0 - observed_reliability) * parent[field]
            )
        result["missing_rate"] = float(
            np.clip(
                total_reliability * child["missing_rate"]
                + (1.0 - total_reliability) * parent["missing_rate"],
                0.0,
                1.0,
            )
        )
        result["reliability"] = float(observed_reliability)
        ordered = np.maximum.accumulate(
            [result["min"], result["q25"], result["q50"], result["q75"], result["max"]]
        )
        for field, value in zip(("min", "q25", "q50", "q75", "max"), ordered):
            result[field] = float(value)
        self._reliabilities.append(float(observed_reliability))
        return result

    def _pool_viewset(
        self, feature: str, records: Sequence[ProjectedMoment]
    ) -> tuple[ProjectedMoment, dict[str, float]]:
        ordered_records = tuple(sorted(records, key=lambda record: (len(record.dims), record.lexical_key)))
        levels: dict[int, list[ProjectedMoment]] = {}
        for record in ordered_records:
            levels.setdefault(len(record.dims), []).append(record)
        current: dict[str, float] | None = None
        for level in sorted(levels):
            pooled = self._convex_pool(levels[level])
            if current is None:
                current = pooled
                current["reliability"] = 1.0
            else:
                current = self._combine_level(current, pooled)
        if current is None:
            raise RuntimeError("multi-view pool unexpectedly empty")
        signature = hashlib.sha256(
            "|".join(record.lexical_key for record in ordered_records).encode("utf-8")
        ).hexdigest()
        synthetic_record = ProjectedMoment(
            feature=feature,
            dims=("__MULTIVIEW__",),
            key_values=(signature,),
            values={
                field: current[field]
                for field in ("n", "n_observed", "mean", "std", "q25", "q50", "q75", "min", "max")
            },
        )
        return synthetic_record, current

    def _multi_view_groups(
        self, frame: pd.DataFrame, feature: str
    ) -> tuple[
        list[tuple[ProjectedMoment, np.ndarray, Mapping[str, float]]],
        np.ndarray,
    ]:
        applicable: list[list[ProjectedMoment]] = [[] for _ in range(len(frame))]
        for dims in self.hierarchy:
            if dims and not all(dim in frame.columns for dim in dims):
                continue
            if not dims:
                record = self._record_for(feature, tuple(), tuple())
                if record is not None:
                    for row_records in applicable:
                        row_records.append(record)
                continue
            subset = frame[list(dims)].copy()
            subset["__position__"] = np.arange(len(frame), dtype=int)
            for key, group in subset.groupby(list(dims), dropna=False, sort=True):
                key_values = key if isinstance(key, tuple) else (key,)
                record = self._record_for(feature, dims, key_values)
                if record is None:
                    continue
                for position in group["__position__"].to_numpy(dtype=int):
                    applicable[position].append(record)
        grouped: dict[tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...], list[int]] = {}
        for position, records in enumerate(applicable):
            if not records:
                continue
            signature = tuple(
                record.index_key
                for record in sorted(records, key=lambda item: (len(item.dims), item.lexical_key))
            )
            grouped.setdefault(signature, []).append(position)
        output = []
        for signature, positions in sorted(grouped.items(), key=lambda item: repr(item[0])):
            records = [self.records[key] for key in signature]
            pooled_record, pooled_moment = self._pool_viewset(feature, records)
            output.append(
                (pooled_record, np.asarray(positions, dtype=int), pooled_moment)
            )
        return output, np.asarray([len(records) for records in applicable], dtype=float)

    def _named_rng(self, record: ProjectedMoment, purpose: str) -> np.random.Generator:
        material = f"{self.seed}|{record.lexical_key}|{purpose}".encode("utf-8")
        named_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little")
        return np.random.default_rng(named_seed)

    @staticmethod
    def _clip_bounds(values: np.ndarray, feature_type: str, moment: Mapping[str, float]) -> np.ndarray:
        low = moment["min"]
        high = moment["max"]
        if feature_type == "rate":
            low, high = max(low, 0.0), min(high, 1.0)
        elif feature_type == "score":
            low = max(low, 0.0)
            if high > 100.0:
                high = 100.0
        if np.isfinite(low):
            values = np.maximum(values, low)
        if np.isfinite(high):
            values = np.minimum(values, high)
        return values

    def _parametric_values(
        self, record: ProjectedMoment, moment: Mapping[str, float], size: int
    ) -> np.ndarray:
        if size <= 0:
            return np.empty(0, dtype=float)
        rng = self._named_rng(record, "parametric-values")
        mean = moment["mean"]
        std = max(moment["std"], 0.0)
        feature_type = safe_feature_type(record.feature, moment)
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
                values = np.zeros(size)
            elif variance > mean:
                probability = float(np.clip(mean / variance, 1e-4, 0.999))
                shape = max(mean * probability / (1.0 - probability), 1e-3)
                values = rng.negative_binomial(shape, probability, size=size)
            else:
                values = rng.poisson(max(mean, 0.0), size=size)
        else:
            values = rng.normal(mean, std if std > 0.0 else 1e-6, size=size)
        values = self._clip_bounds(np.asarray(values, dtype=float), feature_type, moment)
        return np.round(values) if feature_type == "count" else values

    def _stratified_values(
        self, record: ProjectedMoment, moment: Mapping[str, float], size: int
    ) -> np.ndarray:
        if size <= 0:
            return np.empty(0, dtype=float)
        probabilities = np.asarray([0.0, 0.25, 0.50, 0.75, 1.0], dtype=float)
        anchors = np.asarray(
            [moment["min"], moment["q25"], moment["q50"], moment["q75"], moment["max"]],
            dtype=float,
        )
        anchors = np.maximum.accumulate(anchors)
        uniforms = (np.arange(size, dtype=float) + 0.5) / size
        values = np.interp(uniforms, probabilities, anchors)
        target_mean = moment["mean"]
        target_std = max(moment["std"], 0.0)
        feature_type = safe_feature_type(record.feature, moment)
        for _ in range(3):
            current_std = float(values.std(ddof=1)) if size > 1 else 0.0
            if current_std > 1e-12 and target_std > 0.0:
                values = (values - values.mean()) * (target_std / current_std) + target_mean
            else:
                values = values - values.mean() + target_mean
            values = self._clip_bounds(values, feature_type, moment)
        return np.round(values) if feature_type == "count" else values.astype(float)

    @staticmethod
    def _largest_remainder_missing(
        groups: Sequence[tuple[ProjectedMoment, np.ndarray, Mapping[str, float]]]
    ) -> dict[tuple[str, str, tuple[tuple[str, str], ...]], int]:
        expected = [len(positions) * float(moment["missing_rate"]) for _, positions, moment in groups]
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

    def generate(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.reset_index(drop=True).copy()
        assigned_rows = 0
        requested_rows = len(out) * len(self.feature_subset)
        corrected_types: set[str] = set()
        view_counts: list[float] = []
        for feature in self.feature_subset:
            if self.multi_view:
                groups, feature_view_counts = self._multi_view_groups(out, feature)
                view_counts.extend(feature_view_counts[feature_view_counts > 0].tolist())
            else:
                assignments = self._assignments(out, feature)
                groups = [
                    (self.records[key], positions, self._effective_moment(self.records[key]))
                    for key, positions in assignments.items()
                ]
            values = np.full(len(out), np.nan, dtype=float)
            missing_counts = (
                self._largest_remainder_missing(groups)
                if self.stratified_quantiles
                else {}
            )
            for record, positions, moment in groups:
                assigned_rows += len(positions)
                if legacy_feature_type(feature, dict(moment)) != safe_feature_type(feature, moment):
                    corrected_types.add(feature)
                if self.stratified_quantiles:
                    missing_count = missing_counts[record.index_key]
                    observed_count = len(positions) - missing_count
                    sampled = self._stratified_values(record, moment, observed_count)
                    row_order = self._named_rng(record, "row-permutation").permutation(positions)
                    observed_positions = row_order[missing_count:]
                    value_order = self._named_rng(record, "value-permutation").permutation(observed_count)
                    values[observed_positions] = sampled[value_order]
                else:
                    sampled = self._parametric_values(record, moment, len(positions))
                    miss_rng = self._named_rng(record, "bernoulli-missingness")
                    sampled[miss_rng.random(len(positions)) < moment["missing_rate"]] = np.nan
                    values[positions] = sampled
            out[feature] = values
        reliabilities = np.asarray(self._reliabilities, dtype=float)
        self.diagnostics = NumericDiagnostics(
            feature_count=len(self.feature_subset),
            assigned_row_count=int(assigned_rows),
            requested_row_count=int(requested_rows),
            assignment_coverage=(assigned_rows / requested_rows if requested_rows else np.nan),
            shrinkage_record_count=len(reliabilities),
            reliability_mean=float(reliabilities.mean()) if len(reliabilities) else np.nan,
            reliability_min=float(reliabilities.min()) if len(reliabilities) else np.nan,
            reliability_max=float(reliabilities.max()) if len(reliabilities) else np.nan,
            exact_missing_allocation=self.stratified_quantiles,
            seed_role=(
                "within-stratum permutation only"
                if self.stratified_quantiles
                else "named parametric draws and missingness"
            ),
            multi_view_pooling=self.multi_view,
            mean_applicable_view_count=(
                float(np.mean(view_counts)) if view_counts else np.nan
            ),
            multi_view_row_fraction=(
                float(np.mean(np.asarray(view_counts) > 1.0)) if view_counts else 0.0
            ),
            accessed_moment_fields=tuple(sorted(self.accessed_fields)),
            corrected_feature_types=tuple(sorted(corrected_types)),
        )
        return out


def classification_mismatches(card: SummaryCard, schema: DatasetSpec) -> tuple[str, ...]:
    global_moments = {
        str(record.get("feature")): record
        for record in card.numeric_moments
        if str(record.get("group_dims", "")) == ""
    }
    mismatches = []
    for feature in schema.numeric_cols:
        moment = global_moments.get(feature)
        if moment is None:
            continue
        if legacy_feature_type(feature, moment) != safe_feature_type(feature, moment):
            mismatches.append(feature)
    return tuple(sorted(mismatches))


def _matching_positions(
    frame: pd.DataFrame,
    moment: Mapping[str, Any],
    *,
    observed_mask: np.ndarray,
) -> np.ndarray:
    dims_text = str(moment.get("group_dims", ""))
    dims = tuple(dims_text.split("|")) if dims_text else tuple()
    mask = observed_mask.copy()
    for dim in dims:
        if dim not in frame.columns or dim not in moment:
            return np.empty(0, dtype=int)
        reference = _canonical_key_value(moment[dim])
        mask &= frame[dim].map(_canonical_key_value).map(
            lambda value: value == reference
        ).to_numpy(dtype=bool)
    return np.flatnonzero(mask)


def simultaneous_mean_projection(
    frame: pd.DataFrame,
    card: SummaryCard,
    schema: DatasetSpec,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Order-invariant minimum-information projection onto all released means.

    The diagonal geometry is the released target-conditional variance.  A
    canonical Moore-Penrose pseudoinverse handles overlap and redundant views
    simultaneously, rather than counting them as independent experts.
    """

    out = frame.reset_index(drop=True).copy()
    before_scaled: list[float] = []
    after_scaled: list[float] = []
    constraints_total = 0
    unconstrained_bound_violations = 0
    semantic_adjustments = 0
    observed_total = 0
    for feature in schema.numeric_cols:
        values = pd.to_numeric(out[feature], errors="coerce").to_numpy(dtype=float)
        observed_mask = np.isfinite(values)
        observed_positions = np.flatnonzero(observed_mask)
        if not len(observed_positions):
            continue
        position_to_column = np.full(len(out), -1, dtype=int)
        position_to_column[observed_positions] = np.arange(len(observed_positions))
        feature_moments = [
            moment
            for moment in card.numeric_moments
            if str(moment.get("feature", "")) == feature
            and str(moment.get("group_dims", "")) != ""
            and str(moment.get("group_dims", "")) != "GLOBAL_CORRELATION"
        ]
        dims_sets = sorted(
            {str(moment.get("group_dims", "")) for moment in feature_moments}
        )
        group_positions: dict[
            tuple[str, tuple[tuple[str, str], ...]], np.ndarray
        ] = {}
        for dims_text in dims_sets:
            dims = tuple(dims_text.split("|"))
            subset = out.iloc[observed_positions][list(dims)].copy()
            subset["__position__"] = observed_positions
            for key, group in subset.groupby(list(dims), dropna=False, sort=True):
                key_values = key if isinstance(key, tuple) else (key,)
                canonical_key = tuple(
                    _canonical_key_value(value) for value in key_values
                )
                group_positions[(dims_text, canonical_key)] = group[
                    "__position__"
                ].to_numpy(dtype=int)
        constraint_positions: list[np.ndarray] = []
        targets: list[float] = []
        scales: list[float] = []
        for moment in sorted(
            feature_moments,
            key=lambda item: canonical_json(
                {
                    "dims": item.get("group_dims", ""),
                    "keys": {
                        dim: item.get(dim)
                        for dim in str(item.get("group_dims", "")).split("|")
                        if dim
                    },
                }
            ),
        ):
            dims_text = str(moment.get("group_dims", ""))
            dims = tuple(dims_text.split("|"))
            canonical_key = tuple(
                _canonical_key_value(moment[dim]) for dim in dims
            )
            positions = group_positions.get(
                (dims_text, canonical_key), np.empty(0, dtype=int)
            )
            if not len(positions):
                continue
            constraint_positions.append(position_to_column[positions])
            targets.append(float(moment["mean"]))
            scale = float(moment.get("std", 0.0) or 0.0)
            scales.append(scale if np.isfinite(scale) and scale > 1e-9 else 1.0)
        if not constraint_positions:
            continue
        matrix = np.zeros((len(constraint_positions), len(observed_positions)), dtype=float)
        for row_index, columns in enumerate(constraint_positions):
            matrix[row_index, columns] = 1.0 / len(columns)
        target_vector = np.asarray(targets, dtype=float)
        scale_vector = np.asarray(scales, dtype=float)
        observed_values = values[observed_positions]
        before_residual = matrix @ observed_values - target_vector

        target_variance_by_label: dict[tuple[str, str], float] = {}
        global_variance = 1.0
        for moment in card.numeric_moments:
            if str(moment.get("feature", "")) != feature:
                continue
            dims = str(moment.get("group_dims", ""))
            variance = max(float(moment.get("std", 0.0) or 0.0) ** 2, 1e-8)
            if dims == "":
                global_variance = variance
            elif dims == card.target_col and card.target_col in moment:
                target_variance_by_label[
                    _canonical_key_value(moment[card.target_col])
                ] = variance
        target_keys = out.iloc[observed_positions][card.target_col].map(
            _canonical_key_value
        )
        diagonal = target_keys.map(
            lambda key: target_variance_by_label.get(key, global_variance)
        ).to_numpy(dtype=float)
        gram = (matrix * diagonal[np.newaxis, :]) @ matrix.T
        dual = np.linalg.pinv(gram, rcond=1e-12, hermitian=True) @ (
            target_vector - matrix @ observed_values
        )
        projected_unconstrained = observed_values + diagonal * (matrix.T @ dual)

        global_moment = next(
            (
                moment
                for moment in card.numeric_moments
                if str(moment.get("feature", "")) == feature
                and str(moment.get("group_dims", "")) == ""
            ),
            None,
        )
        if global_moment is not None:
            low = float(global_moment.get("min", -np.inf))
            high = float(global_moment.get("max", np.inf))
            unconstrained_bound_violations += int(
                ((projected_unconstrained < low) | (projected_unconstrained > high)).sum()
            )
        else:
            low, high = -np.inf, np.inf
        projected = np.clip(projected_unconstrained, low, high)
        if global_moment is not None and safe_feature_type(feature, global_moment) == "count":
            projected = np.round(projected)
        semantic_adjustments += int(
            (~np.isclose(projected, projected_unconstrained, rtol=0.0, atol=1e-12)).sum()
        )
        after_residual = matrix @ projected - target_vector
        values[observed_positions] = projected
        out[feature] = values
        observed_total += len(projected)
        constraints_total += len(target_vector)
        before_scaled.extend((np.abs(before_residual) / scale_vector).tolist())
        after_scaled.extend((np.abs(after_residual) / scale_vector).tolist())
    diagnostics: dict[str, float | int] = {
        "projection_constraint_count": int(constraints_total),
        "projection_before_scaled_mean_abs_residual": (
            float(np.mean(before_scaled)) if before_scaled else np.nan
        ),
        "projection_after_scaled_mean_abs_residual": (
            float(np.mean(after_scaled)) if after_scaled else np.nan
        ),
        "projection_after_scaled_max_abs_residual": (
            float(np.max(after_scaled)) if after_scaled else np.nan
        ),
        "projection_unconstrained_bound_violation_rate": (
            unconstrained_bound_violations / observed_total if observed_total else np.nan
        ),
        "projection_semantic_adjustment_rate": (
            semantic_adjustments / observed_total if observed_total else np.nan
        ),
        "projection_bound_violation_rate": (
            0.0 if observed_total else np.nan
        ),
    }
    return out, diagnostics


_LEGACY_CACHE_KEY: tuple[str, int, int] | None = None
_LEGACY_CACHE_FRAME: pd.DataFrame | None = None


class _CardOnlyGenerator:
    method_name = "abstract"
    shrinkage = False
    stratified_quantiles = False

    def __init__(self, card: SummaryCard, schema: DatasetSpec, seed: int):
        self.card = json_roundtrip_card(card)
        self.schema = json_roundtrip_schema(schema)
        self.seed = int(seed)
        self.card_hash = canonical_sha256(self.card.to_dict())
        self.schema_hash = canonical_sha256(self.schema.to_dict())
        self.numeric_diagnostics: NumericDiagnostics | None = None
        self.projection_diagnostics: dict[str, float | int] = {}

    def _legacy(self, n: int | None) -> pd.DataFrame:
        global _LEGACY_CACHE_FRAME, _LEGACY_CACHE_KEY
        resolved_n = int(n or self.card.n)
        key = (self.card_hash, self.seed, resolved_n)
        if _LEGACY_CACHE_KEY != key or _LEGACY_CACHE_FRAME is None:
            _LEGACY_CACHE_FRAME = SummitLAGenerator(
                self.card, seed=self.seed
            ).generate(n=resolved_n)
            _LEGACY_CACHE_KEY = key
        return _LEGACY_CACHE_FRAME.copy()

    def component_manifest(self) -> dict[str, Any]:
        return {
            "method": self.method_name,
            "card_sha256": self.card_hash,
            "schema_sha256": self.schema_hash,
            "sidecar_bytes": 0,
            "raw_train_received": False,
            "heldout_received": False,
            "numeric_moment_field_allowlist": sorted(MOMENT_FIELD_ALLOWLIST),
            "group_key_field_allowlist": sorted(
                set(self.schema.categorical_cols + [self.schema.target_col])
            ),
        }


class CurrentSummitCardOnlyGenerator(_CardOnlyGenerator):
    method_name = "A_current_summit"

    def generate(self, n: int | None = None) -> pd.DataFrame:
        return self._legacy(n)

    def component_manifest(self) -> dict[str, Any]:
        return {
            **super().component_manifest(),
            "components": [
                "current ConditionalMomentSampler",
                "legacy substring type classification",
                "legacy parametric draws",
                "independent Bernoulli missingness",
            ],
            "legacy_numeric_fields_observed_in_source": [
                "feature",
                "group_dims",
                "mean",
                "std",
                "min",
                "max",
                "missing_rate",
            ],
        }


class ClassificationFixCardOnlyGenerator(_CardOnlyGenerator):
    method_name = "T_classification_fix"

    def generate(self, n: int | None = None) -> pd.DataFrame:
        out = self._legacy(n)
        features = classification_mismatches(self.card, self.schema)
        sampler = ExistingMomentNumericSampler(
            self.card,
            self.schema,
            self.seed + 101,
            shrinkage=False,
            stratified_quantiles=False,
            feature_subset=features,
        )
        out = sampler.generate(out)
        self.numeric_diagnostics = sampler.diagnostics
        return out

    def component_manifest(self) -> dict[str, Any]:
        return {
            **super().component_manifest(),
            "components": ["current SUMMIT", "safe type resampling of misclassified columns only"],
            "corrected_columns": list(classification_mismatches(self.card, self.schema)),
        }


class ShrunkParametricCardOnlyGenerator(_CardOnlyGenerator):
    method_name = "B_reliability_shrinkage"
    shrinkage = True

    def generate(self, n: int | None = None) -> pd.DataFrame:
        out = self._legacy(n)
        sampler = ExistingMomentNumericSampler(
            self.card,
            self.schema,
            self.seed + 101,
            shrinkage=True,
            stratified_quantiles=False,
        )
        out = sampler.generate(out)
        self.numeric_diagnostics = sampler.diagnostics
        return out

    def component_manifest(self) -> dict[str, Any]:
        return {
            **super().component_manifest(),
            "components": [
                "fixed root-n reliability hierarchical shrinkage",
                "safe token-and-bound type classification",
                "corrected variance-greater-than-mean count family",
                "named parametric draws",
            ],
        }


class StratifiedQuantileCardOnlyGenerator(_CardOnlyGenerator):
    method_name = "C_stratified_quantiles"
    stratified_quantiles = True

    def generate(self, n: int | None = None) -> pd.DataFrame:
        out = self._legacy(n)
        sampler = ExistingMomentNumericSampler(
            self.card,
            self.schema,
            self.seed + 101,
            shrinkage=False,
            stratified_quantiles=True,
        )
        out = sampler.generate(out)
        self.numeric_diagnostics = sampler.diagnostics
        return out

    def component_manifest(self) -> dict[str, Any]:
        return {
            **super().component_manifest(),
            "components": [
                "piecewise released-quantile inverse CDF",
                "deterministic stratified uniforms",
                "largest-remainder exact missing counts",
                "named seed used only for row/value permutations",
                "safe token-and-bound type classification",
            ],
        }


class MultiViewPoolingCardOnlyGenerator(_CardOnlyGenerator):
    method_name = "M_order_invariant_pooling"

    def generate(self, n: int | None = None) -> pd.DataFrame:
        out = self._legacy(n)
        sampler = ExistingMomentNumericSampler(
            self.card,
            self.schema,
            self.seed + 101,
            shrinkage=False,
            stratified_quantiles=False,
            multi_view=True,
        )
        out = sampler.generate(out)
        self.numeric_diagnostics = sampler.diagnostics
        return out

    def component_manifest(self) -> dict[str, Any]:
        return {
            **super().component_manifest(),
            "components": [
                "order-invariant same-level convex precision pooling (diagnostic approximation)",
                "recursive root-n reliability toward target/global",
                "overlapping views never selected by first-match Card order",
                "safe parametric sampling",
            ],
            "approximation_warning": (
                "Overlapping released margins are not independent; this diagnostic arm is "
                "reported separately from simultaneous projection."
            ),
        }


class ShrunkStratifiedNoProjectionCardOnlyGenerator(
    StratifiedQuantileCardOnlyGenerator
):
    method_name = "E_shrinkage_stratified_no_projection"
    shrinkage = True

    def generate(self, n: int | None = None) -> pd.DataFrame:
        out = self._legacy(n)
        sampler = ExistingMomentNumericSampler(
            self.card,
            self.schema,
            self.seed + 101,
            shrinkage=True,
            stratified_quantiles=True,
        )
        out = sampler.generate(out)
        self.numeric_diagnostics = sampler.diagnostics
        return out

    def component_manifest(self) -> dict[str, Any]:
        manifest = super().component_manifest()
        manifest["method"] = self.method_name
        manifest["components"] = [
            "fixed root-n reliability hierarchical shrinkage",
            *manifest["components"],
        ]
        return manifest


class ShrunkStratifiedCardOnlyGenerator(
    ShrunkStratifiedNoProjectionCardOnlyGenerator
):
    method_name = "D_shrinkage_stratified_projection"

    def generate(self, n: int | None = None) -> pd.DataFrame:
        out = super().generate(n)
        out, self.projection_diagnostics = simultaneous_mean_projection(
            out, self.card, self.schema
        )
        # Projection is deliberately implemented outside the sampler, so record
        # its fixed Card-field reads explicitly in the same diagnostics channel.
        # Group-key fields are already captured while the sampler projects every
        # released moment above.
        if self.numeric_diagnostics is not None:
            self.numeric_diagnostics = replace(
                self.numeric_diagnostics,
                accessed_moment_fields=tuple(
                    sorted(
                        set(self.numeric_diagnostics.accessed_moment_fields)
                        | PROJECTION_MOMENT_FIELDS
                    )
                ),
            )
        return out

    def component_manifest(self) -> dict[str, Any]:
        manifest = super().component_manifest()
        manifest["method"] = self.method_name
        manifest["components"] = [
            *manifest["components"],
            "simultaneous minimum-information projection of all released conditional means",
            "canonical Moore-Penrose pseudoinverse; no order or lambda",
        ]
        return manifest


GENERATOR_CLASSES = (
    CurrentSummitCardOnlyGenerator,
    ClassificationFixCardOnlyGenerator,
    ShrunkParametricCardOnlyGenerator,
    StratifiedQuantileCardOnlyGenerator,
    MultiViewPoolingCardOnlyGenerator,
    ShrunkStratifiedNoProjectionCardOnlyGenerator,
    ShrunkStratifiedCardOnlyGenerator,
)

GENERATOR_BY_METHOD = {
    generator_class.method_name: generator_class
    for generator_class in GENERATOR_CLASSES
}


def generator_constructor_has_only_parity_inputs(generator_class: type[_CardOnlyGenerator]) -> bool:
    parameters = tuple(inspect.signature(generator_class.__init__).parameters)
    return parameters == ("self", "card", "schema", "seed")


def numeric_multiset_signature(
    frame: pd.DataFrame,
    *,
    feature: str,
    strata: Sequence[str],
) -> tuple[tuple[str, tuple[float, ...], int], ...]:
    rows = []
    for key, group in frame.groupby(list(strata), dropna=False, sort=True):
        values = pd.to_numeric(group[feature], errors="coerce")
        key_tuple = key if isinstance(key, tuple) else (key,)
        rows.append(
            (
                repr(tuple(_canonical_key_value(value) for value in key_tuple)),
                tuple(np.sort(values.dropna().to_numpy(dtype=float)).tolist()),
                int(values.isna().sum()),
            )
        )
    return tuple(rows)


def hierarchy_shadowing_diagnostics(
    categorical_frame: pd.DataFrame,
    card: SummaryCard,
    schema: DatasetSpec,
) -> pd.DataFrame:
    """Aggregate how current first-match hierarchy shadows applicable views."""

    sampler = ExistingMomentNumericSampler(
        card,
        schema,
        seed=0,
        shrinkage=False,
        stratified_quantiles=False,
        feature_subset=schema.numeric_cols,
    )
    hierarchy_columns = tuple(
        dict.fromkeys(
            dim for dims in sampler.hierarchy for dim in dims if dim
        )
    )
    combinations = (
        categorical_frame.groupby(list(hierarchy_columns), dropna=False, sort=True)
        .size()
        .reset_index(name="row_count")
    )
    first_intersection = (
        "|".join((*card.intersectional_pairs[0], card.target_col))
        if card.intersectional_pairs
        else ""
    )
    accumulator: dict[str, dict[str, Any]] = {}
    for feature in schema.numeric_cols:
        accumulator[feature] = {
            "assigned": 0,
            "first_intersection": 0,
            "multiple_views": 0,
            "same_level_alternative": 0,
            "same_level_higher_support": 0,
            "higher_support_ratio_weighted_sum": 0.0,
            "higher_support_weight": 0,
            "chosen_dims": set(),
            "available_dims": set(),
        }
    for row in combinations.itertuples(index=False):
        weight = int(row.row_count)
        values = {column: getattr(row, column) for column in hierarchy_columns}
        for feature in schema.numeric_cols:
            applicable: list[ProjectedMoment] = []
            for dims in sampler.hierarchy:
                record = sampler._record_for(
                    feature, dims, tuple(values[dim] for dim in dims)
                )
                if record is not None:
                    applicable.append(record)
            if not applicable:
                continue
            chosen = applicable[0]
            stats = accumulator[feature]
            stats["assigned"] += weight
            chosen_dims = "|".join(chosen.dims)
            stats["chosen_dims"].add(chosen_dims)
            stats["available_dims"].update("|".join(record.dims) for record in applicable)
            if chosen_dims == first_intersection:
                stats["first_intersection"] += weight
            if len(applicable) > 1:
                stats["multiple_views"] += weight
            same_level = [
                record
                for record in applicable[1:]
                if len(record.dims) == len(chosen.dims)
            ]
            if same_level:
                stats["same_level_alternative"] += weight
                chosen_support = max(float(chosen.values["n_observed"]), 1.0)
                best_support = max(float(record.values["n_observed"]) for record in same_level)
                if best_support > chosen_support:
                    stats["same_level_higher_support"] += weight
                    stats["higher_support_ratio_weighted_sum"] += (
                        weight * best_support / chosen_support
                    )
                    stats["higher_support_weight"] += weight
    rows = []
    for feature, stats in accumulator.items():
        assigned = int(stats["assigned"])
        higher_weight = int(stats["higher_support_weight"])
        rows.append(
            {
                "feature": feature,
                "assigned_row_count": assigned,
                "first_intersection_assignment_count": int(
                    stats["first_intersection"]
                ),
                "first_intersection_assignment_rate": (
                    stats["first_intersection"] / assigned if assigned else np.nan
                ),
                "multiple_applicable_view_rate": (
                    stats["multiple_views"] / assigned if assigned else np.nan
                ),
                "multiple_applicable_view_count": int(stats["multiple_views"]),
                "same_level_alternative_rate": (
                    stats["same_level_alternative"] / assigned if assigned else np.nan
                ),
                "same_level_alternative_count": int(
                    stats["same_level_alternative"]
                ),
                "same_level_higher_support_rate": (
                    stats["same_level_higher_support"] / assigned if assigned else np.nan
                ),
                "same_level_higher_support_count": int(
                    stats["same_level_higher_support"]
                ),
                "higher_support_ratio_weighted_sum": float(
                    stats["higher_support_ratio_weighted_sum"]
                ),
                "higher_support_ratio_weight": higher_weight,
                "higher_support_ratio_mean_when_shadowed": (
                    stats["higher_support_ratio_weighted_sum"] / higher_weight
                    if higher_weight
                    else np.nan
                ),
                "chosen_dimension_count": len(stats["chosen_dims"]),
                "applicable_dimension_count": len(stats["available_dims"]),
            }
        )
    return pd.DataFrame(rows)
