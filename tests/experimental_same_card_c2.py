"""Tests-only post-C assigned-stratum moment calibration.

C2 consumes exactly the same serialized S4 Card, schema, and named seed as C.
It adds no statistic or stochastic draw.  After C samples each numeric feature,
C2 revisits C's actual first-match assigned moment strata and applies a positive
affine transform toward the already released mean/std.  A deterministic
semantic projection then enforces Card bounds, repairs the feasible mean, and
rounds count variables while preserving weak rank and the missing mask.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from experimental_same_card_numeric import (
    MOMENT_FIELD_ALLOWLIST,
    ExistingMomentNumericSampler,
    StratifiedQuantileCardOnlyGenerator,
    _finite_float,
    safe_feature_type,
)
from summit_la.config import DatasetSpec
from summit_la.summary.card import SummaryCard


C2_METHOD = "C2_assigned_moment_calibration"


def _semantic_bounds(
    feature_type: str, moment: Mapping[str, float]
) -> tuple[float, float]:
    low = _finite_float(moment.get("min"), -np.inf)
    high = _finite_float(moment.get("max"), np.inf)
    if feature_type == "rate":
        low, high = max(low, 0.0), min(high, 1.0)
    elif feature_type == "score":
        low, high = max(low, 0.0), min(high, 100.0)
    if low > high:
        low = high
    return float(low), float(high)


def _clip(values: np.ndarray, low: float, high: float) -> np.ndarray:
    out = np.asarray(values, dtype=float)
    if np.isfinite(low):
        out = np.maximum(out, low)
    if np.isfinite(high):
        out = np.minimum(out, high)
    return out


def _repair_continuous_mean(
    values: np.ndarray,
    *,
    target_mean: float,
    low: float,
    high: float,
) -> np.ndarray:
    """Find the canonical common shift whose clipped mean is the target."""

    if not len(values):
        return values.copy()
    feasible_target = float(np.clip(target_mean, low, high))
    values = _clip(values, low, high)
    if np.isclose(values.mean(), feasible_target, atol=1e-12, rtol=0.0):
        return values
    if not np.isfinite(low) and not np.isfinite(high):
        return values + (feasible_target - float(values.mean()))

    center = feasible_target - float(values.mean())
    step = max(float(values.std(ddof=0)), abs(feasible_target), 1.0)
    lower = center - step
    upper = center + step

    def shifted_mean(delta: float) -> float:
        return float(_clip(values + delta, low, high).mean())

    for _ in range(64):
        if shifted_mean(lower) <= feasible_target:
            break
        step *= 2.0
        lower -= step
    for _ in range(64):
        if shifted_mean(upper) >= feasible_target:
            break
        step *= 2.0
        upper += step
    for _ in range(64):
        midpoint = 0.5 * (lower + upper)
        if shifted_mean(midpoint) < feasible_target:
            lower = midpoint
        else:
            upper = midpoint
    return _clip(values + 0.5 * (lower + upper), low, high)


def _round_count_with_exact_feasible_mean(
    values: np.ndarray,
    *,
    target_mean: float,
    low: float,
    high: float,
) -> np.ndarray:
    """Monotone largest-remainder rounding to the nearest feasible total."""

    if not len(values):
        return values.copy()
    integer_low = int(np.ceil(low)) if np.isfinite(low) else np.iinfo(np.int64).min // 4
    integer_high = int(np.floor(high)) if np.isfinite(high) else np.iinfo(np.int64).max // 4
    target_total = int(np.rint(float(target_mean) * len(values)))
    target_total = int(
        np.clip(target_total, integer_low * len(values), integer_high * len(values))
    )
    clipped = np.clip(values, integer_low, integer_high)
    base = np.floor(clipped).astype(np.int64)
    needed = target_total - int(base.sum())
    if needed < 0:
        # Defensive only: exact continuous mean repair makes this mathematically
        # unnecessary except for floating-point edge cases.
        base = np.ceil(clipped).astype(np.int64)
        needed = target_total - int(base.sum())
        if needed > 0:
            raise RuntimeError("count mean repair bracket inconsistency")
        fractions = base.astype(float) - clipped
        candidates = [index for index in range(len(base)) if base[index] > integer_low]
        order = sorted(candidates, key=lambda index: (-fractions[index], index))
        for index in order[: -needed]:
            base[index] -= 1
        needed = 0
    elif needed:
        fractions = clipped - base.astype(float)
        candidates = [index for index in range(len(base)) if base[index] < integer_high]
        order = sorted(candidates, key=lambda index: (-fractions[index], -index))
        if needed > len(order):
            raise RuntimeError("count mean repair target is not feasible")
        base[np.asarray(order[:needed], dtype=int)] += 1
        needed = 0
    if needed or int(base.sum()) != target_total:
        raise RuntimeError("count mean repair failed")
    if np.any(np.diff(base) < 0):
        raise RuntimeError("count mean repair violated sorted rank")
    return base.astype(float)


def _errors(values: np.ndarray, moment: Mapping[str, float]) -> dict[str, float]:
    target_std = max(_finite_float(moment.get("std")), 0.0)
    scale = target_std if target_std > 1e-9 else 1.0
    if not len(values):
        return {
            "mean_scaled_error": np.nan,
            "std_scaled_error": np.nan,
            "quantile_scaled_error": np.nan,
        }
    observed_std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    observed_quantiles = np.quantile(values, [0.25, 0.50, 0.75])
    target_quantiles = np.asarray(
        [moment["q25"], moment["q50"], moment["q75"]], dtype=float
    )
    return {
        "mean_scaled_error": abs(float(values.mean()) - float(moment["mean"])) / scale,
        "std_scaled_error": abs(observed_std - target_std) / scale,
        "quantile_scaled_error": float(
            np.mean(np.abs(observed_quantiles - target_quantiles)) / scale
        ),
    }


def calibrate_observed_values(
    values: Sequence[float] | np.ndarray,
    *,
    feature: str,
    moment: Mapping[str, float],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Calibrate one observed stratum without randomness or row reordering."""

    source = np.asarray(values, dtype=float)
    if not np.isfinite(source).all():
        raise ValueError("calibrate_observed_values accepts observed finite values only")
    if not len(source):
        return source.copy(), {
            "observed_count": 0,
            "rank_violation_count": 0,
            "bound_violation_count": 0,
            "noninteger_count": 0,
            "affine_std_identifiable": False,
            **{f"pre_{key}": value for key, value in _errors(source, moment).items()},
            **{f"post_{key}": value for key, value in _errors(source, moment).items()},
        }

    order = np.argsort(source, kind="mergesort")
    ranked = source[order]
    target_mean = _finite_float(moment.get("mean"))
    target_std = max(_finite_float(moment.get("std")), 0.0)
    source_std = float(ranked.std(ddof=1)) if len(ranked) > 1 else 0.0
    identifiable = bool(source_std > 1e-12 or target_std <= 1e-12)
    if target_std <= 1e-12:
        transformed = np.full(len(ranked), target_mean, dtype=float)
    elif source_std > 1e-12:
        transformed = (
            (ranked - float(ranked.mean())) * (target_std / source_std)
            + target_mean
        )
    else:
        transformed = ranked - float(ranked.mean()) + target_mean

    feature_type = safe_feature_type(feature, moment)
    low, high = _semantic_bounds(feature_type, moment)
    transformed = _repair_continuous_mean(
        _clip(transformed, low, high),
        target_mean=target_mean,
        low=low,
        high=high,
    )
    if feature_type == "count":
        transformed = _round_count_with_exact_feasible_mean(
            transformed,
            target_mean=target_mean,
            low=low,
            high=high,
        )

    calibrated = np.empty(len(source), dtype=float)
    calibrated[order] = transformed
    ranked_post = calibrated[order]
    rank_violations = int(np.sum(np.diff(ranked_post) < -1e-10))
    bound_violations = int(
        np.sum(
            ((ranked_post < low - 1e-10) if np.isfinite(low) else False)
            | ((ranked_post > high + 1e-10) if np.isfinite(high) else False)
        )
    )
    noninteger = (
        int(np.sum(np.abs(ranked_post - np.rint(ranked_post)) > 1e-10))
        if feature_type == "count"
        else 0
    )
    return calibrated, {
        "observed_count": len(source),
        "feature_type": feature_type,
        "rank_violation_count": rank_violations,
        "bound_violation_count": bound_violations,
        "noninteger_count": noninteger,
        "affine_std_identifiable": identifiable,
        **{f"pre_{key}": value for key, value in _errors(source, moment).items()},
        **{f"post_{key}": value for key, value in _errors(calibrated, moment).items()},
    }


@dataclass(frozen=True)
class AssignedCalibrationDiagnostics:
    feature_count: int
    assigned_stratum_count: int
    calibrated_observed_count: int
    empty_or_all_missing_stratum_count: int
    unidentifiable_std_stratum_count: int
    missing_mask_preserved: bool
    rank_violation_count: int
    bound_violation_count: int
    noninteger_count: int
    changed_observed_value_rate: float
    accessed_moment_fields: tuple[str, ...]
    pre_mean_scaled_error: float
    post_mean_scaled_error: float
    pre_std_scaled_error: float
    post_std_scaled_error: float
    pre_quantile_scaled_error: float
    post_quantile_scaled_error: float
    pre_mean_scaled_error_row_weighted: float
    post_mean_scaled_error_row_weighted: float
    pre_std_scaled_error_row_weighted: float
    post_std_scaled_error_row_weighted: float
    pre_quantile_scaled_error_row_weighted: float
    post_quantile_scaled_error_row_weighted: float

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class AssignedMomentCalibrator:
    def __init__(self, card: SummaryCard, schema: DatasetSpec, seed: int):
        self.sampler = ExistingMomentNumericSampler(
            card,
            schema,
            seed,
            shrinkage=False,
            stratified_quantiles=True,
        )
        self.schema = schema
        self.diagnostics: AssignedCalibrationDiagnostics | None = None
        self.feature_diagnostics: tuple[dict[str, Any], ...] = tuple()

    @staticmethod
    def _average(
        rows: Sequence[Mapping[str, Any]], field: str, *, weighted: bool
    ) -> float:
        valid = [row for row in rows if np.isfinite(float(row[field]))]
        if not valid:
            return np.nan
        values = np.asarray([float(row[field]) for row in valid], dtype=float)
        if not weighted:
            return float(values.mean())
        weights = np.asarray([int(row["observed_count"]) for row in valid], dtype=float)
        return float(np.average(values, weights=weights))

    def calibrate(self, frame: pd.DataFrame) -> pd.DataFrame:
        source = frame.reset_index(drop=True)
        out = source.copy()
        rows: list[dict[str, Any]] = []
        assigned_strata = 0
        empty_strata = 0
        changed = 0
        observed_total = 0
        missing_before = source[self.schema.numeric_cols].isna()

        for feature in self.schema.numeric_cols:
            assignments = self.sampler._assignments(out, feature)
            values = pd.to_numeric(out[feature], errors="coerce").to_numpy(dtype=float)
            for key, positions in assignments.items():
                assigned_strata += 1
                observed_positions = positions[np.isfinite(values[positions])]
                if not len(observed_positions):
                    empty_strata += 1
                    continue
                record = self.sampler.records[key]
                moment = self.sampler._effective_moment(record)
                before = values[observed_positions].copy()
                after, diagnostics = calibrate_observed_values(
                    before, feature=feature, moment=moment
                )
                values[observed_positions] = after
                changed += int(np.sum(np.abs(after - before) > 1e-12))
                observed_total += len(before)
                rows.append({"feature": feature, **diagnostics})
            out[feature] = values

        missing_after = out[self.schema.numeric_cols].isna()
        self.diagnostics = AssignedCalibrationDiagnostics(
            feature_count=len(self.schema.numeric_cols),
            assigned_stratum_count=assigned_strata,
            calibrated_observed_count=observed_total,
            empty_or_all_missing_stratum_count=empty_strata,
            unidentifiable_std_stratum_count=sum(
                not bool(row["affine_std_identifiable"]) for row in rows
            ),
            missing_mask_preserved=missing_before.equals(missing_after),
            rank_violation_count=sum(int(row["rank_violation_count"]) for row in rows),
            bound_violation_count=sum(int(row["bound_violation_count"]) for row in rows),
            noninteger_count=sum(int(row["noninteger_count"]) for row in rows),
            changed_observed_value_rate=(changed / observed_total if observed_total else np.nan),
            accessed_moment_fields=tuple(sorted(self.sampler.accessed_fields)),
            pre_mean_scaled_error=self._average(rows, "pre_mean_scaled_error", weighted=False),
            post_mean_scaled_error=self._average(rows, "post_mean_scaled_error", weighted=False),
            pre_std_scaled_error=self._average(rows, "pre_std_scaled_error", weighted=False),
            post_std_scaled_error=self._average(rows, "post_std_scaled_error", weighted=False),
            pre_quantile_scaled_error=self._average(
                rows, "pre_quantile_scaled_error", weighted=False
            ),
            post_quantile_scaled_error=self._average(
                rows, "post_quantile_scaled_error", weighted=False
            ),
            pre_mean_scaled_error_row_weighted=self._average(
                rows, "pre_mean_scaled_error", weighted=True
            ),
            post_mean_scaled_error_row_weighted=self._average(
                rows, "post_mean_scaled_error", weighted=True
            ),
            pre_std_scaled_error_row_weighted=self._average(
                rows, "pre_std_scaled_error", weighted=True
            ),
            post_std_scaled_error_row_weighted=self._average(
                rows, "post_std_scaled_error", weighted=True
            ),
            pre_quantile_scaled_error_row_weighted=self._average(
                rows, "pre_quantile_scaled_error", weighted=True
            ),
            post_quantile_scaled_error_row_weighted=self._average(
                rows, "post_quantile_scaled_error", weighted=True
            ),
        )
        feature_diagnostics = []
        for feature in self.schema.numeric_cols:
            feature_rows = [row for row in rows if row["feature"] == feature]
            feature_diagnostics.append(
                {
                    "feature": feature,
                    "stratum_count": len(feature_rows),
                    "observed_count": sum(
                        int(row["observed_count"]) for row in feature_rows
                    ),
                    "pre_mean_scaled_error": self._average(
                        feature_rows, "pre_mean_scaled_error", weighted=False
                    ),
                    "post_mean_scaled_error": self._average(
                        feature_rows, "post_mean_scaled_error", weighted=False
                    ),
                    "pre_std_scaled_error": self._average(
                        feature_rows, "pre_std_scaled_error", weighted=False
                    ),
                    "post_std_scaled_error": self._average(
                        feature_rows, "post_std_scaled_error", weighted=False
                    ),
                    "pre_quantile_scaled_error": self._average(
                        feature_rows, "pre_quantile_scaled_error", weighted=False
                    ),
                    "post_quantile_scaled_error": self._average(
                        feature_rows, "post_quantile_scaled_error", weighted=False
                    ),
                    "rank_violation_count": sum(
                        int(row["rank_violation_count"]) for row in feature_rows
                    ),
                    "bound_violation_count": sum(
                        int(row["bound_violation_count"]) for row in feature_rows
                    ),
                    "noninteger_count": sum(
                        int(row["noninteger_count"]) for row in feature_rows
                    ),
                }
            )
        self.feature_diagnostics = tuple(feature_diagnostics)
        return out


class CalibratedStratifiedCardOnlyGenerator(StratifiedQuantileCardOnlyGenerator):
    method_name = C2_METHOD

    def generate(self, n: int | None = None) -> pd.DataFrame:
        out = super().generate(n)
        calibrator = AssignedMomentCalibrator(self.card, self.schema, self.seed + 101)
        out = calibrator.calibrate(out)
        self.calibration_diagnostics = calibrator.diagnostics
        self.calibration_feature_diagnostics = calibrator.feature_diagnostics
        if self.numeric_diagnostics is not None and calibrator.diagnostics is not None:
            self.numeric_diagnostics = replace(
                self.numeric_diagnostics,
                accessed_moment_fields=tuple(
                    sorted(
                        set(self.numeric_diagnostics.accessed_moment_fields)
                        | set(calibrator.diagnostics.accessed_moment_fields)
                    )
                ),
            )
        return out

    def component_manifest(self) -> dict[str, Any]:
        manifest = super().component_manifest()
        manifest["method"] = self.method_name
        manifest["components"] = [
            *manifest["components"],
            "post-C actual-assigned-stratum positive affine mean/std calibration",
            "deterministic Card-bound clipping and feasible mean repair",
            "monotone largest-remainder rounding for count features",
            "missing mask and weak rank preserved; no additional RNG",
        ]
        manifest["calibration_objective"] = (
            "existing released assigned-stratum mean/std only; no utility or held-out data"
        )
        manifest["additional_card_fields"] = []
        return manifest


assert MOMENT_FIELD_ALLOWLIST == frozenset(
    {"feature", "group_dims", "n", "n_observed", "mean", "std", "q25", "q50", "q75", "min", "max"}
)
