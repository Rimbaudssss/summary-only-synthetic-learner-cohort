"""Card-only joint outcome compilation for SUMMIT-LA.

The compiler assigns one coherent binary outcome to a suppression-aware
categorical and global-numeric feature skeleton.  It consumes only statistics
already present in the released Summary Card.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from summit_la.generation.numeric import (
    AdaptiveSparseMomentConfig,
    AdaptiveSparseMomentSampler,
    SUMMIT_NUMERIC_ACTIVATION_EFFECT,
    SUMMIT_NUMERIC_MAX_ACTIVE_FEATURES,
    SUMMIT_NUMERIC_STRONG_EFFECT,
    SUMMIT_NUMERIC_WEAK_MODE_STRENGTH,
)
from summit_la.randomness import named_stream_seed
from summit_la.summary.card import SummaryCard


SUMMIT_OUTCOME_COMPILATION = "support_gated_additive_joint_outcome"
SUMMIT_OUTCOME_MIN_CLASS_SUPPORT = 500
SUMMIT_OUTCOME_NUMERIC_WEIGHT = 4.0
SUMMIT_OUTCOME_NUMERIC_CONSTRAINT_WEIGHT = 1.0
SUMMIT_OUTCOME_NUMERIC_EVIDENCE = True
SUMMIT_OUTCOME_SAMPLE_SIZE_PRIOR = 3_000.0
SUMMIT_OUTCOME_LATENT_ANCHOR = 1.0
SUMMIT_OUTCOME_CATEGORY_C = 0.25
SUMMIT_OUTCOME_CANDIDATE_DRAWS = 16


@dataclass(frozen=True)
class OutcomeCompilerConfig:
    """Global compiler parameters exposed for reproducible calibration."""

    minimum_class_support: int = SUMMIT_OUTCOME_MIN_CLASS_SUPPORT
    numeric_weight: float = SUMMIT_OUTCOME_NUMERIC_WEIGHT
    numeric_constraint_weight: float = SUMMIT_OUTCOME_NUMERIC_CONSTRAINT_WEIGHT
    use_numeric_evidence: bool = SUMMIT_OUTCOME_NUMERIC_EVIDENCE
    sample_size_prior: float = SUMMIT_OUTCOME_SAMPLE_SIZE_PRIOR
    latent_anchor: float = SUMMIT_OUTCOME_LATENT_ANCHOR
    category_c: float = SUMMIT_OUTCOME_CATEGORY_C
    candidate_draws: int = SUMMIT_OUTCOME_CANDIDATE_DRAWS
    sampling_temperature: float = 1.0
    effect_cap: float = 1.5
    activation_effect: float = SUMMIT_NUMERIC_ACTIVATION_EFFECT
    strong_effect: float = SUMMIT_NUMERIC_STRONG_EFFECT
    max_active_features: int = SUMMIT_NUMERIC_MAX_ACTIVE_FEATURES
    weak_mode_strength: float = SUMMIT_NUMERIC_WEAK_MODE_STRENGTH

    def numeric_gate_config(self) -> AdaptiveSparseMomentConfig:
        """Return the numeric-gate settings used by the joint compiler."""

        return AdaptiveSparseMomentConfig(
            activation_effect=self.activation_effect,
            strong_effect=self.strong_effect,
            max_active_features=self.max_active_features,
            weak_mode_strength=self.weak_mode_strength,
        )


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if np.isfinite(result) else default


def _calibrate_intercept(scores: np.ndarray, target_rate: float) -> float:
    target_rate = float(np.clip(target_rate, 1e-6, 1.0 - 1e-6))
    lower, upper = -40.0, 40.0
    for _ in range(100):
        middle = (lower + upper) / 2.0
        if float(expit(scores + middle).mean()) < target_rate:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2.0


class SupportGatedOutcomeCompiler:
    """Compile categorical and selected numeric evidence into one outcome.

    The compiler is active only when the card contains target-conditioned
    numeric moments and both outcome classes have adequate released support.
    Otherwise SUMMIT-LA retains its adaptive sparse moment sampler.
    """

    def __init__(
        self,
        card: SummaryCard,
        seed: int,
        config: OutcomeCompilerConfig | None = None,
    ) -> None:
        self.card = card
        self.seed = int(seed)
        self.config = config or OutcomeCompilerConfig()
        self.minimum_class_count = self._minimum_class_count()
        self.has_target_numeric_moments = any(
            str(record.get("group_dims", "")) == self.card.target_col
            for record in self.card.numeric_moments
        )

    @property
    def is_active(self) -> bool:
        return (
            self.has_target_numeric_moments
            and self.minimum_class_count >= self.config.minimum_class_support
        )

    def _minimum_class_count(self) -> int:
        target = self.card.get_table("target")
        counts = pd.to_numeric(target["count"], errors="coerce")
        if counts.empty or counts.isna().any():
            return 0
        return int(counts.min())

    def _target_count(self, n: int) -> int:
        target = self.card.get_table("target")
        positive = target[
            pd.to_numeric(target[self.card.target_col], errors="coerce")
            == int(self.card.positive_label)
        ]
        released_count = float(pd.to_numeric(positive["count"], errors="coerce").sum())
        count = int(round(n * released_count / max(self.card.n, 1)))
        return min(max(count, 1), max(n - 1, 1))

    def _numeric_reliability(self) -> float:
        support = float(self.minimum_class_count)
        return support / (support + float(self.config.sample_size_prior))

    def _categorical_logits(
        self,
        skeleton: pd.DataFrame,
        latent_target: np.ndarray,
    ) -> np.ndarray:
        columns = list(self.card.categorical_cols)
        if not columns:
            rate = float(np.mean(latent_target == int(self.card.positive_label)))
            return np.full(len(skeleton), logit(np.clip(rate, 1e-6, 1.0 - 1e-6)))
        transformer = ColumnTransformer(
            [
                (
                    "categorical",
                    Pipeline(
                        [
                            (
                                "imputer",
                                SimpleImputer(
                                    strategy="constant",
                                    fill_value="__MISSING__",
                                ),
                            ),
                            ("onehot", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    columns,
                )
            ],
            remainder="drop",
        )
        model = Pipeline(
            [
                ("features", transformer),
                (
                    "model",
                    LogisticRegression(
                        C=float(self.config.category_c),
                        max_iter=1_000,
                        solver="lbfgs",
                        random_state=self.seed,
                    ),
                ),
            ]
        )
        model.fit(skeleton[columns], latent_target)
        classes = model.named_steps["model"].classes_
        positive_index = int(np.flatnonzero(classes == int(self.card.positive_label))[0])
        probability = model.predict_proba(skeleton[columns])[:, positive_index]
        return logit(np.clip(probability, 1e-6, 1.0 - 1e-6))

    def _moment_maps(
        self,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[int, dict[str, Any]]]]:
        target = self.card.target_col
        global_records: dict[str, dict[str, Any]] = {}
        target_records: dict[str, dict[int, dict[str, Any]]] = {}
        for record in self.card.numeric_moments:
            feature = str(record.get("feature", ""))
            dimensions = str(record.get("group_dims", ""))
            if feature not in self.card.numeric_cols:
                continue
            if not dimensions:
                global_records[feature] = record
            elif dimensions == target and target in record:
                target_records.setdefault(feature, {})[int(record[target])] = record
        return global_records, target_records

    def _numeric_logits(self, skeleton: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        numeric_config = self.config.numeric_gate_config()
        gate = AdaptiveSparseMomentSampler(
            self.card,
            seed=named_stream_seed(self.seed, "numeric_gate"),
            hierarchy_mode="full",
            **numeric_config.sampler_kwargs(),
        )
        global_records, target_records = self._moment_maps()
        contributions: list[np.ndarray] = []
        used: list[str] = []
        positive_label = int(self.card.positive_label)
        negative_label = 1 - positive_label
        for feature in sorted(gate.selected_features):
            global_record = global_records.get(feature)
            positive = target_records.get(feature, {}).get(positive_label)
            negative = target_records.get(feature, {}).get(negative_label)
            if global_record is None or positive is None or negative is None:
                continue
            global_mean = _finite(global_record.get("mean"))
            global_std = max(_finite(global_record.get("std"), 1.0), 1e-6)
            pooled_std = np.sqrt(
                max(
                    (
                        _finite(positive.get("std")) ** 2
                        + _finite(negative.get("std")) ** 2
                    )
                    / 2.0,
                    1e-12,
                )
            )
            effect = (
                (_finite(positive.get("mean")) - _finite(negative.get("mean")))
                / pooled_std
            )
            effect = float(
                np.clip(
                    effect * float(gate.base_strength),
                    -self.config.effect_cap,
                    self.config.effect_cap,
                )
            )
            values = pd.to_numeric(skeleton[feature], errors="coerce").to_numpy(dtype=float)
            values = np.where(np.isfinite(values), values, global_mean)
            standardized = np.clip((values - global_mean) / global_std, -4.0, 4.0)
            contributions.append(effect * standardized)
            used.append(feature)
        if not contributions:
            return np.zeros(len(skeleton), dtype=float), used
        matrix = np.column_stack(contributions)
        return matrix.sum(axis=1) / np.sqrt(matrix.shape[1]), used

    def _constraint_loss(self, frame: pd.DataFrame, active_numeric: list[str]) -> float:
        target = self.card.target_col
        positive = int(self.card.positive_label)
        row_scale = len(frame) / max(self.card.n, 1)
        categorical_loss = 0.0
        categorical_terms = 0
        for _, dimensions, released, _ in self.card.iter_tables():
            if target not in dimensions or len(dimensions) <= 1 or released.empty:
                continue
            reference = released[
                pd.to_numeric(released[target], errors="coerce") == positive
            ].copy()
            if reference.empty:
                continue
            keys = [dimension for dimension in dimensions if dimension != target]
            actual = (
                frame[frame[target].astype(int) == positive]
                .groupby(keys, dropna=False)
                .size()
                .reset_index(name="actual")
            )
            merged = reference.merge(actual, on=keys, how="left")
            observed = merged["actual"].fillna(0.0).to_numpy(dtype=float)
            expected = merged["count"].to_numpy(dtype=float) * row_scale
            categorical_loss += float(
                np.mean(
                    ((observed - expected) / np.sqrt(np.maximum(expected, 10.0)))
                    ** 2
                )
            )
            categorical_terms += 1

        global_records, target_records = self._moment_maps()
        positive_rows = frame[frame[target].astype(int) == positive]
        numeric_loss = 0.0
        numeric_terms = 0
        for feature in active_numeric:
            reference = target_records.get(feature, {}).get(positive)
            global_record = global_records.get(feature)
            if reference is None or global_record is None:
                continue
            values = pd.to_numeric(positive_rows[feature], errors="coerce").dropna()
            if values.empty:
                continue
            scale = max(_finite(global_record.get("std"), 1.0), 1e-6)
            numeric_loss += (
                (float(values.mean()) - _finite(reference.get("mean"))) / scale
            ) ** 2
            numeric_terms += 1
        return float(
            categorical_loss / max(categorical_terms, 1)
            + float(self.config.numeric_constraint_weight)
            * numeric_loss
            / max(numeric_terms, 1)
        )

    def _draw_labels(
        self,
        logits: np.ndarray,
        positive_count: int,
        draw_seed: int,
    ) -> np.ndarray:
        rng = np.random.default_rng(draw_seed)
        uniforms = np.clip(rng.random(len(logits)), 1e-12, 1.0 - 1e-12)
        logistic_noise = np.log(uniforms) - np.log1p(-uniforms)
        scores = logits / max(float(self.config.sampling_temperature), 1e-6)
        scores += logistic_noise
        selected = np.argpartition(scores, -positive_count)[-positive_count:]
        negative_label = 1 - int(self.card.positive_label)
        labels = np.full(len(logits), negative_label, dtype=int)
        labels[selected] = int(self.card.positive_label)
        return labels

    def compile(self, skeleton: pd.DataFrame) -> pd.DataFrame:
        """Assign the target while preserving the supplied feature skeleton."""

        if not self.is_active:
            raise RuntimeError("joint outcome compiler is inactive for this Summary Card")
        required = {
            self.card.target_col,
            *self.card.categorical_cols,
            *self.card.numeric_cols,
        }
        missing = sorted(required - set(skeleton.columns))
        if missing:
            raise ValueError(f"feature skeleton is missing columns: {missing}")

        output = skeleton.drop(columns=["synthetic_id"], errors="ignore").reset_index(drop=True).copy()
        latent_target = output[self.card.target_col].astype(int).to_numpy()
        categorical_logits = self._categorical_logits(output, latent_target)
        if self.config.use_numeric_evidence:
            numeric_logits, active_numeric = self._numeric_logits(output)
        else:
            numeric_logits = np.zeros(len(output), dtype=float)
            active_numeric = []
        reliability = self._numeric_reliability()
        numeric_coefficient = (
            float(self.config.numeric_weight) * reliability
            if self.config.use_numeric_evidence
            else 0.0
        )
        latent_direction = np.where(
            latent_target == int(self.card.positive_label),
            1.0,
            -1.0,
        )
        anchor_strength = float(self.config.latent_anchor) * (1.0 - reliability)
        logits = (
            categorical_logits
            + (
                numeric_coefficient * numeric_logits
                if self.config.use_numeric_evidence
                else 0.0
            )
            + anchor_strength * latent_direction
        )
        positive_count = self._target_count(len(output))
        logits += _calibrate_intercept(logits, positive_count / max(len(output), 1))

        best: tuple[float, np.ndarray] | None = None
        for draw in range(max(int(self.config.candidate_draws), 1)):
            labels = self._draw_labels(
                logits,
                positive_count,
                named_stream_seed(self.seed, f"outcome_candidate:{draw}"),
            )
            candidate = output.copy()
            candidate[self.card.target_col] = labels
            loss = self._constraint_loss(candidate, active_numeric)
            if best is None or loss < best[0]:
                best = (loss, labels)
        if best is None:  # pragma: no cover - candidate_draws is bounded above.
            raise RuntimeError("joint outcome compiler produced no candidate")
        output[self.card.target_col] = best[1]
        columns = [
            self.card.target_col,
            *self.card.categorical_cols,
            *self.card.numeric_cols,
        ]
        output = output[columns]
        output.attrs["outcome_compiler_diagnostics"] = {
            "route": SUMMIT_OUTCOME_COMPILATION,
            "minimum_class_count": self.minimum_class_count,
            "minimum_class_support": int(self.config.minimum_class_support),
            "constraint_loss": float(best[0]),
            "active_numeric": "|".join(active_numeric),
            "numeric_evidence_enabled": bool(self.config.use_numeric_evidence),
            "numeric_weight": float(self.config.numeric_weight),
            "effective_numeric_weight": float(numeric_coefficient),
            "effective_numeric_constraint_weight": (
                float(self.config.numeric_constraint_weight)
                if self.config.use_numeric_evidence
                else 0.0
            ),
            "numeric_reliability": float(reliability),
            "effective_latent_anchor": float(anchor_strength),
            "candidate_draws": int(self.config.candidate_draws),
            "summit_numeric_activation_effect": float(
                self.config.activation_effect
            ),
            "summit_numeric_strong_effect": float(self.config.strong_effect),
            "summit_numeric_max_active_features": int(
                self.config.max_active_features
            ),
            "summit_numeric_weak_mode_strength": float(
                self.config.weak_mode_strength
            ),
        }
        return output

    def diagnostics(self) -> dict[str, Any]:
        return {
            "summit_outcome_compilation": SUMMIT_OUTCOME_COMPILATION,
            "summit_outcome_compiler_active": self.is_active,
            "summit_outcome_minimum_class_count": self.minimum_class_count,
            "summit_outcome_has_target_numeric_moments": self.has_target_numeric_moments,
            "summit_outcome_numeric_evidence_enabled": bool(
                self.config.use_numeric_evidence
            ),
        }
