"""Card-only additive outcome compiler prototypes.

These experiments intentionally live outside the maintained generator.  They
replace feature-wise target conditioning with one coherent additive risk
surface while retaining the same released Summary Card.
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

from summit_la.generation.baselines import CensoredEntropyGenerator, SummitLAGenerator
from summit_la.generation.numeric import AdaptiveSparseMomentSampler
from summit_la.randomness import named_stream_seed
from summit_la.summary.card import SummaryCard


@dataclass(frozen=True)
class OutcomeCompilerConfig:
    numeric_weight: float = 1.0
    category_weight: float = 1.0
    evidence_normalization: str = "sqrt"
    effect_cap: float = 1.5
    category_c: float = 0.25
    sampling_temperature: float = 1.0
    candidate_draws: int = 16
    constraint_numeric_weight: float = 1.0
    sample_size_prior: float = 0.0
    latent_anchor: float = 0.0
    anchor_inverse_reliability: bool = False
    minimum_class_support: int = 0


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


class AdditiveRiskOutcomeCompiler:
    """Generate a feature skeleton, then assign one jointly calibrated label.

    The categorical risk surface is distilled from the suppression-aware IPF
    projection. Numeric contributions come only from released target moments
    selected by the maintained global adaptive gate. No learner-level record
    or held-out outcome is used.
    """

    def __init__(
        self,
        card: SummaryCard,
        seed: int,
        config: OutcomeCompilerConfig,
    ) -> None:
        self.card = card
        self.seed = int(seed)
        self.config = config

    def _stream_seed(self, stream: str) -> int:
        return named_stream_seed(
            self.seed,
            f"joint-outcome-optimization:{stream}",
        )

    def _target_counts(self, n: int) -> tuple[int, int]:
        table = self.card.get_table("target")
        counts = {
            int(row[self.card.target_col]): int(row["count"])
            for _, row in table.iterrows()
        }
        positive = int(round(n * counts.get(int(self.card.positive_label), 0) / max(self.card.n, 1)))
        positive = min(max(positive, 1), max(n - 1, 1))
        return positive, n - positive

    def _numeric_reliability(self) -> float:
        if self.config.sample_size_prior <= 0.0:
            return 1.0
        table = self.card.get_table("target")
        minimum = float(pd.to_numeric(table["count"], errors="coerce").min())
        return minimum / (minimum + float(self.config.sample_size_prior))

    def _categorical_logits(self, skeleton: pd.DataFrame, latent_target: np.ndarray) -> np.ndarray:
        columns = list(self.card.categorical_cols)
        if not columns:
            rate = float(np.mean(latent_target))
            return np.full(len(skeleton), logit(np.clip(rate, 1e-6, 1.0 - 1e-6)))
        transformer = ColumnTransformer(
            [
                (
                    "categorical",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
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
                        random_state=self._stream_seed("categorical-model"),
                    ),
                ),
            ]
        )
        model.fit(skeleton[columns], latent_target)
        probabilities = model.predict_proba(skeleton[columns])[:, 1]
        return logit(np.clip(probabilities, 1e-6, 1.0 - 1e-6))

    def _moment_maps(self) -> tuple[dict[str, dict[str, Any]], dict[str, dict[int, dict[str, Any]]]]:
        target = self.card.target_col
        global_records: dict[str, dict[str, Any]] = {}
        target_records: dict[str, dict[int, dict[str, Any]]] = {}
        for record in self.card.numeric_moments:
            feature = str(record.get("feature", ""))
            dims = str(record.get("group_dims", ""))
            if feature not in self.card.numeric_cols:
                continue
            if not dims:
                global_records[feature] = record
            elif dims == target and target in record:
                target_records.setdefault(feature, {})[int(record[target])] = record
        return global_records, target_records

    def _numeric_logits(self, skeleton: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        gate = AdaptiveSparseMomentSampler(
            self.card,
            seed=self._stream_seed("numeric-gate"),
            hierarchy_mode="full",
        )
        selected = sorted(gate.selected_features)
        global_records, target_records = self._moment_maps()
        contributions: list[np.ndarray] = []
        used: list[str] = []
        positive_label = int(self.card.positive_label)
        negative_label = 1 - positive_label
        for feature in selected:
            global_record = global_records.get(feature)
            pair = target_records.get(feature, {})
            positive = pair.get(positive_label)
            negative = pair.get(negative_label)
            if global_record is None or positive is None or negative is None:
                continue
            global_mean = _finite(global_record.get("mean"))
            global_std = max(_finite(global_record.get("std"), 1.0), 1e-6)
            pooled_std = np.sqrt(
                max(
                    (_finite(positive.get("std")) ** 2 + _finite(negative.get("std")) ** 2) / 2.0,
                    1e-12,
                )
            )
            effect = (_finite(positive.get("mean")) - _finite(negative.get("mean"))) / pooled_std
            effect *= float(gate.base_strength)
            effect = float(np.clip(effect, -self.config.effect_cap, self.config.effect_cap))
            values = pd.to_numeric(skeleton[feature], errors="coerce").to_numpy(dtype=float)
            values = np.where(np.isfinite(values), values, global_mean)
            standardized = np.clip((values - global_mean) / global_std, -4.0, 4.0)
            contributions.append(effect * standardized)
            used.append(feature)
        if not contributions:
            return np.zeros(len(skeleton), dtype=float), used
        matrix = np.column_stack(contributions)
        score = matrix.sum(axis=1)
        if self.config.evidence_normalization == "sqrt":
            score /= np.sqrt(matrix.shape[1])
        elif self.config.evidence_normalization == "l2":
            effect_scale = float(np.sqrt(np.mean(np.var(matrix, axis=0))))
            if effect_scale > 1e-9:
                score /= effect_scale
        elif self.config.evidence_normalization != "none":
            raise ValueError(self.config.evidence_normalization)
        return score, used

    def _constraint_loss(self, frame: pd.DataFrame, active_numeric: list[str]) -> float:
        target = self.card.target_col
        positive = int(self.card.positive_label)
        scale = len(frame) / max(self.card.n, 1)
        categorical_loss = 0.0
        categorical_terms = 0
        for _, dims, released, _ in self.card.iter_tables():
            if target not in dims or len(dims) <= 1 or released.empty:
                continue
            reference = released[pd.to_numeric(released[target], errors="coerce") == positive].copy()
            if reference.empty:
                continue
            actual = frame[frame[target].astype(int) == positive].groupby(
                [dim for dim in dims if dim != target],
                dropna=False,
            ).size().reset_index(name="actual")
            keys = [dim for dim in dims if dim != target]
            merged = reference.merge(actual, on=keys, how="left")
            observed = merged["actual"].fillna(0.0).to_numpy(dtype=float)
            expected = merged["count"].to_numpy(dtype=float) * scale
            categorical_loss += float(np.mean(((observed - expected) / np.sqrt(np.maximum(expected, 10.0))) ** 2))
            categorical_terms += 1

        global_records, target_records = self._moment_maps()
        numeric_loss = 0.0
        numeric_terms = 0
        positive_rows = frame[frame[target].astype(int) == positive]
        for feature in active_numeric:
            reference = target_records.get(feature, {}).get(positive)
            global_record = global_records.get(feature)
            if reference is None or global_record is None:
                continue
            values = pd.to_numeric(positive_rows[feature], errors="coerce").dropna()
            if values.empty:
                continue
            scale_value = max(_finite(global_record.get("std"), 1.0), 1e-6)
            numeric_loss += ((float(values.mean()) - _finite(reference.get("mean"))) / scale_value) ** 2
            numeric_terms += 1
        cat_component = categorical_loss / max(categorical_terms, 1)
        num_component = numeric_loss / max(numeric_terms, 1)
        return float(cat_component + self.config.constraint_numeric_weight * num_component)

    def _draw_labels(self, logits: np.ndarray, positive_count: int, draw_seed: int) -> np.ndarray:
        rng = np.random.default_rng(draw_seed)
        uniforms = np.clip(rng.random(len(logits)), 1e-12, 1.0 - 1e-12)
        logistic_noise = np.log(uniforms) - np.log1p(-uniforms)
        scores = logits / max(float(self.config.sampling_temperature), 1e-6) + logistic_noise
        selected = np.argpartition(scores, -positive_count)[-positive_count:]
        labels = np.zeros(len(logits), dtype=int)
        labels[selected] = int(self.card.positive_label)
        if int(self.card.positive_label) == 0:
            labels[:] = 1
            labels[selected] = 0
        return labels

    def generate(
        self,
        n: int | None = None,
        *,
        base: pd.DataFrame | None = None,
        current: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        n = int(n or self.card.n)
        target_table = self.card.get_table("target")
        minimum_class_count = int(pd.to_numeric(target_table["count"], errors="coerce").min())
        if minimum_class_count < int(self.config.minimum_class_support):
            if current is None:
                current = SummitLAGenerator(
                    self.card,
                    seed=self._stream_seed("maintained-fallback"),
                ).generate(n=n)
            output = current.drop(columns=["synthetic_id"], errors="ignore").reset_index(drop=True).copy()
            columns = [self.card.target_col, *self.card.categorical_cols, *self.card.numeric_cols]
            output = output[columns]
            output.attrs["joint_outcome_diagnostics"] = {
                "route": "maintained_sparse_compiler",
                "minimum_class_count": minimum_class_count,
                "minimum_class_support": int(self.config.minimum_class_support),
            }
            return output
        if base is None:
            base = CensoredEntropyGenerator(
                self.card,
                seed=self._stream_seed("categorical-base"),
            ).generate(n=n)
        elif len(base) != n:
            raise ValueError("base cohort row count must match n")
        base = base.reset_index(drop=True).copy()
        latent_target = base[self.card.target_col].astype(int).to_numpy()
        skeleton = base.drop(columns=["synthetic_id"], errors="ignore").copy()
        category_logits = self._categorical_logits(skeleton, latent_target)
        numeric_logits, active_numeric = self._numeric_logits(skeleton)
        reliability = self._numeric_reliability()
        positive_indicator = (
            latent_target == int(self.card.positive_label)
        ).astype(float)
        latent_direction = 2.0 * positive_indicator - 1.0
        anchor_strength = float(self.config.latent_anchor)
        if self.config.anchor_inverse_reliability:
            anchor_strength *= 1.0 - reliability
        raw_logits = (
            float(self.config.category_weight) * category_logits
            + float(self.config.numeric_weight) * reliability * numeric_logits
            + anchor_strength * latent_direction
        )
        positive_count, _ = self._target_counts(n)
        target_rate = positive_count / max(n, 1)
        raw_logits += _calibrate_intercept(raw_logits, target_rate)

        best: tuple[float, np.ndarray] | None = None
        for draw in range(max(int(self.config.candidate_draws), 1)):
            labels = self._draw_labels(
                raw_logits,
                positive_count,
                self._stream_seed(f"outcome-candidate:{draw}"),
            )
            candidate = skeleton.copy()
            candidate[self.card.target_col] = labels
            loss = self._constraint_loss(candidate, active_numeric)
            if best is None or loss < best[0]:
                best = (loss, labels)
        assert best is not None
        skeleton[self.card.target_col] = best[1]
        columns = [self.card.target_col, *self.card.categorical_cols, *self.card.numeric_cols]
        output = skeleton[columns].copy()
        output.attrs["joint_outcome_diagnostics"] = {
            "route": "joint_outcome_compiler",
            "minimum_class_count": minimum_class_count,
            "minimum_class_support": int(self.config.minimum_class_support),
            "constraint_loss": float(best[0]),
            "active_numeric": "|".join(active_numeric),
            "numeric_weight": float(self.config.numeric_weight),
            "numeric_reliability": float(reliability),
            "category_weight": float(self.config.category_weight),
            "sample_size_prior": float(self.config.sample_size_prior),
            "latent_anchor": float(self.config.latent_anchor),
            "effective_latent_anchor": float(anchor_strength),
            "anchor_inverse_reliability": bool(self.config.anchor_inverse_reliability),
            "evidence_normalization": self.config.evidence_normalization,
            "sampling_temperature": float(self.config.sampling_temperature),
        }
        return output
