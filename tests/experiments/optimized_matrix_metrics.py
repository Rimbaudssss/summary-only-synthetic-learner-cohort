"""Aggregate-only evaluator for the tests-only optimized SUMMIT matrix.

The generator-facing experiment supplies a serialized public ``card``.  Raw
training rows, held-out rows, and the evaluator copy of the Card are consumed
only inside these evaluation functions.  The module performs no file I/O and
never returns training or synthetic learner rows.  The returned score vector
is the held-out prediction vector needed for fairness comparison; callers must
not persist it.

``disclosure_metrics`` below is the project's compact aggregate disclosure
diagnostic.  Exact-record privacy, DCR, and other learner-level attacks are
deliberately not computed; this is made explicit in every synthetic result.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
EXPERIMENTS = TESTS / "experiments"
for path in (ROOT, TESTS, EXPERIMENTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from run_same_card_numeric_experiment import (  # noqa: E402
    released_card_numeric_fidelity,
)
from same_card_controlled_ipf import released_count_errors  # noqa: E402
from summit_la.config import DatasetSpec  # noqa: E402
from summit_la.evaluation.metrics import (  # noqa: E402
    dashboard_fidelity,
    disclosure_metrics,
    fairness_summary_and_fidelity,
    summary_fidelity,
)
from summit_la.evaluation.modeling import train_and_evaluate  # noqa: E402
from summit_la.summary.card import SummaryCard  # noqa: E402


UTILITY_METRICS = ("auroc", "auprc", "top10_recall", "ece")
EXACT_PRIVACY_COMPUTED = False
MODEL_NAME = "logistic"


def _finite_values(records: Sequence[Mapping[str, Any]], field: str) -> np.ndarray:
    values = pd.to_numeric(
        pd.Series([record.get(field, np.nan) for record in records], dtype=object),
        errors="coerce",
    ).to_numpy(dtype=float)
    return values[np.isfinite(values)]


def _finite_mean(records: Sequence[Mapping[str, Any]], field: str) -> float:
    values = _finite_values(records, field)
    return float(values.mean()) if len(values) else float("nan")


def _finite_max(records: Sequence[Mapping[str, Any]], field: str) -> float:
    values = _finite_values(records, field)
    return float(values.max()) if len(values) else float("nan")


def _safe_ratio(numerator: Any, denominator: Any) -> float:
    try:
        numerator_float = float(numerator)
        denominator_float = float(denominator)
    except (TypeError, ValueError):
        return float("nan")
    if (
        not np.isfinite(numerator_float)
        or not np.isfinite(denominator_float)
        or abs(denominator_float) <= 1e-12
    ):
        return float("nan")
    return float(numerator_float / denominator_float)


def _chance_adjusted_ratio(value: Any, reference: Any, chance: Any) -> float:
    try:
        value_float = float(value)
        reference_float = float(reference)
        chance_float = float(chance)
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite([value_float, reference_float, chance_float]).all():
        return float("nan")
    return _safe_ratio(value_float - chance_float, reference_float - chance_float)


def _group_definition_count(frame: pd.DataFrame, schema: DatasetSpec) -> int:
    protected = [column for column in schema.protected_cols if column in frame.columns]
    intersections = [
        (left, right)
        for left, right in schema.intersectional_pairs
        if left in frame.columns and right in frame.columns
    ]
    return int(len(protected) + len(intersections))


def _summary_aggregate(
    synthetic: pd.DataFrame, card: SummaryCard
) -> dict[str, float | int]:
    records = summary_fidelity(synthetic, card)
    released_table_count = sum(
        1 for _, _, released, _ in card.iter_tables() if not released.empty
    )
    evaluated_count = int(len(_finite_values(records, "normalized_l1")))
    return {
        "summary_released_table_count": int(released_table_count),
        "summary_evaluated_table_count": evaluated_count,
        "summary_table_coverage_rate": _safe_ratio(
            evaluated_count, released_table_count
        ),
        "summary_l1_mean": _finite_mean(records, "normalized_l1"),
        "summary_l1_max": _finite_max(records, "normalized_l1"),
        "summary_cell_mae_mean": _finite_mean(records, "cell_mae"),
        "summary_released_reference_mass_rate_mean": _finite_mean(
            records, "released_reference_mass_rate"
        ),
        "summary_synthetic_mass_on_released_keys_rate_mean": _finite_mean(
            records, "synthetic_mass_on_released_keys_rate"
        ),
    }


def _dashboard_aggregate(
    train: pd.DataFrame, synthetic: pd.DataFrame, schema: DatasetSpec
) -> dict[str, float | int]:
    records = dashboard_fidelity(train, synthetic, schema, min_group_n=10)
    definition_count = _group_definition_count(train, schema)
    evaluated_count = int(len(_finite_values(records, "risk_mae")))
    rank_count = int(len(_finite_values(records, "risk_spearman")))
    return {
        "dashboard_definition_count": int(definition_count),
        "dashboard_evaluated_count": evaluated_count,
        "dashboard_grouping_coverage_rate": _safe_ratio(
            evaluated_count, definition_count
        ),
        "dashboard_rank_evaluated_count": rank_count,
        "dashboard_rank_coverage_rate": _safe_ratio(rank_count, definition_count),
        "dashboard_risk_mae_mean": _finite_mean(records, "risk_mae"),
        "dashboard_risk_max_error_mean": _finite_mean(records, "risk_max_error"),
        "dashboard_risk_spearman_mean": _finite_mean(records, "risk_spearman"),
        "dashboard_risk_kendall_mean": _finite_mean(records, "risk_kendall"),
        "dashboard_top_group_overlap_mean": _finite_mean(
            records, "top_group_overlap"
        ),
    }


def _fairness_aggregate(
    test: pd.DataFrame,
    y_score: np.ndarray,
    real_y_score: np.ndarray | None,
    schema: DatasetSpec,
) -> dict[str, float | int]:
    records = fairness_summary_and_fidelity(
        test,
        y_score,
        real_y_score,
        schema,
        min_group_n=10,
    )
    definition_count = _group_definition_count(test, schema)
    evaluated_count = int(len(_finite_values(records, "fnr_gap")))
    rank_count = int(len(_finite_values(records, "fnr_rank_spearman")))
    fields = (
        "fnr_gap",
        "tpr_gap",
        "fpr_gap",
        "worst_group_recall",
        "group_ece_mean",
        "fnr_gap_error",
        "tpr_gap_error",
        "worst_group_recall_error",
        "fnr_rank_spearman",
        "high_fnr_overlap",
    )
    aggregate: dict[str, float | int] = {
        "fairness_definition_count": int(definition_count),
        "fairness_evaluated_count": evaluated_count,
        "fairness_grouping_coverage_rate": _safe_ratio(
            evaluated_count, definition_count
        ),
        "fairness_rank_evaluated_count": rank_count,
        "fairness_rank_coverage_rate": _safe_ratio(rank_count, definition_count),
    }
    aggregate.update(
        {
            f"fairness_{field}_mean": _finite_mean(records, field)
            for field in fields
        }
    )
    return aggregate


def _released_residual_aggregate(
    synthetic: pd.DataFrame, card: SummaryCard
) -> dict[str, float | int]:
    residuals = released_count_errors(synthetic, card)
    if residuals.empty or "error" not in residuals.columns:
        return {
            "released_count_cell_count": 0,
            "released_count_residual_max": float("nan"),
            "released_count_residual_mean": float("nan"),
            "released_count_residual_rmse": float("nan"),
            "released_count_exact_rate": float("nan"),
            "target_count_residual_max": float("nan"),
        }
    errors = pd.to_numeric(residuals["error"], errors="coerce").to_numpy(
        dtype=float
    )
    finite = errors[np.isfinite(errors)]
    target = residuals.loc[residuals["table"].eq("target"), "error"]
    target = pd.to_numeric(target, errors="coerce").to_numpy(dtype=float)
    target = target[np.isfinite(target)]
    return {
        "released_count_cell_count": int(len(finite)),
        "released_count_residual_max": (
            float(np.abs(finite).max()) if len(finite) else float("nan")
        ),
        "released_count_residual_mean": (
            float(np.abs(finite).mean()) if len(finite) else float("nan")
        ),
        "released_count_residual_rmse": (
            float(np.sqrt(np.square(finite).mean()))
            if len(finite)
            else float("nan")
        ),
        "released_count_exact_rate": (
            float(np.isclose(finite, 0.0, atol=1e-12).mean())
            if len(finite)
            else float("nan")
        ),
        "target_count_residual_max": (
            float(np.abs(target).max()) if len(target) else float("nan")
        ),
    }


def _utility_chances(test: pd.DataFrame, schema: DatasetSpec) -> dict[str, float]:
    n_test = int(len(test))
    prevalence = float(
        pd.to_numeric(test[schema.target_col], errors="coerce").mean()
    )
    selected = max(1, int(np.ceil(n_test * 0.10))) if n_test else 0
    top10_chance = float(selected / n_test) if n_test else float("nan")
    return {
        "auroc_chance": 0.5,
        "auprc_chance": prevalence,
        "top10_recall_chance": top10_chance,
        "test_positive_rate": prevalence,
    }


def evaluate_real_reference(
    train: pd.DataFrame,
    test: pd.DataFrame,
    schema: DatasetSpec,
    split_seed: int,
) -> tuple[dict[str, float | int], np.ndarray]:
    """Fit the raw-training reference and return aggregate metrics plus scores."""

    _, utility, y_score = train_and_evaluate(
        train,
        test,
        schema,
        model_name=MODEL_NAME,
        random_state=int(split_seed),
    )
    metrics: dict[str, float | int] = {
        metric: float(utility[metric]) for metric in UTILITY_METRICS
    }
    metrics.update(_utility_chances(test, schema))
    metrics.update(_fairness_aggregate(test, y_score, None, schema))
    metrics.update(
        {
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "exact_privacy_computed": EXACT_PRIVACY_COMPUTED,
        }
    )
    return metrics, np.asarray(y_score, dtype=float)


def evaluate_synthetic_aggregate(
    synthetic: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    card: SummaryCard,
    evaluator_card: SummaryCard,
    schema: DatasetSpec,
    split_seed: int,
    real_metrics: Mapping[str, Any],
    real_y_score: np.ndarray,
) -> tuple[dict[str, float | int | bool], np.ndarray]:
    """Evaluate one synthetic arm without persisting any learner-level object.

    ``card`` is the serialized/public generator input. ``evaluator_card`` may
    additionally retain in-memory pre-suppression release diagnostics, but its
    public payload must be identical to ``card``.  Raw ``train`` is used only by
    aggregate dashboard and disclosure evaluators; ``test`` is used only for
    utility and group-fairness evaluation.
    """

    if card.to_dict() != evaluator_card.to_dict():
        raise ValueError("card and evaluator_card public payloads differ")
    if len(real_y_score) != len(test):
        raise ValueError("real_y_score length does not match held-out test rows")

    _, utility, y_score = train_and_evaluate(
        synthetic,
        test,
        schema,
        model_name=MODEL_NAME,
        random_state=int(split_seed),
    )
    chances = _utility_chances(test, schema)
    metrics: dict[str, float | int | bool] = {
        metric: float(utility[metric]) for metric in UTILITY_METRICS
    }
    metrics.update(chances)
    for metric in UTILITY_METRICS:
        metrics[f"real_{metric}"] = float(real_metrics.get(metric, np.nan))

    metrics.update(
        {
            # Backwards-compatible project ratios.
            "auroc_utility_ratio": _chance_adjusted_ratio(
                utility["auroc"], real_metrics.get("auroc"), 0.5
            ),
            "top10_recall_ratio": _safe_ratio(
                utility["top10_recall"], real_metrics.get("top10_recall")
            ),
            # Explicit chance-adjusted ratios for all ranking utilities.
            "auroc_chance_adjusted_ratio": _chance_adjusted_ratio(
                utility["auroc"], real_metrics.get("auroc"), 0.5
            ),
            "auprc_chance_adjusted_ratio": _chance_adjusted_ratio(
                utility["auprc"],
                real_metrics.get("auprc"),
                chances["auprc_chance"],
            ),
            "top10_recall_chance_adjusted_ratio": _chance_adjusted_ratio(
                utility["top10_recall"],
                real_metrics.get("top10_recall"),
                chances["top10_recall_chance"],
            ),
            "auroc_delta_vs_real": float(
                utility["auroc"] - float(real_metrics.get("auroc", np.nan))
            ),
            "auprc_delta_vs_real": float(
                utility["auprc"] - float(real_metrics.get("auprc", np.nan))
            ),
            "top10_recall_delta_vs_real": float(
                utility["top10_recall"]
                - float(real_metrics.get("top10_recall", np.nan))
            ),
            "ece_delta_vs_real": float(
                utility["ece"] - float(real_metrics.get("ece", np.nan))
            ),
        }
    )
    metrics.update(_summary_aggregate(synthetic, card))

    numeric = released_card_numeric_fidelity(synthetic, card)
    metrics.update(
        {
            key: int(value) if key.endswith("_count") else float(value)
            for key, value in numeric.items()
        }
    )
    metrics["numeric_coverage_rate"] = float(
        numeric.get("numeric_moment_coverage", np.nan)
    )

    metrics.update(_dashboard_aggregate(train, synthetic, schema))
    metrics.update(_released_residual_aggregate(synthetic, card))
    metrics.update(_fairness_aggregate(test, y_score, real_y_score, schema))

    min_cell = int(evaluator_card.policy.get("min_cell", 10))
    disclosure = disclosure_metrics(
        train,
        synthetic,
        evaluator_card,
        schema,
        min_cell=min_cell,
    )
    for key, value in disclosure.items():
        if isinstance(value, (bool, np.bool_)):
            metrics[key] = bool(value)
        elif isinstance(value, (int, np.integer)):
            metrics[key] = int(value)
        else:
            metrics[key] = float(value)
    metrics["exact_privacy_computed"] = EXACT_PRIVACY_COMPUTED
    metrics["disclosure_exact_privacy_computed"] = EXACT_PRIVACY_COMPUTED
    return metrics, np.asarray(y_score, dtype=float)


__all__ = [
    "EXACT_PRIVACY_COMPUTED",
    "MODEL_NAME",
    "UTILITY_METRICS",
    "evaluate_real_reference",
    "evaluate_synthetic_aggregate",
]
