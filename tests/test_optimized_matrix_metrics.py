from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


EXPERIMENTS = Path(__file__).resolve().parent / "experiments"
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

import optimized_matrix_metrics as metrics_module
from optimized_matrix_metrics import (
    evaluate_real_reference,
    evaluate_synthetic_aggregate,
)
from summit_la.config import DatasetSpec, DisclosurePolicy
from summit_la.summary.card import SummaryCard, build_summary_card


def _split_frame(prefix: str, per_cell: int) -> pd.DataFrame:
    definitions = (
        ("A", "U", 0.20),
        ("A", "V", 0.40),
        ("B", "U", 0.60),
        ("B", "V", 0.80),
    )
    rows = []
    for cell_index, (group, subgroup, positive_rate) in enumerate(definitions):
        positives = int(round(per_cell * positive_rate))
        targets = np.asarray([1] * positives + [0] * (per_cell - positives))
        targets = targets[np.argsort((np.arange(per_cell) * 7 + cell_index) % per_cell)]
        for row_index, target in enumerate(targets):
            rows.append(
                {
                    "learner_id": f"{prefix}_{cell_index}_{row_index}",
                    "at_risk": int(target),
                    "group": group,
                    "subgroup": subgroup,
                    "signal": float(3.0 * target + ((row_index % 7) - 3) / 10),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture()
def aggregate_fixture():
    train = _split_frame("train", 30)
    test = _split_frame("test", 20)
    schema = DatasetSpec(
        name="optimized_matrix_metric_fixture",
        target_col="at_risk",
        id_col="learner_id",
        categorical_cols=["group", "subgroup"],
        numeric_cols=["signal"],
        protected_cols=["group"],
        intersectional_pairs=[("group", "subgroup")],
    )
    evaluator_card, released_train = build_summary_card(
        train,
        schema,
        level="S4",
        policy=DisclosurePolicy(
            min_cell=2,
            coarsen_low_frequency_categories=False,
        ),
    )
    public_card = SummaryCard.from_dict(evaluator_card.to_dict())
    return train, test, released_train, public_card, evaluator_card, schema


def test_evaluators_return_only_aggregate_scalars_and_scores(aggregate_fixture):
    train, test, synthetic, card, evaluator_card, schema = aggregate_fixture

    real_metrics, real_y_score = evaluate_real_reference(train, test, schema, 7)
    result, y_score = evaluate_synthetic_aggregate(
        synthetic,
        train,
        test,
        card,
        evaluator_card,
        schema,
        7,
        real_metrics,
        real_y_score,
    )

    assert y_score.shape == (len(test),)
    assert real_y_score.shape == (len(test),)
    assert all(
        isinstance(value, (bool, int, float)) for value in result.values()
    )
    assert not any(
        isinstance(value, (pd.DataFrame, pd.Series, np.ndarray, list, dict))
        for value in result.values()
    )

    required = {
        "auroc",
        "auprc",
        "top10_recall",
        "ece",
        "auroc_chance_adjusted_ratio",
        "auprc_chance_adjusted_ratio",
        "top10_recall_chance_adjusted_ratio",
        "summary_l1_mean",
        "summary_table_coverage_rate",
        "numeric_moment_coverage",
        "numeric_mean_scaled_error",
        "numeric_std_scaled_error",
        "numeric_quantile_scaled_error",
        "numeric_missing_rate_abs_error",
        "dashboard_risk_mae_mean",
        "dashboard_risk_spearman_mean",
        "dashboard_grouping_coverage_rate",
        "released_count_residual_max",
        "fairness_fnr_gap_mean",
        "fairness_grouping_coverage_rate",
        "rare_combination_exposure_rate",
        "unsupported_combination_rate",
        "exact_privacy_computed",
    }
    assert required.issubset(result)
    assert result["exact_privacy_computed"] is False
    assert result["disclosure_exact_privacy_computed"] is False
    assert result["summary_table_coverage_rate"] == pytest.approx(1.0)
    assert result["numeric_moment_coverage"] == pytest.approx(1.0)
    assert result["dashboard_grouping_coverage_rate"] == pytest.approx(1.0)


def test_identical_training_rows_give_unit_utility_ratios(aggregate_fixture):
    train, test, _, card, evaluator_card, schema = aggregate_fixture
    real_metrics, real_y_score = evaluate_real_reference(train, test, schema, 3)
    result, y_score = evaluate_synthetic_aggregate(
        train.copy(),
        train,
        test,
        card,
        evaluator_card,
        schema,
        3,
        real_metrics,
        real_y_score,
    )

    np.testing.assert_allclose(y_score, real_y_score, rtol=0.0, atol=0.0)
    assert result["auroc_utility_ratio"] == pytest.approx(1.0)
    assert result["top10_recall_ratio"] == pytest.approx(1.0)
    assert result["auroc_chance_adjusted_ratio"] == pytest.approx(1.0)
    assert result["auprc_chance_adjusted_ratio"] == pytest.approx(1.0)
    assert result["top10_recall_chance_adjusted_ratio"] == pytest.approx(1.0)


def test_public_card_mismatch_is_rejected(aggregate_fixture):
    train, test, synthetic, card, evaluator_card, schema = aggregate_fixture
    real_metrics, real_y_score = evaluate_real_reference(train, test, schema, 0)
    mismatched = SummaryCard.from_dict(evaluator_card.to_dict())
    mismatched.n += 1

    with pytest.raises(ValueError, match="public payloads differ"):
        evaluate_synthetic_aggregate(
            synthetic,
            train,
            test,
            card,
            mismatched,
            schema,
            0,
            real_metrics,
            real_y_score,
        )


def test_raw_frames_are_routed_only_to_public_evaluators(
    aggregate_fixture, monkeypatch
):
    train, test, synthetic, card, evaluator_card, schema = aggregate_fixture
    real_metrics, real_y_score = evaluate_real_reference(train, test, schema, 1)
    calls: dict[str, tuple[int, ...] | bool] = {}

    original_train_and_evaluate = metrics_module.train_and_evaluate
    original_dashboard = metrics_module.dashboard_fidelity
    original_disclosure = metrics_module.disclosure_metrics
    original_fairness = metrics_module.fairness_summary_and_fidelity

    def checked_model(model_train, heldout, *args, **kwargs):
        calls["model"] = (id(model_train), id(heldout))
        return original_train_and_evaluate(model_train, heldout, *args, **kwargs)

    def checked_dashboard(raw_train, generated, *args, **kwargs):
        calls["dashboard"] = (id(raw_train), id(generated))
        return original_dashboard(raw_train, generated, *args, **kwargs)

    def checked_disclosure(raw_train, generated, raw_card, *args, **kwargs):
        calls["disclosure"] = (
            id(raw_train),
            id(generated),
            id(raw_card),
        )
        return original_disclosure(raw_train, generated, raw_card, *args, **kwargs)

    def checked_fairness(heldout, *args, **kwargs):
        calls["fairness"] = (id(heldout),)
        return original_fairness(heldout, *args, **kwargs)

    monkeypatch.setattr(metrics_module, "train_and_evaluate", checked_model)
    monkeypatch.setattr(metrics_module, "dashboard_fidelity", checked_dashboard)
    monkeypatch.setattr(metrics_module, "disclosure_metrics", checked_disclosure)
    monkeypatch.setattr(
        metrics_module, "fairness_summary_and_fidelity", checked_fairness
    )

    evaluate_synthetic_aggregate(
        synthetic,
        train,
        test,
        card,
        evaluator_card,
        schema,
        1,
        real_metrics,
        real_y_score,
    )

    assert calls["model"] == (id(synthetic), id(test))
    assert calls["dashboard"] == (id(train), id(synthetic))
    assert calls["disclosure"] == (
        id(train),
        id(synthetic),
        id(evaluator_card),
    )
    assert calls["fairness"] == (id(test),)
