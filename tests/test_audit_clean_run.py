from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest

from scripts.audit_clean_run import (
    AuditReport,
    PhaseData,
    PhaseSpec,
    _audit_finite_ranges,
    _audit_config,
    _audit_learner_disjoint_split,
    _audit_split_fingerprints_across_phases,
    _audit_paper_table_values,
    _audit_oracle_diagnostics,
    _audit_public_card_release,
    _audit_supplemental_coverage,
    _audit_successful_metrics,
    _audit_summit_not_ipf,
    _strict_json_loads,
)


def _valid_public_card() -> dict:
    return {
        "policy": {"min_cell": 10},
        "protected_cols": [],
        "intersectional_pairs": [],
        "numeric_moments": [
            {
                "feature": "x",
                "group_dims": "",
                "n": 20,
                "n_observed": 18,
                "missing_rate": 0.1,
                "mean": 2.0,
                "std": 1.0,
                "q25": 1.0,
                "q50": 2.0,
                "q75": 3.0,
                "min": 0.0,
                "max": 4.0,
            }
        ],
        "release_report": [
            {
                "name": "numeric_moments::global",
                "release_type": "numeric_moment",
                "dims": "",
                "total_cells": 2,
                "released_cells": 1,
                "suppressed_cells": 1,
                "suppression_rate": 0.5,
                "min_cell_released": 18,
                "small_cell_count": 1,
                "small_cell_rate": 0.5,
            }
        ],
    }


def test_strict_json_rejects_nonstandard_constants_and_duplicate_keys():
    assert _strict_json_loads('{"x": 1}') == {"x": 1}
    with pytest.raises(ValueError):
        _strict_json_loads('{"x": NaN}')
    with pytest.raises(ValueError):
        _strict_json_loads('{"x": 1, "x": 2}')


def test_audit_config_requires_current_numeric_generation_semantics(tmp_path: Path) -> None:
    spec = PhaseSpec("uci", "summary", ("uci_summary_grid",))
    phase = tmp_path / "uci_summary_grid"
    phase.mkdir()
    config = {
        "dataset": "uci",
        "summary_levels": ["S1", "S2", "S3", "S4"],
        "methods": ["independent", "outcome_conditioned", "ipf", "summit"],
        "model": "logistic",
        "seeds": [0, 1, 2, 3, 4],
        "min_cell": 10,
        "test_size": 0.30,
        "n_synthetic_multiplier": 1.0,
        "include_oracles": False,
        "save_synthetic": False,
        "compute_privacy": False,
        "oracle_epochs": 300,
        "oracle_batch_size": "auto",
        "oracle_enable_gpu": True,
        "split_strategy": "learner_group_disjoint",
        "split_candidate_search": 512,
        "seed_pairing": "split_seed_equals_synthesis_seed",
        "numeric_sampling": "stratified_released_quantiles",
        "numeric_feature_typing": "token_and_released_bounds",
        "numeric_missingness": "largest_remainder_exact",
        "ipf_constraint_order": "arity_then_table_name_then_dimensions",
    }
    config_path = phase / "run_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    report = AuditReport()
    _audit_config(phase, spec, 300, report)
    assert report.errors == []

    config["numeric_sampling"] = "independent_normal"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    report = AuditReport()
    _audit_config(phase, spec, 300, report)
    assert any("numeric_sampling" in error for error in report.errors)


def test_public_card_numeric_release_is_k_safe_and_hides_raw_minima():
    card = _valid_public_card()
    report = AuditReport()
    _audit_public_card_release(card, "fixture", "S1", report, "fixture")
    assert report.errors == []

    unsafe = deepcopy(card)
    unsafe["numeric_moments"][0]["n_observed"] = 9
    unsafe["release_report"][0]["min_cell_raw"] = 1
    report = AuditReport()
    _audit_public_card_release(unsafe, "fixture", "S1", report, "fixture")
    assert any("raw minima" in error for error in report.errors)
    assert any("n_observed" in error for error in report.errors)


def test_finite_range_check_rejects_nan_and_out_of_range():
    frame = pd.DataFrame({"metric": [0.5, float("nan"), 1.2]})
    report = AuditReport()
    _audit_finite_ranges(
        frame,
        pd.Series(True, index=frame.index),
        {"metric": (0.0, 1.0)},
        report,
        "fixture",
    )
    assert any("non-finite" in error for error in report.errors)
    assert any("above 1.0" in error for error in report.errors)


def test_audit_requires_zero_overlap_and_explicit_seed_roles():
    fingerprint = "a" * 64
    row = {
        "dataset_instance": "uci_both_early",
        "seed": 0,
        "split_strategy": "learner_group_disjoint",
        "split_group_col": "person_id",
        "split_seed": 0,
        "synthesis_seed": 0,
        "n_train_groups": 463,
        "n_test_groups": 199,
        "group_overlap_count": 0,
        "train_group_fingerprint": fingerprint,
        "test_group_fingerprint": "b" * 64,
        "train_target_positive_rate": 0.22,
        "test_target_positive_rate": 0.22,
    }
    spec = PhaseSpec("uci", "summary", ("uci_summary_grid",))
    report = AuditReport()
    _audit_learner_disjoint_split(pd.DataFrame([row]), spec, report)
    assert report.errors == []

    broken = dict(row, group_overlap_count=1, synthesis_seed=9)
    report = AuditReport()
    _audit_learner_disjoint_split(pd.DataFrame([broken]), spec, report)
    assert any("nonzero learner overlap" in error for error in report.errors)
    assert any("seed roles" in error for error in report.errors)


def test_audit_requires_distinct_and_method_consistent_split_fingerprints():
    base = {
        "dataset_instance": "uci_both_early",
        "seed": 0,
        "split_strategy": "learner_group_disjoint",
        "split_group_col": "person_id",
        "split_seed": 0,
        "synthesis_seed": 0,
        "n_train_groups": 463,
        "n_test_groups": 199,
        "group_overlap_count": 0,
        "train_group_fingerprint": "a" * 64,
        "test_group_fingerprint": "b" * 64,
        "train_target_positive_rate": 0.22,
        "test_target_positive_rate": 0.22,
    }
    spec = PhaseSpec("uci", "summary", ("uci_summary_grid",))

    same_partition_hash = dict(base, test_group_fingerprint="a" * 64)
    report = AuditReport()
    _audit_learner_disjoint_split(pd.DataFrame([same_partition_hash]), spec, report)
    assert any("identical train/test" in error for error in report.errors)

    inconsistent_method_row = dict(base, test_group_fingerprint="c" * 64)
    report = AuditReport()
    _audit_learner_disjoint_split(
        pd.DataFrame([base, inconsistent_method_row]), spec, report
    )
    assert any("inconsistent split fingerprints" in error for error in report.errors)


def test_audit_requires_split_fingerprints_to_match_across_all_phases():
    def phase(kind: str, train_hash: str, test_hash: str) -> PhaseData:
        spec = PhaseSpec("uci", kind, (f"uci_{kind}",))
        model = pd.DataFrame(
            [
                {
                    "dataset_instance": "uci_both_early",
                    "seed": 0,
                    "train_group_fingerprint": train_hash,
                    "test_group_fingerprint": test_hash,
                }
            ]
        )
        return PhaseData(
            spec=spec,
            path=Path("."),
            config={},
            cards={},
            tables={"model_metrics.csv": model},
        )

    phases = {
        ("uci", "summary"): phase("summary", "a" * 64, "b" * 64),
        ("uci", "raw"): phase("raw", "a" * 64, "b" * 64),
        ("uci", "tabddpm"): phase("tabddpm", "a" * 64, "b" * 64),
    }
    report = AuditReport()
    _audit_split_fingerprints_across_phases(phases, report)
    assert report.errors == []

    phases[("uci", "tabddpm")] = phase("tabddpm", "c" * 64, "d" * 64)
    report = AuditReport()
    _audit_split_fingerprints_across_phases(phases, report)
    assert any("fingerprints differ" in error for error in report.errors)


def test_audit_still_requires_one_oulad_assignment_across_horizons():
    common = {
        "seed": 0,
        "split_strategy": "learner_group_disjoint",
        "split_group_col": "person_id",
        "split_seed": 0,
        "synthesis_seed": 0,
        "n_train_groups": 20_149,
        "n_test_groups": 8_636,
        "group_overlap_count": 0,
        "train_group_fingerprint": "a" * 64,
        "test_group_fingerprint": "b" * 64,
        "train_target_positive_rate": 0.528,
        "test_target_positive_rate": 0.528,
    }
    rows = [
        {**common, "dataset_instance": "oulad_week4"},
        {
            **common,
            "dataset_instance": "oulad_week8",
            "train_group_fingerprint": "c" * 64,
            "test_group_fingerprint": "d" * 64,
        },
    ]
    spec = PhaseSpec("oulad", "summary", ("oulad_summary_grid",))
    report = AuditReport()
    _audit_learner_disjoint_split(pd.DataFrame(rows), spec, report)
    assert any("week 4/8/12" in error for error in report.errors)


def test_numeric_nonfinite_is_allowed_only_for_explicitly_uncovered_rows():
    base = {
        "dataset_instance": "uci_both_early",
        "seed": 0,
        "summary_level": "S4",
        "method": "summit",
        "reference_group_n": 20,
        "reference_observed_n": 18,
    }
    frame = pd.DataFrame(
        [
            {
                **base,
                "feature": "x",
                "group_dims": "",
                "evaluation_status": "evaluated",
                "synthetic_group_n": 20,
                "synthetic_observed_n": 18,
                "mean_abs_error": 0.1,
                "mean_scaled_error": 0.1,
                "std_abs_error": 0.1,
                "missing_rate_error": 0.0,
            },
            {
                **base,
                "feature": "y",
                "group_dims": "group|target",
                "evaluation_status": "evaluated",
                "synthetic_group_n": 4,
                "synthetic_observed_n": 0,
                "mean_abs_error": float("nan"),
                "mean_scaled_error": float("nan"),
                "std_abs_error": float("nan"),
                "missing_rate_error": float("nan"),
            },
        ]
    )
    status = {("uci_both_early", 0, "S4", "summit"): "ok"}
    spec = PhaseSpec("uci", "summary", ("uci_summary_grid",))
    report = AuditReport()
    _audit_successful_metrics({"numeric_fidelity.csv": frame}, spec, status, report)
    assert report.errors == []
    assert any("numeric_coverage_rate=0.500000" in warning for warning in report.warnings)

    frame.loc[0, "mean_scaled_error"] = float("nan")
    report = AuditReport()
    _audit_successful_metrics({"numeric_fidelity.csv": frame}, spec, status, report)
    assert any("mean_scaled_error is non-finite" in error for error in report.errors)


def test_dashboard_rank_coefficients_are_jointly_covered_or_jointly_undefined():
    base = {
        "dataset_instance": "uci_both_early",
        "seed": 0,
        "summary_level": "S4",
        "method": "summit",
        "n_groups": 3,
        "risk_mae": 0.1,
        "risk_max_error": 0.2,
        "top_group_overlap": 0.8,
    }
    frame = pd.DataFrame(
        [
            {**base, "grouping": "sex", "risk_spearman": 0.5, "risk_kendall": 0.4},
            {
                **base,
                "grouping": "school",
                "risk_spearman": float("nan"),
                "risk_kendall": float("nan"),
            },
        ]
    )
    status = {("uci_both_early", 0, "S4", "summit"): "ok"}
    spec = PhaseSpec("uci", "summary", ("uci_summary_grid",))
    report = AuditReport()
    _audit_successful_metrics({"dashboard_metrics.csv": frame}, spec, status, report)
    assert report.errors == []
    assert any("dashboard_rank_coverage_rate=0.500000" in warning for warning in report.warnings)

    frame.loc[1, "risk_kendall"] = 0.2
    report = AuditReport()
    _audit_successful_metrics({"dashboard_metrics.csv": frame}, spec, status, report)
    assert any("only one finite rank coefficient" in error for error in report.errors)


def test_fairness_rank_can_be_undefined_with_explicit_coverage_warning():
    base = {
        "dataset_instance": "uci_both_early",
        "seed": 4,
        "summary_level": "S2",
        "method": "outcome_conditioned",
        "n_groups": 2,
        "fnr_gap": 0.0,
        "tpr_gap": 0.0,
        "fpr_gap": 0.1,
        "worst_group_recall": 0.7,
        "group_ece_mean": 0.2,
        "fnr_gap_error": 0.01,
        "tpr_gap_error": 0.01,
        "worst_group_recall_error": 0.02,
        "high_fnr_overlap": 1.0,
    }
    frame = pd.DataFrame(
        [
            {**base, "grouping": "sex", "fnr_rank_spearman": float("nan")},
            {**base, "grouping": "school", "fnr_rank_spearman": 0.5},
        ]
    )
    status = {("uci_both_early", 4, "S2", "outcome_conditioned"): "ok"}
    spec = PhaseSpec("uci", "summary", ("uci_summary_grid",))

    report = AuditReport()
    _audit_successful_metrics({"fairness_metrics.csv": frame}, spec, status, report)
    assert report.errors == []
    assert any(
        "fairness_rank_coverage_rate=0.500000" in warning
        for warning in report.warnings
    )

    frame.loc[0, "high_fnr_overlap"] = float("nan")
    report = AuditReport()
    _audit_successful_metrics({"fairness_metrics.csv": frame}, spec, status, report)
    assert any("high_fnr_overlap is non-finite" in error for error in report.errors)


def test_tabddpm_diagnostics_require_fixed_gpu_protocol_and_backend_provenance():
    row = {
        "dataset_instance": "uci_both_early",
        "seed": 0,
        "summary_level": "S4",
        "method": "tabddpm",
        "oracle_backend": "synthyverse",
        "oracle_backend_version": "0.2.6",
        "oracle_upstream_commit": "23f322f",
        "oracle_training_steps": 5_000,
        "oracle_batch_size": 1_024,
        "oracle_num_timesteps": 1_000,
        "oracle_device": "cuda:0",
        "oracle_gpu_used": True,
        "oracle_missing_imputation": "median",
        "oracle_conditional_generation": True,
        "oracle_training_row_order": "seeded_permutation_before_fit",
        "oracle_training_row_shuffle_seed": 0,
        "generated_target_support": "[0, 1]",
        "generated_target_counts": '{"0": 365, "1": 365}',
        "target_support_complete": True,
    }
    spec = PhaseSpec("uci", "tabddpm", ("uci_s4_tabddpm_reference",))
    report = AuditReport()
    _audit_oracle_diagnostics({"model_metrics.csv": pd.DataFrame([row])}, spec, 300, report)
    assert report.errors == []

    broken = dict(row, oracle_training_steps=4_999, oracle_upstream_commit="unknown")
    report = AuditReport()
    _audit_oracle_diagnostics({"model_metrics.csv": pd.DataFrame([broken])}, spec, 300, report)
    assert any("oracle_training_steps" in error for error in report.errors)
    assert any("oracle_upstream_commit" in error for error in report.errors)


def test_paper_oulad_family_uses_five_paired_seeds():
    frame = pd.DataFrame(
        {
            "dataset_family": ["UCI", "OULAD", "MOOC"],
            "method": ["summit"] * 3,
            "summary_level": ["S4"] * 3,
            "metric": ["auroc_utility_ratio"] * 3,
            "mean": [0.8, 0.8, 0.8],
            "ci95": [0.1, 0.1, 0.1],
            "n": [5, 5, 5],
        }
    )
    report = AuditReport()
    _audit_paper_table_values(frame, "table_03_summit_release_frontier.csv", report)
    assert report.errors == []

    frame.loc[frame["dataset_family"].eq("OULAD"), "n"] = 15
    report = AuditReport()
    _audit_paper_table_values(frame, "table_03_summit_release_frontier.csv", report)
    assert any("n=5" in error for error in report.errors)


def test_paper_main_results_require_complete_finite_coverage_metrics():
    rows = []
    for family in ("UCI", "OULAD", "MOOC"):
        for method in ("independent", "outcome_conditioned", "ipf", "summit"):
            for level in ("S1", "S2", "S3", "S4"):
                for metric in (
                    "numeric_coverage_rate",
                    "dashboard_rank_coverage_rate",
                    "fairness_rank_coverage_rate",
                ):
                    rows.append(
                        {
                            "dataset_family": family,
                            "method": method,
                            "summary_level": level,
                            "metric": metric,
                            "mean": 0.95,
                            "ci95": 0.01,
                            "n": 5,
                        }
                    )
        for method in ("ctgan", "tvae", "tabddpm"):
            for metric in (
                "numeric_coverage_rate",
                "dashboard_rank_coverage_rate",
                "fairness_rank_coverage_rate",
            ):
                rows.append(
                    {
                        "dataset_family": family,
                        "method": method,
                        "summary_level": "S4",
                        "metric": metric,
                        "mean": 0.9,
                        "ci95": 0.02,
                        "n": 5,
                    }
                )
    frame = pd.DataFrame(rows)
    report = AuditReport()
    _audit_paper_table_values(frame, "table_02_main_results_by_method_level.csv", report)
    assert report.errors == []

    numeric_index = frame.index[frame["metric"].eq("numeric_coverage_rate")][0]
    frame.loc[numeric_index, "mean"] = float("nan")
    report = AuditReport()
    _audit_paper_table_values(frame, "table_02_main_results_by_method_level.csv", report)
    assert any("numeric_coverage_rate" in error for error in report.errors)


def test_paper_main_results_reject_real_raw_combinations():
    rows = []
    for family in ("UCI", "OULAD", "MOOC"):
        for method in ("independent", "outcome_conditioned", "ipf", "summit"):
            for level in ("S1", "S2", "S3", "S4"):
                for metric in (
                    "numeric_coverage_rate",
                    "dashboard_rank_coverage_rate",
                    "fairness_rank_coverage_rate",
                ):
                    rows.append(
                        {
                            "dataset_family": family,
                            "method": method,
                            "summary_level": level,
                            "metric": metric,
                            "mean": 1.0,
                            "ci95": 0.0,
                            "n": 5,
                        }
                    )
        for method in ("ctgan", "tvae", "tabddpm"):
            for metric in (
                "numeric_coverage_rate",
                "dashboard_rank_coverage_rate",
                "fairness_rank_coverage_rate",
            ):
                rows.append(
                    {
                        "dataset_family": family,
                        "method": method,
                        "summary_level": "S4",
                        "metric": metric,
                        "mean": 1.0,
                        "ci95": 0.0,
                        "n": 5,
                    }
                )
        for metric in (
            "numeric_coverage_rate",
            "dashboard_rank_coverage_rate",
            "fairness_rank_coverage_rate",
        ):
            rows.append(
                {
                    "dataset_family": family,
                    "method": "real",
                    "summary_level": "RAW",
                    "metric": metric,
                    "mean": float("nan"),
                    "ci95": float("nan"),
                    "n": 0,
                }
            )

    frame = pd.DataFrame(rows)
    report = AuditReport()
    _audit_paper_table_values(frame, "table_02_main_results_by_method_level.csv", report)
    assert any("only the 57 synthetic" in error for error in report.errors)


def test_supplemental_analysis_requires_exact_synthetic_bases_and_finite_coverage():
    family_instances = {
        "UCI": (("uci_both_early", "uci_both_early"),),
        "OULAD": (("oulad_week4", 4), ("oulad_week8", 8), ("oulad_week12", 12)),
        "MOOC": (("mooc_harvardx_50k", "mooc_harvardx_50k"),),
    }
    rows = []
    for family, instances in family_instances.items():
        for instance, week in instances:
            for seed in range(5):
                for method in ("independent", "outcome_conditioned", "ipf", "summit"):
                    for level in ("S1", "S2", "S3", "S4"):
                        rows.append(
                            {
                                "dataset_family": family,
                                "dataset_instance": instance,
                                "week": week,
                                "seed": seed,
                                "method": method,
                                "summary_level": level,
                                "numeric_coverage_rate": 0.95,
                                "dashboard_rank_coverage_rate": 1.0,
                                "fairness_rank_coverage_rate": 1.0,
                                "auroc_utility_ratio": 0.8,
                                "normalized_l1": 0.1,
                                "exact_train_match_rate": 0.01 if level == "S4" else float("nan"),
                            }
                        )
                for method in ("ctgan", "tvae", "tabddpm"):
                    rows.append(
                        {
                            "dataset_family": family,
                            "dataset_instance": instance,
                            "week": week,
                            "seed": seed,
                            "method": method,
                            "summary_level": "S4",
                            "numeric_coverage_rate": 0.9,
                            "dashboard_rank_coverage_rate": 0.9,
                            "fairness_rank_coverage_rate": 0.9,
                            "auroc_utility_ratio": 0.7,
                            "normalized_l1": 0.2,
                            "exact_train_match_rate": 0.02,
                        }
                    )
    frame = pd.DataFrame(rows)
    report = AuditReport()
    _audit_supplemental_coverage(frame, "supp.csv", report)
    assert report.errors == []

    frame.loc[0, "numeric_coverage_rate"] = float("nan")
    report = AuditReport()
    _audit_supplemental_coverage(frame, "supp.csv", report)
    assert any("synthetic numeric_coverage_rate" in error for error in report.errors)

    frame.loc[0, "numeric_coverage_rate"] = 1.0
    with_real = pd.concat(
        [
            frame,
            pd.DataFrame(
                [
                    {
                        "dataset_family": "UCI",
                        "dataset_instance": "uci_both_early",
                        "week": "uci_both_early",
                        "seed": 0,
                        "method": "real",
                        "summary_level": "RAW",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    report = AuditReport()
    _audit_supplemental_coverage(with_real, "supp.csv", report)
    assert any("real/RAW rows must not appear" in error for error in report.errors)


def _summit_ipf_phase(summit_auroc: float) -> PhaseData:
    rows = []
    for method, value in (("ipf", 0.7), ("summit", summit_auroc)):
        rows.append(
            {
                "dataset_instance": "uci_both_early",
                "seed": 0,
                "summary_level": "S4",
                "method": method,
                "auroc": value,
                "auprc": 0.6,
                "top10_recall": 0.5,
                "auroc_utility_ratio": 0.8,
                "top10_recall_ratio": 0.9,
            }
        )
    spec = PhaseSpec("uci", "summary", ("uci_summary_grid",))
    return PhaseData(spec=spec, path=Path("."), config={}, cards={}, tables={"model_metrics.csv": pd.DataFrame(rows)})


def test_summit_ipf_degeneracy_check_requires_a_core_difference():
    report = AuditReport()
    _audit_summit_not_ipf({("uci", "summary"): _summit_ipf_phase(0.7)}, report)
    assert any("all" in error and "identical" in error for error in report.errors)

    report = AuditReport()
    _audit_summit_not_ipf({("uci", "summary"): _summit_ipf_phase(0.71)}, report)
    assert report.errors == []
