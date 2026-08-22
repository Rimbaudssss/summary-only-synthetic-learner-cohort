from pathlib import Path

import pandas as pd

from summit_la.visualization.paper import PaperBundle, load_paper_bundle, make_analysis_frame, write_tables


TABLE_NAMES = (
    "model_metrics.csv",
    "summary_fidelity.csv",
    "numeric_fidelity.csv",
    "dashboard_metrics.csv",
    "fairness_metrics.csv",
    "disclosure_metrics.csv",
    "privacy_metrics.csv",
    "results_long.csv",
)
FAMILY_INSTANCES = {
    "UCI": (("uci_both_early", "uci_both_early"),),
    "OULAD": (("oulad_week4", 4), ("oulad_week8", 8), ("oulad_week12", 12)),
    "MOOC": (("mooc_harvardx_50k", "mooc_harvardx_50k"),),
}
MAIN_METHODS = ("independent", "outcome_conditioned", "ipf", "summit")
RAW_METHODS = ("ctgan", "tvae", "tabddpm")
LEVELS = ("S1", "S2", "S3", "S4")


def _base(family, instance, week, seed, level, method, run):
    return {
        "run": run,
        "dataset_family": family,
        "dataset_instance": instance,
        "week": week,
        "seed": seed,
        "summary_level": level,
        "method": method,
    }


def _clean_bundle() -> PaperBundle:
    model = []
    summary = []
    numeric = []
    dashboard = []
    fairness = []
    privacy = []
    for family, instances in FAMILY_INSTANCES.items():
        prefix = family.lower()
        for instance, week in instances:
            for seed in range(5):
                real = _base(family, instance, week, seed, "RAW", "real", f"{prefix}_summary_grid")
                model.append({**real, "n_train": 100, "n_test": 40, "auroc": 0.8, "top10_recall": 0.5})
                fairness.append({**real, "grouping": "gender", "fnr_gap_error": pd.NA})

                for method in MAIN_METHODS:
                    for level in LEVELS:
                        base = _base(
                            family, instance, week, seed, level, method, f"{prefix}_summary_grid"
                        )
                        model.append({**base, "auroc_utility_ratio": 0.8, "top10_recall_ratio": 0.7})
                        summary.append({**base, "normalized_l1": 0.1, "cell_mae": 1.0})
                        numeric.append(
                            {
                                **base,
                                "evaluation_status": "evaluated",
                                "synthetic_observed_n": 10,
                                "mean_scaled_error": 0.2,
                                "missing_rate_error": 0.1,
                            }
                        )
                        dashboard.append(
                            {
                                **base,
                                "grouping": "gender",
                                "risk_mae": 0.1,
                                "risk_spearman": 0.8,
                                "risk_kendall": 0.7,
                                "top_group_overlap": 1.0,
                            }
                        )
                        fairness.append({**base, "grouping": "gender", "fnr_gap_error": 0.1})
                        if level == "S4":
                            # The raw/privacy phase repeats non-privacy metrics;
                            # the summary-grid copy must remain authoritative.
                            duplicate = {**base, "run": f"{prefix}_s4_raw_references"}
                            model.append(
                                {
                                    **duplicate,
                                    "auroc_utility_ratio": 999.0,
                                    "top10_recall_ratio": 999.0,
                                }
                            )
                            privacy.append({**duplicate, "exact_train_match_rate": 0.01})

                for method in RAW_METHODS:
                    base = _base(
                        family, instance, week, seed, "S4", method, f"{prefix}_s4_raw_references"
                    )
                    model.append({**base, "auroc_utility_ratio": 0.6, "top10_recall_ratio": 0.5})
                    summary.append({**base, "normalized_l1": 0.2, "cell_mae": 2.0})
                    numeric.append(
                        {
                            **base,
                            "evaluation_status": "evaluated",
                            "synthetic_observed_n": 10,
                            "mean_scaled_error": 0.3,
                            "missing_rate_error": 0.2,
                        }
                    )
                    dashboard.append(
                        {
                            **base,
                            "grouping": "gender",
                            "risk_mae": 0.2,
                            "risk_spearman": 0.6,
                            "risk_kendall": 0.5,
                            "top_group_overlap": 0.8,
                        }
                    )
                    fairness.append({**base, "grouping": "gender", "fnr_gap_error": 0.2})
                    if method != "tabddpm":
                        privacy.append({**base, "exact_train_match_rate": 0.02})

    tables = {name: pd.DataFrame() for name in TABLE_NAMES}
    tables.update(
        {
            "model_metrics.csv": pd.DataFrame(model),
            "summary_fidelity.csv": pd.DataFrame(summary),
            "numeric_fidelity.csv": pd.DataFrame(numeric),
            "dashboard_metrics.csv": pd.DataFrame(dashboard),
            "fairness_metrics.csv": pd.DataFrame(fairness),
            "privacy_metrics.csv": pd.DataFrame(privacy),
        }
    )
    return PaperBundle(root=Path("."), tables=tables)


def test_analysis_frame_merges_clean_phases_on_synthetic_base_natural_key():
    analysis = make_analysis_frame(_clean_bundle())
    natural_key = ["dataset_family", "dataset_instance", "week", "seed", "summary_level", "method"]

    assert len(analysis) == 475
    assert not analysis.duplicated(natural_key).any()
    assert "run" not in analysis.columns
    assert "real" not in set(analysis["method"])
    assert set(analysis["method"]) == set(MAIN_METHODS + RAW_METHODS)

    main_s4 = analysis[
        analysis["method"].isin(MAIN_METHODS) & analysis["summary_level"].eq("S4")
    ]
    assert len(main_s4) == 100
    assert main_s4[
        ["auroc_utility_ratio", "normalized_l1", "exact_train_match_rate"]
    ].notna().all().all()
    assert main_s4["auroc_utility_ratio"].eq(0.8).all()


def test_main_table_contains_only_57_synthetic_family_method_levels(tmp_path):
    bundle = _clean_bundle()
    analysis = make_analysis_frame(bundle)

    write_tables(bundle, analysis, tmp_path)
    table = pd.read_csv(tmp_path / "main_tables" / "table_02_main_results_by_method_level.csv")
    combinations = table[["dataset_family", "method", "summary_level"]].drop_duplicates()

    assert len(combinations) == 57
    assert "real" not in set(combinations["method"])


def test_collector_merges_independent_tabddpm_phase_without_duplicate_real(tmp_path):
    base = {
        "dataset_instance": "uci_both_early",
        "week": "uci_both_early",
        "seed": 0,
    }
    phases = {
        "uci_summary_grid": [
            {**base, "summary_level": "RAW", "method": "real", "auroc": 0.8},
            {**base, "summary_level": "S4", "method": "summit", "auroc": 0.7},
        ],
        "uci_s4_raw_references": [
            {**base, "summary_level": "RAW", "method": "real", "auroc": 0.9},
            {**base, "summary_level": "S4", "method": "ctgan", "auroc": 0.6},
        ],
        "uci_s4_tabddpm_reference": [
            {**base, "summary_level": "RAW", "method": "real", "auroc": 0.95},
            {**base, "summary_level": "S4", "method": "tabddpm", "auroc": 0.65},
        ],
    }
    for phase, rows in phases.items():
        tables = tmp_path / phase / "tables"
        tables.mkdir(parents=True)
        pd.DataFrame(rows).to_csv(tables / "model_metrics.csv", index=False)

    model = load_paper_bundle(tmp_path).tables["model_metrics.csv"]

    real = model[model["method"].eq("real")]
    assert len(real) == 1
    assert real.iloc[0]["run"] == "uci_summary_grid"
    assert real.iloc[0]["auroc"] == 0.8
    assert set(model["method"]) == {"real", "summit", "ctgan", "tabddpm"}
