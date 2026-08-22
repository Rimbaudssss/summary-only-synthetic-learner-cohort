from pathlib import Path

import numpy as np
import pandas as pd

from summit_la.visualization.paper import PaperBundle, make_analysis_frame, write_tables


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


def _fairness_row(seed, grouping, rank, gap_error=0.1):
    return {
        "run": "uci_summary_grid",
        "dataset_family": "UCI",
        "dataset_instance": "uci_both_early",
        "week": "uci_both_early",
        "seed": seed,
        "summary_level": "S2",
        "method": "outcome_conditioned",
        "grouping": grouping,
        "fnr_gap_error": gap_error,
        "tpr_gap_error": gap_error,
        "worst_group_recall_error": gap_error,
        "fnr_rank_spearman": rank,
        "high_fnr_overlap": 1.0,
    }


def _bundle(fairness: pd.DataFrame) -> PaperBundle:
    tables = {name: pd.DataFrame() for name in TABLE_NAMES}
    tables["fairness_metrics.csv"] = fairness
    return PaperBundle(root=Path("."), tables=tables)


def test_analysis_frame_reports_fairness_rank_coverage_and_finite_mean():
    fairness = pd.DataFrame(
        [
            _fairness_row(0, "sex", np.nan, 0.1),
            _fairness_row(0, "school", 0.6, 0.2),
            _fairness_row(0, "address", np.inf, 0.3),
            _fairness_row(1, "sex", np.nan, 0.2),
            _fairness_row(1, "school", np.nan, 0.4),
        ]
    )

    analysis = make_analysis_frame(_bundle(fairness)).sort_values("seed").reset_index(drop=True)

    assert len(analysis) == 2
    assert np.isclose(analysis.loc[0, "fairness_rank_coverage_rate"], 1 / 3)
    assert np.isclose(analysis.loc[0, "fnr_rank_spearman"], 0.6)
    assert np.isclose(analysis.loc[0, "fnr_gap_error"], 0.2)
    assert analysis.loc[1, "fairness_rank_coverage_rate"] == 0.0
    assert np.isnan(analysis.loc[1, "fnr_rank_spearman"])


def test_fairness_rank_coverage_is_in_main_results_table(tmp_path):
    fairness = pd.DataFrame(
        [
            _fairness_row(0, "sex", 0.5),
            _fairness_row(0, "school", np.nan),
            _fairness_row(1, "sex", 0.7),
            _fairness_row(1, "school", 0.8),
        ]
    )
    bundle = _bundle(fairness)
    analysis = make_analysis_frame(bundle)

    write_tables(bundle, analysis, tmp_path)
    table = pd.read_csv(tmp_path / "main_tables" / "table_02_main_results_by_method_level.csv")
    coverage = table[table["metric"] == "fairness_rank_coverage_rate"].iloc[0]

    assert np.isclose(coverage["mean"], 0.75)
    assert coverage["n"] == 2
