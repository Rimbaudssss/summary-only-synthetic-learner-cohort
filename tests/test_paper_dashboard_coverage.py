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


def _dashboard_row(seed, grouping, spearman, kendall, mae=0.1):
    return {
        "run": "oulad_summary_grid",
        "dataset_family": "OULAD",
        "dataset_instance": "oulad_week4",
        "week": 4,
        "seed": seed,
        "summary_level": "S4",
        "method": "summit",
        "grouping": grouping,
        "risk_spearman": spearman,
        "risk_kendall": kendall,
        "risk_mae": mae,
        "top_group_overlap": 0.5,
    }


def _bundle(dashboard: pd.DataFrame) -> PaperBundle:
    tables = {name: pd.DataFrame() for name in TABLE_NAMES}
    tables["dashboard_metrics.csv"] = dashboard
    return PaperBundle(root=Path("."), tables=tables)


def test_analysis_frame_reports_dashboard_rank_coverage_and_finite_means():
    dashboard = pd.DataFrame(
        [
            _dashboard_row(0, "gender", 0.6, 0.5, 0.1),
            _dashboard_row(0, "disability", 0.8, np.nan, 0.2),
            _dashboard_row(0, "education", np.nan, 0.7, 0.3),
            _dashboard_row(0, "imd", np.inf, 0.9, 0.4),
            _dashboard_row(1, "gender", np.nan, np.nan, 0.2),
            _dashboard_row(1, "disability", np.nan, np.nan, 0.4),
        ]
    )

    analysis = make_analysis_frame(_bundle(dashboard)).sort_values("seed").reset_index(drop=True)

    assert len(analysis) == 2
    assert np.isclose(analysis.loc[0, "dashboard_rank_coverage_rate"], 1 / 4)
    assert np.isclose(analysis.loc[0, "risk_spearman"], 0.7)
    assert np.isclose(analysis.loc[0, "risk_kendall"], 0.7)
    assert np.isclose(analysis.loc[0, "risk_mae"], 0.25)
    assert analysis.loc[1, "dashboard_rank_coverage_rate"] == 0.0
    assert np.isnan(analysis.loc[1, "risk_spearman"])
    assert np.isnan(analysis.loc[1, "risk_kendall"])


def test_dashboard_rank_coverage_is_in_main_results_table(tmp_path):
    dashboard = pd.DataFrame(
        [
            _dashboard_row(0, "gender", 0.5, 0.4),
            _dashboard_row(0, "disability", np.nan, np.nan),
            _dashboard_row(1, "gender", 0.7, 0.6),
            _dashboard_row(1, "disability", 0.8, 0.7),
        ]
    )
    bundle = _bundle(dashboard)
    analysis = make_analysis_frame(bundle)

    write_tables(bundle, analysis, tmp_path)
    table = pd.read_csv(tmp_path / "main_tables" / "table_02_main_results_by_method_level.csv")
    coverage = table[table["metric"] == "dashboard_rank_coverage_rate"].iloc[0]

    assert np.isclose(coverage["mean"], 0.75)
    assert coverage["n"] == 2
