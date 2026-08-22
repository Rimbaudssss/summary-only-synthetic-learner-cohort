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


def _numeric_row(seed, status, observed_n, mean_error, missing_error):
    return {
        "run": "uci_summary_grid",
        "dataset_family": "UCI",
        "dataset_instance": "uci_both_early",
        "week": "uci_both_early",
        "seed": seed,
        "summary_level": "S4",
        "method": "summit",
        "evaluation_status": status,
        "synthetic_observed_n": observed_n,
        "mean_scaled_error": mean_error,
        "missing_rate_error": missing_error,
    }


def _bundle(numeric: pd.DataFrame) -> PaperBundle:
    tables = {name: pd.DataFrame() for name in TABLE_NAMES}
    tables["numeric_fidelity.csv"] = numeric
    return PaperBundle(root=Path("."), tables=tables)


def test_analysis_frame_reports_numeric_coverage_without_zero_filling_errors():
    numeric = pd.DataFrame(
        [
            _numeric_row(0, "evaluated", 10, 1.0, 0.1),
            _numeric_row(0, "evaluated", 0, np.nan, 0.0),
            _numeric_row(0, "empty_synthetic_group", 0, np.nan, np.nan),
            _numeric_row(0, "evaluated", 4, np.inf, 0.3),
            _numeric_row(0, "missing_group_dimension", 5, 7.0, 0.7),
            _numeric_row(1, "evaluated", 0, np.nan, np.nan),
        ]
    )

    analysis = make_analysis_frame(_bundle(numeric)).sort_values("seed").reset_index(drop=True)

    assert len(analysis) == 2
    assert np.isclose(analysis.loc[0, "numeric_coverage_rate"], 1 / 5)
    assert np.isclose(analysis.loc[0, "mean_scaled_error"], 1.0)
    assert np.isclose(analysis.loc[0, "missing_rate_error"], (0.1 + 0.0 + 0.3) / 3)
    assert analysis.loc[1, "numeric_coverage_rate"] == 0.0
    assert np.isnan(analysis.loc[1, "mean_scaled_error"])
    assert np.isnan(analysis.loc[1, "missing_rate_error"])


def test_numeric_coverage_is_in_main_results_table(tmp_path):
    numeric = pd.DataFrame(
        [
            _numeric_row(0, "evaluated", 5, 0.4, 0.1),
            _numeric_row(0, "evaluated", 0, np.nan, np.nan),
            _numeric_row(1, "evaluated", 5, 0.6, 0.2),
            _numeric_row(1, "evaluated", 5, 0.8, 0.3),
        ]
    )
    bundle = _bundle(numeric)
    analysis = make_analysis_frame(bundle)

    write_tables(bundle, analysis, tmp_path)
    table = pd.read_csv(tmp_path / "main_tables" / "table_02_main_results_by_method_level.csv")
    coverage = table[table["metric"] == "numeric_coverage_rate"].iloc[0]

    assert np.isclose(coverage["mean"], 0.75)
    assert coverage["n"] == 2
