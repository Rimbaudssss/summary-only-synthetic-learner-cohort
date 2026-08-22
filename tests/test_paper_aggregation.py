import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from summit_la.visualization import paper
from summit_la.visualization.paper import _paired_seed_metric_values, _summary_stats


def _oulad_rows() -> pd.DataFrame:
    rows = []
    for seed in range(5):
        for week_index, week in enumerate((4, 8, 12)):
            rows.append(
                {
                    "dataset_family": "OULAD",
                    "dataset_instance": f"oulad_week{week}",
                    "week": week,
                    "seed": seed,
                    "method": "summit",
                    "summary_level": "S4",
                    "auroc": seed + week_index,
                }
            )
    return pd.DataFrame(rows)


def test_dataset_level_ci_uses_paired_seeds_not_weeks_as_replicates():
    frame = _oulad_rows()

    result = _summary_stats(
        frame,
        ["dataset_family", "method", "summary_level"],
        ["auroc"],
    ).iloc[0]

    per_seed = frame.groupby("seed")["auroc"].mean()
    assert result["n"] == 5
    assert np.isclose(result["mean"], per_seed.mean())
    assert np.isclose(result["ci95"], 1.96 * per_seed.std(ddof=1) / np.sqrt(5))


def test_instance_level_ci_keeps_five_seeds_per_week():
    frame = _oulad_rows()

    result = _summary_stats(
        frame,
        ["dataset_family", "dataset_instance", "method", "summary_level"],
        ["auroc"],
    )

    assert set(result["n"]) == {5}
    assert len(result) == 3


def test_incomplete_week_excludes_that_seed_from_dataset_ci():
    frame = _oulad_rows()
    frame.loc[(frame["seed"] == 2) & (frame["week"] == 8), "auroc"] = np.nan

    result = _summary_stats(
        frame,
        ["dataset_family", "method", "summary_level"],
        ["auroc"],
    ).iloc[0]

    assert result["n"] == 4


def _family_units():
    return {
        "OULAD": [("oulad_week4", 4), ("oulad_week8", 8), ("oulad_week12", 12)],
        "UCI": [("uci_both_early", "uci_both_early")],
    }


def _capture_ci_sample_sizes(monkeypatch):
    sample_sizes = []
    original = paper._mean_ci

    def capture(values):
        sample_sizes.append(len(pd.to_numeric(values, errors="coerce").dropna()))
        return original(values)

    monkeypatch.setattr(paper, "_mean_ci", capture)
    monkeypatch.setattr(paper, "_save", lambda fig, path: plt.close(fig))
    return sample_sizes


def test_summary_richness_figure_uses_five_paired_seeds(monkeypatch, tmp_path):
    rows = []
    metrics = [
        "top10_recall_ratio",
        "risk_spearman",
        "fnr_gap_error",
        "rare_combination_exposure_rate",
    ]
    for family, units in _family_units().items():
        for instance_index, (instance, week) in enumerate(units):
            for seed in range(5):
                for level_index, level in enumerate(paper.SUMMARY_LEVELS):
                    row = {
                        "dataset_family": family,
                        "dataset_instance": instance,
                        "week": week,
                        "seed": seed,
                        "method": "summit",
                        "summary_level": level,
                    }
                    for metric_index, metric in enumerate(metrics):
                        row[metric] = seed + instance_index + level_index + metric_index / 10
                    rows.append(row)

    sample_sizes = _capture_ci_sample_sizes(monkeypatch)
    paper.fig_summary_richness(pd.DataFrame(rows), tmp_path)

    assert sample_sizes
    assert set(sample_sizes) == {5}


def test_raw_oracle_figure_uses_five_paired_seeds(monkeypatch, tmp_path):
    rows = []
    methods = ["real", "summit", "ctgan", "tvae", "tabddpm"]
    metrics = ["auroc_utility_ratio", "top10_recall_ratio", "ece"]
    for family, units in _family_units().items():
        family_prefix = family.lower()
        for instance_index, (instance, week) in enumerate(units):
            for seed in range(5):
                for method_index, method in enumerate(methods):
                    row = {
                        "run": f"{family_prefix}_{'summary_grid' if method in {'real', 'summit'} else 's4_privacy'}",
                        "dataset_family": family,
                        "dataset_instance": instance,
                        "week": week,
                        "seed": seed,
                        "method": method,
                        "summary_level": "RAW" if method == "real" else "S4",
                        "access": "summary_only" if method == "summit" else "raw_rows",
                    }
                    for metric_index, metric in enumerate(metrics):
                        row[metric] = seed + instance_index + method_index + metric_index / 10
                    rows.append(row)

    sample_sizes = _capture_ci_sample_sizes(monkeypatch)
    paper.fig_raw_oracle_tstr(pd.DataFrame(rows), tmp_path)

    assert sample_sizes
    assert set(sample_sizes) == {5}


def test_exact_privacy_figure_uses_five_paired_seeds(monkeypatch, tmp_path):
    rows = []
    methods = paper.METHOD_ORDER + ["ctgan", "tvae"]
    metrics = ["exact_train_match_rate", "dcr_train_p01", "mia_dcr_auc", "full_profile_rare_rate"]
    for family, units in _family_units().items():
        for instance_index, (instance, week) in enumerate(units):
            for seed in range(5):
                for method_index, method in enumerate(methods):
                    row = {
                        "dataset_family": family,
                        "dataset_instance": instance,
                        "week": week,
                        "seed": seed,
                        "method": method,
                        "summary_level": "S4",
                    }
                    for metric_index, metric in enumerate(metrics):
                        row[metric] = seed + instance_index + method_index + metric_index / 10
                    rows.append(row)

    sample_sizes = _capture_ci_sample_sizes(monkeypatch)
    paper.fig_exact_privacy(pd.DataFrame(rows), tmp_path)

    assert sample_sizes
    assert set(sample_sizes) == {5}


def test_paired_seed_helper_requires_complete_instances():
    frame = _oulad_rows()
    frame.loc[(frame["seed"] == 2) & (frame["week"] == 8), "auroc"] = np.nan

    values = _paired_seed_metric_values(frame, "auroc")

    assert len(values.dropna()) == 4


def test_analysis_frame_reports_numeric_coverage_instead_of_hiding_empty_groups(tmp_path):
    keys = {
        "run": "uci_summary_grid",
        "dataset_family": "UCI",
        "dataset_instance": "uci_both_early",
        "week": "uci_both_early",
        "seed": 0,
        "summary_level": "S4",
        "method": "summit",
    }
    numeric = pd.DataFrame(
        [
            {
                **keys,
                "evaluation_status": "evaluated",
                "synthetic_observed_n": 12,
                "mean_scaled_error": 0.2,
                "missing_rate_error": 0.0,
            },
            {
                **keys,
                "evaluation_status": "empty_synthetic_group",
                "synthetic_observed_n": 0,
                "mean_scaled_error": np.nan,
                "missing_rate_error": np.nan,
            },
        ]
    )
    names = [
        "model_metrics.csv",
        "summary_fidelity.csv",
        "numeric_fidelity.csv",
        "dashboard_metrics.csv",
        "fairness_metrics.csv",
        "disclosure_metrics.csv",
        "privacy_metrics.csv",
        "results_long.csv",
    ]
    tables = {name: pd.DataFrame() for name in names}
    tables["numeric_fidelity.csv"] = numeric
    bundle = paper.PaperBundle(root=tmp_path, tables=tables)

    analysis = paper.make_analysis_frame(bundle)

    assert len(analysis) == 1
    assert analysis.iloc[0]["numeric_coverage_rate"] == 0.5
    assert analysis.iloc[0]["mean_scaled_error"] == 0.2
