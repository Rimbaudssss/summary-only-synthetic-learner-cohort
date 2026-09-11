"""Regression checks for the RQ-aligned publication figure system."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection

from scripts import build_lak2027_figures as figures


def test_active_main_and_supplement_manifests_are_complete_and_not_legacy():
    main = figures.MAIN_FIGURE_STEMS
    supplement = figures.SUPPLEMENTARY_FIGURE_STEMS
    active = main + supplement
    assert len(main) == 6
    assert len(supplement) == 6
    assert len(set(active)) == 12
    assert not set(active).intersection(figures.LEGACY_FIGURE_STEMS)
    assert main[-1] == "fig_06_summary_disclosure"
    assert not any("membership" in stem or "privacy" in stem for stem in active)
    assert "fig_03_fidelity_utility" in main
    assert supplement[-1] == "supp_fig_06_fidelity_breakdown"
    assert not set(figures.EXPECTED_DATA_FILES).intersection(figures.LEGACY_DATA_FILES)


@pytest.fixture(scope="module")
def raw_models():
    if not figures.DEFAULT_RAW_MODEL.exists():
        pytest.skip("Publication evaluation artifacts are not available")
    return pd.read_csv(figures.DEFAULT_RAW_MODEL, low_memory=False)


def test_rq1_uses_actual_seed_macros_and_does_not_invent_regret_points(
    raw_models, tmp_path, monkeypatch
):
    raw = raw_models[
        raw_models.run.str.contains("summary_grid", regex=False)
        & raw_models.method.eq("summit")
        & raw_models.summary_level.isin(figures.LEVELS)
        & raw_models.downstream_model.isin(figures.MODELS)
        & raw_models.evaluation_status.eq("ok")
    ].copy()
    seed = "replicate_seed" if "replicate_seed" in raw else "seed"
    keys = ["dataset_family", "summary_level", seed]
    expected = raw.groupby(keys, as_index=False).auroc.mean()
    selection = pd.read_csv(
        figures.DEFAULT_DATA / "fig_02c_pipeline_selection_regret.csv",
        float_precision="round_trip",
    )

    def capture(fig, output_dir, stem):
        assert stem == "fig_02_information_capability_frontier"
        assert len(fig.axes) == 6
        for column, dataset in enumerate(figures.DATASETS):
            top, bottom = fig.axes[column], fig.axes[3 + column]
            seed_points = [
                item for item in top.collections if isinstance(item, PathCollection)
            ]
            assert len(seed_points) == 4
            for level, points in zip(figures.LEVELS, seed_points):
                values = expected[
                    expected.dataset_family.eq(dataset)
                    & expected.summary_level.eq(level)
                ].sort_values(seed)
                assert len(points.get_offsets()) == 3
                np.testing.assert_allclose(points.get_offsets()[:, 1], values.auroc)
            # Only regret summary statistics were retained: their mean and SD
            # must not be turned into three fabricated individual observations.
            assert not any(
                isinstance(item, PathCollection) for item in bottom.collections
            )
            regret = (
                selection[
                    selection.dataset.eq(dataset)
                    & selection.metric.eq("selection_regret")
                ]
                .set_index("summary_level")
                .loc[figures.LEVELS]
            )
            container = bottom.containers[0]
            np.testing.assert_allclose(
                np.asarray(container.lines[0].get_ydata(), dtype=float), regret["mean"]
            )
            segments = container.lines[2][0].get_segments()
            np.testing.assert_allclose(
                [[segment[0, 1], segment[1, 1]] for segment in segments],
                np.column_stack(
                    [regret["mean"] - regret.sd, regret["mean"] + regret.sd]
                ),
            )
            lower, upper = bottom.get_ylim()
            assert lower <= float((regret["mean"] - regret.sd).min())
            assert upper >= float((regret["mean"] + regret.sd).max())
        plt.close(fig)

    monkeypatch.setattr(figures, "save_figure", capture)
    figures.figure_minimum_release(
        figures.read_table(
            figures.DEFAULT_TABLES, "table_06_downstream_model_robustness.csv"
        ),
        figures.read_table(figures.DEFAULT_TABLES, "table_04_raw_oracle_tstr.csv"),
        figures.read_table(
            figures.DEFAULT_TABLES, "table_03_summit_release_frontier.csv"
        ),
        raw_models,
        selection,
        tmp_path,
        tmp_path,
    )
    actual_seeds = pd.read_csv(tmp_path / "fig_02_predictive_seed_points.csv")
    expected = expected.rename(columns={seed: "replicate_seed"})
    order = ["dataset_family", "summary_level", "replicate_seed"]
    pd.testing.assert_frame_equal(
        actual_seeds.sort_values(order).reset_index(drop=True),
        expected.sort_values(order).reset_index(drop=True),
        check_dtype=False,
    )
    actual = pd.read_csv(tmp_path / "fig_02a_predictive_transfer.csv")
    expected_summary = expected.groupby(["dataset_family", "summary_level"]).auroc.agg(
        mean="mean", std="std", n="count"
    )
    pd.testing.assert_frame_equal(
        actual.set_index(["dataset_family", "summary_level"])[["mean", "std", "n"]],
        expected_summary,
        check_dtype=False,
    )


def test_capacity_standard_deviation_bars_are_not_clipped(
    raw_models, tmp_path, monkeypatch
):
    expected = figures.capacity_recall_ratios(raw_models)

    def capture(fig, output_dir, stem):
        assert stem == "supp_fig_05_capacity_prioritization"
        assert len(fig.axes) == 6
        for row, capacity in enumerate((0.10, 0.20)):
            for col, dataset in enumerate(figures.DATASETS):
                ax = fig.axes[row * 3 + col]
                rows = (
                    expected[
                        expected.dataset_family.eq(dataset)
                        & np.isclose(expected.review_capacity, capacity)
                    ]
                    .set_index("summary_level")
                    .loc[figures.LEVELS]
                )
                segments = ax.containers[0].lines[2][0].get_segments()
                endpoints = np.asarray([[line[0, 1], line[1, 1]] for line in segments])
                np.testing.assert_allclose(
                    endpoints,
                    np.column_stack(
                        [rows["mean"] - rows["std"], rows["mean"] + rows["std"]]
                    ),
                )
                assert ax.get_ylim()[0] <= endpoints.min()
                assert ax.get_ylim()[1] >= endpoints.max()
        plt.close(fig)

    monkeypatch.setattr(figures, "save_figure", capture)
    figures.supplementary_capacity_prioritization(raw_models, tmp_path, tmp_path)
