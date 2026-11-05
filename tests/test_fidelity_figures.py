from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from summit_la.visualization import fidelity

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    return pd.DataFrame(
        [
            {
                "dataset_family": dataset,
                "seed": seed,
                "method": method,
                "target_mean_error": (
                    0 if method == "llm_chatgpt" else 0.01 * (index + 1)
                ),
                "auroc": 0.5 + index * 0.02 + seed * 0.01,
                "numeric_coverage": 1.0,
            }
            for dataset in fidelity.DATASETS
            for seed in range(3)
            for index, method in enumerate(fidelity.MAIN_METHODS)
        ]
    )


def test_exact_methods_datasets_and_replicates_are_required():
    fidelity.validate_groups(fixture(), fidelity.MAIN_METHODS)
    with pytest.raises(ValueError, match="7 methods"):
        fidelity.validate_groups(fixture().iloc[:-1], fidelity.MAIN_METHODS)
    rows = fixture()
    rows.loc[0, "method"] = "conditional_moments"
    with pytest.raises(ValueError, match="7 methods"):
        fidelity.validate_groups(rows, fidelity.MAIN_METHODS)


def test_main_figure_has_three_panels_full_labels_and_no_footer(tmp_path, monkeypatch):
    def capture(fig, output, stem):
        assert stem == fidelity.MAIN_STEM
        assert len(fig.axes) == 3
        assert not fig.texts
        assert len(fig.legends) == 2
        legend = {text.get_text() for legend in fig.legends for text in legend.get_texts()}
        assert "ChatGPT (GPT-5.6 xhigh)" in legend
        assert "DeepSeek (v4 pro)" in legend
        assert "Grok (4.6 expert)" in legend
        assert {"CTGAN", "TVAE", "TabDDPM"}.issubset(legend)
        assert len(legend) == 7
        assert {legend.get_title().get_text() for legend in fig.legends} == {
            "Summary Card access (S4)", "Learner-row access"
        }
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        assert fig.legends[0].get_window_extent(renderer).y1 < min(
            ax.xaxis.label.get_window_extent(renderer).y0 for ax in fig.axes
        )
        for ax in fig.axes:
            assert ax.get_xscale() == "symlog"
            assert len(ax.collections) == 14
            offsets = np.concatenate(
                [collection.get_offsets() for collection in ax.collections]
            )
            assert (offsets[:, 0] == 0).any()
        plt.close(fig)

    monkeypatch.setattr(fidelity, "_save", capture)
    fidelity.fidelity_utility_figure(fixture(), tmp_path, tmp_path)
    assert len(pd.read_csv(tmp_path / f"{fidelity.MAIN_STEM}.csv")) == 63


def test_duplicate_snapshots_are_not_extra_replicates(tmp_path):
    rows = fixture()
    with pytest.raises(ValueError, match="one fully covered"):
        fidelity.fidelity_utility_figure(
            pd.concat([rows, rows.iloc[:1]]), tmp_path, tmp_path
        )


def test_incomplete_numeric_coverage_is_not_silent(tmp_path):
    rows = fixture()
    rows.loc[0, "numeric_coverage"] = 0.9
    with pytest.raises(ValueError, match="fully covered"):
        fidelity.fidelity_utility_figure(rows, tmp_path, tmp_path)


def test_small_positive_cell_errors_do_not_round_to_zero():
    assert fidelity._cell_label(0.0) == "0"
    assert fidelity._cell_label(1.2e-17) == "1.2e-17"


@pytest.fixture(scope="module")
def project_data():
    if not (ROOT / "LLM/validation_manifest.json").exists():
        pytest.skip("Paper artifacts are not available")
    return fidelity.prepare_fidelity_data(ROOT)


def test_project_comparison_is_information_matched_and_conditioned(project_data):
    main, full = project_data
    assert len(main) == len(full) == 81
    assert main.card_sha256.nunique() == 9
    assert main.n_models.eq(3).all()
    assert main.numeric_coverage.eq(1.0).all()
    raw = fidelity._source_rows(ROOT, "raw_numeric_fidelity.csv")
    expected = (
        raw[raw.group_dims.eq("at_risk")]
        .groupby(fidelity.KEYS)
        .mean_scaled_error.mean()
    )
    actual = main.set_index(fidelity.KEYS).target_mean_error
    np.testing.assert_allclose(expected.sort_index(), actual.sort_index())

    combined = raw.groupby(fidelity.KEYS).mean_scaled_error.mean()
    assert not np.allclose(actual.sort_index(), combined.sort_index())


def test_full_fidelity_has_separate_scales_and_no_footer(
    project_data, tmp_path, monkeypatch
):
    def capture(fig, output, stem):
        assert stem == fidelity.SUPP_STEM
        assert len(fig.axes) == 16
        assert not fig.texts
        assert len(fig.axes[0].texts) == 36
        assert fig.axes[0].images[0].norm is not fig.axes[1].images[0].norm
        assert len(fig.axes[3].texts) == 27
        assert "1.0000" not in {text.get_text() for text in fig.axes[3].texts}
        plt.close(fig)

    monkeypatch.setattr(fidelity, "_save", capture)
    fidelity.fidelity_breakdown_figure(project_data[1], tmp_path, tmp_path)


def test_missing_numeric_cell_fails_card_coverage_check(monkeypatch):
    original = fidelity._source_rows

    def missing_cell(root, name):
        rows = original(root, name)
        return rows.iloc[1:].copy() if name == "raw_numeric_fidelity.csv" else rows

    monkeypatch.setattr(fidelity, "_source_rows", missing_cell)
    with pytest.raises(ValueError, match="released numeric"):
        fidelity.prepare_fidelity_data(ROOT)


def test_wrong_llm_card_reference_is_rejected(monkeypatch):
    original = fidelity._load_cards

    def incorrect_reference(root):
        cards = original(root)
        cards["UCI", 0]["reference"]["card_sha256"] = "incorrect"
        return cards

    monkeypatch.setattr(fidelity, "_load_cards", incorrect_reference)
    with pytest.raises(ValueError, match="exact S4 Card"):
        fidelity.prepare_fidelity_data(ROOT)
