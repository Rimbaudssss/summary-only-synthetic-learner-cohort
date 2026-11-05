"""Keep standalone captions complete and synchronized with result figures."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from scripts.build_result_figures import (
    DEFAULT_DATA,
    MAIN_FIGURE_STEMS,
    SUPPLEMENTARY_FIGURE_STEMS,
    prepare_development_decision_data,
    save_figure,
)
from summit_la.visualization.captions import figure_captions, write_figure_caption


def test_all_result_figures_have_complete_plain_text_captions():
    captions = figure_captions()
    revised_stems = {
        "fig_02_predictive_utility",
        "fig_03_profile_reconstruction",
        "fig_04_generator_fidelity",
        "fig_05_cohort_disclosure",
        "fig_05_disclosure_risk",
        "fig_06_cohort_disclosure",
        "fig_06_development_decisions",
        "fig_07_development_decisions",
    }
    assert set(captions) == set(MAIN_FIGURE_STEMS + SUPPLEMENTARY_FIGURE_STEMS) | revised_stems
    for stem, caption in captions.items():
        parts = stem.split("_")
        identifier = f"S{int(parts[2])}" if parts[0] == "supp" else str(int(parts[1]))
        assert caption.startswith(f"Figure {identifier}. ")
        assert caption.endswith("\n")
        assert len(caption) > 100
        assert not any(token in caption for token in ("\\", "{", "}", "$", "?"))


def test_summary_figure_has_all_attacks_and_exploratory_caveat():
    summary = figure_captions()["fig_06_summary_disclosure"]
    for attack in ("Gaussian LR", "ZK-MIA", "reconstruction"):
        assert attack in summary
    assert "exploratory" in summary


def test_plain_captions_keep_equations_and_caveat_symbols():
    captions = figure_captions()
    assert "\u2020 marks row-trained" in captions["fig_05_cohort_disclosure"]
    assert "mean \u00b1 sample SD" in captions["fig_05_disclosure_risk"]
    assert "|A_syn \u2229 A_Real|/k" in captions["fig_06_development_decisions"]
    assert "k=ceil(qn)" in captions["fig_06_development_decisions"]
    assert "10^-9" in captions["fig_03_profile_reconstruction"]
    assert "Table 3" in captions["fig_04_generator_fidelity"]


def test_exporter_writes_a_caption_next_to_the_artwork(tmp_path):
    stem = "fig_01_governed_workflow"
    fig, ax = plt.subplots(figsize=(1, 1))
    ax.plot([0, 1], [0, 1])
    save_figure(fig, tmp_path, stem)
    assert {path.suffix for path in tmp_path.iterdir()} == {".pdf", ".png", ".txt"}
    assert (tmp_path / f"{stem}.txt").read_text(encoding="utf-8") == figure_captions()[stem]


def test_missing_caption_fails_instead_of_exporting_an_unlabeled_asset(tmp_path):
    with pytest.raises(ValueError, match="No caption available"):
        write_figure_caption(tmp_path, "fig_99_missing")
    assert not list(tmp_path.iterdir())


def test_retained_decision_summaries_preserve_every_published_value():
    overlap = pd.read_csv(
        DEFAULT_DATA / "supp_fig_03_alert_list_agreement.csv",
        float_precision="round_trip",
    )
    regret = pd.read_csv(
        DEFAULT_DATA / "fig_02c_pipeline_selection_regret.csv",
        float_precision="round_trip",
    )
    rebuilt_overlap, rebuilt_regret = prepare_development_decision_data(overlap, regret)
    pd.testing.assert_frame_equal(rebuilt_overlap, overlap, check_like=True, check_exact=True)
    pd.testing.assert_frame_equal(rebuilt_regret, regret, check_exact=True)
