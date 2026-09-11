"""Keep standalone captions complete and synchronized with paper figures."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from scripts.build_lak2027_figures import (
    DEFAULT_DATA,
    MAIN_FIGURE_STEMS,
    SUPPLEMENTARY_FIGURE_STEMS,
    prepare_development_decision_data,
    save_figure,
)
from summit_la.visualization.captions import (
    _argument,
    _plain_text,
    figure_captions,
    write_figure_caption,
)


def test_caption_arguments_handle_nested_groups_and_escaped_braces():
    assert _argument(
        r"\caption{A {nested} label \{x\}.}\label{fig:a}", r"\caption"
    ) == (r"A {nested} label \{x\}.")
    with pytest.raises(ValueError, match="Unbalanced"):
        _argument(r"\caption{incomplete", r"\caption")


def test_plain_captions_resolve_macros_and_references():
    text = r"\summit{}: $\pm 1.96\,SE$; S1--S4; 1\% FPR; Table~\ref{tab:x}."
    assert _plain_text(text, {"tab:x": "S8"}) == (
        "SUMMIT: ± 1.96 SE; S1–S4; 1% FPR; Table S8."
    )
    with pytest.raises(ValueError, match="Unresolved"):
        _plain_text(r"\ref{missing}", {})
    with pytest.raises(ValueError, match="Unsupported"):
        _plain_text(r"\unknown{macro}", {})


def test_all_paper_figures_have_distinct_plain_text_captions():
    captions = figure_captions()
    assert set(captions) == set(MAIN_FIGURE_STEMS + SUPPLEMENTARY_FIGURE_STEMS)
    assert len(captions) == 12
    for stems, prefix in ((MAIN_FIGURE_STEMS, ""), (SUPPLEMENTARY_FIGURE_STEMS, "S")):
        for number, stem in enumerate(stems, start=1):
            assert captions[stem].startswith(f"Figure {prefix}{number}. ")
            assert len(captions[stem]) > 100
            assert not any(
                token in captions[stem] for token in ("\\", "{", "}", "$$", "??")
            )


def test_synthetic_attacks_are_tables_and_summary_figure_has_all_attacks():
    captions = figure_captions()
    assert not any(
        word in stem
        for stem in captions
        for word in ("privacy", "membership", "attacks")
    )
    summary = captions["fig_06_summary_disclosure"]
    for attack in ("Gaussian LR", "ZK-MIA", "reconstruction"):
        assert attack in summary
    assert "exploratory" in summary


def test_plain_table_captions_remove_formatting_but_keep_caveat_symbols():
    assert _plain_text(r"\textit{Note.} ZK$\dagger$; FPR $\leq1\%$.", {}) == (
        "Note. ZK†; FPR ≤1%."
    )


def test_exporter_writes_a_caption_next_to_the_artwork(tmp_path):
    stem = "fig_01_governed_workflow"
    fig, ax = plt.subplots(figsize=(1, 1))
    ax.plot([0, 1], [0, 1])
    save_figure(fig, tmp_path, stem)
    assert {path.suffix for path in tmp_path.iterdir()} == {".pdf", ".png", ".txt"}
    assert (tmp_path / f"{stem}.txt").read_text(encoding="utf-8") == figure_captions()[
        stem
    ]


def test_missing_caption_fails_instead_of_exporting_an_unlabeled_asset(tmp_path):
    with pytest.raises(ValueError, match="No manuscript caption"):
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
    pd.testing.assert_frame_equal(
        rebuilt_overlap, overlap, check_like=True, check_exact=True
    )
    pd.testing.assert_frame_equal(rebuilt_regret, regret, check_exact=True)
