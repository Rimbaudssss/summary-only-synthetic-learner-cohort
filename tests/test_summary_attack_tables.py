"""Direct-Card tables preserve all attacks without conflating their metrics."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from summit_la.visualization.summary_attacks import (
    METRICS,
    STYLES,
    figure_summary_disclosure,
    validate,
    write_summary_attack_table,
)


def fixture():
    return pd.DataFrame(
        [
            {
                "dataset_family": dataset,
                "summary_level": tier,
                "seed": seed,
                "attack": attack,
                "primary_metric": METRICS[attack],
                "primary_value": 0.48 + seed * 0.01,
                "query_totals_verified": True,
                "auroc": 0.48 + seed * 0.01,
                "tpr_at_fpr_01": 0.01 + seed * 0.001,
                "member_fingerprint": f"{dataset}:{seed}:in",
                "nonmember_fingerprint": f"{dataset}:{seed}:out",
                "reference_fingerprint": f"{dataset}:{seed}:reference",
            }
            for dataset in ("UCI", "OULAD", "MOOC")
            for tier in ("S1", "S2", "S3", "S4")
            for seed in range(3)
            for attack in STYLES
        ]
    )


def test_all_tiers_and_datasets_are_required():
    validate(fixture())
    with pytest.raises(ValueError, match="4 tiers"):
        validate(fixture().iloc[:-1])


def test_synthetic_attack_cannot_replace_a_summary_attack():
    rows = fixture()
    rows.loc[0, "attack"] = "domias"
    with pytest.raises(ValueError, match="direct aggregate"):
        validate(rows)


def test_different_reference_pools_across_tiers_fail():
    rows = fixture()
    rows.loc[0, "member_fingerprint"] = "wrong"
    with pytest.raises(ValueError, match="identical learner"):
        validate(rows)


def test_one_table_contains_all_three_attacks_and_twelve_dataset_tier_rows(tmp_path):
    write_summary_attack_table(fixture(), tmp_path, tmp_path)
    table = (tmp_path / "supp_table_09_summary_attacks.tex").read_text(encoding="utf-8")
    for label in ("Gaussian LR", "ZK-MIA", "Reconstruction"):
        assert label in table
    for tier in ("S1", "S2", "S3", "S4"):
        assert table.count(f" & {tier} & ") == 3
    assert len(pd.read_csv(tmp_path / "supp_table_09_summary_attacks.csv")) == 108
    assert not any(path.suffix in {".pdf", ".png"} for path in tmp_path.iterdir())


def test_table_reports_different_units_and_exploratory_zk_caveat(tmp_path):
    write_summary_attack_table(fixture(), tmp_path, tmp_path)
    table = (tmp_path / "supp_table_09_summary_attacks.tex").read_text(encoding="utf-8")
    assert table.count(r"$0.490 \pm 0.010$") == 24
    assert table.count(r"$49.00 \pm 1.00$") == 12
    assert "Secret acc." in table
    assert "AUROC & TPR" in table
    assert r"ZK-MIA$^\dagger$" in table
    assert "OUT-only feature-screening edge case remains unresolved" in table
    assert "results are exploratory" in table
    assert "first-shadow diagnostic found no removed candidate effect" in table


def test_secret_accuracy_cannot_be_presented_as_membership_auc():
    rows = fixture()
    rows.loc[rows.attack.eq("linear_reconstruction"), "primary_metric"] = "membership_auroc"
    with pytest.raises(ValueError, match="must not be conflated"):
        validate(rows)


def test_unverified_or_missing_attack_results_fail():
    rows = fixture()
    rows.loc[0, "query_totals_verified"] = False
    with pytest.raises(ValueError, match="Unverified"):
        validate(rows)
    rows = fixture()
    rows.loc[0, "primary_value"] = float("nan")
    with pytest.raises(ValueError, match="missing attack"):
        validate(rows)


def test_main_summary_figure_contains_all_attacks_and_true_seed_errors(tmp_path, monkeypatch):
    rows = fixture()
    original = plt.Figure.savefig
    calls = []

    def capture(fig, filename, **kwargs):
        assert len(fig.axes) == 9
        assert not fig.texts  # No explanatory footer embedded in the image.
        for row_index, attack in enumerate(STYLES):
            scale = 100 if attack == "linear_reconstruction" else 1
            for col_index, dataset in enumerate(("UCI", "OULAD", "MOOC")):
                ax = fig.axes[row_index * 3 + col_index]
                errorbar = ax.containers[0]
                np.testing.assert_allclose(
                    np.asarray(errorbar.lines[0].get_ydata(), dtype=float), 0.49 * scale
                )
                endpoints = np.array([[v[0, 1], v[1, 1]] for v in errorbar.lines[2][0].get_segments()])
                np.testing.assert_allclose(endpoints, np.tile([0.48 * scale, 0.5 * scale], (4, 1)))
                assert len(ax.collections) == 4  # Error bars plus three actual seeds.
                if row_index == 0:
                    assert ax.get_title() == dataset
        calls.append(filename.suffix)
        if filename.suffix == ".png":
            original(fig, filename, **kwargs)

    monkeypatch.setattr(plt.Figure, "savefig", capture)
    figure_summary_disclosure(rows, tmp_path, tmp_path)
    assert calls == [".pdf", ".png"]
    exported = pd.read_csv(tmp_path / "fig_06_summary_disclosure.csv")
    assert len(exported) == 108
    assert exported.exploratory_protocol.sum() == 36
    np.testing.assert_allclose(exported.primary_value, rows.primary_value)
    assert set(exported.display_unit) == {"AUROC", "percent"}
    assert (tmp_path / "fig_06_summary_disclosure.txt").exists()
