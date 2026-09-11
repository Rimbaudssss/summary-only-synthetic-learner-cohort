"""Disclosure tables retain all threats/models and do not conflate endpoints."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from summit_la.visualization import disclosure_tables as module
from summit_la.visualization.summary_attacks import load_summary_attacks

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def frozen_rows():
    return (
        load_summary_attacks(ROOT),
        module.load_controlled_results(ROOT),
        module.load_domias_results(ROOT),
    )


def test_summary_includes_three_attacks_and_every_seed(frozen_rows):
    rows = module.prepare_summary_table(frozen_rows[0])
    assert len(rows) == 108
    assert rows.groupby("attack").size().to_dict() == {
        "aggregate_gaussian_lr": 36,
        "zk_mia": 36,
        "linear_reconstruction": 36,
    }
    assert (
        rows.groupby(["dataset_family", "summary_level", "attack"]).size().eq(3).all()
    )
    assert set(rows.observable_object) == {"Summary Card"}
    assert set(rows.loc[rows.exploratory_protocol, "attack"]) == {"zk_mia"}
    pd.testing.assert_frame_equal(rows[frozen_rows[0].columns], frozen_rows[0])


def test_summary_units_and_zk_exploratory_marker(frozen_rows):
    rows = module.prepare_summary_table(frozen_rows[0])
    reconstruction = rows.attack.eq("linear_reconstruction")
    assert set(rows.loc[reconstruction, "metric"]) == {"paired_secret_accuracy"}
    np.testing.assert_allclose(
        rows.loc[reconstruction, "display_value"],
        100 * rows.loc[reconstruction, "primary_value"],
    )
    np.testing.assert_allclose(
        rows.loc[~reconstruction, "display_value"],
        rows.loc[~reconstruction, "primary_value"],
    )
    assert rows.loc[rows.attack.eq("zk_mia"), "exploratory_protocol"].all()


@pytest.mark.parametrize(
    "change", ["drop_zk", "duplicate", "wrong_metric", "wrong_budget"]
)
def test_summary_invalid_inputs_rejected(frozen_rows, change):
    rows = frozen_rows[0].copy()
    if change == "drop_zk":
        rows = rows[rows.attack.ne("zk_mia")]
    elif change == "duplicate":
        rows = pd.concat([rows, rows.iloc[[0]]])
    elif change == "wrong_metric":
        rows.loc[rows.attack.eq("linear_reconstruction"), "primary_metric"] = (
            "membership_auroc"
        )
    else:
        rows.loc[rows.attack.eq("linear_reconstruction"), "n_targets"] = 8
    with pytest.raises(ValueError):
        module.prepare_summary_table(rows)


def test_synthetic_all_models_no_ablations(frozen_rows):
    rows = module.prepare_synthetic_table(frozen_rows[1], frozen_rows[2])
    assert len(rows) == 576
    assert set(rows.method) == set(module.METHODS)
    assert rows.groupby("endpoint").size().to_dict() == {
        endpoint: 72 for endpoint in module.SYNTHETIC_ENDPOINTS
    }
    assert rows.groupby(["dataset_family", "method", "endpoint"]).size().eq(3).all()
    assert set(rows.observable_object) == {"Synthetic cohort"}
    assert {"ChatGPT (GPT-5.6 xhigh)", "DeepSeek (v4 pro)", "Grok (4.6 expert)"} <= set(
        rows.method_label
    )
    assert set(rows.loc[rows.method.eq("summit_s3"), "summary_level"]) == {"S3"}
    assert set(rows.loc[rows.method.eq("summit"), "summary_level"]) == {"S4"}
    paired = rows[rows.endpoint.eq("paired_dcr_auroc")]
    assert set(paired.attack) == {"domias_paired_dcr"}
    learned = rows[rows.endpoint.eq("learned_mia_auroc")]
    assert set(learned.attack) == {"mia_learned_neighbor"}
    assert set(learned.loc[learned.dataset_family.eq("UCI"), "n_members"]) == {199}
    assert set(paired.loc[paired.dataset_family.eq("UCI"), "n_members"]) == {100}


def test_controlled_signed_excess_not_absolute_or_pooled(frozen_rows):
    rows = module.prepare_synthetic_table(frozen_rows[1], frozen_rows[2])
    controlled = rows[rows.endpoint.str.endswith("excess")]
    np.testing.assert_allclose(
        controlled.value,
        controlled.train_rate - controlled.control_rate,
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(controlled.display_value, 100 * controlled.value)
    assert controlled.display_value.gt(0).any()
    assert controlled.display_value.lt(0).any()
    assert "not across DOMIAS and " in module.SYNTHETIC_NOTE


@pytest.mark.parametrize(
    "change",
    ["missing", "wrong_tier", "bad_fpr", "different_pool", "different_artifact"],
)
def test_synthetic_invalid_inputs_rejected(frozen_rows, change):
    controlled, domias = frozen_rows[1].copy(), frozen_rows[2].copy()
    if change == "missing":
        controlled = controlled[controlled.method.ne("llm_grok")]
    elif change == "wrong_tier":
        domias.loc[domias.method.eq("llm_grok"), "summary_level"] = "S2"
    elif change == "bad_fpr":
        domias.loc[domias.attack.eq("domias_kde"), "achieved_fpr_01"] = 0.02
    elif change == "different_pool":
        domias.loc[domias.method.eq("ctgan"), "members_group_fingerprint"] = (
            "other_pool"
        )
    else:
        controlled.loc[controlled.method.eq("ctgan"), "synthetic_sha256"] = (
            "other_artifact"
        )
    with pytest.raises(ValueError):
        module.prepare_synthetic_table(controlled, domias)


def test_mean_plus_sample_sd_not_standard_error(frozen_rows):
    values = pd.Series([0.1, 0.2, 0.3])
    assert module._cell(values, 3) == "$0.200 \\pm 0.100$"
    assert module._cell(pd.Series([-0.001, 0.001, 0.002]), 2, signed=True).startswith(
        "$+0.00"
    )
    with pytest.raises(ValueError):
        module._cell(pd.Series([0.1, np.nan, 0.3]), 3)
    text = module.render_synthetic_table(
        module.prepare_synthetic_table(frozen_rows[1], frozen_rows[2])
    )
    assert "\\resizebox" not in text
    assert "\\fontsize{9}{10.5}" in text
    assert "\\begin{table}[!ht]" in text
    assert "\\textbf{UCI}" not in text
    assert text.count("ChatGPT (GPT-5.6 xhigh)") == 1
    assert "\\fontsize{8}{9.3}" in text
    assert "Paired\\\\DCR" in text and "Learned\\\\MIA" in text


def test_build_single_main_table_caption_and_seed_level_export(tmp_path):
    tables, data = tmp_path / "tables", tmp_path / "data"
    datasets = module.build_disclosure_tables(ROOT, tables, data)
    assert tuple(datasets) == module.STEMS
    assert len(list(tables.glob("*.tex"))) == len(list(tables.glob("*.txt"))) == 1
    assert len(list(data.glob("*.csv"))) == 3
    assert tuple(datasets) == ("table_06_synthetic_disclosure",)
    for stem, rows in datasets.items():
        csv = pd.read_csv(data / f"{stem}.csv")
        assert len(csv) == len(rows)
        assert (tables / f"{stem}.tex").stat().st_size > 2000
        assert (tables / f"{stem}.txt").stat().st_size > 500
        assert "\\" not in (tables / f"{stem}.txt").read_text(encoding="utf-8")
    replicates = pd.read_csv(data / f"{module.SYNTHETIC_STEM}_macro_replicates.csv")
    summary = pd.read_csv(data / f"{module.SYNTHETIC_STEM}_macro_summary.csv")
    assert len(replicates) == 192 and len(summary) == 64


def test_summary_only_has_no_main_table_or_archive_dependency(tmp_path, monkeypatch):
    def unexpected(_root):
        raise AssertionError(
            "Summary-only build must not load synthetic attack archives"
        )

    monkeypatch.setattr(module, "load_controlled_results", unexpected)
    monkeypatch.setattr(module, "load_domias_results", unexpected)
    tables, data = tmp_path / "tables", tmp_path / "data"
    result = module.build_disclosure_tables(tmp_path, tables, data, summary_only=True)
    assert result == {}
    assert not tables.exists() and not data.exists()


def test_macro_aggregation_is_equal_dataset_then_seed(frozen_rows):
    rows = module.prepare_synthetic_table(frozen_rows[1], frozen_rows[2])
    replicates, summary = module.aggregate_synthetic_table(rows)
    assert len(replicates) == len(module.METHODS) * 3 * len(module.SYNTHETIC_ENDPOINTS)
    assert len(summary) == len(module.METHODS) * len(module.SYNTHETIC_ENDPOINTS)
    assert replicates.n_datasets.eq(3).all()
    assert replicates.weight_per_dataset.eq(1 / 3).all()
    assert summary.n_replicates.eq(3).all()
    assert summary.n_datasets.eq(3).all()
    for cell in summary.itertuples(index=False):
        values = rows.loc[rows.method.eq(cell.method) & rows.endpoint.eq(cell.endpoint)]
        expected = values.groupby("seed").display_value.mean()
        assert cell.mean == pytest.approx(expected.mean())
        assert cell.sample_sd == pytest.approx(expected.std(ddof=1))


def test_macro_sd_not_average_dataset_sd_or_pooled_sd(frozen_rows):
    rows = module.prepare_synthetic_table(frozen_rows[1], frozen_rows[2])
    target = rows.method.eq("summit") & rows.endpoint.eq("domias_auroc")
    for dataset, values in {
        "UCI": [0.2, 0.4, 0.6],
        "OULAD": [0.6, 0.4, 0.2],
        "MOOC": [0.4, 0.4, 0.4],
    }.items():
        for seed, value in enumerate(values):
            subset = target & rows.dataset_family.eq(dataset) & rows.seed.eq(seed)
            rows.loc[subset, ["value", "display_value"]] = value
    _, summary = module.aggregate_synthetic_table(rows)
    cell = summary[
        summary.method.eq("summit") & summary.endpoint.eq("domias_auroc")
    ].iloc[0]
    assert cell["mean"] == pytest.approx(0.4)
    assert cell.sample_sd == pytest.approx(0)
    assert rows.loc[target].groupby("dataset_family").display_value.std().mean() > 0.1


@pytest.mark.parametrize("change", ["missing_dataset", "duplicate", "wrong_units"])
def test_macro_incomplete_or_mixed_units_rejected(frozen_rows, change):
    rows = module.prepare_synthetic_table(frozen_rows[1], frozen_rows[2])
    if change == "missing_dataset":
        rows = rows[rows.dataset_family.ne("UCI")]
    elif change == "duplicate":
        rows = pd.concat([rows, rows.iloc[[0]]])
    else:
        rows.loc[rows.index[0], "unit"] = "incompatible unit"
    with pytest.raises(ValueError):
        module.aggregate_synthetic_table(rows)


@pytest.mark.parametrize(
    "column", ["synthetic_sha256", "members_group_fingerprint", "n_reference"]
)
def test_paired_dcr_provenance_must_match_domias(frozen_rows, column):
    controlled, domias = frozen_rows[1].copy(), frozen_rows[2].copy()
    target = domias.attack.eq("domias_paired_dcr") & domias.method.eq("ctgan")
    domias.loc[target, column] = 1 if column == "n_reference" else "changed"
    with pytest.raises(ValueError, match="Paired DCR"):
        module.prepare_synthetic_table(controlled, domias)


def test_macro_does_not_weight_large_cohorts_more(frozen_rows):
    rows = module.prepare_synthetic_table(frozen_rows[1], frozen_rows[2])
    initial = module.aggregate_synthetic_table(rows)
    rows.loc[rows.dataset_family.eq("MOOC"), "n_synthetic"] = 10**9
    rows.loc[rows.dataset_family.eq("MOOC"), "n_members"] = 10**9
    changed = module.aggregate_synthetic_table(rows)
    for expected, actual in zip(initial, changed):
        pd.testing.assert_frame_equal(expected, actual)


def test_singling_coverage_is_retained_in_raw_and_macro(frozen_rows):
    rows = module.prepare_synthetic_table(frozen_rows[1], frozen_rows[2])
    singling = rows[rows.endpoint.eq("singling_out_excess")]
    coverage = singling[singling.method.eq("tvae") & singling.dataset_family.eq("UCI")]
    assert coverage.sort_values("seed").query_coverage.tolist() == pytest.approx(
        [0.932, 0.692, 1]
    )
    _, summary = module.aggregate_synthetic_table(rows)
    row = summary[
        summary.method.eq("tvae") & summary.endpoint.eq("singling_out_excess")
    ].iloc[0]
    assert row.query_coverage_mean == pytest.approx((0.932 + 0.692 + 7) / 9)
    assert row.query_coverage_min == pytest.approx(0.692)
