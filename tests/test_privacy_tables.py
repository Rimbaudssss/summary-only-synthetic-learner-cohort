"""Keep privacy publication tables faithful to frozen attack endpoints."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from summit_la.visualization import privacy as publication


def raw_fixture():
    return pd.DataFrame(
        [
            {
                "dataset_family": dataset,
                "method": method,
                "seed": seed,
                "summary_level": "S3" if method == "summit_s3" else "S4",
                "exact_train_match_rate": 0.001 * seed,
                "exact_test_match_rate": 0.0005 * seed,
                "train_record_reproduction_rate": 0.002 * seed,
                "test_record_reproduction_rate": 0.003 * seed,
                "mia_dcr_auc": 0.49 + 0.01 * seed,
                "learned_neighbor_mia_auc": 0.59 + 0.01 * seed,
            }
            for dataset, method, seed in product(
                publication.DATASETS, publication.METHODS, range(3)
            )
        ]
    )


def controlled_fixture():
    return pd.DataFrame(
        [
            {
                "dataset_family": dataset,
                "method": method,
                "seed": seed,
                "attack": attack,
                "train_rate": 0.38,
                "control_rate": 0.40,
                "excess": -0.02,
                "query_coverage": 0.8 if method == "tvae" else 1.0,
            }
            for dataset, method, seed, attack in product(
                publication.DATASETS, publication.METHODS, range(3), publication.ATTACKS
            )
        ]
    )


def domias_fixture():
    return pd.DataFrame(
        [
            {
                "dataset_family": dataset,
                "method": method,
                "seed": seed,
                "attack": attack,
                "auroc": 0.7 + 0.01 * seed if attack == "domias_kde" else 0.5,
                "n_members": 100,
                "n_nonmembers": 100,
                "n_reference": 99,
                "tpr_at_fpr_01": 0.02 if attack == "domias_kde" else 0.01,
                "tpr_at_fpr_05": 0.07 if attack == "domias_kde" else 0.05,
            }
            for dataset, method, seed, attack in product(
                publication.DATASETS,
                publication.METHODS,
                range(3),
                ["domias_kde", "domias_paired_dcr"],
            )
        ]
    )


def test_tables_keep_distinct_record_denominators_and_membership_attacks(tmp_path):
    publication.write_tables(raw_fixture(), controlled_fixture(), tmp_path)
    table = (tmp_path / "supp_table_03_privacy_diagnostics.tex").read_text("utf-8")
    assert "0.1000/0.0500" in table
    assert "0.2000/0.3000" in table
    assert "0.500 & 0.600" in table
    assert "DCR AUC & Learned AUC" in table
    assert "DOMIAS" not in table
    assert "identity disclosure rates" in table


def test_all_models_keep_full_labels_and_actual_s3_s4_rows(tmp_path):
    raw = raw_fixture()
    raw.loc[raw.method.eq("summit_s3"), "learned_neighbor_mia_auc"] = 0.7
    publication.write_tables(raw, controlled_fixture(), tmp_path)
    table = (tmp_path / "supp_table_03_privacy_diagnostics.tex").read_text("utf-8")
    for label in ("ChatGPT (GPT-5.6 xhigh)", "DeepSeek (v4 pro)", "Grok (4.6 expert)"):
        assert table.count(label) == 3
    assert table.count(r"\summit{} (S3)") == 3
    assert table.count(r"\summit{} (S4)") == 3
    assert table.count("0.500 & 0.700") == 3
    assert table.count("0.500 & 0.600") == 21
    assert not {"ipf", "independent", "conditional_moments"} & set(publication.METHODS)
    assert not any(path.suffix in {".pdf", ".png"} for path in tmp_path.iterdir())


def test_controlled_table_retains_controls_and_query_shortfalls(tmp_path):
    publication.write_tables(raw_fixture(), controlled_fixture(), tmp_path)
    table = (tmp_path / "supp_table_06_controlled_privacy_attacks.tex").read_text("utf-8")
    assert "Outcome & Protected & Linkage & Singling" in table
    assert table.count("38.00/40.00") == 96
    assert table.count(" & 80.0") == 3
    assert "Low Q is limited attack coverage" in table


def test_domias_table_keeps_paired_dcr_uncertainty_tails_and_counts(tmp_path):
    rows = domias_fixture()
    publication.write_domias_table(rows, tmp_path, tmp_path)
    table = (tmp_path / "supp_table_08_domias.tex").read_text("utf-8")
    assert r"\shortstack{Paired DCR\\AUROC}" in table
    assert r"\shortstack{DOMIAS\\AUROC}" in table
    assert table.count(
        r"$0.710 \pm 0.010$ & $2.00 \pm 0.00$ & $7.00 \pm 0.00$ & $0.500 \pm 0.000$"
    ) == 24
    assert r"\begin{longtable}{@{}lrrrr@{}}" in table
    assert r"\multicolumn{5}{@{}l}{\textbf{UCI}}" in table
    assert "UCI: 99/100; OULAD: 99/100; MOOC: 99/100" in table
    assert r"\fontsize{9}{10.5}\selectfont" in table
    assert r"\resizebox" not in table
    assert "conditional bootstrap confidence intervals for AUROC" in table
    assert "minimum--maximum count across seeds, not a confidence interval" in table
    assert "zero TPR SD does not establish zero uncertainty" in table
    saved = pd.read_csv(tmp_path / "supp_table_08_domias.csv")
    assert len(saved) == 144
    assert set(saved.attack) == {"domias_kde", "domias_paired_dcr"}
    assert set(saved.method) == set(publication.METHODS)
    assert not any(path.suffix in {".pdf", ".png"} for path in tmp_path.iterdir())


def test_domias_sd_is_sample_sd_and_count_ranges_are_not_intervals(tmp_path):
    rows = domias_fixture()
    target = rows.dataset_family.eq("UCI") & rows.method.eq("summit_s3")
    rows.loc[target, "n_reference"] = [98, 98, 99, 99, 100, 100]
    rows.loc[target & rows.attack.eq("domias_paired_dcr"), "auroc"] = [0.4, 0.5, 0.6]
    rows.loc[target & rows.attack.eq("domias_kde"), "tpr_at_fpr_01"] = [0.01, 0.02, 0.03]
    publication.write_domias_table(rows, tmp_path, tmp_path)
    table = (tmp_path / "supp_table_08_domias.tex").read_text("utf-8")
    assert r"$0.710 \pm 0.010$ & $2.00 \pm 1.00$ & $7.00 \pm 0.00$ & $0.500 \pm 0.100$" in table
    assert "98--100/100" in table


def test_publication_rejects_missing_s3_instead_of_substituting_s4():
    rows = raw_fixture()
    with pytest.raises(ValueError, match="72"):
        publication.validate_raw(rows[rows.method.ne("summit_s3")])
    rows.loc[rows.method.eq("summit_s3"), "summary_level"] = "S4"
    with pytest.raises(ValueError, match="actual S3"):
        publication.validate_raw(rows)
    rows = domias_fixture()
    with pytest.raises(ValueError, match="every paired"):
        publication.validate_domias(rows[rows.method.ne("summit_s3")])


def test_missing_seed_cannot_silently_reduce_the_mean(tmp_path):
    rows = raw_fixture()
    rows.loc[0, "learned_neighbor_mia_auc"] = np.nan
    with pytest.raises(ValueError, match="Missing privacy endpoints"):
        publication.write_tables(rows, controlled_fixture(), tmp_path)
    with pytest.raises(ValueError, match="72"):
        publication.write_tables(raw_fixture(), controlled_fixture().iloc[:-1], tmp_path)
    rows = controlled_fixture()
    rows.loc[0, "control_rate"] = np.nan
    with pytest.raises(ValueError, match="every replicate"):
        publication.write_tables(raw_fixture(), rows, tmp_path)


@pytest.mark.parametrize("column", ["auroc", "tpr_at_fpr_01", "tpr_at_fpr_05"])
def test_domias_missing_endpoints_are_not_replaced_by_other_attack(tmp_path, column):
    rows = domias_fixture()
    rows.loc[0, column] = np.nan
    with pytest.raises(ValueError):
        publication.write_domias_table(rows, tmp_path, tmp_path)
