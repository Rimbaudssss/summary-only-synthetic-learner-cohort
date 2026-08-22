import json

import numpy as np
import pandas as pd

from summit_la.config import DatasetSpec, DisclosurePolicy
from summit_la.evaluation.metrics import disclosure_metrics, numeric_moment_fidelity, summary_fidelity
from summit_la.summary.card import ReleasedTable, SummaryCard, build_summary_card


def _numeric_release_fixture() -> tuple[pd.DataFrame, DatasetSpec]:
    target = np.repeat([0, 1], 12)
    group = np.tile(np.repeat(["A", "B"], 6), 2)
    subgroup = np.tile(np.repeat(["U", "V"], 3), 4)
    sparse = np.arange(24, dtype=float)
    sparse[14:] = np.nan  # target=1 has only two observed values (< k=3).
    frame = pd.DataFrame(
        {
            "learner_id": [f"L{i}" for i in range(24)],
            "target": target,
            "group": group,
            "subgroup": subgroup,
            "full_feature": np.arange(24, dtype=float),
            "sparse_feature": sparse,
        }
    )
    spec = DatasetSpec(
        name="numeric_release_test",
        target_col="target",
        id_col="learner_id",
        categorical_cols=["group", "subgroup"],
        numeric_cols=["full_feature", "sparse_feature"],
        protected_cols=["group"],
        intersectional_pairs=[("group", "subgroup")],
    )
    return frame, spec


def test_numeric_summary_hierarchy_and_per_feature_suppression():
    frame, spec = _numeric_release_fixture()
    policy = DisclosurePolicy(min_cell=3, coarsen_low_frequency_categories=False)

    for level in ["S1", "S2", "S3"]:
        card, _ = build_summary_card(frame, spec, level=level, policy=policy)
        assert {row["group_dims"] for row in card.numeric_moments} == {""}

    card, _ = build_summary_card(frame, spec, level="S4", policy=policy)
    released_dims = {row["group_dims"] for row in card.numeric_moments}
    assert released_dims == {"", "target", "group|target", "group|subgroup|target"}

    target_sparse = [
        row
        for row in card.numeric_moments
        if row["feature"] == "sparse_feature" and row["group_dims"] == "target"
    ]
    assert [row["target"] for row in target_sparse] == [0]
    assert target_sparse[0]["n_observed"] == 12

    public_report = next(row for row in card.release_report if row["name"] == "numeric_moments::target")
    assert public_report["total_cells"] == 4
    assert public_report["released_cells"] == 3
    assert public_report["suppressed_cells"] == 1
    assert "min_cell_raw" not in public_report
    payload = card.to_dict()
    assert "_evaluation_release_report" not in payload
    assert all("min_cell_raw" not in report for report in payload["release_report"])
    assert all("min_cell_raw" not in table["report"] for table in payload["tables"].values())


def test_numeric_fidelity_evaluates_integer_conditional_keys():
    frame, spec = _numeric_release_fixture()
    card, released_frame = build_summary_card(
        frame,
        spec,
        level="S4",
        policy=DisclosurePolicy(min_cell=3, coarsen_low_frequency_categories=False),
    )

    rows = numeric_moment_fidelity(released_frame, card)
    assert len(rows) == len(card.numeric_moments)
    assert all(row["evaluation_status"] == "evaluated" for row in rows)
    target_rows = [row for row in rows if row["group_dims"] == "target"]
    assert {row["target"] for row in target_rows} == {0, 1}
    assert all(np.isclose(row["mean_abs_error"], 0.0) for row in rows)


def test_summary_card_is_strict_json_with_mixed_numeric_hierarchies(tmp_path):
    frame, spec = _numeric_release_fixture()
    card, _ = build_summary_card(
        frame,
        spec,
        level="S4",
        policy=DisclosurePolicy(min_cell=3, coarsen_low_frequency_categories=False),
    )
    path = tmp_path / "card.json"

    card.save(path)
    payload = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
    )

    assert payload["numeric_moments"]
    assert any("target" not in row for row in payload["numeric_moments"])


def test_numeric_fidelity_handles_empty_subset_before_later_group_key():
    frame, spec = _numeric_release_fixture()
    card, released_frame = build_summary_card(
        frame,
        spec,
        level="S4",
        policy=DisclosurePolicy(min_cell=3, coarsen_low_frequency_categories=False),
    )
    synthetic = released_frame.loc[
        released_frame["group"].eq("A") & released_frame["target"].eq(0)
    ].reset_index(drop=True)

    rows = numeric_moment_fidelity(synthetic, card)
    assert len(rows) == len(card.numeric_moments)
    missing_group_rows = [
        row
        for row in rows
        if row["group_dims"] == "group|target" and row["group"] == "B"
    ]
    assert missing_group_rows
    assert all(row["evaluation_status"] == "empty_synthetic_group" for row in missing_group_rows)
    assert all(row["synthetic_group_n"] == 0 for row in missing_group_rows)


def test_summary_fidelity_excludes_unreleased_keys_from_error():
    card = SummaryCard(
        dataset_name="released_cells_test",
        level="S1",
        n=12,
        target_col="target",
        positive_label=1,
        categorical_cols=["group"],
        numeric_cols=[],
        protected_cols=["group"],
        intersectional_pairs=[],
        policy={},
        categorical_levels={"group": ["A", "B"]},
        tables={
            "marginal::group": ReleasedTable(
                name="marginal::group",
                dims=["group"],
                counts=[{"group": "A", "count": 10}],
                report={},
            )
        },
    )
    synthetic = pd.DataFrame({"group": ["A"] * 10 + ["B"] * 2})

    row = summary_fidelity(synthetic, card)[0]
    assert row["comparison_scope"] == "released_cells_only"
    assert row["released_cells"] == 1
    assert row["released_cell_normalized_l1"] == 0.0
    assert row["normalized_l1"] == 0.0
    assert row["synthetic_mass_on_released_keys"] == 10


def test_disclosure_metrics_include_numeric_release_burden():
    frame, spec = _numeric_release_fixture()
    card, released_frame = build_summary_card(
        frame,
        spec,
        level="S4",
        policy=DisclosurePolicy(min_cell=3, coarsen_low_frequency_categories=False),
    )
    metrics = disclosure_metrics(frame, released_frame, card, spec, min_cell=3)

    assert metrics["numeric_moment_report_count"] == 4
    assert metrics["numeric_total_moments"] > metrics["numeric_released_moments"]
    assert metrics["numeric_suppressed_moments"] > 0
    assert metrics["numeric_moment_suppression_rate"] > 0
    assert metrics["numeric_released_min_observed"] >= 3
    assert metrics["numeric_raw_min_observed_before_suppression"] < 3
    assert metrics["total_suppressed_cells"] >= metrics["numeric_suppressed_moments"]
