from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from summit_la.config import DatasetSpec, DisclosurePolicy
from summit_la.data.process_mooc import process_mooc_harvardx
from summit_la.data.process_oulad import process_oulad
from summit_la.summary.card import build_summary_card


def _assert_split_metadata_is_not_released(df: pd.DataFrame, spec: DatasetSpec) -> None:
    split_col = spec.split_group_col
    assert split_col == "person_id"
    assert split_col in df.columns
    assert split_col != spec.id_col
    assert split_col not in spec.categorical_cols
    assert split_col not in spec.numeric_cols
    assert split_col not in spec.protected_cols
    assert all(split_col not in pair for pair in spec.intersectional_pairs)

    card, card_frame = build_summary_card(
        df,
        spec,
        level="S4",
        policy=DisclosurePolicy(min_cell=1),
    )
    assert split_col not in card_frame.columns
    assert split_col not in json.dumps(card.to_dict(), sort_keys=True)


def _write_oulad_fixture(root: Path) -> None:
    pd.DataFrame(
        {
            "code_module": ["AAA", "BBB", "AAA"],
            "code_presentation": ["2013J", "2014J", "2013J"],
            "id_student": [7, 7, 9],
            "gender": ["F", "F", "M"],
            "region": ["North", "North", "South"],
            "highest_education": ["A Level or Equivalent", "A Level or Equivalent", "Lower Than A Level"],
            "imd_band": ["20-30%", "20-30%", "80-90%"],
            "age_band": ["0-35", "0-35", "35-55"],
            "num_of_prev_attempts": [0, 1, 0],
            "studied_credits": [60, 120, 60],
            "disability": ["N", "N", "Y"],
            "final_result": ["Pass", "Withdrawn", "Fail"],
        }
    ).to_csv(root / "studentInfo.csv", index=False)
    pd.DataFrame(
        {
            "code_module": ["AAA", "BBB", "AAA"],
            "code_presentation": ["2013J", "2014J", "2013J"],
            "id_student": [7, 7, 9],
            "date_registration": [-20, -12, -7],
        }
    ).to_csv(root / "studentRegistration.csv", index=False)
    pd.DataFrame(
        {
            "code_module": ["AAA", "BBB", "AAA"],
            "code_presentation": ["2013J", "2014J", "2013J"],
            "id_student": [7, 7, 9],
            "id_site": [101, 201, 101],
            "date": [1, 2, 3],
            "sum_click": [4, 5, 2],
        }
    ).to_csv(root / "studentVle.csv", index=False)
    pd.DataFrame(
        columns=["id_assessment", "id_student", "date_submitted", "score"]
    ).to_csv(root / "studentAssessment.csv", index=False)
    pd.DataFrame(
        columns=["code_module", "code_presentation", "id_assessment", "assessment_type", "date", "weight"]
    ).to_csv(root / "assessments.csv", index=False)
    pd.DataFrame(
        {
            "id_site": [101, 201],
            "code_module": ["AAA", "BBB"],
            "code_presentation": ["2013J", "2014J"],
            "activity_type": ["resource", "forumng"],
        }
    ).to_csv(root / "vle.csv", index=False)


def test_oulad_preserves_underlying_student_for_person_level_split(tmp_path: Path) -> None:
    raw_dir = tmp_path / "oulad"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    _write_oulad_fixture(raw_dir)

    [(csv_path, meta_path)] = process_oulad(raw_dir, processed_dir, weeks=(4,))
    df = pd.read_csv(csv_path)
    spec = DatasetSpec.load(meta_path)

    learner_seven = df[df["person_id"] == 7]
    assert set(learner_seven["course_id"]) == {"AAA_2013J", "BBB_2014J"}
    assert learner_seven["learner_id"].nunique() == 2
    _assert_split_metadata_is_not_released(df, spec)


def test_mooc_preserves_underlying_user_for_person_level_split(tmp_path: Path) -> None:
    raw_path = tmp_path / "mooc.csv"
    processed_dir = tmp_path / "processed"
    pd.DataFrame(
        {
            "course_id": ["HarvardX/CB22x/2013_Spring", "HarvardX/PH207x/2012_Fall", "MITx/6.002x/2012_Fall"],
            "userid_DI": ["user-7", "user-7", "user-9"],
            "registered": [1, 1, 1],
            "certified": [1, 0, 0],
            "viewed": [1, 1, 1],
            "explored": [1, 0, 1],
            "nevents": [20, 4, 10],
            "ndays_act": [5, 2, 3],
            "nplay_video": [3, 1, 2],
            "nchapters": [4, 1, 2],
            "nforum_posts": [0, 1, 0],
            "final_cc_cname_DI": ["United States", "United States", "India"],
            "LoE_DI": ["Bachelor's", "Bachelor's", "Secondary"],
            "gender": ["f", "f", "m"],
            "YoB": [1988, 1988, 1975],
            "start_time_DI": ["2013-01-01", "2012-09-01", "2012-09-01"],
            "last_event_DI": ["2013-02-01", "2012-09-10", "2012-10-01"],
        }
    ).to_csv(raw_path, index=False)

    csv_path, meta_path = process_mooc_harvardx(raw_path, processed_dir, sample_n=10)
    df = pd.read_csv(csv_path)
    spec = DatasetSpec.load(meta_path)

    learner_seven = df[df["person_id"] == "user-7"]
    assert set(learner_seven["course_id"]) == {
        "HarvardX/CB22x/2013_Spring",
        "HarvardX/PH207x/2012_Fall",
    }
    assert learner_seven["learner_id"].nunique() == 2
    _assert_split_metadata_is_not_released(df, spec)


def test_legacy_dataset_specs_default_to_row_level_split() -> None:
    spec = DatasetSpec.from_dict(
        {
            "name": "legacy",
            "target_col": "target",
            "id_col": "row_id",
            "categorical_cols": [],
            "numeric_cols": [],
            "protected_cols": [],
        }
    )
    assert spec.split_group_col is None
