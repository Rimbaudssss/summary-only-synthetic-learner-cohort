from __future__ import annotations

from pathlib import Path

import pandas as pd

from summit_la.config import DatasetSpec, DisclosurePolicy
from summit_la.data.process_uci import (
    SPLIT_GROUP_COL,
    UCI_STUDENT_MATCH_COLS,
    process_uci_student,
)
from summit_la.evaluation.modeling import make_pipeline
from summit_la.summary.card import build_summary_card


def _student_row(**overrides) -> dict:
    row = {
        "school": "GP",
        "sex": "M",
        "age": 17,
        "address": "U",
        "famsize": "GT3",
        "Pstatus": "T",
        "Medu": 3,
        "Fedu": 2,
        "Mjob": "teacher",
        "Fjob": "services",
        "reason": "course",
        "guardian": "mother",
        "traveltime": 1,
        "studytime": 2,
        "failures": 0,
        "schoolsup": "no",
        "famsup": "yes",
        "paid": "no",
        "activities": "yes",
        "nursery": "yes",
        "higher": "yes",
        "internet": "yes",
        "romantic": "no",
        "famrel": 4,
        "freetime": 3,
        "goout": 2,
        "Dalc": 1,
        "Walc": 2,
        "health": 5,
        "absences": 2,
        "G1": 9,
        "G2": 10,
        "G3": 8,
    }
    row.update(overrides)
    return row


def _write_subjects(extracted_dir: Path) -> None:
    extracted_dir.mkdir(parents=True, exist_ok=True)
    math = pd.DataFrame(
        [
            _student_row(),
            _student_row(sex="F", guardian="father", G3=13),
        ]
    )
    portuguese = pd.DataFrame(
        [
            # Non-key fields and the outcome may differ across subjects. The
            # official 13-column identity key must still link this learner.
            _student_row(guardian="father", studytime=4, absences=11, G1=14, G2=15, G3=16),
            _student_row(address="R", guardian="other", G3=12),
        ]
    )
    math.to_csv(extracted_dir / "student-mat.csv", sep=";", index=False)
    portuguese.to_csv(extracted_dir / "student-por.csv", sep=";", index=False)


def test_uci_both_uses_stable_official_cross_subject_group_identity(tmp_path):
    extracted = tmp_path / "extracted"
    _write_subjects(extracted)

    csv_path, meta_path = process_uci_student(extracted, tmp_path / "processed", subjects="both")
    frame = pd.read_csv(csv_path)
    spec = DatasetSpec.load(meta_path)

    assert UCI_STUDENT_MATCH_COLS == [
        "school",
        "sex",
        "age",
        "address",
        "famsize",
        "Pstatus",
        "Medu",
        "Fedu",
        "Mjob",
        "Fjob",
        "reason",
        "nursery",
        "internet",
    ]
    assert spec.split_group_col == SPLIT_GROUP_COL
    linked = frame.loc[
        frame["sex"].eq("M") & frame["address"].eq("U"),
        ["course_id", SPLIT_GROUP_COL],
    ]
    assert set(linked["course_id"]) == {"Mathematics", "Portuguese"}
    assert linked[SPLIT_GROUP_COL].nunique() == 1
    assert linked[SPLIT_GROUP_COL].iloc[0].startswith("UCI_GROUP_")

    # Reprocessing the same source must produce the same pseudonymous groups.
    second_csv, _ = process_uci_student(extracted, tmp_path / "processed_again", subjects="both")
    second = pd.read_csv(second_csv)
    assert frame[["learner_id", SPLIT_GROUP_COL]].equals(
        second[["learner_id", SPLIT_GROUP_COL]]
    )


def test_uci_single_subject_groups_each_row_and_excludes_group_from_features(tmp_path):
    extracted = tmp_path / "extracted"
    _write_subjects(extracted)

    csv_path, meta_path = process_uci_student(extracted, tmp_path / "processed", subjects="mat")
    frame = pd.read_csv(csv_path)
    spec = DatasetSpec.load(meta_path)

    assert spec.split_group_col == SPLIT_GROUP_COL
    assert frame[SPLIT_GROUP_COL].is_unique
    assert frame[SPLIT_GROUP_COL].tolist() == frame[spec.id_col].tolist()
    assert SPLIT_GROUP_COL not in spec.categorical_cols
    assert SPLIT_GROUP_COL not in spec.numeric_cols

    pipeline = make_pipeline(spec)
    preprocess = pipeline.named_steps["preprocess"]
    model_columns = [column for _, _, columns in preprocess.transformers for column in columns]
    assert SPLIT_GROUP_COL not in model_columns

    card, released_frame = build_summary_card(
        frame,
        spec,
        level="S4",
        policy=DisclosurePolicy(min_cell=1),
    )
    assert SPLIT_GROUP_COL not in released_frame.columns
    assert SPLIT_GROUP_COL not in card.categorical_cols
    assert SPLIT_GROUP_COL not in card.numeric_cols
    assert all(SPLIT_GROUP_COL not in table.dims for table in card.tables.values())
