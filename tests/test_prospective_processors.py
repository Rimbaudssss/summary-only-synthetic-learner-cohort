from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd
import pytest

from summit_la.config import DatasetSpec
from summit_la.data.process_mooc import process_mooc_harvardx
from summit_la.data.process_oulad import (
    KEYS,
    _base_student_table,
    _load_oulad_tables,
    _prospective_landmark_cohort,
    process_oulad,
)
from summit_la.data.splitting import binary_group_train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OULAD_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "oulad" / "extracted"
MOOC_RAW_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "mooc_harvardx"
    / "HXPC13_DI_v3_11-13-2019.csv"
)

OULAD_LEAKAGE_FIELDS = {"final_result", "date_unregistration"}
MOOC_POST_OUTCOME_FIELDS = {
    "certified",
    "viewed",
    "explored",
    "grade",
    "incomplete_flag",
    "last_event",
    "last_event_DI",
    "nevents",
    "ndays_act",
    "nplay_video",
    "nchapters",
    "nforum_posts",
    "days_active_span",
}


def _released_features(spec: DatasetSpec) -> set[str]:
    return set(spec.categorical_cols) | set(spec.numeric_cols)


def _minimal_oulad_tables() -> dict[str, pd.DataFrame]:
    student_info = pd.DataFrame(
        [
            # Included at the exact registration boundary.
            ("AAA", "2013J", 1, "Pass"),
            # Included because withdrawal happens after the landmark.
            ("AAA", "2013J", 2, "Fail"),
            # Excluded at the exact withdrawal boundary.
            ("AAA", "2013J", 3, "Withdrawn"),
            # Excluded because registration happens after the landmark.
            ("AAA", "2013J", 4, "Pass"),
            # Excluded because a withdrawn learner has no known withdrawal date.
            ("AAA", "2013J", 5, "Withdrawn"),
        ],
        columns=KEYS + ["final_result"],
    )
    student_info = student_info.assign(
        imd_band="20-30%",
        highest_education="A Level or Equivalent",
        studied_credits=60,
        num_of_prev_attempts=0,
        gender="F",
        region="Test Region",
        age_band="0-35",
        disability="N",
    )
    student_registration = pd.DataFrame(
        [
            ("AAA", "2013J", 1, 56, None),
            ("AAA", "2013J", 2, 0, 57),
            ("AAA", "2013J", 3, 0, 56),
            ("AAA", "2013J", 4, 57, None),
            ("AAA", "2013J", 5, 0, None),
        ],
        columns=KEYS + ["date_registration", "date_unregistration"],
    )
    return {
        "studentInfo": student_info,
        "studentRegistration": student_registration,
    }


def _stub_vle_features(tables: dict, week: int) -> pd.DataFrame:
    frame = tables["studentInfo"][KEYS].copy()
    for name in (
        f"clicks_week{week}",
        f"active_days_week{week}",
        f"vle_events_week{week}",
        f"resource_diversity_week{week}",
    ):
        frame[name] = 1
    return frame


def _stub_assessment_features(tables: dict, week: int) -> pd.DataFrame:
    frame = tables["studentInfo"][KEYS].copy()
    values = {
        f"assessments_due_week{week}": 1,
        f"submitted_count_week{week}": 1,
        f"mean_score_week{week}": 70.0,
        f"weighted_score_week{week}": 7.0,
        f"missing_assessments_week{week}": 0,
        f"avg_delay_week{week}": 0.0,
        f"late_rate_week{week}": 0.0,
    }
    return frame.assign(**values)


def test_oulad_landmark_eligibility_boundaries() -> None:
    base = _base_student_table(_minimal_oulad_tables())

    cohort = _prospective_landmark_cohort(base, cutoff=56)

    assert set(cohort["id_student"]) == {1, 2}
    assert dict(zip(cohort["id_student"], cohort["at_risk"], strict=True)) == {1: 0, 2: 1}
    assert cohort["date_registration"].le(56).all()
    assert (cohort["date_unregistration"].isna() | cohort["date_unregistration"].gt(56)).all()


@pytest.mark.parametrize("weeks", [(4,), (12,), (4, 8, 12), (8, 8)])
def test_oulad_rejects_every_noncanonical_landmark(tmp_path: Path, weeks: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="one fixed prospective landmark: week 8"):
        process_oulad(tmp_path, tmp_path, weeks=weeks)


def test_oulad_processed_schema_is_week8_and_leakage_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module("summit_la.data.process_oulad")
    tables = _minimal_oulad_tables()
    monkeypatch.setattr(module, "_load_oulad_tables", lambda _: tables)
    monkeypatch.setattr(module, "_vle_features", _stub_vle_features)
    monkeypatch.setattr(module, "_assessment_features", _stub_assessment_features)

    [(csv_path, meta_path)] = process_oulad(tmp_path, tmp_path, weeks=(8,))
    frame = pd.read_csv(csv_path)
    spec = DatasetSpec.load(meta_path)

    assert spec.week == 8
    assert set(frame["person_id"]) == {1, 2}
    assert OULAD_LEAKAGE_FIELDS.isdisjoint(frame.columns)
    assert OULAD_LEAKAGE_FIELDS.isdisjoint(_released_features(spec))
    assert spec.target_col == "at_risk"
    assert spec.split_group_col == "person_id"


def test_local_oulad_strict_cohort_regression() -> None:
    required = ["studentInfo.csv", "studentRegistration.csv"]
    if not all((OULAD_RAW_DIR / name).exists() for name in required):
        pytest.skip("local OULAD raw tables are not available")

    tables = _load_oulad_tables(OULAD_RAW_DIR)
    cohort = _prospective_landmark_cohort(_base_student_table(tables), cutoff=56)

    assert len(cohort) == 26_413
    assert cohort["learner_id"].nunique() == 26_413
    assert cohort["person_id"].nunique() == 24_027
    assert int(cohort["at_risk"].sum()) == 11_032
    assert cohort["date_registration"].le(56).all()
    assert (cohort["date_unregistration"].isna() | cohort["date_unregistration"].gt(56)).all()


def test_mooc_registration_schema_and_derived_features(tmp_path: Path) -> None:
    raw = pd.DataFrame(
        {
            "userid_DI": [101, 102, 103, 104, 105, 106, 107],
            "course_id": ["HX/A/1"] * 7,
            "registered": [1] * 7,
            "certified": [0, 1, 0, 0, 0, 0, 1],
            "YoB": [1984, 1970, 1990, 1980, 1985, 1992, 1975],
            "start_time_DI": [
                "2014-01-01",
                "2014-01-03",
                "2014-01-05",
                "2014-01-01",
                "2014-02-01",
                "2014-03-20",
                "2014-01-01",
            ],
            "final_cc_cname_DI": ["United States"] * 7,
            "LoE_DI": ["Bachelor's"] * 7,
            "gender": ["f", "m", "f", "m", "f", "m", "f"],
            "viewed": [1] * 7,
            "explored": [1, 1, 0, 0, 0, 0, 1],
            "grade": [0.0, 0.9, 0.1, 0.0, 0.0, 0.0, 0.8],
            # Exact day 28 is risk; day 29 is retained. Rows 104--106
            # exercise incomplete, reversed-date, and right-censoring filters.
            "last_event_DI": [
                "2014-01-29",
                "2014-02-01",
                None,
                "2014-03-01",
                "2014-01-31",
                "2014-04-01",
                "2014-04-01",
            ],
            "incomplete_flag": [None, None, None, 1, None, None, None],
            "nevents": [10, 20, 5, 0, 0, 1, 100],
            "ndays_act": [2, 4, 1, 0, 0, 1, 20],
            "nplay_video": [3, 4, 0, 0, 0, 0, 10],
            "nchapters": [2, 3, 1, 0, 0, 1, 8],
            "nforum_posts": [0, 1, 0, 0, 0, 0, 2],
            "days_active_span": [20, 30, 2, 0, 0, 1, 90],
        }
    )
    raw_path = tmp_path / "mooc.csv"
    raw.to_csv(raw_path, index=False)

    csv_path, meta_path = process_mooc_harvardx(raw_path, tmp_path, sample_n=100, seed=42)
    frame = pd.read_csv(csv_path)
    spec = DatasetSpec.load(meta_path)

    assert len(frame) == 4
    assert MOOC_POST_OUTCOME_FIELDS.isdisjoint(frame.columns)
    assert MOOC_POST_OUTCOME_FIELDS.isdisjoint(_released_features(spec))
    assert set(spec.numeric_cols) == {"age_at_registration", "registration_lag_days"}
    assert spec.split_group_col == "person_id"
    assert spec.name == "mooc_harvardx_day28_0k"

    by_person = frame.set_index("person_id")
    assert by_person.loc[101, "age_at_registration"] == pytest.approx(30)
    assert by_person.loc[102, "registration_lag_days"] == pytest.approx(2)
    assert by_person.loc[103, "registration_lag_days"] == pytest.approx(4)
    assert by_person["at_risk"].to_dict() == {101: 1, 102: 0, 103: 1, 107: 0}


@pytest.fixture(scope="module")
def local_mooc_processed(tmp_path_factory: pytest.TempPathFactory) -> tuple[pd.DataFrame, DatasetSpec]:
    if not MOOC_RAW_FILE.exists():
        pytest.skip("local HarvardX person-course file is not available")
    output_dir = tmp_path_factory.mktemp("mooc_processed")
    csv_path, meta_path = process_mooc_harvardx(
        MOOC_RAW_FILE,
        output_dir,
        sample_n=50_000,
        seed=42,
    )
    return pd.read_csv(csv_path), DatasetSpec.load(meta_path)


def test_local_mooc_sample_regression(
    local_mooc_processed: tuple[pd.DataFrame, DatasetSpec],
) -> None:
    frame, spec = local_mooc_processed

    assert len(frame) == 50_000
    assert frame["person_id"].nunique() == 49_091
    assert int(frame["at_risk"].sum()) == 33_344
    assert spec.name == "mooc_harvardx_day28_50k"
    assert MOOC_POST_OUTCOME_FIELDS.isdisjoint(frame.columns)
    assert MOOC_POST_OUTCOME_FIELDS.isdisjoint(_released_features(spec))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_local_mooc_splits_are_learner_disjoint(
    local_mooc_processed: tuple[pd.DataFrame, DatasetSpec], seed: int
) -> None:
    frame, spec = local_mooc_processed

    train, test = binary_group_train_test_split(
        frame,
        target_col=spec.target_col,
        group_col=spec.split_group_col or "",
        test_size=0.30,
        seed=seed,
        positive_label=spec.positive_label,
    )

    train_people = set(train["person_id"])
    test_people = set(test["person_id"])
    assert train_people.isdisjoint(test_people)
    assert set(train["at_risk"]) == {0, 1}
    assert set(test["at_risk"]) == {0, 1}
