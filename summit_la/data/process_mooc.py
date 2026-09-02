from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

from summit_la.config import DatasetSpec


FOLLOWUP_DAYS = 28


def _age_band(age: object) -> str:
    value = pd.to_numeric(pd.Series([age]), errors="coerce").iloc[0]
    if pd.isna(value):
        return "missing"
    age = int(value)
    if age < 13 or age > 90:
        return "missing"
    if age < 18:
        return "under_18"
    if age <= 24:
        return "18-24"
    if age <= 34:
        return "25-34"
    if age <= 44:
        return "35-44"
    if age <= 54:
        return "45-54"
    return "55+"


def _month_label(x: pd.Series) -> pd.Series:
    dt = pd.to_datetime(x, errors="coerce", format="mixed")
    return dt.dt.month.fillna(0).astype(int).astype(str).replace({"0": "missing"})


def _top_categories(s: pd.Series, top_n: int = 12) -> pd.Series:
    clean = s.astype(str).replace({"nan": "missing", "NA": "missing", "": "missing"}).fillna("missing")
    top = set(clean.value_counts(dropna=False).head(top_n).index)
    return clean.where(clean.isin(top), "__OTHER__")


def process_mooc_harvardx(
    raw_file: str | Path,
    processed_dir: str | Path = "data/processed",
    sample_n: int = 50_000,
    seed: int = 42,
) -> Tuple[Path, Path]:
    """Build one registration-time HarvardX 28-day disengagement task.

    The public person-course file contains only full-course engagement totals,
    not timestamped events. Those totals are deliberately excluded so this
    task remains prospective: every predictor is available when the learner
    registers. The outcome is whether any interaction occurs after day 28.
    """
    raw_file = Path(raw_file)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    if sample_n <= 0:
        raise ValueError("sample_n must be positive")

    df = pd.read_csv(raw_file, low_memory=False)
    for col in ["registered", "YoB"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    registration_date = pd.to_datetime(df["start_time_DI"], errors="coerce", format="mixed")
    last_event_date = pd.to_datetime(df["last_event_DI"], errors="coerce", format="mixed")
    registered = df["registered"].fillna(0).astype(int).eq(1)
    internally_consistent = df["incomplete_flag"].isna() & (
        last_event_date.isna() | last_event_date.ge(registration_date)
    )
    observable = registered & registration_date.notna() & internally_consistent

    # The release has no official course-end field. The latest internally
    # consistent event in each course is therefore used as a conservative
    # recording boundary; learners without 28 days of observable follow-up are
    # excluded rather than labelled as disengaged.
    recording_end = (
        last_event_date.where(observable).groupby(df["course_id"]).transform("max")
    )
    outcome_date = registration_date + pd.Timedelta(days=FOLLOWUP_DAYS)
    eligible = observable & outcome_date.le(recording_end)

    first_registration = registration_date.where(observable).groupby(df["course_id"]).transform(
        "min"
    )
    age = registration_date.dt.year - df["YoB"]
    df["age_at_registration"] = age.where(age.between(13, 90))
    df["registration_lag_days"] = (registration_date - first_registration).dt.days.clip(
        lower=0
    )
    df["at_risk"] = (last_event_date.isna() | last_event_date.le(outcome_date)).astype(int)
    df = df.loc[eligible].copy()

    if len(df) > sample_n:
        df = df.sample(n=sample_n, random_state=seed).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    # `learner_id` identifies a person-course record. `person_id` preserves the
    # underlying learner across courses solely for leakage-safe splitting.
    df["person_id"] = df["userid_DI"]
    df["learner_id"] = df["course_id"].astype(str) + "_" + df["userid_DI"].astype(str)
    df["country_group"] = _top_categories(df["final_cc_cname_DI"], top_n=12)
    df["education_level"] = (
        df["LoE_DI"].astype(str).replace({"nan": "missing", "NA": "missing", "": "missing"}).fillna("missing")
    )
    df["gender"] = (
        df["gender"]
        .astype(str)
        .replace({"nan": "missing", "NA": "missing", "": "missing", " ": "missing"})
        .fillna("missing")
    )
    df["age_band"] = df["age_at_registration"].map(_age_band)
    df["registration_month"] = _month_label(df["start_time_DI"])

    numeric_cols = ["age_at_registration", "registration_lag_days"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    categorical_cols = [
        "course_id",
        "country_group",
        "education_level",
        "gender",
        "age_band",
        "registration_month",
    ]
    keep = ["learner_id", "person_id", "at_risk"] + categorical_cols + numeric_cols
    out = df[keep].copy()
    for col in categorical_cols:
        out[col] = out[col].astype(str).fillna("missing")

    name = f"mooc_harvardx_day{FOLLOWUP_DAYS}_{len(out) // 1000}k"
    spec = DatasetSpec(
        name=name,
        target_col="at_risk",
        id_col="learner_id",
        split_group_col="person_id",
        course_col="course_id",
        categorical_cols=categorical_cols,
        numeric_cols=numeric_cols,
        protected_cols=["gender", "education_level", "country_group", "age_band"],
        intersectional_pairs=[
            ("gender", "education_level"),
            ("country_group", "education_level"),
            ("gender", "age_band"),
        ],
        positive_label=1,
    )

    csv_path = processed_dir / f"{name}.csv"
    meta_path = processed_dir / f"{name}.meta.json"
    out.to_csv(csv_path, index=False)
    spec.save(meta_path)
    return csv_path, meta_path
