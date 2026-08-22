from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from summit_la.config import DatasetSpec


def _course_part(course_id: object, idx: int, default: str) -> str:
    parts = str(course_id).split("/")
    if len(parts) > idx and parts[idx]:
        return parts[idx]
    return default


def _age_band(yob: object) -> str:
    year = pd.to_numeric(pd.Series([yob]), errors="coerce").iloc[0]
    if pd.isna(year):
        return "missing"
    age = 2013 - int(year)
    if age < 18 or age > 90:
        return "missing"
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
    dt = pd.to_datetime(x, errors="coerce")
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
    """Process HarvardX person-course MOOC records into SUMMIT-LA format."""
    raw_file = Path(raw_file)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_file)
    for col in ["registered", "viewed", "explored", "certified", "nevents", "ndays_act", "nplay_video", "nchapters", "nforum_posts"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[df["registered"].fillna(0).astype(int) == 1].copy()
    df["certified"] = df["certified"].fillna(0).astype(int)
    df["at_risk"] = (1 - df["certified"]).astype(int)

    if len(df) > sample_n:
        df = df.sample(n=sample_n, random_state=seed).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    # `learner_id` identifies a person-course record. `person_id` preserves the
    # underlying learner across courses solely for leakage-safe splitting.
    df["person_id"] = df["userid_DI"]
    df["learner_id"] = df["course_id"].astype(str) + "_" + df["userid_DI"].astype(str)
    df["institution"] = df["course_id"].map(lambda x: _course_part(x, 0, "unknown"))
    df["course_code"] = df["course_id"].map(lambda x: _course_part(x, 1, "unknown"))
    df["term"] = df["course_id"].map(lambda x: _course_part(x, 2, "unknown"))
    df["country_group"] = _top_categories(df["final_cc_cname_DI"], top_n=12)
    df["education_level"] = (
        df["LoE_DI"].astype(str).replace({"nan": "missing", "NA": "missing", "": "missing"}).fillna("missing")
    )
    df["gender"] = df["gender"].astype(str).replace({"nan": "missing", "NA": "missing", "": "missing"}).fillna("missing")
    df["age_band"] = df["YoB"].map(_age_band)
    df["start_month"] = _month_label(df["start_time_DI"])

    start = pd.to_datetime(df["start_time_DI"], errors="coerce")
    last = pd.to_datetime(df["last_event_DI"], errors="coerce")
    df["days_active_span"] = (last - start).dt.days.clip(lower=0)

    numeric_cols = [
        "viewed",
        "explored",
        "nevents",
        "ndays_act",
        "nplay_video",
        "nchapters",
        "nforum_posts",
        "days_active_span",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    categorical_cols = [
        "course_id",
        "institution",
        "course_code",
        "term",
        "country_group",
        "education_level",
        "gender",
        "age_band",
        "start_month",
    ]
    keep = ["learner_id", "person_id", "at_risk"] + categorical_cols + numeric_cols
    out = df[keep].copy()
    for col in categorical_cols:
        out[col] = out[col].astype(str).fillna("missing")

    name = f"mooc_harvardx_{len(out) // 1000}k"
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
