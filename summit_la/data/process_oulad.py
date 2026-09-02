from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd

from summit_la.config import DatasetSpec
from summit_la.data.download import find_file


KEYS = ["code_module", "code_presentation", "id_student"]
COURSE_KEYS = ["code_module", "code_presentation"]


def _coarsen_imd(x: object) -> str:
    if pd.isna(x) or str(x).strip() in {"", "nan", "?"}:
        return "missing"
    s = str(x)
    if s.startswith(("0-10", "10-20", "20-30")):
        return "low"
    if s.startswith(("30-40", "40-50", "50-60", "60-70")):
        return "middle"
    return "high"


def _coarsen_education(x: object) -> str:
    s = str(x).lower()
    if "no formal" in s or "lower" in s:
        return "low"
    if "a level" in s or "he qualification" in s:
        return "medium"
    if "post graduate" in s:
        return "high"
    return str(x)


def _coarsen_credits(x: float) -> str:
    try:
        v = float(x)
    except Exception:
        return "missing"
    if v <= 60:
        return "low"
    if v <= 120:
        return "normal"
    return "high"


def _coarsen_prev_attempts(x: float) -> str:
    try:
        v = int(x)
    except Exception:
        return "missing"
    if v <= 0:
        return "0"
    if v == 1:
        return "1"
    return "2+"


def _load_oulad_tables(extracted_dir: Path) -> dict:
    files = {
        "studentInfo": "studentInfo.csv",
        "studentVle": "studentVle.csv",
        "studentAssessment": "studentAssessment.csv",
        "assessments": "assessments.csv",
        "studentRegistration": "studentRegistration.csv",
        "vle": "vle.csv",
    }
    tables = {}
    for key, fname in files.items():
        path = find_file(extracted_dir, fname)
        tables[key] = pd.read_csv(path)
    return tables


def _base_student_table(tables: dict) -> pd.DataFrame:
    info = tables["studentInfo"].copy()
    # `learner_id` identifies a registration, while `person_id` identifies the
    # same learner across module presentations.  The latter is split-only
    # metadata and is deliberately excluded from every feature list below.
    info["person_id"] = info["id_student"]
    info["learner_id"] = (
        info["code_module"].astype(str)
        + "_"
        + info["code_presentation"].astype(str)
        + "_"
        + info["id_student"].astype(str)
    )
    info["course_id"] = info["code_module"].astype(str) + "_" + info["code_presentation"].astype(str)
    info["imd_band3"] = info["imd_band"].map(_coarsen_imd)
    info["highest_education3"] = info["highest_education"].map(_coarsen_education)
    info["studied_credits_bin"] = info["studied_credits"].map(_coarsen_credits)
    info["prev_attempts_bin"] = info["num_of_prev_attempts"].map(_coarsen_prev_attempts)

    reg = tables["studentRegistration"].copy()
    reg_small = reg[KEYS + ["date_registration", "date_unregistration"]].copy()
    info = info.merge(reg_small, on=KEYS, how="left")
    for column in ["date_registration", "date_unregistration"]:
        info[column] = pd.to_numeric(info[column], errors="coerce")
    return info


def _prospective_landmark_cohort(base: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    """Return learners whose outcome is still unknown at the landmark.

    Registration and withdrawal dates are expressed as days relative to the
    module-presentation start. A learner must have registered by the end of the
    landmark day and must not have withdrawn on or before it. Withdrawn records
    without a recorded withdrawal date are excluded because their prospective
    eligibility cannot be established.
    """

    work = base.copy()
    registered = work["date_registration"].notna() & work["date_registration"].le(cutoff)
    still_enrolled = work["date_unregistration"].isna() | work["date_unregistration"].gt(cutoff)
    withdrawal_time_known = ~work["final_result"].eq("Withdrawn") | work["date_unregistration"].notna()
    work = work.loc[registered & still_enrolled & withdrawal_time_known].copy()
    work["at_risk"] = work["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
    return work


def _vle_features(tables: dict, week: int) -> pd.DataFrame:
    cutoff = week * 7
    svle = tables["studentVle"].copy()
    svle["date"] = pd.to_numeric(svle["date"], errors="coerce")
    svle["sum_click"] = pd.to_numeric(svle["sum_click"], errors="coerce").fillna(0)
    svle = svle[(svle["date"] >= 0) & (svle["date"] <= cutoff)].copy()
    if svle.empty:
        return pd.DataFrame(columns=KEYS)
    agg = svle.groupby(KEYS).agg(
        **{
            f"clicks_week{week}": ("sum_click", "sum"),
            f"active_days_week{week}": ("date", "nunique"),
            f"vle_events_week{week}": ("sum_click", "size"),
            f"resource_diversity_week{week}": ("id_site", "nunique"),
        }
    ).reset_index()

    try:
        vle = tables["vle"][["id_site", "code_module", "code_presentation", "activity_type"]]
        typed = svle.merge(vle, on=["id_site", "code_module", "code_presentation"], how="left")
        top_types = ["forumng", "oucontent", "resource", "homepage", "subpage", "url"]
        pivot = (
            typed[typed["activity_type"].isin(top_types)]
            .pivot_table(index=KEYS, columns="activity_type", values="sum_click", aggfunc="sum", fill_value=0)
            .reset_index()
        )
        pivot.columns = [
            f"clicks_{c}_week{week}" if c not in KEYS else c for c in pivot.columns
        ]
        agg = agg.merge(pivot, on=KEYS, how="left")
    except Exception:
        pass
    return agg


def _assessment_features(tables: dict, week: int) -> pd.DataFrame:
    cutoff = week * 7
    assessments = tables["assessments"].copy()
    assessments["date"] = pd.to_numeric(assessments["date"], errors="coerce")
    assessments["weight"] = pd.to_numeric(assessments["weight"], errors="coerce")
    assessments = assessments[assessments["date"].notna()].copy()
    due = assessments[(assessments["date"] >= 0) & (assessments["date"] <= cutoff)].copy()

    base_keys = tables["studentInfo"][KEYS].drop_duplicates().copy()
    if due.empty:
        base_keys[f"assessments_due_week{week}"] = 0
        base_keys[f"submitted_count_week{week}"] = 0
        base_keys[f"weighted_score_week{week}"] = 0.0
        base_keys[f"missing_assessments_week{week}"] = 0
        base_keys[f"late_rate_week{week}"] = 0.0
        base_keys[f"mean_score_week{week}"] = np.nan
        base_keys[f"avg_delay_week{week}"] = np.nan
        return base_keys

    due_counts = due.groupby(COURSE_KEYS).agg(
        **{f"assessments_due_week{week}": ("id_assessment", "nunique")}
    ).reset_index()

    sa = tables["studentAssessment"].copy()
    sa["date_submitted"] = pd.to_numeric(sa["date_submitted"], errors="coerce")
    sa["score"] = pd.to_numeric(sa["score"], errors="coerce")
    joined = sa.merge(assessments, on="id_assessment", how="left")
    joined = joined[(joined["date"].notna()) & (joined["date"] >= 0) & (joined["date"] <= cutoff)].copy()
    joined = joined[joined["date_submitted"].fillna(np.inf) <= cutoff].copy()
    joined["submission_delay"] = joined["date_submitted"] - joined["date"]
    joined["late_submission"] = (joined["submission_delay"] > 0).astype(int)
    joined["weighted_score_component"] = joined["score"] * joined["weight"].fillna(0) / 100.0

    if joined.empty:
        submitted = pd.DataFrame(columns=KEYS)
    else:
        submitted = joined.groupby(KEYS).agg(
            **{
                f"submitted_count_week{week}": ("id_assessment", "nunique"),
                f"mean_score_week{week}": ("score", "mean"),
                f"weighted_score_week{week}": ("weighted_score_component", "sum"),
                f"avg_delay_week{week}": ("submission_delay", "mean"),
                f"late_rate_week{week}": ("late_submission", "mean"),
            }
        ).reset_index()

    features = base_keys.merge(due_counts, on=COURSE_KEYS, how="left")
    features[f"assessments_due_week{week}"] = features[f"assessments_due_week{week}"].fillna(0)
    features = features.merge(submitted, on=KEYS, how="left")
    for c in [f"submitted_count_week{week}", f"weighted_score_week{week}", f"late_rate_week{week}"]:
        if c in features:
            features[c] = features[c].fillna(0)
    features[f"missing_assessments_week{week}"] = (
        features[f"assessments_due_week{week}"] - features[f"submitted_count_week{week}"].fillna(0)
    )
    return features

def process_oulad(
    extracted_dir: str | Path,
    processed_dir: str | Path = "data/processed",
    weeks: Iterable[int] = (8,),
    sample_max_rows: int | None = None,
) -> List[Tuple[Path, Path]]:
    extracted_dir = Path(extracted_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    weeks = tuple(int(week) for week in weeks)
    if weeks != (8,):
        raise ValueError("The maintained OULAD task uses one fixed prospective landmark: week 8.")

    tables = _load_oulad_tables(extracted_dir)
    base = _base_student_table(tables)

    outputs: List[Tuple[Path, Path]] = []
    for week in weeks:
        cutoff = week * 7
        df = _prospective_landmark_cohort(base, cutoff)
        vle = _vle_features(tables, week)
        assess = _assessment_features(tables, week)
        if not vle.empty:
            df = df.merge(vle, on=KEYS, how="left")
        if not assess.empty:
            df = df.merge(assess, on=KEYS, how="left")
        numeric_prefixes = [
            f"clicks_week{week}",
            f"active_days_week{week}",
            f"vle_events_week{week}",
            f"resource_diversity_week{week}",
            f"submitted_count_week{week}",
            f"weighted_score_week{week}",
            f"missing_assessments_week{week}",
            f"late_rate_week{week}",
        ]
        # fill count-like missing values with zero. Leave mean score/delay missing if no submission.
        for col in df.columns:
            if col.startswith("clicks_") or col in numeric_prefixes:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        for col in [f"mean_score_week{week}", f"avg_delay_week{week}"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        if sample_max_rows is not None and len(df) > sample_max_rows:
            df = df.sample(sample_max_rows, random_state=42).reset_index(drop=True)

        categorical_cols = [
            "course_id",
            "code_module",
            "code_presentation",
            "gender",
            "region",
            "highest_education3",
            "imd_band3",
            "age_band",
            "prev_attempts_bin",
            "studied_credits_bin",
            "disability",
        ]
        numeric_cols = [
            "date_registration",
            f"clicks_week{week}",
            f"active_days_week{week}",
            f"vle_events_week{week}",
            f"resource_diversity_week{week}",
            f"submitted_count_week{week}",
            f"mean_score_week{week}",
            f"weighted_score_week{week}",
            f"avg_delay_week{week}",
            f"late_rate_week{week}",
            f"assessments_due_week{week}",
            f"missing_assessments_week{week}",
        ]
        # include activity type click columns if present
        for col in df.columns:
            if col.startswith("clicks_") and col.endswith(f"_week{week}") and col not in numeric_cols:
                numeric_cols.append(col)

        keep = ["learner_id", "person_id", "at_risk"] + categorical_cols + numeric_cols
        out = df[keep].copy()
        for col in categorical_cols:
            out[col] = out[col].astype(str).fillna("__MISSING__")
        for col in numeric_cols:
            out[col] = pd.to_numeric(out[col], errors="coerce")

        name = f"oulad_week{week}"
        spec = DatasetSpec(
            name=name,
            target_col="at_risk",
            id_col="learner_id",
            split_group_col="person_id",
            course_col="course_id",
            categorical_cols=categorical_cols,
            numeric_cols=numeric_cols,
            protected_cols=["gender", "disability", "highest_education3", "imd_band3", "age_band"],
            intersectional_pairs=[
                ("disability", "highest_education3"),
                ("gender", "age_band"),
                ("imd_band3", "highest_education3"),
            ],
            week=week,
            positive_label=1,
        )
        csv_path = processed_dir / f"{name}.csv"
        meta_path = processed_dir / f"{name}.meta.json"
        out.to_csv(csv_path, index=False)
        spec.save(meta_path)
        outputs.append((csv_path, meta_path))
    return outputs
